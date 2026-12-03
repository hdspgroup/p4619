"""
FIELD96
Forward ERT 3D con geometría serpentina de 96 electrodos
y protocolo polo-polo global.

Geometría basada en el notebook de adquisición:
- 96 electrodos
- área 50 x 50 m
- 5 pasadas horizontales
- trayectoria serpentina continua
- electrodos equiespaciados por longitud de arco

Protocolo:
- cada electrodo actúa como fuente A
- todos los otros 95 electrodos actúan como receptores M
- Nd = 96 * 95 = 9120

Modelo:
- background: 100 ohm-m
- anomalía conductora: 20 ohm-m
- centro: (0, 0, -15) m
- radio: 10 m

Validaciones:
1. geometría y número de datos
2. forward homogéneo SimPEG
3. forward con anomalía SimPEG
4. forward con anomalía PyTorch/ADERT
5. SimPEG vs PyTorch
6. respuesta física de la anomalía
7. intra-pass vs cross-pass
8. reciprocidad polo-polo
9. outputs reproducibles
"""

import json
import shutil
import sys
import platform
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import matplotlib.pyplot as plt

# Importar SimPEG antes de discretize para este entorno modificado
import SimPEG
from SimPEG import maps
from SimPEG.config import SimpegConfig
from SimPEG.electromagnetics.static import resistivity as dc
from discretize.utils import active_from_xyz

# Reutilizamos la topografía y la malla ya validadas en Forward 3D v1
from run_forward_3d import (
    build_topography,
    build_mesh,
)


# ============================================================
# 1. SERPENTINA DE 96 ELECTRODOS
# ============================================================

def build_serpentine_96(
    n_electrodes=96,
    extent=50.0,
    n_passes=5,
):
    """
    Reproduce la lógica geométrica del notebook:
    serpentina rectilínea continua en un cuadrado extent x extent,
    remuestreada uniformemente por longitud de arco.
    """

    xmin = -extent / 2.0
    xmax =  extent / 2.0
    ymax =  extent / 2.0
    ymin = -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x, y]

    path_parts = []

    for k, yk in enumerate(y_levels):

        # pasada horizontal
        if k % 2 == 0:
            seg = sample_line(
                (xmin, yk),
                (xmax, yk),
                n=400,
            )
        else:
            seg = sample_line(
                (xmax, yk),
                (xmin, yk),
                n=400,
            )

        path_parts.append(seg)

        # conector vertical hacia la siguiente pasada
        if k < n_passes - 1:

            y_next = y_levels[k + 1]

            if k % 2 == 0:
                conn = sample_line(
                    (xmax, yk),
                    (xmax, y_next),
                    n=120,
                )
            else:
                conn = sample_line(
                    (xmin, yk),
                    (xmin, y_next),
                    n=120,
                )

            path_parts.append(conn)

    # Camino continuo sin duplicar vértices
    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

    # Longitud de arco acumulada
    ds = np.sqrt(
        np.sum(
            np.diff(path_xy, axis=0) ** 2,
            axis=1,
        )
    )

    s = np.r_[
        0.0,
        np.cumsum(ds),
    ]

    total_length = float(s[-1])

    # 96 posiciones uniformes por longitud de arco
    s_uniform = np.linspace(
        0.0,
        total_length,
        n_electrodes,
    )

    x_e = np.interp(
        s_uniform,
        s,
        path_xy[:, 0],
    )

    y_e = np.interp(
        s_uniform,
        s,
        path_xy[:, 1],
    )

    z_e = np.zeros_like(x_e)

    electrodes = np.c_[
        x_e,
        y_e,
        z_e,
    ]

    # Identificador aproximado de pasada horizontal:
    # cada electrodo se asigna al nivel Y más cercano.
    # Los electrodos situados en conectores quedan asociados
    # a una de las dos pasadas vecinas.
    line_id = np.argmin(
        np.abs(
            y_e[:, None]
            - y_levels[None, :]
        ),
        axis=1,
    )

    target_spacing = (
        total_length
        / (n_electrodes - 1)
    )

    euclidean_spacing = np.linalg.norm(
        np.diff(
            electrodes[:, :2],
            axis=0,
        ),
        axis=1,
    )

    return (
        electrodes,
        line_id,
        y_levels,
        path_xy,
        total_length,
        target_spacing,
        euclidean_spacing,
    )


# ============================================================
# 2. SURVEY POLO-POLO GLOBAL
# ============================================================

def build_pole_pole_survey(
    electrodes,
    line_id,
):
    """
    Cada electrodo es fuente A una vez.
    Para cada A, todos los otros electrodos son receptores M.
    """

    n_electrodes = (
        electrodes.shape[0]
    )

    source_list = []

    pair_A = []
    pair_M = []
    pair_same_line = []

    for iA in range(
        n_electrodes
    ):

        A = electrodes[iA]

        receiver_locations = []

        for iM in range(
            n_electrodes
        ):

            if iM == iA:
                continue

            receiver_locations.append(
                electrodes[iM]
            )

            pair_A.append(iA)
            pair_M.append(iM)

            pair_same_line.append(
                line_id[iA]
                == line_id[iM]
            )

        receiver_locations = np.asarray(
            receiver_locations
        )

        rx = dc.receivers.Pole(
            locations=receiver_locations,
            data_type="volt",
        )

        src = dc.sources.Pole(
            receiver_list=[rx],
            location=A,
        )

        source_list.append(src)

    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )

    return (
        survey,
        np.asarray(pair_A),
        np.asarray(pair_M),
        np.asarray(
            pair_same_line,
            dtype=bool,
        ),
    )


# ============================================================
# 3. MODELOS: HOMOGÉNEO + ANOMALÍA CONDUCTORA
# ============================================================

def build_models(
    mesh,
    topo_xyz,
):
    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = (
        mesh.cell_centers[
            active_cells,
            :
        ]
    )

    n_active = int(
        active_cells.sum()
    )

    # background
    rho_background = 100.0

    rho_homogeneous = (
        rho_background
        * np.ones(n_active)
    )

    # anomalía
    rho_anomaly = (
        rho_homogeneous.copy()
    )

    anomaly_center = np.array(
        [0.0, 0.0, -15.0]
    )

    anomaly_radius = 10.0

    distance = np.linalg.norm(
        active_centers
        - anomaly_center,
        axis=1,
    )

    anomaly_mask = (
        distance <= anomaly_radius
    )

    rho_anomaly[
        anomaly_mask
    ] = 20.0

    # aire
    air_conductivity = 1e-8
    air_resistivity = (
        1.0 / air_conductivity
    )

    mapping = (
        maps.InjectActiveCells(
            mesh,
            active_cells,
            air_resistivity,
        )
        * maps.ExpMap(
            nP=n_active
        )
    )

    return (
        active_cells,
        active_centers,
        rho_homogeneous,
        rho_anomaly,
        anomaly_mask,
        mapping,
    )


# ============================================================
# 4. FORWARD SIMPEG
# ============================================================

def forward_vanilla(
    mesh,
    survey,
    mapping,
    rho,
):
    cfg = SimpegConfig()

    cfg.torch_is_active = False
    cfg.device = "cpu"
    cfg.dtype = torch.float64

    simulation = (
        dc.simulation.Simulation3DNodal(
            mesh,
            survey=survey,
            rhoMap=mapping,
        )
    )

    m = np.log(rho)

    t0 = time.perf_counter()

    dc_data = (
        simulation.make_synthetic_data(
            m,
            relative_error=0.0,
            add_noise=False,
        )
    )

    elapsed = (
        time.perf_counter()
        - t0
    )

    return (
        np.asarray(
            dc_data.dobs
        ),
        elapsed,
    )


# ============================================================
# 5. FORWARD PYTORCH / ADERT
# ============================================================

def forward_torch(
    mesh,
    survey,
    mapping,
    rho,
):
    cfg = SimpegConfig()

    cfg.torch_is_active = True
    cfg.device = "cpu"
    cfg.dtype = torch.float64
    cfg.solver = "superlu"

    m = torch.tensor(
        np.log(rho),
        dtype=torch.float64,
        device="cpu",
        requires_grad=True,
    )

    simulation = (
        dc.simulation.Simulation3DNodal(
            mesh,
            survey=survey,
            rhoMap=mapping,
        )
    )

    t0 = time.perf_counter()

    dc_data = (
        simulation.make_synthetic_data(
            m,
            relative_error=0.0,
            add_noise=False,
        )
    )

    elapsed = (
        time.perf_counter()
        - t0
    )

    return (
        dc_data.dobs,
        m,
        elapsed,
    )


# ============================================================
# 6. RECIPROCIDAD POLO-POLO
# ============================================================

def reciprocity_test(
    data,
    pair_A,
    pair_M,
    n_electrodes,
):
    """
    Comprueba:
        d(A_i -> M_j) ~ d(A_j -> M_i)
    para todas las parejas i < j.
    """

    lookup = {
        (int(a), int(m)): idx
        for idx, (a, m)
        in enumerate(
            zip(pair_A, pair_M)
        )
    }

    direct = []
    reciprocal = []

    for i in range(
        n_electrodes
    ):
        for j in range(
            i + 1,
            n_electrodes,
        ):

            direct.append(
                data[
                    lookup[(i, j)]
                ]
            )

            reciprocal.append(
                data[
                    lookup[(j, i)]
                ]
            )

    direct = np.asarray(direct)
    reciprocal = np.asarray(
        reciprocal
    )

    diff = (
        direct
        - reciprocal
    )

    max_abs = float(
        np.max(
            np.abs(diff)
        )
    )

    rel_l2 = float(
        np.linalg.norm(diff)
        /
        max(
            np.linalg.norm(direct),
            np.finfo(float).eps,
        )
    )

    return (
        direct,
        reciprocal,
        max_abs,
        rel_l2,
    )


# ============================================================
# 7. OUTPUTS
# ============================================================

def save_outputs(
    electrodes,
    line_id,
    y_levels,
    path_xy,
    total_length,
    target_spacing,
    euclidean_spacing,
    pair_A,
    pair_M,
    pair_same_line,
    mesh,
    active_cells,
    active_centers,
    rho_homogeneous,
    rho_anomaly,
    anomaly_mask,
    d_homogeneous,
    d_anomaly_simpeg,
    d_anomaly_torch_np,
    delta_d,
    numerical_relative_error,
    numerical_max_error,
    reciprocal_max_error,
    reciprocal_relative_error,
    t_homogeneous,
    t_anomaly_simpeg,
    t_anomaly_torch,
    pass_test,
):
    output_dir = (
        Path(__file__).resolve().parent
        / "outputs"
        / "field96_serpentine_pole_pole"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = {
        "experiment": "FIELD96",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "simpeg": SimPEG.__version__,
        },

        "geometry": {
            "n_electrodes": 96,
            "n_passes": 5,
            "extent_m": 50.0,
            "path_length_m": float(
                total_length
            ),
            "target_arc_spacing_m": float(
                target_spacing
            ),
            "euclidean_spacing_min_m": float(
                euclidean_spacing.min()
            ),
            "euclidean_spacing_mean_m": float(
                euclidean_spacing.mean()
            ),
            "euclidean_spacing_max_m": float(
                euclidean_spacing.max()
            ),
        },

        "survey": {
            "type": "pole-pole",
            "n_sources": 96,
            "n_data": int(
                pair_A.size
            ),
            "expected_data": 96 * 95,
            "same_pass_data": int(
                pair_same_line.sum()
            ),
            "cross_pass_data": int(
                (~pair_same_line).sum()
            ),
        },

        "mesh": {
            "type": type(mesh).__name__,
            "n_cells": int(mesh.nC),
            "n_active": int(
                active_cells.sum()
            ),
        },

        "model": {
            "rho_background_ohm_m": 100.0,
            "rho_anomaly_ohm_m": 20.0,
            "anomaly_center_m": [
                0.0,
                0.0,
                -15.0,
            ],
            "anomaly_radius_m": 10.0,
            "anomaly_cells": int(
                anomaly_mask.sum()
            ),
        },

        "timing": {
            "homogeneous_simpeg_s": float(
                t_homogeneous
            ),
            "anomaly_simpeg_s": float(
                t_anomaly_simpeg
            ),
            "anomaly_torch_s": float(
                t_anomaly_torch
            ),
        },

        "simpeg_vs_torch": {
            "max_absolute_error": float(
                numerical_max_error
            ),
            "relative_L2_error": float(
                numerical_relative_error
            ),
        },

        "physical_response": {
            "norm_delta_d": float(
                np.linalg.norm(delta_d)
            ),
            "mean_abs_delta_d": float(
                np.mean(np.abs(delta_d))
            ),
            "max_abs_delta_d": float(
                np.max(np.abs(delta_d))
            ),
        },

        "reciprocity": {
            "max_absolute_error": float(
                reciprocal_max_error
            ),
            "relative_L2_error": float(
                reciprocal_relative_error
            ),
        },

        "validation": {
            "status": (
                "PASS"
                if pass_test
                else "REVIEW"
            ),
        },
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=4,
            ensure_ascii=False,
        )

    np.savez_compressed(
        output_dir / "field96_forward_data.npz",
        electrodes=electrodes,
        line_id=line_id,
        y_levels=y_levels,
        path_xy=path_xy,
        pair_A=pair_A,
        pair_M=pair_M,
        pair_same_line=pair_same_line,
        active_cells=active_cells,
        active_centers=active_centers,
        rho_homogeneous=rho_homogeneous,
        rho_anomaly=rho_anomaly,
        anomaly_mask=anomaly_mask,
        d_homogeneous=d_homogeneous,
        d_anomaly_simpeg=d_anomaly_simpeg,
        d_anomaly_torch=d_anomaly_torch_np,
        delta_d=delta_d,
    )

    # Figura 1: geometría
    fig = plt.figure(
        figsize=(9, 8)
    )

    ax = fig.add_axes(
        [0.10, 0.10, 0.82, 0.82]
    )

    ax.plot(
        path_xy[:, 0],
        path_xy[:, 1],
        linewidth=1.0,
        alpha=0.6,
        label="Trayectoria",
    )

    ax.scatter(
        electrodes[:, 0],
        electrodes[:, 1],
        s=18,
        label="96 electrodos",
    )

    for i in range(
        0,
        96,
        12,
    ):
        ax.text(
            electrodes[i, 0] + 0.4,
            electrodes[i, 1] + 0.4,
            f"E{i+1}",
            fontsize=7,
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(
        "FIELD96 - Geometría serpentina"
    )
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()

    fig.savefig(
        output_dir
        / "geometry_serpentine_96.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Figura 2: modelo, corte cerca de y=0
    fig = plt.figure(
        figsize=(9, 7)
    )

    ax = fig.add_axes(
        [0.12, 0.12, 0.78, 0.78]
    )

    y_tol = 2.6

    slice_mask = (
        np.abs(
            active_centers[:, 1]
        )
        <= y_tol
    )

    sc = ax.scatter(
        active_centers[
            slice_mask, 0
        ],
        active_centers[
            slice_mask, 2
        ],
        c=rho_anomaly[
            slice_mask
        ],
        s=18,
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(
        "FIELD96 - Anomalía conductora, corte y≈0"
    )
    ax.grid(True)

    cbar = fig.colorbar(
        sc,
        ax=ax,
    )
    cbar.set_label(
        "Resistividad (ohm-m)"
    )

    fig.savefig(
        output_dir
        / "conductive_anomaly_slice.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Figura 3: respuesta del forward
    idx = np.arange(
        d_homogeneous.size
    )

    fig = plt.figure(
        figsize=(11, 7)
    )

    ax = fig.add_axes(
        [0.10, 0.12, 0.84, 0.80]
    )

    ax.plot(
        idx,
        d_homogeneous,
        linewidth=0.8,
        label="Homogéneo - SimPEG",
    )

    ax.plot(
        idx,
        d_anomaly_simpeg,
        linewidth=0.8,
        label="Anomalía - SimPEG",
    )

    ax.set_xlabel(
        "Índice del dato"
    )
    ax.set_ylabel(
        "Voltaje"
    )
    ax.set_title(
        "FIELD96 - Forward polo-polo"
    )
    ax.grid(True)
    ax.legend()

    fig.savefig(
        output_dir
        / "forward_response_9120.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Figura 4: cambio por anomalía
    fig = plt.figure(
        figsize=(11, 6)
    )

    ax = fig.add_axes(
        [0.10, 0.12, 0.84, 0.80]
    )

    ax.plot(
        idx,
        np.abs(delta_d),
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Índice del dato"
    )
    ax.set_ylabel(
        "|Δd|"
    )
    ax.set_title(
        "FIELD96 - Respuesta a la anomalía conductora"
    )
    ax.grid(True)

    fig.savefig(
        output_dir
        / "anomaly_response_delta_d.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    shutil.copy2(
        Path(__file__).resolve(),
        output_dir
        / "run_forward_serpentine_pp_96_snapshot.py",
    )

    return output_dir


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print()
    print("=" * 78)
    print(
        "FIELD96 - FORWARD ERT 3D - SERPENTINA 96 ELECTRODOS - POLO-POLO"
    )
    print("=" * 78)

    # --------------------------------------------------------
    # Geometría
    # --------------------------------------------------------

    (
        electrodes,
        line_id,
        y_levels,
        path_xy,
        total_length,
        target_spacing,
        euclidean_spacing,
    ) = build_serpentine_96()

    print("\n[1] Geometría de campo")

    print(
        "    electrodos:",
        electrodes.shape[0],
    )

    print(
        "    pasadas:",
        len(y_levels),
    )

    print(
        "    longitud total de trayectoria:",
        total_length,
        "m",
    )

    print(
        "    espaciamiento objetivo sobre trayectoria:",
        target_spacing,
        "m",
    )

    print(
        "    distancia euclídea consecutiva min/mean/max:",
        euclidean_spacing.min(),
        euclidean_spacing.mean(),
        euclidean_spacing.max(),
    )

    print(
        "    niveles Y:",
        y_levels,
    )

    # --------------------------------------------------------
    # Survey
    # --------------------------------------------------------

    (
        survey,
        pair_A,
        pair_M,
        pair_same_line,
    ) = build_pole_pole_survey(
        electrodes,
        line_id,
    )

    same_line = int(
        pair_same_line.sum()
    )

    cross_line = int(
        (~pair_same_line).sum()
    )

    print("\n[2] Protocolo polo-polo global")

    print(
        "    fuentes:",
        survey.nSrc,
    )

    print(
        "    datos:",
        survey.nD,
    )

    print(
        "    esperado:",
        96 * 95,
    )

    print(
        "    misma pasada aprox.:",
        same_line,
    )

    print(
        "    entre pasadas aprox.:",
        cross_line,
    )

    print(
        "    porcentaje cross-pass:",
        100.0
        * cross_line
        / survey.nD,
        "%",
    )

    # Ejemplos de conectividad
    for src_idx in [0, 47, 95]:

        inds = np.where(
            pair_A == src_idx
        )[0]

        receiver_lines = np.unique(
            line_id[
                pair_M[inds]
            ]
        )

        print(
            f"    E{src_idx+1}: "
            f"{inds.size} receptores, "
            f"alcanza pasadas "
            f"{(receiver_lines + 1).tolist()}"
        )

    # --------------------------------------------------------
    # Topografía + malla
    # --------------------------------------------------------

    topo_xyz = (
        build_topography()
    )

    mesh = build_mesh(
        topo_xyz,
        survey,
    )

    (
        active_cells,
        active_centers,
        rho_homogeneous,
        rho_anomaly,
        anomaly_mask,
        mapping,
    ) = build_models(
        mesh,
        topo_xyz,
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
        option="top",
    )

    print("\n[3] Malla y modelo")

    print(
        "    nC:",
        mesh.nC,
    )

    print(
        "    activas:",
        active_cells.sum(),
    )

    print(
        "    rho background:",
        rho_homogeneous.min(),
        "ohm-m",
    )

    print(
        "    rho anomalía:",
        rho_anomaly.min(),
        "ohm-m",
    )

    print(
        "    celdas de anomalía:",
        anomaly_mask.sum(),
    )

    # --------------------------------------------------------
    # Forward homogéneo
    # --------------------------------------------------------

    print(
        "\n[4] Forward homogéneo - SimPEG"
    )

    (
        d_homogeneous,
        t_homogeneous,
    ) = forward_vanilla(
        mesh,
        survey,
        mapping,
        rho_homogeneous,
    )

    print(
        "    shape:",
        d_homogeneous.shape,
    )

    print(
        "    finite:",
        np.all(
            np.isfinite(
                d_homogeneous
            )
        ),
    )

    print(
        "    tiempo:",
        t_homogeneous,
        "s",
    )

    # --------------------------------------------------------
    # Forward anomalía SimPEG
    # --------------------------------------------------------

    print(
        "\n[5] Forward anomalía - SimPEG"
    )

    (
        d_anomaly_simpeg,
        t_anomaly_simpeg,
    ) = forward_vanilla(
        mesh,
        survey,
        mapping,
        rho_anomaly,
    )

    print(
        "    shape:",
        d_anomaly_simpeg.shape,
    )

    print(
        "    finite:",
        np.all(
            np.isfinite(
                d_anomaly_simpeg
            )
        ),
    )

    print(
        "    tiempo:",
        t_anomaly_simpeg,
        "s",
    )

    # --------------------------------------------------------
    # Forward anomalía Torch
    # --------------------------------------------------------

    print(
        "\n[6] Forward anomalía - PyTorch / ADERT"
    )

    (
        d_anomaly_torch,
        m_torch,
        t_anomaly_torch,
    ) = forward_torch(
        mesh,
        survey,
        mapping,
        rho_anomaly,
    )

    d_anomaly_torch_np = (
        d_anomaly_torch
        .detach()
        .cpu()
        .numpy()
    )

    print(
        "    shape:",
        tuple(
            d_anomaly_torch.shape
        ),
    )

    print(
        "    requires_grad:",
        d_anomaly_torch.requires_grad,
    )

    print(
        "    finite:",
        np.all(
            np.isfinite(
                d_anomaly_torch_np
            )
        ),
    )

    print(
        "    tiempo:",
        t_anomaly_torch,
        "s",
    )

    # --------------------------------------------------------
    # SimPEG vs Torch
    # --------------------------------------------------------

    numerical_difference = (
        d_anomaly_torch_np
        - d_anomaly_simpeg
    )

    numerical_max_error = float(
        np.max(
            np.abs(
                numerical_difference
            )
        )
    )

    numerical_relative_error = float(
        np.linalg.norm(
            numerical_difference
        )
        /
        max(
            np.linalg.norm(
                d_anomaly_simpeg
            ),
            np.finfo(float).eps,
        )
    )

    print(
        "\n[7] SimPEG vs PyTorch"
    )

    print(
        "    error máximo:",
        numerical_max_error,
    )

    print(
        "    error relativo L2:",
        numerical_relative_error,
    )

    # --------------------------------------------------------
    # Respuesta física
    # --------------------------------------------------------

    delta_d = (
        d_anomaly_simpeg
        - d_homogeneous
    )

    print(
        "\n[8] Respuesta física de la anomalía"
    )

    print(
        "    ||d_anom - d_hom||:",
        np.linalg.norm(
            delta_d
        ),
    )

    print(
        "    |Δd| medio:",
        np.mean(
            np.abs(
                delta_d
            )
        ),
    )

    print(
        "    |Δd| máximo:",
        np.max(
            np.abs(
                delta_d
            )
        ),
    )

    # intra/cross
    delta_intra = (
        delta_d[
            pair_same_line
        ]
    )

    delta_cross = (
        delta_d[
            ~pair_same_line
        ]
    )

    print(
        "    ||Δd intra-pass||:",
        np.linalg.norm(
            delta_intra
        ),
    )

    print(
        "    ||Δd cross-pass||:",
        np.linalg.norm(
            delta_cross
        ),
    )

    # --------------------------------------------------------
    # Reciprocidad
    # --------------------------------------------------------

    (
        direct,
        reciprocal,
        reciprocal_max_error,
        reciprocal_relative_error,
    ) = reciprocity_test(
        d_anomaly_simpeg,
        pair_A,
        pair_M,
        electrodes.shape[0],
    )

    print(
        "\n[9] Reciprocidad polo-polo"
    )

    print(
        "    pares recíprocos:",
        direct.size,
    )

    print(
        "    error máximo:",
        reciprocal_max_error,
    )

    print(
        "    error relativo L2:",
        reciprocal_relative_error,
    )

    # --------------------------------------------------------
    # PASS
    # --------------------------------------------------------

    pass_test = (
        electrodes.shape[0] == 96
        and survey.nSrc == 96
        and survey.nD == 9120
        and anomaly_mask.sum() > 0
        and np.all(
            np.isfinite(
                d_homogeneous
            )
        )
        and np.all(
            np.isfinite(
                d_anomaly_simpeg
            )
        )
        and np.all(
            np.isfinite(
                d_anomaly_torch_np
            )
        )
        and d_anomaly_torch.requires_grad
        and numerical_relative_error < 1e-10
        and np.linalg.norm(
            delta_d
        ) > 0.0
        and np.linalg.norm(
            delta_cross
        ) > 0.0
        and reciprocal_relative_error < 1e-8
    )

    # --------------------------------------------------------
    # Outputs
    # --------------------------------------------------------

    print(
        "\n[10] Guardando outputs"
    )

    output_dir = save_outputs(
        electrodes=electrodes,
        line_id=line_id,
        y_levels=y_levels,
        path_xy=path_xy,
        total_length=total_length,
        target_spacing=target_spacing,
        euclidean_spacing=euclidean_spacing,
        pair_A=pair_A,
        pair_M=pair_M,
        pair_same_line=pair_same_line,
        mesh=mesh,
        active_cells=active_cells,
        active_centers=active_centers,
        rho_homogeneous=rho_homogeneous,
        rho_anomaly=rho_anomaly,
        anomaly_mask=anomaly_mask,
        d_homogeneous=d_homogeneous,
        d_anomaly_simpeg=d_anomaly_simpeg,
        d_anomaly_torch_np=d_anomaly_torch_np,
        delta_d=delta_d,
        numerical_relative_error=numerical_relative_error,
        numerical_max_error=numerical_max_error,
        reciprocal_max_error=reciprocal_max_error,
        reciprocal_relative_error=reciprocal_relative_error,
        t_homogeneous=t_homogeneous,
        t_anomaly_simpeg=t_anomaly_simpeg,
        t_anomaly_torch=t_anomaly_torch,
        pass_test=pass_test,
    )

    print(
        "    carpeta:",
        output_dir,
    )

    print()
    print("=" * 78)

    if pass_test:
        print(
            "FIELD96 SERPENTINA POLO-POLO + ANOMALÍA - PASS"
        )
    else:
        print(
            "FIELD96 SERPENTINA POLO-POLO + ANOMALÍA - REVISAR"
        )

    print("=" * 78)


if __name__ == "__main__":
    main()