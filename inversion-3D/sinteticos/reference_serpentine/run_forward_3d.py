"""
Primer forward ERT 3D para el desarrollo de ADERT 3D.

Objetivo:
1. Construir un survey ERT verdaderamente 3D.
2. Construir una TreeMesh 3D.
3. Definir topografía y celdas activas.
4. Crear un modelo sintético de resistividad.
5. Ejecutar el forward con SimPEG clásico.
6. Ejecutar el mismo forward con PyTorch.
7. Comparar ambos resultados.

Todavía NO realiza inversión.
Todavía NO compara gradientes AD vs JV.
"""

import time
import numpy as np
import torch

# IMPORTANTE:
# SimPEG se importa antes que discretize para evitar el
# problema de importación circular observado en este entorno.
import SimPEG

from SimPEG.config import SimpegConfig
from SimPEG import maps
from SimPEG.utils import model_builder
from SimPEG.electromagnetics.static import resistivity as dc
from SimPEG.electromagnetics.static.utils.static_utils import (
    generate_dcip_sources_line,
    apparent_resistivity_from_voltage,
)

from discretize import TreeMesh
from discretize.utils import mkvc, active_from_xyz

import json
import shutil
import sys
import platform
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# 1. TOPOGRAFÍA
# ============================================================

def build_topography():

    x_topo, y_topo = np.meshgrid(
        np.linspace(-80.0, 80.0, 33),
        np.linspace(-40.0, 40.0, 17),
    )

    # Primera prueba: superficie plana
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    return topo_xyz


# ============================================================
# 2. SURVEY ERT 3D
# ============================================================

def build_survey(topo_xyz):

    survey_type = "dipole-dipole"
    data_type = "volt"
    dimension_type = "3D"

    # Tres líneas paralelas.
    # Esto hace que el levantamiento tenga extensión en X e Y.
    end_locations_list = [
        np.r_[-40.0, 40.0, -20.0, -20.0],
        np.r_[-40.0, 40.0,   0.0,   0.0],
        np.r_[-40.0, 40.0,  20.0,  20.0],
    ]

    station_separation = 10.0
    num_rx_per_src = 4

    source_list = []

    for end_locations in end_locations_list:

        source_list += generate_dcip_sources_line(
            survey_type,
            data_type,
            dimension_type,
            end_locations,
            topo_xyz,
            num_rx_per_src,
            station_separation,
        )

    survey = dc.survey.Survey(source_list)

    return survey


# ============================================================
# 3. MALLA 3D
# ============================================================

def build_mesh(topo_xyz, survey):

    dh = 5.0

    # Dominio pequeño para primera prueba.
    # Todos son múltiplos compatibles con TreeMesh.
    nbcx = 32
    nbcy = 16
    nbcz = 16

    hx = [(dh, nbcx)]
    hy = [(dh, nbcy)]
    hz = [(dh, nbcz)]

    mesh = TreeMesh(
        [hx, hy, hz],
        x0="CCN",
        diagonal_balance=True,
    )

    # Hacer coincidir la parte superior de la malla
    # con la elevación máxima de la topografía.
    mesh.origin = (
        mesh.origin
        + np.r_[0.0, 0.0, topo_xyz[:, 2].max()]
    )

    # Refinamiento cerca de la superficie.
    mesh.refine_surface(
        topo_xyz,
        padding_cells_by_level=[0, 2, 2],
        finalize=False,
    )

    # Refinamiento cerca de los electrodos.
    unique_locations = survey.unique_electrode_locations

    mesh.refine_points(
        unique_locations,
        padding_cells_by_level=[4, 4, 2],
        finalize=False,
    )

    mesh.finalize()

    return mesh


# ============================================================
# 4. MODELO DE RESISTIVIDAD
# ============================================================

def build_model(mesh, topo_xyz):

    # Celdas situadas debajo de la topografía.
    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    n_active = int(np.sum(active_cells))

    # Medio homogéneo:
    # rho = 100 ohm-m
    rho_background = 100.0

    resistivity_model = (
        rho_background
        * np.ones(n_active)
    )

    # Anomalía conductora:
    # rho = 20 ohm-m
    sphere_center = np.r_[
        0.0,
        0.0,
        -20.0,
    ]

    sphere_radius = 15.0

    ind_anomaly = model_builder.get_indices_sphere(
        sphere_center,
        sphere_radius,
        mesh.cell_centers[active_cells, :],
    )

    resistivity_model[ind_anomaly] = 20.0

    # Aire altamente resistivo.
    air_conductivity = 1e-8
    air_resistivity = 1.0 / air_conductivity

    # m_active = log(rho_active)
    #
    # ExpMap:
    #     rho = exp(m)
    #
    # InjectActiveCells:
    #     introduce las celdas activas en la malla completa.
    log_resistivity_map = (
        maps.InjectActiveCells(
            mesh,
            active_cells,
            air_resistivity,
        )
        * maps.ExpMap(nP=n_active)
    )

    return (
        active_cells,
        resistivity_model,
        log_resistivity_map,
    )


# ============================================================
# 5. FORWARD SIMPEG CLÁSICO
# ============================================================

def forward_vanilla(
    mesh,
    survey,
    log_resistivity_map,
    resistivity_model,
):

    cfg = SimpegConfig()

    cfg.torch_is_active = False
    cfg.device = "cpu"
    cfg.dtype = torch.float64

    simulation = dc.simulation.Simulation3DNodal(
        mesh,
        survey=survey,
        rhoMap=log_resistivity_map,
    )

    model_log = np.log(
        resistivity_model
    )

    t0 = time.perf_counter()

    dc_data = simulation.make_synthetic_data(
        model_log,
        relative_error=0.0,
        add_noise=False,
    )

    elapsed = time.perf_counter() - t0

    dobs = apparent_resistivity_from_voltage(
        survey,
        dc_data.dobs,
    )

    return (
        np.asarray(dobs),
        simulation,
        elapsed,
    )


# ============================================================
# 6. FORWARD PYTORCH
# ============================================================

def forward_torch(
    mesh,
    survey,
    log_resistivity_map,
    resistivity_model,
):

    cfg = SimpegConfig()

    cfg.torch_is_active = True
    cfg.device = "cpu"
    cfg.dtype = torch.float64

    # Usaremos primero SuperLU porque ya comprobamos
    # que funciona correctamente en nuestro entorno.
    cfg.solver = "superlu"

    # Este tensor es nuestra variable física inicial rho.
    rho = torch.tensor(
        resistivity_model,
        dtype=torch.float64,
        device="cpu",
        requires_grad=True,
    )

    # Parámetro utilizado por SimPEG:
    #
    # m = log(rho)
    model_log = torch.log(rho)

    simulation = dc.simulation.Simulation3DNodal(
        mesh,
        survey=survey,
        rhoMap=log_resistivity_map,
    )

    t0 = time.perf_counter()

    dc_data = simulation.make_synthetic_data(
        model_log,
        relative_error=0.0,
        add_noise=False,
    )

    elapsed = time.perf_counter() - t0

    dobs = apparent_resistivity_from_voltage(
        survey,
        dc_data.dobs,
    )

    return (
        dobs,
        rho,
        simulation,
        elapsed,
    )

# ============================================================
# 7. GUARDAR RESULTADOS DEL FORWARD 3D
# ============================================================

def save_forward_artifacts(
    topo_xyz,
    survey,
    mesh,
    active_cells,
    resistivity_model,
    d_vanilla,
    d_torch_np,
    time_vanilla,
    time_torch,
    max_abs_error,
    relative_error,
    correlation,
    torch_requires_grad,
    torch_grad_fn,
):
    """
    Guarda métricas, datos crudos, figuras y una copia del script
    correspondiente al Forward ERT 3D v1.
    """

    output_dir = (
        Path(__file__).resolve().parent
        / "outputs"
        / "forward_smoke_01"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Información adicional
    # --------------------------------------------------------

    difference = d_torch_np - d_vanilla

    electrode_locations = np.asarray(
        survey.unique_electrode_locations
    )

    active_centers = np.asarray(
        mesh.cell_centers[active_cells, :]
    )

    finite_vanilla = bool(
        np.all(np.isfinite(d_vanilla))
    )

    finite_torch = bool(
        np.all(np.isfinite(d_torch_np))
    )

    # Criterio inicial del smoke test.
    forward_pass = bool(
        finite_vanilla
        and finite_torch
        and relative_error < 1e-10
    )

    # --------------------------------------------------------
    # METRICS.JSON
    # --------------------------------------------------------

    metrics = {
        "experiment": "forward_smoke_01",
        "stage": "Forward ERT 3D v1",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "simpeg": SimPEG.__version__,
        },

        "survey": {
            "dimension": "3D",
            "array": "dipole-dipole",
            "n_sources": int(
                len(survey.source_list)
            ),
            "n_data": int(
                survey.nD
            ),
            "n_unique_electrodes": int(
                electrode_locations.shape[0]
            ),
            "output_quantity": (
                "apparent_resistivity"
            ),
        },

        "mesh": {
            "mesh_type": type(mesh).__name__,
            "n_cells": int(mesh.nC),
            "n_active_cells": int(
                np.sum(active_cells)
            ),
        },

        "model": {
            "parameterization": (
                "m = ln(rho)"
            ),
            "rho_min_ohm_m": float(
                resistivity_model.min()
            ),
            "rho_max_ohm_m": float(
                resistivity_model.max()
            ),
        },

        "simpeg_forward": {
            "time_seconds": float(
                time_vanilla
            ),
            "data_min": float(
                d_vanilla.min()
            ),
            "data_max": float(
                d_vanilla.max()
            ),
            "finite": finite_vanilla,
        },

        "torch_forward": {
            "time_seconds": float(
                time_torch
            ),
            "data_min": float(
                d_torch_np.min()
            ),
            "data_max": float(
                d_torch_np.max()
            ),
            "finite": finite_torch,
            "requires_grad": bool(
                torch_requires_grad
            ),
            "grad_fn": str(
                torch_grad_fn
            ),
        },

        "comparison": {
            "max_absolute_error": float(
                max_abs_error
            ),
            "relative_L2_error": float(
                relative_error
            ),
            "correlation": float(
                correlation
            ),
        },

        "validation": {
            "relative_error_tolerance": 1e-10,
            "status": (
                "PASS"
                if forward_pass
                else "FAIL"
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

    # --------------------------------------------------------
    # DATOS NUMÉRICOS
    # --------------------------------------------------------

    np.savez_compressed(
        output_dir / "forward_data.npz",

        d_simpeg=d_vanilla,

        d_torch=d_torch_np,

        residual=difference,

        resistivity_model=resistivity_model,

        active_cells=active_cells,

        active_cell_centers=active_centers,

        electrode_locations=electrode_locations,

        topography=topo_xyz,
    )

    # --------------------------------------------------------
    # FIGURA 1: SURVEY ERT 3D
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(9, 7)
    )

    ax = fig.add_axes(
        [0.08, 0.08, 0.84, 0.84],
        projection="3d",
    )

    ax.scatter(
        topo_xyz[:, 0],
        topo_xyz[:, 1],
        topo_xyz[:, 2],
        s=3,
        alpha=0.25,
        label="Topografía",
    )

    ax.scatter(
        electrode_locations[:, 0],
        electrode_locations[:, 1],
        electrode_locations[:, 2],
        s=35,
        label="Electrodos",
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_title(
        "Survey ERT 3D - Forward v1"
    )

    ax.legend()

    fig.savefig(
        output_dir / "survey_3d.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # FIGURA 2: MODELO DE RESISTIVIDAD 3D
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(9, 7)
    )

    ax = fig.add_axes(
        [0.08, 0.08, 0.78, 0.84],
        projection="3d",
    )

    scatter = ax.scatter(
        active_centers[:, 0],
        active_centers[:, 1],
        active_centers[:, 2],
        c=resistivity_model,
        s=12,
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_title(
        "Modelo sintético de resistividad"
    )

    cbar = fig.colorbar(
        scatter,
        ax=ax,
        fraction=0.03,
        pad=0.08,
    )

    cbar.set_label(
        "Resistividad (ohm-m)"
    )

    fig.savefig(
        output_dir / "model_3d.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # FIGURA 3: COMPARACIÓN DE FORWARD
    # --------------------------------------------------------

    index = np.arange(
        d_vanilla.size
    )

    fig = plt.figure(
        figsize=(10, 6)
    )

    ax = fig.add_axes(
        [0.12, 0.14, 0.83, 0.78]
    )

    ax.plot(
        index,
        d_vanilla,
        marker="o",
        label="SimPEG",
    )

    ax.plot(
        index,
        d_torch_np,
        marker="x",
        label="PyTorch / ADERT",
    )

    ax.set_xlabel(
        "Índice del dato"
    )

    ax.set_ylabel(
        "Resistividad aparente (ohm-m)"
    )

    ax.set_title(
        "Validación del Forward ERT 3D"
    )

    ax.legend()
    ax.grid(True)

    fig.savefig(
        output_dir
        / "forward_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # CONGELAR UNA COPIA DEL CÓDIGO
    # --------------------------------------------------------

    shutil.copy2(
        Path(__file__).resolve(),
        output_dir
        / "run_forward_3d_snapshot.py",
    )

    return (
        output_dir,
        forward_pass,
    )

# ============================================================
# 8. PROGRAMA PRINCIPAL
# ============================================================

def main():

    print()
    print("=" * 60)
    print("FORWARD ERT 3D - DESARROLLO ADERT")
    print("=" * 60)

    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------

    topo_xyz = build_topography()

    print("\n[1] Topografía")
    print("    puntos:", topo_xyz.shape[0])

    # --------------------------------------------------------
    # Survey
    # --------------------------------------------------------

    survey = build_survey(
        topo_xyz
    )

    print("\n[2] Survey 3D")
    print("    fuentes:", len(survey.source_list))
    print("    datos:", survey.nD)

    # --------------------------------------------------------
    # Mesh
    # --------------------------------------------------------

    mesh = build_mesh(
        topo_xyz,
        survey,
    )

    print("\n[3] Malla 3D")
    print("    nC:", mesh.nC)

    # --------------------------------------------------------
    # Modelo
    # --------------------------------------------------------

    (
        active_cells,
        resistivity_model,
        log_resistivity_map,
    ) = build_model(
        mesh,
        topo_xyz,
    )

    print("\n[4] Modelo")
    print("    celdas activas:", np.sum(active_cells))
    print("    rho min:", resistivity_model.min(), "ohm-m")
    print("    rho max:", resistivity_model.max(), "ohm-m")

    # Electrodos sobre la superficie de la malla.
    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
        option="top",
    )

    # --------------------------------------------------------
    # SimPEG clásico
    # --------------------------------------------------------

    print("\n[5] Forward SimPEG clásico")

    (
        d_vanilla,
        simulation_vanilla,
        time_vanilla,
    ) = forward_vanilla(
        mesh,
        survey,
        log_resistivity_map,
        resistivity_model,
    )

    print("    shape:", d_vanilla.shape)
    print("    min:", d_vanilla.min())
    print("    max:", d_vanilla.max())
    print("    finite:", np.all(np.isfinite(d_vanilla)))
    print("    tiempo:", time_vanilla, "s")

    # --------------------------------------------------------
    # PyTorch
    # --------------------------------------------------------

    print("\n[6] Forward PyTorch / ADERT")

    (
        d_torch,
        rho_tensor,
        simulation_torch,
        time_torch,
    ) = forward_torch(
        mesh,
        survey,
        log_resistivity_map,
        resistivity_model,
    )

    print("    tipo:", type(d_torch))

    if isinstance(d_torch, torch.Tensor):

        print("    shape:", tuple(d_torch.shape))
        print(
            "    requires_grad:",
            d_torch.requires_grad,
        )
        print(
            "    grad_fn:",
            d_torch.grad_fn,
        )

        d_torch_np = (
            d_torch
            .detach()
            .cpu()
            .numpy()
        )

    else:

        print(
            "    ADVERTENCIA: d_torch no es torch.Tensor"
        )

        d_torch_np = np.asarray(
            d_torch
        )

    print("    min:", d_torch_np.min())
    print("    max:", d_torch_np.max())
    print(
        "    finite:",
        np.all(np.isfinite(d_torch_np)),
    )
    print("    tiempo:", time_torch, "s")

    # --------------------------------------------------------
    # Comparación
    # --------------------------------------------------------

    print("\n[7] Comparación forward")

    difference = (
        d_torch_np
        - d_vanilla
    )

    max_abs_error = np.max(
        np.abs(difference)
    )

    relative_error = (
        np.linalg.norm(difference)
        /
        max(
            np.linalg.norm(d_vanilla),
            np.finfo(float).eps,
        )
    )

    if d_vanilla.size > 1:

        correlation = np.corrcoef(
            d_vanilla.flatten(),
            d_torch_np.flatten(),
        )[0, 1]

    else:

        correlation = np.nan

    print(
        "    error máximo absoluto:",
        max_abs_error,
    )

    print(
        "    error relativo L2:",
        relative_error,
    )

    print(
        "    correlación:",
        correlation,
    )

# --------------------------------------------------------
# Guardar resultados
# --------------------------------------------------------

    print("\n[8] Guardando resultados")

    output_dir, forward_pass = save_forward_artifacts(
        topo_xyz=topo_xyz,
        survey=survey,
        mesh=mesh,
        active_cells=active_cells,
        resistivity_model=resistivity_model,
        d_vanilla=d_vanilla,
        d_torch_np=d_torch_np,
        time_vanilla=time_vanilla,
        time_torch=time_torch,
        max_abs_error=max_abs_error,
        relative_error=relative_error,
        correlation=correlation,

        torch_requires_grad=(
            d_torch.requires_grad
            if isinstance(
                d_torch,
                torch.Tensor,
            )
            else False
        ),

        torch_grad_fn=(
            d_torch.grad_fn
            if isinstance(
                d_torch,
                torch.Tensor,
            )
            else None
        ),
    )

    print(
        "    carpeta:",
        output_dir,
    )

    print(
        "    validación:",
        "PASS" if forward_pass else "FAIL",
    )

    # --------------------------------------------------------
    # Estado final
    # --------------------------------------------------------

    print()
    print("=" * 60)

    if forward_pass:
        print(
            "FORWARD ERT 3D v1 - VALIDACIÓN PASS"
        )
    else:
        print(
            "FORWARD ERT 3D v1 - VALIDACIÓN FAIL"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()