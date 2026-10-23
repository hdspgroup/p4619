from __future__ import annotations

import numpy as np

from operators.fv_cell_centered import (
    TensorFVGeometry,
    ABMNSurvey,
)


def build_common_case():
    """
    Caso pequeño y reproducible para comparar forward y gradiente.

    Dominio:
        40 x 40 x 20 m
        celdas uniformes de 2 m
        20 x 20 x 10 = 4000 celdas

    Survey:
        20 electrodos activos, 4 pasadas x 5 electrodos
        190 pares A-M únicos
        B y N remotos finitos dentro del dominio

    Modelo:
        fondo 100 ohm m
        esfera conductora 20 ohm m
    """

    geometry = TensorFVGeometry(
        dx=2.0 * np.ones(20),
        dy=2.0 * np.ones(20),
        dz=2.0 * np.ones(10),
    )

    x_pass = np.array(
        [13.0, 17.0, 21.0, 25.0, 29.0],
        dtype=float,
    )

    y_levels = np.array(
        [13.0, 17.0, 21.0, 25.0],
        dtype=float,
    )

    electrodes = []

    for ipass, yy in enumerate(y_levels):
        xs = (
            x_pass
            if ipass % 2 == 0
            else x_pass[::-1]
        )

        for xx in xs:
            electrodes.append(
                [xx, yy, 1.0]
            )

    electrodes = np.asarray(
        electrodes,
        dtype=float,
    )

    B_remote = np.array(
        [3.0, 19.0, 1.0],
        dtype=float,
    )

    N_remote = np.array(
        [37.0, 21.0, 1.0],
        dtype=float,
    )

    A_xyz = []
    B_xyz = []
    M_xyz = []
    N_xyz = []

    n_elec = electrodes.shape[0]

    for ia in range(n_elec):
        for im in range(
            ia + 1,
            n_elec,
        ):
            A_xyz.append(
                electrodes[ia]
            )
            B_xyz.append(
                B_remote
            )
            M_xyz.append(
                electrodes[im]
            )
            N_xyz.append(
                N_remote
            )

    survey = ABMNSurvey.from_xyz(
        geometry,
        A_xyz=np.asarray(A_xyz),
        B_xyz=np.asarray(B_xyz),
        M_xyz=np.asarray(M_xyz),
        N_xyz=np.asarray(N_xyz),
        current=1.0,
    )

    X, Y, Z = np.meshgrid(
        geometry.x_centers,
        geometry.y_centers,
        geometry.z_centers,
        indexing="ij",
    )

    rho = 100.0 * np.ones(
        (
            geometry.nx,
            geometry.ny,
            geometry.nz,
        ),
        dtype=np.float64,
    )

    center = np.array(
        [21.0, 19.0, 7.0],
        dtype=float,
    )

    radius = 5.0

    mask = (
        np.sqrt(
            (X - center[0]) ** 2
            + (Y - center[1]) ** 2
            + (Z - center[2]) ** 2
        )
        <= radius
    )

    rho[mask] = 20.0

    m = np.log(
        rho.ravel(
            order="F"
        )
    )

    return {
        "geometry": geometry,
        "survey": survey,
        "electrodes_xyz": electrodes,
        "B_remote_xyz": B_remote,
        "N_remote_xyz": N_remote,
        "rho_grid": rho,
        "m": m,
        "anomaly_mask": mask,
        "anomaly_center": center,
        "anomaly_radius": radius,
    }
