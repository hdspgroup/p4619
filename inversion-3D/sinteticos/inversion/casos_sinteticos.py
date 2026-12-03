"""Geometría, verdad sintética y protocolo extraídos de los notebooks HIST originales.
No usa datos de campo ni una inversión anterior para generar la verdad.
"""
import numpy as np
import math


def case_09b_unet_esfera_dd(dc, maps, TensorMesh, active_from_xyz, mkvc):
    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0

    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    # --------------------------------------------------------
    # Survey serpentino
    # --------------------------------------------------------
    data_type = "volt"
    n_electrodes = 96
    extent = 50.0
    n_passes = 5

    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x_line = p0[0] + (p1[0] - p0[0]) * t
        y_line = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x_line, y_line]

    path_parts = []

    for k, yk in enumerate(y_levels):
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

        if k < len(y_levels) - 1:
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

    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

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

    s_uniform = np.linspace(
        0.0,
        s[-1],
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

    # --------------------------------------------------------
    # V5: FUENTES DIVERSAS, MISMO NÚMERO TOTAL DE CUADRIPOLOS
    # --------------------------------------------------------
    # En lugar de usar sólo las fuentes (i,i+1), se construyen
    # dipolos A-B de offsets 1/2/4/8 en la serpentina.
    # Los receptores M-N se seleccionan por longitud geométrica
    # con semilla fija, sin usar resistividades ni datos de la esfera.
    # Se excluyen electrodos repetidos y pares recíprocos AB<->MN.
    # Este esquema es tridimensional, NO un DD de perfiles 2D.
    # --------------------------------------------------------
    source_ab = [
        (iA, iA+offset)
        for offset in DD_AB_OFFSETS
        for iA in range(n_electrodes-offset)
    ]
    n_sources = len(source_ab)
    target_n = int(DD_TARGET_ND)
    q_per_source, n_extra = divmod(target_n, n_sources)
    rng_geometry = np.random.default_rng(DD_GEOMETRY_SEED)

    # Recibidores candidatos sobre los 96 electrodos.
    all_M, all_N = np.triu_indices(n_electrodes, k=1)
    mn_len_all = np.linalg.norm(electrodes[all_M]-electrodes[all_N], axis=1)
    all_codes = all_M * n_electrodes + all_N
    source_codes = np.asarray([a*n_electrodes+b for a,b in source_ab], dtype=int)
    source_code_set = np.zeros(n_electrodes*n_electrodes, dtype=bool)
    source_code_set[source_codes] = True

    # Quotas geométricas para no perder dipolos M-N cortos/medios/largos.
    # El reparto se completa con candidatos disponibles sin duplicados.
    mn_geo_edges = np.array([0.0, 5.0, 12.0, 25.0, 40.0, np.inf])
    mn_geo_fraction = np.array([0.12, 0.19, 0.25, 0.26, 0.18])
    mn_geo_class = np.searchsorted(mn_geo_edges[1:-1], mn_len_all, side="left")

    source_list = []
    pair_A, pair_B, pair_M, pair_N, pair_n = [], [], [], [], []
    for source_index, (iA, iB) in enumerate(source_ab):
        need = q_per_source + (source_index < n_extra)
        source_code = iA*n_electrodes + iB
        valid = (
            (all_M != iA) & (all_N != iA)
            & (all_M != iB) & (all_N != iB)
            & (~source_code_set[all_codes] | (all_codes > source_code))
        )
        permitted = np.flatnonzero(valid)
        if permitted.size < need:
            raise RuntimeError(f"AB {iA}-{iB}: sólo {permitted.size} candidatos para {need}")
        picked_by_bin = []
        picked_mask = np.zeros(all_M.size, dtype=bool)
        for j in range(mn_geo_fraction.size):
            idxs = permitted[mn_geo_class[permitted] == j]
            n_j = min(int(round(mn_geo_fraction[j]*need)), len(idxs))
            if n_j:
                chosen = rng_geometry.choice(idxs, size=n_j, replace=False)
                picked_mask[chosen] = True
                picked_by_bin.append(chosen)
        picked = (np.concatenate(picked_by_bin) if picked_by_bin else
                  np.empty(0, dtype=np.int64))
        to_fill = need - picked.size
        if to_fill:
            remaining = permitted[~picked_mask[permitted]]
            if len(remaining) < to_fill:
                raise RuntimeError("Insuficientes MN tras estratificación geométrica")
            picked = np.concatenate([picked, rng_geometry.choice(
                remaining, size=to_fill, replace=False
            )])
        picked.sort()  # orden consistente de los receptores por ID
        mi, ni = all_M[picked], all_N[picked]
        if len(mi) != need:
            raise AssertionError("Número por fuente incorrecto")
        rx = dc.receivers.Dipole(
            electrodes[mi], electrodes[ni], data_type=data_type
        )
        src = dc.sources.Dipole([rx], electrodes[iA], electrodes[iB])
        source_list.append(src)
        pair_A.extend([iA]*need)
        pair_B.extend([iB]*need)
        pair_M.extend(mi.tolist())
        pair_N.extend(ni.tolist())
        # n clásico sólo existe para A-B vecinos y M-N vecinos en secuencia.
        pair_n.extend(np.where((iB == iA+1) & (mi > iB) & (ni == mi+1),
                               mi-iB, -1).tolist())

    survey = dc.survey.Survey(source_list, survey_type="dipole-dipole")
    pair_A = np.asarray(pair_A, dtype=np.int32)
    pair_B = np.asarray(pair_B, dtype=np.int32)
    pair_M = np.asarray(pair_M, dtype=np.int32)
    pair_N = np.asarray(pair_N, dtype=np.int32)
    pair_n = np.asarray(pair_n, dtype=np.int32)
    assert survey.nD == DD_TARGET_ND
    assert len(source_list) == len(source_ab)
    assert np.all((pair_A != pair_M)&(pair_A != pair_N)
                  &(pair_B != pair_M)&(pair_B != pair_N))
    # Test de parejas recíprocas: las dos direcciones no pueden coexistir.
    codes_ab = pair_A.astype(np.int64)*n_electrodes + pair_B
    codes_mn = pair_M.astype(np.int64)*n_electrodes + pair_N
    canonical = np.minimum(codes_ab, codes_mn)*(
        n_electrodes*n_electrodes) + np.maximum(codes_ab, codes_mn)
    assert np.unique(canonical).size == DD_TARGET_ND

    # --------------------------------------------------------
    # TensorMesh
    # --------------------------------------------------------
    dh = 1.0

    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))

    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)

    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]

    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )

    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = np.asarray(
        mesh.cell_centers[
            active_cells,
            :
        ],
        dtype=np.float64,
    )

    n_active = int(
        np.count_nonzero(
            active_cells
        )
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )

    # --------------------------------------------------------
    # Modelo verdadero
    # --------------------------------------------------------
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0

    z_interface_1 = 2.0
    z_interface_2 = 5.0

    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]

    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (
        (z < -z_interface_1)
        & (z >= -z_interface_2)
    )
    mask_layer3 = z < -z_interface_2

    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )

    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3

    rho_sphere = 50.0
    sphere_center = np.r_[0.0, 0.0, -3.0]
    sphere_radius = 3.0

    distance_to_sphere_center = np.sqrt(
        (x - sphere_center[0]) ** 2
        + (y - sphere_center[1]) ** 2
        + (z - sphere_center[2]) ** 2
    )

    ind_sphere = (
        distance_to_sphere_center
        <= sphere_radius
    )

    rho_true[ind_sphere] = rho_sphere

    sphere_in_layer1 = int(
        (ind_sphere & mask_layer1).sum()
    )
    sphere_in_layer2 = int(
        (ind_sphere & mask_layer2).sum()
    )
    sphere_in_layer3 = int(
        (ind_sphere & mask_layer3).sum()
    )

    m_true_np = np.log(
        rho_true
    )

    air_conductivity = 1e-8
    air_resistivity = (
        1.0
        / air_conductivity
    )

    state = {
        "Lx": Lx,
        "Ly": Ly,
        "depth": depth,
        "x_half": x_half,
        "y_half": y_half,
        "x_topo": x_topo,
        "y_topo": y_topo,
        "z_topo": z_topo,
        "topo_xyz": topo_xyz,
        "data_type": data_type,
        "n_electrodes": n_electrodes,
        "extent": extent,
        "n_passes": n_passes,
        "y_levels": y_levels,
        "path_xy": path_xy,
        "s": s,
        "electrodes": electrodes,
        "source_list": source_list,
        "survey": survey,
        "pair_A": pair_A,
        "pair_B": pair_B,
        "pair_M": pair_M,
        "pair_N": pair_N,
        "pair_n": pair_n,
        "dd_survey_mode": DD_SURVEY_MODE,
        "dd_theoretical_absolute_max": DD_THEORETICAL_ABSOLUTE_MAX,
        "dh": dh,
        "nbcx": nbcx,
        "nbcy": nbcy,
        "nbcz": nbcz,
        "hx": hx,
        "hy": hy,
        "hz": hz,
        "mesh_origin": mesh_origin,
        "mesh": mesh,
        "active_cells": active_cells,
        "active_centers": active_centers,
        "n_active": n_active,
        "rho_layer1": rho_layer1,
        "rho_layer2": rho_layer2,
        "rho_layer3": rho_layer3,
        "z_interface_1": z_interface_1,
        "z_interface_2": z_interface_2,
        "mask_layer1": mask_layer1,
        "mask_layer2": mask_layer2,
        "mask_layer3": mask_layer3,
        "rho_true": rho_true,
        "m_true_np": m_true_np,
        "air_conductivity": air_conductivity,
        "air_resistivity": air_resistivity,

        "rho_sphere": rho_sphere,
        "sphere_center": sphere_center,
        "sphere_radius": sphere_radius,
        "distance_to_sphere_center": distance_to_sphere_center,
        "ind_sphere": ind_sphere,
        "sphere_in_layer1": sphere_in_layer1,
        "sphere_in_layer2": sphere_in_layer2,
        "sphere_in_layer3": sphere_in_layer3,

    }

    return state

def case_09a_unet_esfera_pp(dc, maps, TensorMesh, active_from_xyz, mkvc):
    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0

    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    # --------------------------------------------------------
    # Survey serpentino
    # --------------------------------------------------------
    data_type = "volt"
    n_electrodes = 96
    extent = 50.0
    n_passes = 5

    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x_line = p0[0] + (p1[0] - p0[0]) * t
        y_line = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x_line, y_line]

    path_parts = []

    for k, yk in enumerate(y_levels):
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

        if k < len(y_levels) - 1:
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

    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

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

    s_uniform = np.linspace(
        0.0,
        s[-1],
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

    source_list = []
    pair_A = []
    pair_M = []

    for iA in range(n_electrodes):
        receiver_locations = []

        for iM in range(n_electrodes):
            if iM == iA:
                continue

            receiver_locations.append(
                electrodes[iM]
            )
            pair_A.append(iA)
            pair_M.append(iM)

        rx = dc.receivers.Pole(
            locations=np.asarray(
                receiver_locations
            ),
            data_type=data_type,
        )

        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[iA],
        )

        source_list.append(src)

    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )

    pair_A = np.asarray(
        pair_A,
        dtype=int,
    )
    pair_M = np.asarray(
        pair_M,
        dtype=int,
    )

    # --------------------------------------------------------
    # TensorMesh
    # --------------------------------------------------------
    dh = 1.0

    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))

    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)

    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]

    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )

    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = np.asarray(
        mesh.cell_centers[
            active_cells,
            :
        ],
        dtype=np.float64,
    )

    n_active = int(
        np.count_nonzero(
            active_cells
        )
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )

    # --------------------------------------------------------
    # Modelo verdadero
    # --------------------------------------------------------
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0

    z_interface_1 = 2.0
    z_interface_2 = 5.0

    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]

    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (
        (z < -z_interface_1)
        & (z >= -z_interface_2)
    )
    mask_layer3 = z < -z_interface_2

    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )

    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3

    rho_sphere = 50.0
    sphere_center = np.r_[0.0, 0.0, -3.0]
    sphere_radius = 3.0

    distance_to_sphere_center = np.sqrt(
        (x - sphere_center[0]) ** 2
        + (y - sphere_center[1]) ** 2
        + (z - sphere_center[2]) ** 2
    )

    ind_sphere = (
        distance_to_sphere_center
        <= sphere_radius
    )

    rho_true[ind_sphere] = rho_sphere

    sphere_in_layer1 = int(
        (ind_sphere & mask_layer1).sum()
    )
    sphere_in_layer2 = int(
        (ind_sphere & mask_layer2).sum()
    )
    sphere_in_layer3 = int(
        (ind_sphere & mask_layer3).sum()
    )

    m_true_np = np.log(
        rho_true
    )

    air_conductivity = 1e-8
    air_resistivity = (
        1.0
        / air_conductivity
    )

    state = {
        "Lx": Lx,
        "Ly": Ly,
        "depth": depth,
        "x_half": x_half,
        "y_half": y_half,
        "x_topo": x_topo,
        "y_topo": y_topo,
        "z_topo": z_topo,
        "topo_xyz": topo_xyz,
        "data_type": data_type,
        "n_electrodes": n_electrodes,
        "extent": extent,
        "n_passes": n_passes,
        "y_levels": y_levels,
        "path_xy": path_xy,
        "s": s,
        "electrodes": electrodes,
        "source_list": source_list,
        "survey": survey,
        "pair_A": pair_A,
        "pair_M": pair_M,
        "dh": dh,
        "nbcx": nbcx,
        "nbcy": nbcy,
        "nbcz": nbcz,
        "hx": hx,
        "hy": hy,
        "hz": hz,
        "mesh_origin": mesh_origin,
        "mesh": mesh,
        "active_cells": active_cells,
        "active_centers": active_centers,
        "n_active": n_active,
        "rho_layer1": rho_layer1,
        "rho_layer2": rho_layer2,
        "rho_layer3": rho_layer3,
        "z_interface_1": z_interface_1,
        "z_interface_2": z_interface_2,
        "mask_layer1": mask_layer1,
        "mask_layer2": mask_layer2,
        "mask_layer3": mask_layer3,
        "rho_true": rho_true,
        "m_true_np": m_true_np,
        "air_conductivity": air_conductivity,
        "air_resistivity": air_resistivity,

        "rho_sphere": rho_sphere,
        "sphere_center": sphere_center,
        "sphere_radius": sphere_radius,
        "distance_to_sphere_center": distance_to_sphere_center,
        "ind_sphere": ind_sphere,
        "sphere_in_layer1": sphere_in_layer1,
        "sphere_in_layer2": sphere_in_layer2,
        "sphere_in_layer3": sphere_in_layer3,

    }

    return state

def case_08b_unet_capas_dd(dc, maps, TensorMesh, active_from_xyz, mkvc):
    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0

    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    # --------------------------------------------------------
    # Survey serpentino
    # --------------------------------------------------------
    data_type = "volt"
    n_electrodes = 96
    extent = 50.0
    n_passes = 5

    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x_line = p0[0] + (p1[0] - p0[0]) * t
        y_line = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x_line, y_line]

    path_parts = []

    for k, yk in enumerate(y_levels):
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

        if k < len(y_levels) - 1:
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

    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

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

    s_uniform = np.linspace(
        0.0,
        s[-1],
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

    # --------------------------------------------------------
    # V5: FUENTES DIVERSAS, MISMO NÚMERO TOTAL DE CUADRIPOLOS
    # --------------------------------------------------------
    # En lugar de usar sólo las fuentes (i,i+1), se construyen
    # dipolos A-B de offsets 1/2/4/8 en la serpentina.
    # Los receptores M-N se seleccionan por longitud geométrica
    # con semilla fija, independiente del modelo de resistividad.
    # Se excluyen electrodos repetidos y pares recíprocos AB<->MN.
    # Este esquema es tridimensional, NO un DD de perfiles 2D.
    # --------------------------------------------------------
    source_ab = [
        (iA, iA+offset)
        for offset in DD_AB_OFFSETS
        for iA in range(n_electrodes-offset)
    ]
    n_sources = len(source_ab)
    target_n = int(DD_TARGET_ND)
    q_per_source, n_extra = divmod(target_n, n_sources)
    rng_geometry = np.random.default_rng(DD_GEOMETRY_SEED)

    # Recibidores candidatos sobre los 96 electrodos.
    all_M, all_N = np.triu_indices(n_electrodes, k=1)
    mn_len_all = np.linalg.norm(electrodes[all_M]-electrodes[all_N], axis=1)
    all_codes = all_M * n_electrodes + all_N
    source_codes = np.asarray([a*n_electrodes+b for a,b in source_ab], dtype=int)
    source_code_set = np.zeros(n_electrodes*n_electrodes, dtype=bool)
    source_code_set[source_codes] = True

    # Quotas geométricas para no perder dipolos M-N cortos/medios/largos.
    # El reparto se completa con candidatos disponibles sin duplicados.
    mn_geo_edges = np.array([0.0, 5.0, 12.0, 25.0, 40.0, np.inf])
    mn_geo_fraction = np.array([0.12, 0.19, 0.25, 0.26, 0.18])
    mn_geo_class = np.searchsorted(mn_geo_edges[1:-1], mn_len_all, side="left")

    source_list = []
    pair_A, pair_B, pair_M, pair_N, pair_n = [], [], [], [], []
    for source_index, (iA, iB) in enumerate(source_ab):
        need = q_per_source + (source_index < n_extra)
        source_code = iA*n_electrodes + iB
        valid = (
            (all_M != iA) & (all_N != iA)
            & (all_M != iB) & (all_N != iB)
            & (~source_code_set[all_codes] | (all_codes > source_code))
        )
        permitted = np.flatnonzero(valid)
        if permitted.size < need:
            raise RuntimeError(f"AB {iA}-{iB}: sólo {permitted.size} candidatos para {need}")
        picked_by_bin = []
        picked_mask = np.zeros(all_M.size, dtype=bool)
        for j in range(mn_geo_fraction.size):
            idxs = permitted[mn_geo_class[permitted] == j]
            n_j = min(int(round(mn_geo_fraction[j]*need)), len(idxs))
            if n_j:
                chosen = rng_geometry.choice(idxs, size=n_j, replace=False)
                picked_mask[chosen] = True
                picked_by_bin.append(chosen)
        picked = (np.concatenate(picked_by_bin) if picked_by_bin else
                  np.empty(0, dtype=np.int64))
        to_fill = need - picked.size
        if to_fill:
            remaining = permitted[~picked_mask[permitted]]
            if len(remaining) < to_fill:
                raise RuntimeError("Insuficientes MN tras estratificación geométrica")
            picked = np.concatenate([picked, rng_geometry.choice(
                remaining, size=to_fill, replace=False
            )])
        picked.sort()  # orden consistente de los receptores por ID
        mi, ni = all_M[picked], all_N[picked]
        if len(mi) != need:
            raise AssertionError("Número por fuente incorrecto")
        rx = dc.receivers.Dipole(
            electrodes[mi], electrodes[ni], data_type=data_type
        )
        src = dc.sources.Dipole([rx], electrodes[iA], electrodes[iB])
        source_list.append(src)
        pair_A.extend([iA]*need)
        pair_B.extend([iB]*need)
        pair_M.extend(mi.tolist())
        pair_N.extend(ni.tolist())
        # n clásico sólo existe para A-B vecinos y M-N vecinos en secuencia.
        pair_n.extend(np.where((iB == iA+1) & (mi > iB) & (ni == mi+1),
                               mi-iB, -1).tolist())

    survey = dc.survey.Survey(source_list, survey_type="dipole-dipole")
    pair_A = np.asarray(pair_A, dtype=np.int32)
    pair_B = np.asarray(pair_B, dtype=np.int32)
    pair_M = np.asarray(pair_M, dtype=np.int32)
    pair_N = np.asarray(pair_N, dtype=np.int32)
    pair_n = np.asarray(pair_n, dtype=np.int32)
    assert survey.nD == DD_TARGET_ND
    assert len(source_list) == len(source_ab)
    assert np.all((pair_A != pair_M)&(pair_A != pair_N)
                  &(pair_B != pair_M)&(pair_B != pair_N))
    # Test de parejas recíprocas: las dos direcciones no pueden coexistir.
    codes_ab = pair_A.astype(np.int64)*n_electrodes + pair_B
    codes_mn = pair_M.astype(np.int64)*n_electrodes + pair_N
    canonical = np.minimum(codes_ab, codes_mn)*(
        n_electrodes*n_electrodes) + np.maximum(codes_ab, codes_mn)
    assert np.unique(canonical).size == DD_TARGET_ND

    # --------------------------------------------------------
    # TensorMesh
    # --------------------------------------------------------
    dh = 1.0

    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))

    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)

    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]

    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )

    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = np.asarray(
        mesh.cell_centers[
            active_cells,
            :
        ],
        dtype=np.float64,
    )

    n_active = int(
        np.count_nonzero(
            active_cells
        )
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )

    # --------------------------------------------------------
    # Modelo verdadero
    # --------------------------------------------------------
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0

    z_interface_1 = 2.0
    z_interface_2 = 5.0

    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]

    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (
        (z < -z_interface_1)
        & (z >= -z_interface_2)
    )
    mask_layer3 = z < -z_interface_2

    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )

    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3

    m_true_np = np.log(
        rho_true
    )

    air_conductivity = 1e-8
    air_resistivity = (
        1.0
        / air_conductivity
    )

    state = {
        "Lx": Lx,
        "Ly": Ly,
        "depth": depth,
        "x_half": x_half,
        "y_half": y_half,
        "x_topo": x_topo,
        "y_topo": y_topo,
        "z_topo": z_topo,
        "topo_xyz": topo_xyz,
        "data_type": data_type,
        "n_electrodes": n_electrodes,
        "extent": extent,
        "n_passes": n_passes,
        "y_levels": y_levels,
        "path_xy": path_xy,
        "s": s,
        "electrodes": electrodes,
        "source_list": source_list,
        "survey": survey,
        "pair_A": pair_A,
        "pair_B": pair_B,
        "pair_M": pair_M,
        "pair_N": pair_N,
        "pair_n": pair_n,
        "dd_survey_mode": DD_SURVEY_MODE,
        "dd_theoretical_absolute_max": DD_THEORETICAL_ABSOLUTE_MAX,
        "dh": dh,
        "nbcx": nbcx,
        "nbcy": nbcy,
        "nbcz": nbcz,
        "hx": hx,
        "hy": hy,
        "hz": hz,
        "mesh_origin": mesh_origin,
        "mesh": mesh,
        "active_cells": active_cells,
        "active_centers": active_centers,
        "n_active": n_active,
        "rho_layer1": rho_layer1,
        "rho_layer2": rho_layer2,
        "rho_layer3": rho_layer3,
        "z_interface_1": z_interface_1,
        "z_interface_2": z_interface_2,
        "mask_layer1": mask_layer1,
        "mask_layer2": mask_layer2,
        "mask_layer3": mask_layer3,
        "rho_true": rho_true,
        "m_true_np": m_true_np,
        "air_conductivity": air_conductivity,
        "air_resistivity": air_resistivity,

    }

    return state

def case_07_neural_field_esfera(dc, maps, TensorMesh, active_from_xyz, mkvc):
    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0

    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    # --------------------------------------------------------
    # Survey serpentino
    # --------------------------------------------------------
    data_type = "volt"
    n_electrodes = 96
    extent = 50.0
    n_passes = 5

    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x_line = p0[0] + (p1[0] - p0[0]) * t
        y_line = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x_line, y_line]

    path_parts = []

    for k, yk in enumerate(y_levels):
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

        if k < len(y_levels) - 1:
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

    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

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

    s_uniform = np.linspace(
        0.0,
        s[-1],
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

    source_list = []
    pair_A = []
    pair_M = []

    for iA in range(n_electrodes):
        receiver_locations = []

        for iM in range(n_electrodes):
            if iM == iA:
                continue

            receiver_locations.append(
                electrodes[iM]
            )
            pair_A.append(iA)
            pair_M.append(iM)

        rx = dc.receivers.Pole(
            locations=np.asarray(
                receiver_locations
            ),
            data_type=data_type,
        )

        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[iA],
        )

        source_list.append(src)

    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )

    pair_A = np.asarray(
        pair_A,
        dtype=int,
    )
    pair_M = np.asarray(
        pair_M,
        dtype=int,
    )

    # --------------------------------------------------------
    # TensorMesh
    # --------------------------------------------------------
    dh = 1.0

    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))

    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)

    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]

    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )

    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = np.asarray(
        mesh.cell_centers[
            active_cells,
            :
        ],
        dtype=np.float64,
    )

    n_active = int(
        np.count_nonzero(
            active_cells
        )
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )

    # --------------------------------------------------------
    # Modelo verdadero
    # --------------------------------------------------------
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0

    z_interface_1 = 2.0
    z_interface_2 = 5.0

    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]

    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (
        (z < -z_interface_1)
        & (z >= -z_interface_2)
    )
    mask_layer3 = z < -z_interface_2

    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )

    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3

    rho_sphere = 50.0
    sphere_center = np.r_[0.0, 0.0, -3.0]
    sphere_radius = 3.0

    distance_to_sphere_center = np.sqrt(
        (x - sphere_center[0]) ** 2
        + (y - sphere_center[1]) ** 2
        + (z - sphere_center[2]) ** 2
    )

    ind_sphere = (
        distance_to_sphere_center
        <= sphere_radius
    )

    rho_true[ind_sphere] = rho_sphere

    sphere_in_layer1 = int(
        (ind_sphere & mask_layer1).sum()
    )
    sphere_in_layer2 = int(
        (ind_sphere & mask_layer2).sum()
    )
    sphere_in_layer3 = int(
        (ind_sphere & mask_layer3).sum()
    )

    m_true_np = np.log(
        rho_true
    )

    air_conductivity = 1e-8
    air_resistivity = (
        1.0
        / air_conductivity
    )

    state = {
        "Lx": Lx,
        "Ly": Ly,
        "depth": depth,
        "x_half": x_half,
        "y_half": y_half,
        "x_topo": x_topo,
        "y_topo": y_topo,
        "z_topo": z_topo,
        "topo_xyz": topo_xyz,
        "data_type": data_type,
        "n_electrodes": n_electrodes,
        "extent": extent,
        "n_passes": n_passes,
        "y_levels": y_levels,
        "path_xy": path_xy,
        "s": s,
        "electrodes": electrodes,
        "source_list": source_list,
        "survey": survey,
        "pair_A": pair_A,
        "pair_M": pair_M,
        "dh": dh,
        "nbcx": nbcx,
        "nbcy": nbcy,
        "nbcz": nbcz,
        "hx": hx,
        "hy": hy,
        "hz": hz,
        "mesh_origin": mesh_origin,
        "mesh": mesh,
        "active_cells": active_cells,
        "active_centers": active_centers,
        "n_active": n_active,
        "rho_layer1": rho_layer1,
        "rho_layer2": rho_layer2,
        "rho_layer3": rho_layer3,
        "z_interface_1": z_interface_1,
        "z_interface_2": z_interface_2,
        "mask_layer1": mask_layer1,
        "mask_layer2": mask_layer2,
        "mask_layer3": mask_layer3,
        "rho_true": rho_true,
        "m_true_np": m_true_np,
        "air_conductivity": air_conductivity,
        "air_resistivity": air_resistivity,

        "rho_sphere": rho_sphere,
        "sphere_center": sphere_center,
        "sphere_radius": sphere_radius,
        "distance_to_sphere_center": distance_to_sphere_center,
        "ind_sphere": ind_sphere,
        "sphere_in_layer1": sphere_in_layer1,
        "sphere_in_layer2": sphere_in_layer2,
        "sphere_in_layer3": sphere_in_layer3,

    }

    return state

def case_05_tensor_capas_bloque(dc, maps, TensorMesh, active_from_xyz, mkvc):
    RHO_INITIAL=100.0
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0
    
    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)
    
    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]
    
    print("topography points:", topo_xyz.shape[0])
    print("z topography min/max:", topo_xyz[:, 2].min(), topo_xyz[:, 2].max())
    
    data_type = "volt"
    
    n_electrodes = 96
    extent = 50.0
    n_passes = 5
    
    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0
    
    y_levels = np.linspace(ymax, ymin, n_passes)
    
    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x, y]
    
    
    path_parts = []
    
    for k, yk in enumerate(y_levels):
        if k % 2 == 0:
            seg = sample_line((xmin, yk), (xmax, yk), n=400)
        else:
            seg = sample_line((xmax, yk), (xmin, yk), n=400)
    
        path_parts.append(seg)
    
        if k < len(y_levels) - 1:
            y_next = y_levels[k + 1]
    
            if k % 2 == 0:
                conn = sample_line((xmax, yk), (xmax, y_next), n=120)
            else:
                conn = sample_line((xmin, yk), (xmin, y_next), n=120)
    
            path_parts.append(conn)
    
    
    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )
    
    ds = np.sqrt(np.sum(np.diff(path_xy, axis=0) ** 2, axis=1))
    s = np.r_[0.0, np.cumsum(ds)]
    
    s_uniform = np.linspace(0.0, s[-1], n_electrodes)
    
    x_e = np.interp(s_uniform, s, path_xy[:, 0])
    y_e = np.interp(s_uniform, s, path_xy[:, 1])
    z_e = np.zeros_like(x_e)
    
    electrodes = np.c_[x_e, y_e, z_e]
    
    source_list = []
    pair_A = []
    pair_M = []
    
    for iA in range(n_electrodes):
    
        receiver_locations = []
    
        for iM in range(n_electrodes):
            if iM == iA:
                continue
    
            receiver_locations.append(electrodes[iM])
            pair_A.append(iA)
            pair_M.append(iM)
    
        rx = dc.receivers.Pole(
            locations=np.asarray(receiver_locations),
            data_type=data_type,
        )
    
        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[iA],
        )
    
        source_list.append(src)
    
    
    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )
    
    pair_A = np.asarray(pair_A, dtype=int)
    pair_M = np.asarray(pair_M, dtype=int)
    
    print("electrodos       :", electrodes.shape[0])
    print("fuentes          :", len(survey.source_list))
    print("datos            :", survey.nD)
    print("path length [m]  :", s[-1])
    
    assert electrodes.shape[0] == 96
    assert survey.nD == 9120
    
    dh = 1.0
    
    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))
    
    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)
    
    # Origen numérico explícito compatible con discretize 0.10.x.
    # Para la topografía plana del experimento produce (-25, -25, -10)
    # y mantiene exactamente el techo de la malla en z=0.
    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]
    
    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )
    
    active_cells = active_from_xyz(mesh, topo_xyz)
    active_centers = mesh.cell_centers[active_cells, :]
    n_active = int(active_cells.sum())
    
    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )
    
    print("mesh shape   :", mesh.shape_cells)
    print("mesh cells   :", mesh.nC)
    print("active cells :", n_active)
    print("nodes        :", mesh.nN)
    print("dx           :", np.unique(mesh.h[0]))
    print("dy           :", np.unique(mesh.h[1]))
    print("dz           :", np.unique(mesh.h[2]))
    
    assert mesh.shape_cells == (50, 50, 10)
    assert mesh.nC == 25000
    assert n_active == 25000
    
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0
    
    z_interface_1 = 2.0
    z_interface_2 = 5.0
    
    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]
    
    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (z < -z_interface_1) & (z >= -z_interface_2)
    mask_layer3 = z < -z_interface_2
    
    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )
    
    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3
    
    # ------------------------------------------------------------
    # Esfera del notebook de referencia
    # ------------------------------------------------------------
    rho_sphere = 50.0
    sphere_center = np.r_[0.0, 0.0, -3.0]
    sphere_radius = 3.0
    
    distance_to_sphere_center = np.sqrt(
        (x - sphere_center[0]) ** 2
        + (y - sphere_center[1]) ** 2
        + (z - sphere_center[2]) ** 2
    )
    
    ind_sphere = (
        distance_to_sphere_center
        <= sphere_radius
    )
    
    rho_true[ind_sphere] = rho_sphere
    
    rho_initial = (
        RHO_INITIAL
        * np.ones(
            n_active,
            dtype=np.float64,
        )
    )
    
    m_true_np = np.log(rho_true)
    m_initial_np = np.log(rho_initial)
    
    air_conductivity = 1e-8
    air_resistivity = 1.0 / air_conductivity
    
    
    def make_rho_map():
        return (
            maps.InjectActiveCells(
                mesh,
                active_cells,
                air_resistivity,
            )
            * maps.ExpMap(
                nP=n_active
            )
        )
    
    
    sphere_in_layer1 = int(
        (ind_sphere & mask_layer1).sum()
    )
    
    sphere_in_layer2 = int(
        (ind_sphere & mask_layer2).sum()
    )
    
    sphere_in_layer3 = int(
        (ind_sphere & mask_layer3).sum()
    )
    
    print("rho true unique [ohm m] :", np.unique(rho_true))
    print("rho sphere [ohm m]      :", rho_sphere)
    print("sphere center [m]        :", sphere_center)
    print("sphere radius [m]        :", sphere_radius)
    print("sphere discrete cells    :", int(ind_sphere.sum()))
    print("sphere cells layer 1     :", sphere_in_layer1)
    print("sphere cells layer 2     :", sphere_in_layer2)
    print("sphere cells layer 3     :", sphere_in_layer3)
    print("rho initial [ohm m]      :", RHO_INITIAL)
    
    assert int(ind_sphere.sum()) == 136
    assert sphere_in_layer1 == 36
    assert sphere_in_layer2 == 88
    assert sphere_in_layer3 == 12
    return locals()

def case_06_neural_field_capas(dc, maps, TensorMesh, active_from_xyz, mkvc):
    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0

    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    # --------------------------------------------------------
    # Survey serpentino
    # --------------------------------------------------------
    data_type = "volt"
    n_electrodes = 100
    extent = 50.0
    n_passes = 5

    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x_line = p0[0] + (p1[0] - p0[0]) * t
        y_line = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x_line, y_line]

    path_parts = []

    for k, yk in enumerate(y_levels):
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

        if k < len(y_levels) - 1:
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

    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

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

    s_uniform = np.linspace(
        0.0,
        s[-1],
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

    source_list = []
    pair_A = []
    pair_M = []

    for iA in range(n_electrodes):
        receiver_locations = []

        for iM in range(n_electrodes):
            if iM == iA:
                continue

            receiver_locations.append(
                electrodes[iM]
            )
            pair_A.append(iA)
            pair_M.append(iM)

        rx = dc.receivers.Pole(
            locations=np.asarray(
                receiver_locations
            ),
            data_type=data_type,
        )

        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[iA],
        )

        source_list.append(src)

    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )

    pair_A = np.asarray(
        pair_A,
        dtype=int,
    )
    pair_M = np.asarray(
        pair_M,
        dtype=int,
    )

    # --------------------------------------------------------
    # TensorMesh
    # --------------------------------------------------------
    dh = 1.0

    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))

    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)

    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]

    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )

    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = np.asarray(
        mesh.cell_centers[
            active_cells,
            :
        ],
        dtype=np.float64,
    )

    n_active = int(
        np.count_nonzero(
            active_cells
        )
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )

    # --------------------------------------------------------
    # Modelo verdadero
    # --------------------------------------------------------
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0

    z_interface_1 = 2.0
    z_interface_2 = 5.0

    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]

    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (
        (z < -z_interface_1)
        & (z >= -z_interface_2)
    )
    mask_layer3 = z < -z_interface_2

    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )

    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3

    m_true_np = np.log(
        rho_true
    )

    air_conductivity = 1e-8
    air_resistivity = (
        1.0
        / air_conductivity
    )

    state = {
        "Lx": Lx,
        "Ly": Ly,
        "depth": depth,
        "x_half": x_half,
        "y_half": y_half,
        "x_topo": x_topo,
        "y_topo": y_topo,
        "z_topo": z_topo,
        "topo_xyz": topo_xyz,
        "data_type": data_type,
        "n_electrodes": n_electrodes,
        "extent": extent,
        "n_passes": n_passes,
        "y_levels": y_levels,
        "path_xy": path_xy,
        "s": s,
        "electrodes": electrodes,
        "source_list": source_list,
        "survey": survey,
        "pair_A": pair_A,
        "pair_M": pair_M,
        "dh": dh,
        "nbcx": nbcx,
        "nbcy": nbcy,
        "nbcz": nbcz,
        "hx": hx,
        "hy": hy,
        "hz": hz,
        "mesh_origin": mesh_origin,
        "mesh": mesh,
        "active_cells": active_cells,
        "active_centers": active_centers,
        "n_active": n_active,
        "rho_layer1": rho_layer1,
        "rho_layer2": rho_layer2,
        "rho_layer3": rho_layer3,
        "z_interface_1": z_interface_1,
        "z_interface_2": z_interface_2,
        "mask_layer1": mask_layer1,
        "mask_layer2": mask_layer2,
        "mask_layer3": mask_layer3,
        "rho_true": rho_true,
        "m_true_np": m_true_np,
        "air_conductivity": air_conductivity,
        "air_resistivity": air_resistivity,

    }

    return state

def case_08a_unet_capas_pp(dc, maps, TensorMesh, active_from_xyz, mkvc):
    # --------------------------------------------------------
    # Topografía
    # --------------------------------------------------------
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0

    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)

    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]

    # --------------------------------------------------------
    # Survey serpentino
    # --------------------------------------------------------
    data_type = "volt"
    n_electrodes = 96
    extent = 50.0
    n_passes = 5

    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0

    y_levels = np.linspace(
        ymax,
        ymin,
        n_passes,
    )

    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x_line = p0[0] + (p1[0] - p0[0]) * t
        y_line = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x_line, y_line]

    path_parts = []

    for k, yk in enumerate(y_levels):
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

        if k < len(y_levels) - 1:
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

    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )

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

    s_uniform = np.linspace(
        0.0,
        s[-1],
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

    source_list = []
    pair_A = []
    pair_M = []

    for iA in range(n_electrodes):
        receiver_locations = []

        for iM in range(n_electrodes):
            if iM == iA:
                continue

            receiver_locations.append(
                electrodes[iM]
            )
            pair_A.append(iA)
            pair_M.append(iM)

        rx = dc.receivers.Pole(
            locations=np.asarray(
                receiver_locations
            ),
            data_type=data_type,
        )

        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[iA],
        )

        source_list.append(src)

    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )

    pair_A = np.asarray(
        pair_A,
        dtype=int,
    )
    pair_M = np.asarray(
        pair_M,
        dtype=int,
    )

    # --------------------------------------------------------
    # TensorMesh
    # --------------------------------------------------------
    dh = 1.0

    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))

    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)

    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]

    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )

    active_cells = active_from_xyz(
        mesh,
        topo_xyz,
    )

    active_centers = np.asarray(
        mesh.cell_centers[
            active_cells,
            :
        ],
        dtype=np.float64,
    )

    n_active = int(
        np.count_nonzero(
            active_cells
        )
    )

    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )

    # --------------------------------------------------------
    # Modelo verdadero
    # --------------------------------------------------------
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0

    z_interface_1 = 2.0
    z_interface_2 = 5.0

    x = active_centers[:, 0]
    y = active_centers[:, 1]
    z = active_centers[:, 2]

    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (
        (z < -z_interface_1)
        & (z >= -z_interface_2)
    )
    mask_layer3 = z < -z_interface_2

    rho_true = np.empty(
        n_active,
        dtype=np.float64,
    )

    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3

    m_true_np = np.log(
        rho_true
    )

    air_conductivity = 1e-8
    air_resistivity = (
        1.0
        / air_conductivity
    )

    state = {
        "Lx": Lx,
        "Ly": Ly,
        "depth": depth,
        "x_half": x_half,
        "y_half": y_half,
        "x_topo": x_topo,
        "y_topo": y_topo,
        "z_topo": z_topo,
        "topo_xyz": topo_xyz,
        "data_type": data_type,
        "n_electrodes": n_electrodes,
        "extent": extent,
        "n_passes": n_passes,
        "y_levels": y_levels,
        "path_xy": path_xy,
        "s": s,
        "electrodes": electrodes,
        "source_list": source_list,
        "survey": survey,
        "pair_A": pair_A,
        "pair_M": pair_M,
        "dh": dh,
        "nbcx": nbcx,
        "nbcy": nbcy,
        "nbcz": nbcz,
        "hx": hx,
        "hy": hy,
        "hz": hz,
        "mesh_origin": mesh_origin,
        "mesh": mesh,
        "active_cells": active_cells,
        "active_centers": active_centers,
        "n_active": n_active,
        "rho_layer1": rho_layer1,
        "rho_layer2": rho_layer2,
        "rho_layer3": rho_layer3,
        "z_interface_1": z_interface_1,
        "z_interface_2": z_interface_2,
        "mask_layer1": mask_layer1,
        "mask_layer2": mask_layer2,
        "mask_layer3": mask_layer3,
        "rho_true": rho_true,
        "m_true_np": m_true_np,
        "air_conductivity": air_conductivity,
        "air_resistivity": air_resistivity,

    }

    return state

def case_04_tensor_capas(dc, maps, TensorMesh, active_from_xyz, mkvc):
    RHO_INITIAL=100.0
    Lx, Ly, depth = 50.0, 50.0, 10.0
    x_half, y_half = Lx / 2.0, Ly / 2.0
    
    x_topo, y_topo = np.meshgrid(
        np.linspace(-x_half, x_half, 61),
        np.linspace(-y_half, y_half, 61),
    )
    z_topo = np.zeros_like(x_topo)
    
    topo_xyz = np.c_[
        mkvc(x_topo),
        mkvc(y_topo),
        mkvc(z_topo),
    ]
    
    print("topography points:", topo_xyz.shape[0])
    print("z topography min/max:", topo_xyz[:, 2].min(), topo_xyz[:, 2].max())
    
    data_type = "volt"
    
    n_electrodes = 100
    extent = 50.0
    n_passes = 5
    
    xmin, xmax = -extent / 2.0, extent / 2.0
    ymax, ymin = extent / 2.0, -extent / 2.0
    
    y_levels = np.linspace(ymax, ymin, n_passes)
    
    def sample_line(p0, p1, n=400):
        t = np.linspace(0.0, 1.0, n)
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        return np.c_[x, y]
    
    
    path_parts = []
    
    for k, yk in enumerate(y_levels):
        if k % 2 == 0:
            seg = sample_line((xmin, yk), (xmax, yk), n=400)
        else:
            seg = sample_line((xmax, yk), (xmin, yk), n=400)
    
        path_parts.append(seg)
    
        if k < len(y_levels) - 1:
            y_next = y_levels[k + 1]
    
            if k % 2 == 0:
                conn = sample_line((xmax, yk), (xmax, y_next), n=120)
            else:
                conn = sample_line((xmin, yk), (xmin, y_next), n=120)
    
            path_parts.append(conn)
    
    
    path_xy = np.vstack(
        [
            seg if i == 0 else seg[1:]
            for i, seg in enumerate(path_parts)
        ]
    )
    
    ds = np.sqrt(np.sum(np.diff(path_xy, axis=0) ** 2, axis=1))
    s = np.r_[0.0, np.cumsum(ds)]
    
    s_uniform = np.linspace(0.0, s[-1], n_electrodes)
    
    x_e = np.interp(s_uniform, s, path_xy[:, 0])
    y_e = np.interp(s_uniform, s, path_xy[:, 1])
    z_e = np.zeros_like(x_e)
    
    electrodes = np.c_[x_e, y_e, z_e]
    
    source_list = []
    pair_A = []
    pair_M = []
    
    for iA in range(n_electrodes):
    
        receiver_locations = []
    
        for iM in range(n_electrodes):
            if iM == iA:
                continue
    
            receiver_locations.append(electrodes[iM])
            pair_A.append(iA)
            pair_M.append(iM)
    
        rx = dc.receivers.Pole(
            locations=np.asarray(receiver_locations),
            data_type=data_type,
        )
    
        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[iA],
        )
    
        source_list.append(src)
    
    
    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )
    
    pair_A = np.asarray(pair_A, dtype=int)
    pair_M = np.asarray(pair_M, dtype=int)
    
    print("electrodos       :", electrodes.shape[0])
    print("fuentes          :", len(survey.source_list))
    print("datos            :", survey.nD)
    print("path length [m]  :", s[-1])
    
    assert electrodes.shape[0] == 100
    assert survey.nD == 9900
    
    dh = 1.0
    
    nbcx = int(round(Lx / dh))
    nbcy = int(round(Ly / dh))
    nbcz = int(round(depth / dh))
    
    hx = dh * np.ones(nbcx)
    hy = dh * np.ones(nbcy)
    hz = dh * np.ones(nbcz)
    
    # Origen numérico explícito compatible con discretize 0.10.x.
    # Para la topografía plana del experimento produce (-25, -25, -10)
    # y mantiene exactamente el techo de la malla en z=0.
    mesh_origin = np.r_[
        -0.5 * np.sum(hx),
        -0.5 * np.sum(hy),
        float(topo_xyz[:, 2].max()) - np.sum(hz),
    ]
    
    mesh = TensorMesh(
        [hx, hy, hz],
        origin=mesh_origin,
    )
    
    active_cells = active_from_xyz(mesh, topo_xyz)
    active_centers = mesh.cell_centers[active_cells, :]
    n_active = int(active_cells.sum())
    
    survey.drape_electrodes_on_topography(
        mesh,
        active_cells,
    )
    
    print("mesh shape   :", mesh.shape_cells)
    print("mesh cells   :", mesh.nC)
    print("active cells :", n_active)
    print("nodes        :", mesh.nN)
    print("dx           :", np.unique(mesh.h[0]))
    print("dy           :", np.unique(mesh.h[1]))
    print("dz           :", np.unique(mesh.h[2]))
    
    assert mesh.shape_cells == (50, 50, 10)
    assert mesh.nC == 25000
    assert n_active == 25000
    
    rho_layer1 = 1000.0
    rho_layer2 = 600.0
    rho_layer3 = 300.0
    
    z_interface_1 = 2.0
    z_interface_2 = 5.0
    
    z = active_centers[:, 2]
    
    mask_layer1 = z >= -z_interface_1
    mask_layer2 = (z < -z_interface_1) & (z >= -z_interface_2)
    mask_layer3 = z < -z_interface_2
    
    rho_true = np.empty(n_active, dtype=np.float64)
    rho_true[mask_layer1] = rho_layer1
    rho_true[mask_layer2] = rho_layer2
    rho_true[mask_layer3] = rho_layer3
    
    # Modelo inicial homogéneo fijo: 100 Ω·m.
    rho_initial = RHO_INITIAL * np.ones(n_active, dtype=np.float64)
    
    m_true_np = np.log(rho_true)
    m_initial_np = np.log(rho_initial)
    
    air_conductivity = 1e-8
    air_resistivity = 1.0 / air_conductivity
    
    def make_rho_map():
        return (
            maps.InjectActiveCells(
                mesh,
                active_cells,
                air_resistivity,
            )
            * maps.ExpMap(nP=n_active)
        )
    
    print("rho true unique [ohm m]     :", np.unique(rho_true))
    print("layer 1 cells               :", int(mask_layer1.sum()))
    print("layer 2 cells               :", int(mask_layer2.sum()))
    print("layer 3 cells               :", int(mask_layer3.sum()))
    print("rho inicial [ohm m]         :", RHO_INITIAL)
    print("max true/start contrast     :", rho_true.max() / RHO_INITIAL)
    return locals()

def case_03_esfera_tensor_equivalente(dc,maps,TensorMesh,active_from_xyz,mkvc):
    from run_forward_serpentine_pp_96 import build_serpentine_96,build_pole_pole_survey
    electrodes,line_id,*_=build_serpentine_96()
    survey,pair_A,pair_M,_=build_pole_pole_survey(electrodes,line_id)
    mesh=TensorMesh([np.full(32,5.),np.full(16,5.),np.full(16,5.)],origin=[-80.,-40.,-80.])
    active_cells=np.ones(mesh.nC,dtype=bool);active_centers=mesh.cell_centers[active_cells];n_active=int(active_cells.sum())
    survey.drape_electrodes_on_topography(mesh,active_cells,option='top')
    rho_true=np.full(n_active,100.);rho_true[np.linalg.norm(active_centers-np.array([0,0,-15.]),axis=1)<=10.]=20.
    return locals()

DD_AB_OFFSETS=(1,2,4,8)
DD_TARGET_ND=410874
DD_GEOMETRY_SEED=20261030
DD_SURVEY_MODE="diverse_AB_410874"
DD_THEORETICAL_ABSOLUTE_MAX=3*math.comb(96,4)
