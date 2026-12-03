"""Inversión TRE-3D SimPEG para una serpentina (geometría y error desde XYZ).

Uso: python 03_FlashRES_Inversion_3D_AUTO_15m.py ruta/al/Job-N_ABMN_MIXTO_INVERSION.xyz
O bien define INPUT_XYZ en esta sección. Requiere numpy, pandas, scipy,
matplotlib, discretize y simpeg. La inversión ABMN sigue siendo exploratoria:
comprobar unidades, polaridad, referencia común y topografía antes de interpretarla.
"""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymatsolver import Pardiso
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from discretize import TensorMesh
from simpeg import maps, data, data_misfit, regularization, optimization, inverse_problem, directives, inversion
from simpeg.electromagnetics.static import resistivity as dc

# --------------------------- CONFIGURACIÓN ---------------------------
# Se usa la ruta escrita aquí o el primer argumento de la línea de comandos.
INPUT_XYZ = None
INPUT_FOLDER = Path("resultados_xyz")
OUTPUT_ROOT = Path("Resultados_03_Inversion_XYZ_JOB43")

ALLOW_EXPLORATORY_ABMN = True
# No aplicar de nuevo un límite fijo de Q o rho: el archivo ya fue filtrado
# durante el procesamiento. Define Q_MAX=5.0 solo para exigir un tope extra.
Q_MAX = None
RHO_INITIAL = None  # Mediana de resistividad aparente del XYZ
# Límites del MODELO recuperado, diferentes de los filtros de rho aparente.
RHO_MIN, RHO_MAX = 1.0, 3000.0

# Incertidumbre AUTOMÁTICA: si existe STD_PROPUESTO_V_PER_A en XYZ, se usa
# directamente (es PROVISIONAL, no calibración instrumental). Si no existe,
# se calcula un modelo provisional dependiente de los datos:
# std = sqrt((5 % * |DOBS|)^2 + (1 % * mediana |DOBS|)^2).
USE_XYZ_STD_IF_PRESENT = True
FALLBACK_RELATIVE_ERROR = 0.05
FALLBACK_FLOOR_FRACTION_OF_MEDIAN = 0.01

MAX_ITER = 30
CG_MAXITER = 50
CG_RTOL = 0.01
# Beta inicial estimado por SimPEG desde los operadores del problema.
BETA0_RATIO = 1.0
BETA_COOLING_FACTOR, BETA_COOLING_RATE = 2.0, 2
SMOOTH_XY = 4.0
SMOOTH_Z = 2.5

# La malla se ajusta automáticamente a la extensión XY del XYZ.
CORE_DEPTH_M = 15.0  # Núcleo invertido EXACTAMENTE hasta 15 m de profundidad
AUTO_CELL_FRACTION_OF_SPACING = 0.40
MIN_INITIAL_CELL_M = 0.50
CORE_MARGIN_SPACINGS = 2.0
CORE_MARGIN_FOOTPRINT_FRACTION = 0.08
PADDING_CELLS_XY = 6
PADDING_CELLS_BELOW = 6
PADDING_GROWTH = 1.30
MAX_TOTAL_CELLS = 120000

RUN_INVERSION = True
SAVED_MODEL = None
DEPTH_M = 5.0  # Profundidad del corte horizontal XY; se adapta si excede 15 m
VERTICAL_MAX_DEPTH_M = CORE_DEPTH_M
COLOR_MIN, COLOR_MAX = None, None
CMAP = "viridis"
PLOT_SURFACE_SMOOTH_XY = 1.25  # Solo presentación: el modelo original no se cambia
PLOT_SURFACE_SMOOTH_Z = 0.55
PLOT_SURFACE_DEPTH_M = 3.0


def calcular_incertidumbre(tabla):
    """Devuelve std por dato y metadatos, nunca atribuye precisión al equipo."""
    dobs_local = tabla["DOBS_V_PER_A"].to_numpy(float)
    if not np.isfinite(dobs_local).all():
        raise ValueError("Hay observaciones DOBS no finitas")
    escala = np.abs(dobs_local)
    positivos = escala[escala > 0]
    if not len(positivos):
        raise ValueError("Todos los DOBS son nulos: no es posible estimar el error")
    mediana = float(np.median(positivos))
    piso = max(np.finfo(float).tiny, FALLBACK_FLOOR_FRACTION_OF_MEDIAN * mediana)
    if USE_XYZ_STD_IF_PRESENT and "STD_PROPUESTO_V_PER_A" in tabla.columns:
        std_local = pd.to_numeric(tabla["STD_PROPUESTO_V_PER_A"], errors="raise").to_numpy(float)
        procedencia = "STD_PROPUESTO_V_PER_A del XYZ (provisional)"
        metodo = "campo_individual_del_xyz"
    else:
        std_local = np.hypot(FALLBACK_RELATIVE_ERROR * escala, piso)
        procedencia = "modelo provisional calculado con |DOBS| del XYZ"
        metodo = "relativo_mas_piso_mediana"
    if not np.all(np.isfinite(std_local) & (std_local > 0)):
        raise ValueError("Las desviaciones estándar deben ser finitas y positivas")
    meta = {
        "metodo": metodo,
        "fuente": procedencia,
        "incertidumbre_instrumental_validada": False,
        "fraccion_relativa_respaldo": FALLBACK_RELATIVE_ERROR,
        "fraccion_piso_mediana_respaldo": FALLBACK_FLOOR_FRACTION_OF_MEDIAN,
        "piso_respaldo_v_por_a": float(piso),
        "mediana_abs_dobs_v_por_a": mediana,
        "std_min_v_por_a": float(std_local.min()),
        "std_mediana_v_por_a": float(np.median(std_local)),
        "std_max_v_por_a": float(std_local.max()),
    }
    return std_local, meta


def proponer_malla(xy_local, z_superficie, espaciado):
    """Malla ortogonal: XYZ decide extensión y espaciado, profundidad 15 m."""
    if not np.isfinite(xy_local).all() or len(xy_local) < 4:
        raise ValueError("Coordenadas XY inválidas o insuficientes")
    if not np.isfinite(espaciado) or espaciado <= 0:
        raise ValueError("Espaciamiento inválido")
    if not (CORE_DEPTH_M > 0 and MAX_TOTAL_CELLS > 0 and PADDING_GROWTH > 1):
        raise ValueError("Configuración de malla inválida")
    ancho = np.ptp(xy_local, axis=0)
    if np.any(ancho <= 0):
        raise ValueError("El arreglo debe tener extensión positiva en X e Y para inversión 3D")
    centro = (xy_local.min(axis=0) + xy_local.max(axis=0)) / 2
    margen = max(CORE_MARGIN_SPACINGS * espaciado,
                 CORE_MARGIN_FOOTPRINT_FRACTION * float(max(ancho)))
    celda = max(MIN_INITIAL_CELL_M, AUTO_CELL_FRACTION_OF_SPACING * espaciado)
    for intento in range(90):
        nx, ny = np.ceil((ancho + 2 * margen) / celda).astype(int)
        nz = max(1, int(np.ceil(CORE_DEPTH_M / celda)))
        dz = CORE_DEPTH_M / nz  # exactamente 15 m en Z, incluso tras ajuste de celda
        n_total = (nx + 2 * PADDING_CELLS_XY) * (ny + 2 * PADDING_CELLS_XY) * (nz + PADDING_CELLS_BELOW + 1)
        if n_total <= MAX_TOTAL_CELLS:
            break
        celda *= 1.10
    else:
        raise MemoryError("No fue posible ajustar la malla al presupuesto de celdas")
    if (nx < 3 or ny < 3 or nz < 3):
        raise ValueError("La reducción automática dejó muy pocas celdas: aumenta MAX_TOTAL_CELLS")
    pad = celda * PADDING_GROWTH ** np.arange(1, PADDING_CELLS_XY + 1)
    pad_z = dz * PADDING_GROWTH ** np.arange(1, PADDING_CELLS_BELOW + 1)
    hx = np.r_[pad[::-1], np.full(nx, celda), pad]
    hy = np.r_[pad[::-1], np.full(ny, celda), pad]
    hz = np.r_[pad_z[::-1], np.full(nz, dz), dz]  # una celda de aire superior
    core_x, core_y = float(nx * celda), float(ny * celda)
    origen = [float(centro[0] - core_x / 2 - pad.sum()),
              float(centro[1] - core_y / 2 - pad.sum()),
              float(z_superficie - CORE_DEPTH_M - pad_z.sum())]
    info = {"core_x_m": core_x, "core_y_m": core_y,
            "core_depth_m": CORE_DEPTH_M, "cell_xy_m": float(celda),
            "cell_z_m": float(dz), "nx": int(nx), "ny": int(ny), "nz": int(nz),
            "xy_span_electrodos_m": ancho.tolist(), "margin_core_m": float(margen),
            "n_cells_total": int(n_total), "adaptation_steps": intento,
            "pad_xy": PADDING_CELLS_XY, "pad_bottom": PADDING_CELLS_BELOW}
    return [hx, hy, hz], origen, info

if len(sys.argv) > 2:
    raise ValueError("Uso: python script.py [ruta_al_xyz]")
if len(sys.argv) == 2:
    INPUT_XYZ = sys.argv[1]
if INPUT_XYZ is None:
    candidates = sorted(INPUT_FOLDER.rglob("*_ABMN_MIXTO_INVERSION.xyz"))
    if len(candidates) != 1:
        raise ValueError(
            f"Define INPUT_XYZ o pasa la ruta como argumento. "
            f"Se encontraron {len(candidates)} XYZ de inversión: {[str(p) for p in candidates]}"
        )
    INPUT_XYZ = candidates[0]
INPUT_XYZ = Path(INPUT_XYZ).expanduser()
if not INPUT_XYZ.is_file():
    raise FileNotFoundError(INPUT_XYZ)

observations = pd.read_csv(INPUT_XYZ, sep=r"\s+")
needed = (["DATA_ID", "SERIAL_NO", "A_ID", "B_ID", "M_ID", "N_ID", "DOBS_V_PER_A",
           "RHO_A_OHM_M_DIAG", "GEOMETRIC_G_1_PER_M", "Q_M", "Q_N", "Q_PAIR_MAX"]
          + [p + a for p in "ABMN" for a in "XYZ"])
missing = sorted(set(needed) - set(observations.columns))
if missing:
    raise ValueError(f"Faltan columnas en XYZ: {missing}")
if observations.empty:
    raise ValueError("El XYZ está vacío")
for col in needed:
    observations[col] = pd.to_numeric(observations[col], errors="raise")
if not np.isfinite(observations[needed].to_numpy(float)).all():
    raise ValueError("El XYZ tiene datos no finitos")
if observations.DATA_ID.duplicated().any():
    raise ValueError("DATA_ID duplicado")
if not np.allclose(observations.Q_PAIR_MAX, np.maximum(observations.Q_M, observations.Q_N)):
    raise ValueError("Q_PAIR_MAX no coincide con Q_M/Q_N")
if (observations.Q_PAIR_MAX < 0).any():
    raise ValueError("Hay índices de calidad Q negativos")
if Q_MAX is not None and (observations.Q_PAIR_MAX > Q_MAX).any():
    raise ValueError(f"XYZ contiene índices Q superiores al límite opcional {Q_MAX}")
# El rango del XYZ ya fue seleccionado en el notebook de procesamiento;
# NO imponer un máximo fijo de 1000 ohm.m que contradiga otro rango del usuario.
if (observations.RHO_A_OHM_M_DIAG <= 0).any():
    raise ValueError("El XYZ de inversión contiene resistividades aparentes no positivas")
if (observations.A_ID == observations.B_ID).any() or (observations.M_ID == observations.N_ID).any():
    raise ValueError("Hay dipolos de longitud nula")

# Verificación del mismo factor geométrico usado en 02
points = {p: observations[[p+a for a in "XYZ"]].to_numpy(float) for p in "ABMN"}
def invr(u,v):
    r = np.linalg.norm(points[u] - points[v], axis=1)
    if np.any(r <= 1e-7):
        raise ValueError(f"Electrodos coincidentes en {u}-{v}")
    return 1.0/r
g = (invr("A","M") - invr("A","N") - invr("B","M") + invr("B","N"))/(2*np.pi)
if np.any(np.abs(g) < 1e-12):
    raise ValueError("Hay factores geométricos nulos")
if not np.allclose(g, observations.GEOMETRIC_G_1_PER_M, rtol=2e-3, atol=2e-6):
    raise ValueError("Factor geométrico incompatible con coordenadas")
if not np.allclose(observations.DOBS_V_PER_A.to_numpy()/observations.GEOMETRIC_G_1_PER_M.to_numpy(),
                   observations.RHO_A_OHM_M_DIAG.to_numpy(), rtol=1e-5, atol=1e-5):
    raise ValueError("Resistividad aparente y V/A no coinciden")

observations = observations.sort_values(["SERIAL_NO", "DATA_ID"], kind="stable").reset_index(drop=True)
records = []
for label in "ABMN":
    piece = observations[[f"{label}_ID", label+"X", label+"Y", label+"Z"]].copy()
    piece.columns = ["ELECTRODE_ID", "X", "Y", "Z"]
    records.append(piece)
raw_electrodes = pd.concat(records, ignore_index=True)
coordinate_counts = raw_electrodes.groupby("ELECTRODE_ID")[["X","Y","Z"]].agg(lambda x: np.ptp(x.to_numpy()))
if coordinate_counts.to_numpy().max() > 1e-5:
    raise ValueError("Un electrodo tiene coordenadas inconsistentes entre observaciones")
coordinates = raw_electrodes.drop_duplicates("ELECTRODE_ID").sort_values("ELECTRODE_ID").reset_index(drop=True)
xy = coordinates[["X","Y"]].to_numpy(float)
z = coordinates.Z.to_numpy(float)
if len(xy) < 4 or np.ptp(z) > 0.05:
    raise ValueError("Se necesita geometría suficiente y superficie plana Z constante")
z_surface = float(np.median(z))
nearest = cKDTree(xy).query(xy, k=2)[0][:,1]
if not np.all(np.isfinite(nearest) & (nearest > 0)):
    raise ValueError("Coordenadas de electrodos coincidentes")
spacing = float(np.median(nearest))
table = observations
source_sha256 = hashlib.sha256(INPUT_XYZ.read_bytes()).hexdigest()
print(f"XYZ: {INPUT_XYZ.name} | datos: {len(table):,} | electrodos presentes: {len(coordinates)}")
print(f"Rango presente en XYZ: {table.RHO_A_OHM_M_DIAG.min():.3g}–{table.RHO_A_OHM_M_DIAG.max():.3g} Ω·m; "
      f"Q máximo presente: {table.Q_PAIR_MAX.max():g}; espaciamiento mediano: {spacing:.3f} m")
print("AVISO: ABMN exploratorio; comprobar signos, unidades y referencia de potencial.")
if np.ptp(z) <= 0.05:
    print("Superficie plana Z; no se incorpora topografía real.")
if not ALLOW_EXPLORATORY_ABMN:
    raise RuntimeError("Activa ALLOW_EXPLORATORY_ABMN=True solo si aceptas la inversión exploratoria")

h_3d, origin_3d, mesh_info = proponer_malla(xy, z_surface, spacing)
mesh = TensorMesh(h_3d, origin=origin_3d)
if mesh.nC != mesh_info["n_cells_total"] or mesh.nC > MAX_TOTAL_CELLS:
    raise MemoryError("La malla calculada supera MAX_TOTAL_CELLS")
active_cells = mesh.cell_centers[:, 2] < z_surface - 1e-8
if not np.all((xy[:, 0] >= mesh.nodes_x[0]) & (xy[:, 0] <= mesh.nodes_x[-1])) or not np.all(
    (xy[:, 1] >= mesh.nodes_y[0]) & (xy[:, 1] <= mesh.nodes_y[-1])
):
    raise ValueError("Electrodos fuera de la malla generada automáticamente")
# Validar que el núcleo activo llegue a los 15 m especificados.
if not np.isclose(np.sum(mesh.h[2][PADDING_CELLS_BELOW:-1]), CORE_DEPTH_M):
    raise ValueError("La profundidad del núcleo no es exactamente 15 m")

sources, data_order = [], []
for serial, group in table.groupby("SERIAL_NO", sort=False):
    a = group[["AX","AY","AZ"]].to_numpy(float)
    b = group[["BX","BY","BZ"]].to_numpy(float)
    if not (np.allclose(a, a[0], rtol=0, atol=1e-6) and np.allclose(b, b[0], rtol=0, atol=1e-6)):
        raise ValueError(f"Fuente A/B inconsistente: SERIAL_NO={serial}")
    rx = dc.receivers.Dipole(group[["MX","MY","MZ"]].to_numpy(float),
                             group[["NX","NY","NZ"]].to_numpy(float), data_type="volt")
    sources.append(dc.sources.Dipole([rx], location_a=a[0], location_b=b[0], current=1.0))
    data_order.extend(group.DATA_ID.to_numpy())
if not np.array_equal(data_order, table.DATA_ID.to_numpy()):
    raise ValueError("El orden del survey difiere de la tabla")
survey = dc.Survey(sources)
dobs = table.DOBS_V_PER_A.to_numpy(float)
std, error_info = calcular_incertidumbre(table)
obs = data.Data(survey, dobs=dobs, standard_deviation=std)
print(f"Malla: {mesh.shape_cells} | totales: {mesh.nC:,} | activas: {active_cells.sum():,}")
print(f"Núcleo automático: {mesh_info['core_x_m']:.2f} × {mesh_info['core_y_m']:.2f} "
      f"× {CORE_DEPTH_M:g} m; celda XY={mesh_info['cell_xy_m']:.3f} m, "
      f"celda Z={mesh_info['cell_z_m']:.3f} m; padding={PADDING_CELLS_XY}/{PADDING_CELLS_BELOW}")
print(f"Error: {error_info['fuente']}; std mediana={error_info['std_mediana_v_por_a']:.5g} V/A "
      "(estimación provisional, no verificada instrumentalmente)")
print(f"Observaciones: {len(dobs):,}; inyecciones: {len(survey.source_list)}")

rho0 = float(np.median(table.RHO_A_OHM_M_DIAG)) if RHO_INITIAL is None else float(RHO_INITIAL)
if not (0 < RHO_MIN < rho0 < RHO_MAX):
    raise ValueError("Resistividad inicial o límites inválidos")
m0 = np.full(int(active_cells.sum()), -np.log(rho0))
sigma_map = maps.ExpMap(mesh) * maps.InjectActiveCells(mesh, active_cells, value_inactive=np.log(1e-8))
sim = dc.Simulation3DNodal(mesh, survey=survey, sigmaMap=sigma_map, bc_type="Robin", miniaturize=True,solver=Pardiso)
misfit = data_misfit.L2DataMisfit(simulation=sim, data=obs)
reg = regularization.WeightedLeastSquares(mesh, active_cells=active_cells, reference_model=m0,
                                          length_scale_x=SMOOTH_XY*spacing, length_scale_y=SMOOTH_XY*spacing,
                                          length_scale_z=SMOOTH_Z*spacing)
opt = optimization.ProjectedGNCG(lower=-np.log(RHO_MAX), upper=-np.log(RHO_MIN), maxIter=MAX_ITER,
                                  maxIterLS=20, cg_maxiter=CG_MAXITER, cg_rtol=CG_RTOL)
problem = inverse_problem.BaseInvProblem(misfit, reg, opt)  # beta automática por directiva

class SaveIteration(directives.InversionDirective):
    def __init__(self, directory, **kwargs):
        super().__init__(**kwargs)
        self.directory = Path(directory)
        self.history = []
    def endIter(self):
        m = np.asarray(self.invProb.model, float).copy()
        predicted = np.asarray(self.invProb.dpred, float).ravel().copy()
        residual = dobs - predicted
        i = len(self.history)+1
        self.history.append({"iteration": i, "phi_d": float(self.invProb.phi_d),
                             "phi_m": float(self.invProb.phi_m), "beta": float(self.invProb.beta),
                             "rmse_v_per_a": float(np.sqrt(np.mean(residual**2))),
                             "chi2_mean": float(np.mean((residual/std)**2))})
        np.savez_compressed(self.directory / "latest.npz", model_log_sigma=m, predicted=predicted,
                            active_cells=active_cells, mesh_hx=mesh.h[0], mesh_hy=mesh.h[1],
                            mesh_hz=mesh.h[2], mesh_origin=mesh.origin, source_sha256=source_sha256)
        pd.DataFrame(self.history).to_csv(self.directory / "history.csv", index=False)
        print(f"Iteración {i}/{MAX_ITER} | RMSE={self.history[-1]['rmse_v_per_a']:.5g} V/A | beta={self.history[-1]['beta']:.4g}")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
output = OUTPUT_ROOT / datetime.now().strftime("INV_XYZ_%Y%m%d_%H%M%S_%f")
output.mkdir(parents=True, exist_ok=False)
config = {"input_xyz": str(INPUT_XYZ.resolve()), "input_sha256": source_sha256,
          "mode": "ABMN_EXPLORATORY_NOT_VALIDATED_AS_POLE_POLE", "n_data": len(table),
          "q_max_optional": Q_MAX,
          "rhoa_range_observed_ohm_m": [float(table.RHO_A_OHM_M_DIAG.min()),
                                     float(table.RHO_A_OHM_M_DIAG.max())],
          "note_rhoa_filter": "Se usa íntegramente el XYZ ya filtrado; sin filtro adicional fijo de rhoa.",
          "rho_initial_ohm_m": rho0, "n_cells": mesh.nC,
          "n_active": int(active_cells.sum()), "mesh": mesh_info,
          "max_cells": MAX_TOTAL_CELLS, "max_iterations": MAX_ITER,
          "uncertainty": error_info,
          "beta_initial": "auto_estimado_por_BetaEstimate_ByEig" if RUN_INVERSION else "no_reestimado",
          "beta0_ratio": BETA0_RATIO,
          "smooth_xy": SMOOTH_XY, "smooth_z": SMOOTH_Z,
          "regularization_length_scale_m": [SMOOTH_XY*spacing, SMOOTH_XY*spacing, SMOOTH_Z*spacing],
          "depth_horizontal_slice_m": DEPTH_M,
          "vertical_plot_depth_m": VERTICAL_MAX_DEPTH_M,
          "planar_topography_assumed": True,
          "plot_scale": "linear_ohm_m",
          "plot_surface_smooth_xy_cells": PLOT_SURFACE_SMOOTH_XY,
          "plot_surface_smooth_z_cells": PLOT_SURFACE_SMOOTH_Z,
          "plot_surface_depth_m": PLOT_SURFACE_DEPTH_M}
(output / "configuracion.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
table.assign(STD_V_PER_A=std).to_csv(output / "observaciones_invertidas.csv", index=False)

if RUN_INVERSION:
    directives_list = [directives.BetaEstimate_ByEig(beta0_ratio=BETA0_RATIO, random_seed=1),
                       directives.BetaSchedule(coolingFactor=BETA_COOLING_FACTOR,
                                               coolingRate=BETA_COOLING_RATE),
                       SaveIteration(output), directives.TargetMisfit()]
    inv = inversion.BaseInversion(problem, directiveList=directives_list)
    print(f"Iniciando inversión: máximo {MAX_ITER} iteraciones")
    recovered = np.asarray(inv.run(m0), float).copy()
    config["beta_final"] = float(problem.beta)
    (output / "configuracion.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
else:
    if SAVED_MODEL is None:
        raise ValueError("Define SAVED_MODEL con RUN_INVERSION=False")
    with np.load(SAVED_MODEL, allow_pickle=False) as f:
        if "source_sha256" not in f or str(f["source_sha256"].item()) != source_sha256:
            raise ValueError("Modelo guardado de otro XYZ; no mezclar observaciones")
        for key, expected in (("mesh_hx",mesh.h[0]),("mesh_hy",mesh.h[1]),
                              ("mesh_hz",mesh.h[2]),("mesh_origin",mesh.origin),
                              ("active_cells",active_cells)):
            if key not in f or not np.array_equal(f[key],expected):
                raise ValueError(f"Modelo guardado incompatible: {key}")
        recovered = np.asarray(f["model_log_sigma"], float).copy()
        if recovered.size != active_cells.sum():
            raise ValueError("Longitud de modelo guardado incorrecta")
    print("Modelo cargado; no se ha repetido la inversión")

if recovered.size != int(active_cells.sum()) or not np.isfinite(recovered).all():
    raise ValueError("Modelo invertido inválido o incompatible con la malla")
pred = np.asarray(sim.dpred(recovered), float).ravel()
if pred.size != len(dobs) or not np.isfinite(pred).all():
    raise ValueError("Predicciones inválidas")
residual = dobs - pred
# RMS normalizado global: todos los datos, ponderados por su std.
rms_normalizado_global = float(np.linalg.norm(residual / std) / np.sqrt(len(residual)))
# RMS porcentual tradicional sin sustituir denominadores pequeños por números
# mayores: puede ser muy alto si hay voltajes próximos a cero.
nonzero_dobs = dobs != 0
if np.any(nonzero_dobs):
    relative_residuals = residual[nonzero_dobs] / dobs[nonzero_dobs]
    rms_percent = (float(100 * np.linalg.norm(relative_residuals) / np.sqrt(len(relative_residuals)))
                   if np.isfinite(relative_residuals).all() else None)
else:
    rms_percent = None
rho_obs = table.RHO_A_OHM_M_DIAG.to_numpy(float)
rho_pred = pred / table.GEOMETRIC_G_1_PER_M.to_numpy(float)
ok = np.isfinite(rho_pred) & (rho_pred > 0)
metrics = {"n": len(dobs), "error_source": error_info["fuente"],
           "rms_normalizado_global": rms_normalizado_global,
           "rms_pct_dobs_no_ceros": rms_percent,
           "n_dobs_cero_excluidos_solo_del_rms_pct": int((~nonzero_dobs).sum()),
           "rmse_v_per_a": float(np.sqrt(np.mean(residual**2))),
           "mae_v_per_a": float(np.mean(np.abs(residual))),
           "chi2_mean": float(np.mean((residual/std)**2)),
           "n_rho_pred_positive": int(ok.sum()), "n_rho_pred_excluded_log": int((~ok).sum())}
(output / "metricas.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
results = table.copy()
results["STD_V_PER_A"] = std
results["DPRED_V_PER_A"] = pred
results["RESIDUAL_V_PER_A"] = residual
results["RHO_PRED_OHM_M"] = rho_pred
results.to_csv(output / "observado_predicho.csv", index=False)
resistivity = np.exp(-recovered)
np.savez_compressed(output / "MODELO_FINAL_3D.npz", model_log_sigma=recovered,
                    resistivity_ohm_m=resistivity, active_cells=active_cells,
                    mesh_hx=mesh.h[0],mesh_hy=mesh.h[1],mesh_hz=mesh.h[2],
                    mesh_origin=mesh.origin,source_sha256=source_sha256,
                    observed=dobs, predicted=pred, std=std)

rho_positive = rho_obs[ok]
rho_positive_pred = rho_pred[ok]
log_diff = np.log10(rho_positive_pred) - np.log10(rho_positive) if ok.any() else np.array([])
rmse_log = float(np.sqrt(np.mean(log_diff**2))) if len(log_diff) else None
within_factor2 = float(100*np.mean(np.abs(log_diff) <= np.log10(2))) if len(log_diff) else None
metrics.update({"rmse_log10_rhoa_positive": rmse_log,
                "pct_factor2_rhoa_positive": within_factor2})
(output / "metricas.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
fig, ax = plt.subplots(figsize=(7,7))
ax.scatter(rho_obs[ok], rho_pred[ok], s=7, c="#208278", alpha=0.5, linewidths=0)
if np.any(ok):
    lo = min(rho_obs[ok].min(), rho_pred[ok].min())
    hi = max(rho_obs[ok].max(), rho_pred[ok].max())
    ax.plot([lo,hi],[lo,hi], "k--", lw=1.2, label="Línea 1:1")
    ax.plot([lo,hi],[2*lo,2*hi], ls=":", c="0.5", lw=1)
    ax.plot([lo,hi],[lo/2,hi/2], ls=":", c="0.5", lw=1, label="Factor 2")
    ax.text(.04,.97,f"N={ok.sum():,}/{len(ok):,}\nRMSE log10={rmse_log:.3f}\nFactor 2={within_factor2:.1f}%",
            transform=ax.transAxes,va="top",fontsize=10,
            bbox=dict(facecolor="white",edgecolor="0.8",alpha=.92))
    ax.legend(loc="lower right",fontsize=9)
    ax.set(xlim=(lo*.8,hi*1.2), ylim=(lo*.8,hi*1.2))
ax.set(xscale="log",yscale="log",xlabel="ρa observada (Ω·m)",ylabel="ρa predicha (Ω·m)",
       title=f"Cross-plot ABMN | N={ok.sum():,}/{len(ok):,}")
ax.grid(alpha=.18,which="both")
fig.tight_layout()
fig.savefig(output/"CROSSPLOT.png",dpi=300,bbox_inches="tight")
plt.close(fig)

# Reconstruir los valores originales; el modelo NPZ nunca se suaviza
full = np.full(mesh.nC, np.nan)
full[active_cells] = resistivity
cube = full.reshape(mesh.shape_cells, order="F")
ix = np.arange(PADDING_CELLS_XY, len(mesh.h[0])-PADDING_CELLS_XY)
iy = np.arange(PADDING_CELLS_XY, len(mesh.h[1])-PADDING_CELLS_XY)
zc = mesh.cell_centers_z
iz = np.flatnonzero((zc < z_surface) & (zc >= z_surface-VERTICAL_MAX_DEPTH_M-1e-8))
if not len(iz):
    raise ValueError("No hay celdas en el rango de profundidad solicitado")
core = cube[np.ix_(ix, iy, iz)]
if not np.isfinite(core).all() or np.any(core <= 0):
    raise ValueError("El núcleo contiene celdas inactivas o resistividades inválidas")

x_nodes = mesh.nodes_x[ix[0]:ix[-1]+2]
y_nodes = mesh.nodes_y[iy[0]:iy[-1]+2]
z_nodes = mesh.nodes_z[iz[0]:iz[-1]+2]
x = x_nodes - x_nodes[0]
y = y_nodes - y_nodes[0]
depth = z_surface - z_nodes
profundidad_xy = float(np.clip(DEPTH_M, 0, CORE_DEPTH_M))
IZ = int(np.argmin(abs(zc[iz]-(z_surface-profundidad_xy))))
IX, IY = len(ix)//2, len(iy)//2

# Suavizar log(resistividad) SOLO para la figura; mayor peso cerca de superficie
log_core = np.log(core)
base = gaussian_filter(log_core, sigma=(0.35, 0.35, 0.20), mode="nearest")
surface = gaussian_filter(log_core, sigma=(PLOT_SURFACE_SMOOTH_XY,
                                           PLOT_SURFACE_SMOOTH_XY,
                                           PLOT_SURFACE_SMOOTH_Z), mode="nearest")
depth_cells = z_surface-zc[iz]
if PLOT_SURFACE_DEPTH_M <= 0 or min(PLOT_SURFACE_SMOOTH_XY, PLOT_SURFACE_SMOOTH_Z) < 0:
    raise ValueError("Parámetros de suavizado visual incorrectos")
weight = np.exp(-0.5*(depth_cells/PLOT_SURFACE_DEPTH_M)**2)[None,None,:]
core_visual = np.exp((1-weight)*base + weight*surface)

vmin, vmax = np.percentile(core, [2,98])
vmin = vmin if COLOR_MIN is None else float(COLOR_MIN)
vmax = vmax if COLOR_MAX is None else float(COLOR_MAX)
if not np.isfinite([vmin, vmax]).all() or vmax <= vmin:
    raise ValueError("COLOR_MIN y COLOR_MAX deben ser finitos y crecientes")
norm = Normalize(vmin=vmin, vmax=vmax, clip=False)

# La figura por celdas permite contrastar que el suavizado no alteró la inversión
for label, field, interpol, paths in (
    ("Sin suavizado visual", core, "nearest",
     ["CORTES_INVERSION_3D_SIN_SUAVIZAR.png", "CORTES_INVERSION_3D_SIN_SUAVIZAR.svg"]),
    ("Suavizado de presentación; modelo original sin modificar", core_visual, "bilinear",
     ["CORTES_INVERSION_3D.png", "CORTES_INVERSION_3D.svg",
      "CORTES_INVERSION_3D_SUAVIZADO.png"])
):
    fig = plt.figure(figsize=(14.5, 8.5), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1,1.1,.055],
                          height_ratios=[1,1], wspace=.08, hspace=.15)
    ax_xy = fig.add_subplot(gs[:,0])
    ax_xz = fig.add_subplot(gs[0,1])
    ax_yz = fig.add_subplot(gs[1,1])
    cax = fig.add_subplot(gs[:,2])

    im = ax_xy.imshow(field[:,:,IZ].T, origin="lower", interpolation=interpol,
                      extent=(x[0],x[-1],y[0],y[-1]), cmap=CMAP, norm=norm,
                      aspect="equal")
    ax_xy.scatter(xy[:,0]-x_nodes[0], xy[:,1]-y_nodes[0],
                  s=7, c="white", edgecolors="0.2", linewidths=.25,
                  label="Electrodos", zorder=4)
    ax_xy.set(title=f"XY | {z_surface-zc[iz[IZ]]:.1f} m",
              xlabel="Este local (m)", ylabel="Norte local (m)")

    ax_xz.imshow(field[:,IY,:].T, origin="lower", interpolation=interpol,
                 extent=(x[0],x[-1],depth[0],depth[-1]),
                 cmap=CMAP,norm=norm,aspect="equal")
    ax_xz.set(title=f"XZ | Y={mesh.cell_centers_y[iy[IY]]-y_nodes[0]:.1f} m",
              xlabel="Este local (m)", ylabel="Profundidad (m)",
              ylim=(min(VERTICAL_MAX_DEPTH_M, depth[0]), 0))

    ax_yz.imshow(field[IX,:,:].T, origin="lower", interpolation=interpol,
                 extent=(y[0],y[-1],depth[0],depth[-1]),
                 cmap=CMAP,norm=norm,aspect="equal")
    ax_yz.set(title=f"YZ | X={mesh.cell_centers_x[ix[IX]]-x_nodes[0]:.1f} m",
              xlabel="Norte local (m)", ylabel="Profundidad (m)",
              ylim=(min(VERTICAL_MAX_DEPTH_M, depth[0]), 0))

    for ax in (ax_xy,ax_xz,ax_yz):
        ax.tick_params(labelsize=9)
        ax.grid(False)

    fig.colorbar(im,cax=cax,label="Resistividad invertida (Ω·m)",extend="both")
    fig.suptitle(f"Inversión TRE 3D | {label}",fontsize=14,fontweight="bold")
    for filename in paths:
        fig.savefig(output/filename,dpi=300,bbox_inches="tight")
    plt.close(fig)

print("ADVERTENCIA: profundidad de malla 15 m; NO implica sensibilidad ni resolución hasta 15 m.")
print("Cortes guardados: original por celdas y presentación suavizada")
print("Métricas:", json.dumps(metrics,ensure_ascii=False))
print("Resultados:",output.resolve())
