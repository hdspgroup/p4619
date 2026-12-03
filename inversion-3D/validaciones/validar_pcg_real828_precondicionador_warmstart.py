from pathlib import Path
import sys, json, time, math, platform, warnings, os

RUN_MODE = "full"
assert RUN_MODE in {"prepare", "smoke", "full"}
JOB = 828

PLOT_DIAGNOSTICS = False
PREPARE_WITH_TORCH = True
STRICT_GPU_PREFLIGHT = True

if RUN_MODE != "prepare" or PREPARE_WITH_TORCH:
    import torch
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, flush=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg", force=True)  # gráficos a PNG, no backend interactivo
import matplotlib.pyplot as plt

USE_FILE_DIALOG = False

_candidates = [Path.cwd(), *Path.cwd().parents,
               Path.home() / "Downloads" / "ADERT_3D_Original_Forward_Windows",
               Path.home() / "ADERT_3D_Original_Forward_Windows",
               Path.home() / "ADERT_3D",
               Path.home() / "Documents" / "ADERT_3D"]
PROJECT_ROOT = next((p for p in _candidates if (p / "datos" / "Job-828" / "Job-828_ABMN_Q5_RHO_0_1000.xyz").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "No encuentro datos/Job-828/Job-828_ABMN_Q5_RHO_0_1000.xyz. "
        "Copia desde Windows la carpeta datos/Job-828/ a la raíz del proyecto Linux "
        "(la misma raíz que contiene GPU_ADERT/) y abre el notebook desde notebooks/. "
        f"Rutas revisadas: {[str(p) for p in _candidates]}"
    )
GPU_ADERT_ROOT = PROJECT_ROOT / "GPU_ADERT"
if not GPU_ADERT_ROOT.is_dir() and (PROJECT_ROOT / "backend" / "GPU_ERT").is_dir():
    GPU_ADERT_ROOT = PROJECT_ROOT / "backend" / "GPU_ERT"
if not PROJECT_ROOT.is_dir():
    raise FileNotFoundError(f"No existe el proyecto: {PROJECT_ROOT}")
if not GPU_ADERT_ROOT.is_dir():
    raise FileNotFoundError(f"No existe GPU_ADERT en: {GPU_ADERT_ROOT}")

SOLVER_SEARCH_ROOTS = [PROJECT_ROOT, GPU_ADERT_ROOT,
                       GPU_ADERT_ROOT / "src", GPU_ADERT_ROOT / "GPU_ADERT",
                       GPU_ADERT_ROOT / "patches", PROJECT_ROOT / "backend" / "DC_torch"]
SOLVER_MODULE_CANDIDATES = []
for root in SOLVER_SEARCH_ROOTS:
    file = root / "solver" / "pcgsolverGPU.py"
    if file.is_file():
        SOLVER_MODULE_CANDIDATES.append(file)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

JOB_DATA_DIR = PROJECT_ROOT / "datos" / "Job-828"
# SOLO PERFIL: no se crean directorios, registros ni archivos.
RESULTS_DIR = None
DEBUG_LOG = None

def checkpoint(etapa):
    if not etapa.startswith("Iteración "):
        print(f"[{time.strftime('%H:%M:%S')}] {etapa}", flush=True)

checkpoint("CONFIGURACIÓN completada")

XYZ_PATH = JOB_DATA_DIR / "Job-828_ABMN_Q5_RHO_0_1000.xyz"
ELECTRODES_PATH = JOB_DATA_DIR / "Job-828_ELECTRODOS_EPSG9377.csv"

CORE_X_M, CORE_Y_M, CORE_DEPTH_M = 29.0, 29.0, 10.0
CELL_SIZE_M = 1.0
PADDING_CELLS_XY = 8             # 8 a cada lado en X y Y
PADDING_CELLS_BELOW = 8          # 8 por debajo del núcleo
PADDING_GROWTH = 1.30
MAX_TOTAL_CELLS = 100_000

RELATIVE_DATA_ERROR = 0.05
ERROR_FLOOR_V_PER_A = 0.11868557950934827

RHO_MIN_OHM_M, RHO_MAX_OHM_M = 1.0, 100000.0

SMOKE_MAX_SOURCE_PAIRS = 8
SMOKE_MAX_RECEIVERS_PER_SOURCE = 48
SMOKE_N_ITER = 40
FULL_N_ITER = 900
OUTPUT_TAG = f"{RUN_MODE}_WLS_SIN_MODELO_INICIAL_8M"
FULL_SAVE_EVERY = 100
PROGRESS_UPDATE_EVERY = 10
DEPTH_M_COMPARACION = 5.0
VIEW_DEPTH_M = 8.0
VERTICAL_MAX_DEPTH_M = VIEW_DEPTH_M
COLORMAP_COMPARACION = "viridis"
COLOR_MIN = None   # mismo rango en las figuras, basado en percentiles del modelo SIN suavizar
COLOR_MAX = None
REQUIRE_SMOKE_BEFORE_FULL = False

UNET_CHANNELS = (32, 64, 128, 256)  # misma arquitectura en smoke y full
DIP_NOISE_CHANNELS = 8
UNET_NATIVE_SHAPE_ZYX = (16, 64, 64)
UNET_SEED = 20260916
DIP_NOISE_SEED = 20260915
LR_INITIAL = 3.0e-4
LR_DECAY_GAMMA = 0.998
GLOBAL_BIAS_LR_MULTIPLIER = 1.0
GRAD_CLIP_NORM = 10.0

SMOOTH_XY = 5.0
SMOOTH_Z = 2.5
# Modelo WLS: penalizaciones en ln(rho) sin filtro visual
REG_XY_FOCUS_FACTOR = 3.0
REG_FOCUS_PADDING_CELLS = 2
BETA_XY_TARGET_GRAD_RATIO = 0.70
BETA_Z_TARGET_GRAD_RATIO = 0.12
BETA_CALIBRATION_ITER = 25
BETA_LIMIT_MIN, BETA_LIMIT_MAX = 1e-7, 1e4
BETA_UPDATE_EVERY = 30
BETA_DECREASE_IF_CHI_HIGH = 0.80
BETA_INCREASE_IF_CHI_LOW = 1.15
BETA_SCALE_MIN, BETA_SCALE_MAX = 0.01, 20.0
CHI2_SELECTION_MIN, CHI2_SELECTION_MAX = 0.90, 1.45
SELECTION_MODE = "smooth_chi_band"
STALL_GRAD_NORM, STALL_CHI2 = 1e-10, 10.0
RECOVERY_MAX = 3
RECOVERY_BAD_PATIENCE = 3
RECOVERY_LR_FACTOR = 0.40
RECOVERY_MIN_LR = 2e-5
SATURATION_MARGIN = 0.015
SATURATION_LIMIT = 0.80
SAFE_GRAD_NORM_MIN = 1e-8
RECOVERY_CHI_RATIO = 2.2
FORWARD_GRADIENT_AUDIT = False  # 2 llamadas GPU extra solo en la primera iteración
FIXED_INPUT_NOISE = True

GPU_INDEX = int(os.environ.get("ERT_GPU_INDEX", "0"))
if GPU_INDEX < 0:
    raise ValueError("ERT_GPU_INDEX debe ser un índice de GPU no negativo")
GPU_DEVICE = f"cuda:{GPU_INDEX}"
PCG_TOL = 1e-8
PCG_MAXITER = 10000
PCG_CHECK_EVERY = 10

print("Proyecto:", PROJECT_ROOT)
print("GPU_ADERT:", GPU_ADERT_ROOT)
print("solver encontrado en:", [str(p) for p in SOLVER_MODULE_CANDIDATES] or "NO en rutas habituales")
print("Datos:", JOB_DATA_DIR)
print("Resultados de perfil: solo salida de Jupyter; NO se escriben archivos")
print("RUN_MODE:", RUN_MODE, "| etiqueta de salidas:", OUTPUT_TAG)
print("Selección CUDA:", GPU_DEVICE, "(ERT_GPU_INDEX, por defecto 0)")
print(f"Regularización: H1 XY/Z propia; sin modelo inicial físico ni modelo de referencia, núcleo visible {VIEW_DEPTH_M:g} m")

print("Python:", platform.python_version())
print("Kernel activo:", sys.executable)
print("Ambiente detectado:", Path(sys.prefix).name)
if Path(sys.prefix).name.lower() not in {"e2e", "adert3d"}:
    print("AVISO: verifica que el kernel tenga el backend ADERT GPU instalado y validado")


import importlib.util
import subprocess

checkpoint("INICIO: PREFLIGHT GPU_ADERT")
INSTALLERS = list(GPU_ADERT_ROOT.rglob("install_gpu_adert.py"))
CONFIG_FILES = list(GPU_ADERT_ROOT.rglob("config.py"))
PCG_FILES = list(GPU_ADERT_ROOT.rglob("pcgsolverGPU.py"))
print("Installers:", [str(p) for p in INSTALLERS] or "no encontrado")
print("Archivos config.py:", [str(p) for p in CONFIG_FILES[:10]] or "no encontrado")
print("Archivos pcgsolverGPU.py:", [str(p) for p in PCG_FILES] or "no encontrado")

preflight_source = """
import os, sys
import torch
import SimPEG
from SimPEG.config import SimpegConfig
from solver.pcgsolverGPU import PCGSolverGPU, _pcg_solve
assert torch.cuda.is_available(), "PyTorch no detecta CUDA"
idx = int(os.environ.get("ERT_GPU_INDEX", "0"))
assert 0 <= idx < torch.cuda.device_count(), "Índice de GPU inválido"
torch.cuda.set_device(idx)
assert hasattr(PCGSolverGPU, "check_every"), "El PCG instalado carece del overlay esperado"
# Comprobación real de CUDA: FP64, autograd y multiplicación dispersa.
dev = torch.device("cuda", idx)
x = torch.tensor([1.0, 2.0], device=dev, dtype=torch.float64, requires_grad=True)
mat = torch.sparse_coo_tensor(
    torch.tensor([[0, 1], [0, 1]], device=dev),
    torch.tensor([2.0, 3.0], device=dev, dtype=torch.float64),
    size=(2, 2), device=dev, dtype=torch.float64
).coalesce()
val = torch.sparse.mm(mat, x[:, None]).square().sum()
val.backward()
torch.cuda.synchronize(idx)
assert torch.isfinite(val) and torch.isfinite(x.grad).all(), "Prueba CUDA FP64 fallida"
print("GPU CUDA activa:", torch.cuda.get_device_name(idx))
print("Capacidad CUDA:", torch.cuda.get_device_capability(idx))
print("Arquitecturas de PyTorch:", torch.cuda.get_arch_list())
print("Prueba FP64/sparse/autograd: PASS")
print("Importaciones GPU_ADERT: PASS")
print("SimPEG:", SimPEG.__file__)
print("Python:", sys.executable)
"""
preflight_env = os.environ.copy()
preflight_env["PYTHONPATH"] = os.pathsep.join([str(p) for p in SOLVER_SEARCH_ROOTS if p.is_dir()] + [preflight_env.get("PYTHONPATH", "")])
proc = subprocess.run([sys.executable, "-c", preflight_source],
                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                      env=preflight_env, timeout=90)
OVERLAY_IMPORT_OK = proc.returncode == 0
print("GPU_ADERT import OK?", OVERLAY_IMPORT_OK, "| returncode:", proc.returncode)
if proc.stdout.strip(): print("stdout:\n", proc.stdout[-2500:])
if proc.stderr.strip(): print("stderr:\n", proc.stderr[-3500:])
if not OVERLAY_IMPORT_OK:
    print("La importación o prueba FP64/autograd CUDA del backend falló en el entorno activo.")
    print("No se han modificado ni instalado paquetes. Revisa la instalación y comparte los resultados.")
    if RUN_MODE in {"smoke", "full"} and STRICT_GPU_PREFLIGHT:
        checkpoint("PREFLIGHT NO APROBADO — no ejecutar operador GPU")
        raise RuntimeError(
            "El backend GPU_ADERT no pasó el preflight CUDA en este entorno. "
            "Revisa los archivos encontrados en GPU_ADERT y el stderr mostrado. "
            "No ejecutes full ni instales el overlay sin inspeccionar el instalador."
        )
checkpoint("FIN: PREFLIGHT GPU_ADERT")


checkpoint("INICIO: LECTURA")
if USE_FILE_DIALOG:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        p_xyz = filedialog.askopenfilename(title="Selecciona XYZ ABMN filtrado del Job-828", filetypes=[("XYZ y tablas", "*.xyz *.txt *.csv")])
        p_ele = filedialog.askopenfilename(title="Selecciona electrodos EPSG9377 del Job-828", filetypes=[("CSV", "*.csv")])
        root.destroy()
        if not p_xyz or not p_ele:
            raise RuntimeError("Selección de archivos cancelada.")
        XYZ_PATH = Path(p_xyz)
        ELECTRODES_PATH = Path(p_ele)
    except ImportError as e:
        raise RuntimeError("tkinter no está disponible. Usa USE_FILE_DIALOG=False y ajusta JOB_DATA_DIR.") from e

for path in (XYZ_PATH, ELECTRODES_PATH):
    if not path.exists():
        raise FileNotFoundError(f"No se encontró {path}. Copia las dos salidas de Job-828 o edita las rutas de la celda de configuración.")

abmn_all = pd.read_csv(XYZ_PATH, sep=r"\s+")
electrodes_df = pd.read_csv(ELECTRODES_PATH)
required_abmn = ["DATA_ID", "A_ID", "B_ID", "M_ID", "N_ID",
                 "DOBS_V_PER_A", "RHO_A_OHM_M_DIAG", "GEOMETRIC_G_1_PER_M"]
required_e = ["ELECTRODO", "X_EPSG9377", "Y_EPSG9377", "Z_ASUMIDA_M"]
missing_a = sorted(set(required_abmn) - set(abmn_all.columns))
missing_e = sorted(set(required_e) - set(electrodes_df.columns))
if missing_a or missing_e:
    raise ValueError(f"Columnas faltantes: ABMN={missing_a}; electrodos={missing_e}")

ids = electrodes_df["ELECTRODO"].to_numpy(dtype=int)
if len(ids) < 4 or not np.array_equal(ids, np.arange(1, len(ids) + 1)):
    raise ValueError("El CSV de electrodos debe contener E1..En en orden, sin duplicados.")

if "ORDEN_KML_INVERTIDO" in electrodes_df.columns:
    marcas = electrodes_df["ORDEN_KML_INVERTIDO"].astype(str).str.strip().str.lower()
    if marcas.isin(["true", "1", "si", "sí", "yes"]).any():
        raise ValueError(
            "Este CSV fue generado con numeración E1↔E96 invertida. "
            "Usa los archivos originales de Job-828 (KML sin inversión)."
        )
if "ETIQUETA_ORIGINAL_KML" in electrodes_df.columns:
    etiquetas = electrodes_df["ETIQUETA_ORIGINAL_KML"].astype(str).str.strip().str.upper()
    esperado = [f"E{i}" for i in range(1, len(electrodes_df) + 1)]
    if not np.array_equal(etiquetas.to_numpy(), esperado):
        raise ValueError(
            "Las etiquetas de electrodos del CSV no siguen E1..En del KML original. "
            "Vuelve a exportar Job-828 sin invertir el orden."
        )
print("Orden de electrodos conservado: E1..E" + str(len(ids)) + " (sin inversión)")

coords_global = electrodes_df[["X_EPSG9377", "Y_EPSG9377", "Z_ASUMIDA_M"]].to_numpy(dtype=float)
if not np.isfinite(coords_global).all():
    raise ValueError("Hay coordenadas inválidas.")
xy_offset = coords_global[:, :2].min(axis=0)
coords_local = coords_global.copy()
coords_local[:, :2] -= xy_offset

abmn_all = abmn_all.sort_values("DATA_ID").reset_index(drop=True)
if abmn_all["DATA_ID"].duplicated().any():
    raise ValueError("DATA_ID está duplicado; revisar archivo exportado.")
for col in ["A_ID", "B_ID", "M_ID", "N_ID"]:
    v = abmn_all[col].to_numpy(float)
    if not np.all(np.isfinite(v) & (v == np.round(v)) & (v >= 1) & (v <= len(ids))):
        raise ValueError(f"IDs inválidos en {col}")
    abmn_all[col] = v.astype(int)

indices = abmn_all[["A_ID", "B_ID", "M_ID", "N_ID"]].to_numpy(int)
if np.any(np.array([len(set(row)) != 4 for row in indices])):
    raise ValueError("Se encontraron A/B/M/N no distintos en alguna observación.")

for prefix, idx_col in [("A","A_ID"), ("B","B_ID"), ("M","M_ID"), ("N","N_ID")]:
    cols = [prefix + axis for axis in "XYZ"]
    if all(c in abmn_all.columns for c in cols):
        from_xyz = abmn_all[cols].to_numpy(float)
        from_elec = coords_global[abmn_all[idx_col].to_numpy(int)-1]
        delta = np.max(np.linalg.norm(from_xyz-from_elec, axis=1))
        if delta > 0.01:
            raise ValueError(f"Diferencia de coordenadas {prefix} frente a electrodos: {delta:.3f} m")

dobs_all = abmn_all["DOBS_V_PER_A"].to_numpy(float)
rho_a = abmn_all["RHO_A_OHM_M_DIAG"].to_numpy(float)
g_export = abmn_all["GEOMETRIC_G_1_PER_M"].to_numpy(float)
if (not np.isfinite(dobs_all).all() or not np.isfinite(rho_a).all()
    or not np.isfinite(g_export).all() or np.any(rho_a <= 0)):
    raise ValueError("Datos no finitos o resistividad aparente no positiva.")

a,b,m,n = [(indices[:, i]-1) for i in range(4)]
xyz = coords_local
r = lambda ii,jj: np.linalg.norm(xyz[ii]-xyz[jj],axis=1)
g_calc = (1/r(a,m) - 1/r(a,n) - 1/r(b,m) + 1/r(b,n))/(2*np.pi)
if not np.allclose(g_calc, g_export, rtol=1e-4, atol=1e-9):
    raise ValueError("G no coincide con las coordenadas del CSV: revisar KML/procesamiento.")
if not np.allclose(dobs_all/g_export, rho_a, rtol=1e-4, atol=1e-5):
    raise ValueError("La relación ρa=(ΔV/I)/G no se reproduce: revisar escala y polaridad.")

print("Electrodos:", len(ids))
print("Observaciones ABMN:", len(abmn_all))
print("Fuentes AB únicas:", abmn_all.groupby(["A_ID","B_ID"]).ngroups)
print("Extensión [m] X/Y:", np.ptp(xyz[:,0]), np.ptp(xyz[:,1]))
print("Z min/max exportados:", xyz[:,2].min(), xyz[:,2].max())
print("ρa [Ω m] p5/p50/p95:", np.percentile(rho_a,[5,50,95]))
print("|ΔV/I| [V/A] mediana:", np.median(abs(dobs_all)))
print("AVISO: unidades y polaridad se validarán con el forward, no basta ρa>0.")
checkpoint("FIN: LECTURA")


checkpoint('INICIO: PREPARACIÓN DE DATOS')
checkpoint('PREPARACIÓN: antes de figura geometría')
pass
checkpoint('PREPARACIÓN: figura geometría omitida o guardada')
checkpoint('PREPARACIÓN: antes de selección de ABMN')
if RUN_MODE == 'smoke':
    unique_sources = abmn_all[['A_ID', 'B_ID']].drop_duplicates().reset_index(drop=True)
    source_ids = unique_sources.iloc[np.unique(np.linspace(0, len(unique_sources) - 1, min(SMOKE_MAX_SOURCE_PAIRS, len(unique_sources)), dtype=int))]
    portions = []
    for row in source_ids.itertuples(index=False):
        group = abmn_all[(abmn_all.A_ID == row.A_ID) & (abmn_all.B_ID == row.B_ID)]
        picks = np.unique(np.linspace(0, len(group) - 1, min(SMOKE_MAX_RECEIVERS_PER_SOURCE, len(group)), dtype=int))
        portions.append(group.iloc[picks])
    abmn = pd.concat(portions, ignore_index=True)
else:
    abmn = abmn_all.copy()
checkpoint(f'PREPARACIÓN: selección completada: {len(abmn):,} mediciones')
checkpoint('PREPARACIÓN: antes de cálculo de incertidumbre')
d = abmn['DOBS_V_PER_A'].to_numpy(float)
abs_floor = ERROR_FLOOR_V_PER_A
if not (np.isfinite(abs_floor) and abs_floor > 0):
    raise ValueError('Floor absoluto de incertidumbre inválido.')
std_data = RELATIVE_DATA_ERROR * np.abs(d) + abs_floor
if not np.all(np.isfinite(std_data)):
    raise ValueError('Incertidumbres no finitas')
checkpoint('PREPARACIÓN: incertidumbres calculadas')
pass
checkpoint('PREPARACIÓN: histogramas omitidos o guardados')
num_sources = abmn.groupby(['A_ID', 'B_ID']).ngroups
print(f'Datos para {RUN_MODE}: {len(abmn):,} de {len(abmn_all):,}; fuentes AB únicas: {num_sources:,}', flush=True)
checkpoint('FIN: PREPARACIÓN DE DATOS')


checkpoint("INICIO: MALLA Y SURVEY")
print("Importando SimPEG y discretize...", flush=True)
try:
    import SimPEG
    from SimPEG import maps
    from SimPEG.electromagnetics.static import resistivity as dc
    import discretize
    from discretize import TensorMesh
except ImportError as exc:
    raise ImportError(
        "No se pudieron importar SimPEG/discretize en el Python activo: "
        f"{sys.executable}. Verifica el kernel e2e y sus paquetes."
    ) from exc

try:
    from SimPEG.config import SimpegConfig
    SIMPEG_CONFIG_DISPONIBLE = True
except ModuleNotFoundError as exc:
    if exc.name != "SimPEG.config":
        raise
    SimpegConfig = None
    SIMPEG_CONFIG_DISPONIBLE = False
    print("AVISO: 'SimPEG.config' no está disponible en este entorno.")
    print("El diagnóstico prepare utilizará SimPEG estándar por CPU.")
    print("Para GPU smoke/full hace falta revisar el overlay compatible con el entorno activo.")
print("SimPEG instalado en:", SimPEG.__file__)
print("SimPEG.config disponible:", SIMPEG_CONFIG_DISPONIBLE)

z_surface = float(np.median(coords_local[:, 2]))
if np.ptp(coords_local[:, 2]) > 0.05:
    raise ValueError("La malla comparativa 03 supone superficie plana: dispersión Z > 0.05 m")

nx_core = int(round(CORE_X_M / CELL_SIZE_M))
ny_core = int(round(CORE_Y_M / CELL_SIZE_M))
nz_core = int(round(CORE_DEPTH_M / CELL_SIZE_M))
if any(abs(s*CELL_SIZE_M-v)>1e-9 for s,v in
       [(nx_core, CORE_X_M),(ny_core, CORE_Y_M),(nz_core, CORE_DEPTH_M)]):
    raise ValueError("El tamaño del núcleo debe ser un múltiplo de la celda")
if np.ptp(coords_local[:, 0]) > CORE_X_M or np.ptp(coords_local[:, 1]) > CORE_Y_M:
    raise ValueError("Los electrodos de Job-828 exceden el núcleo 29 × 29 m del script 03")

pad_xy = CELL_SIZE_M * PADDING_GROWTH ** np.arange(1, PADDING_CELLS_XY+1)
pad_bottom = CELL_SIZE_M * PADDING_GROWTH ** np.arange(1, PADDING_CELLS_BELOW+1)
hx = np.r_[pad_xy[::-1], np.full(nx_core, CELL_SIZE_M), pad_xy]
hy = np.r_[pad_xy[::-1], np.full(ny_core, CELL_SIZE_M), pad_xy]
hz = np.r_[pad_bottom[::-1], np.full(nz_core, CELL_SIZE_M), CELL_SIZE_M]
x_mid = 0.5*(coords_local[:,0].min()+coords_local[:,0].max())
y_mid = 0.5*(coords_local[:,1].min()+coords_local[:,1].max())
x0 = x_mid - CORE_X_M/2 - pad_xy.sum()
y0 = y_mid - CORE_Y_M/2 - pad_xy.sum()
z0 = z_surface - CORE_DEPTH_M - pad_bottom.sum()

checkpoint("ANTES de crear TensorMesh comparable")
mesh = TensorMesh([hx, hy, hz], origin=[x0, y0, z0])
if mesh.nC > MAX_TOTAL_CELLS:
    raise MemoryError(f"Malla de {mesh.nC:,} celdas excede límite {MAX_TOTAL_CELLS:,}")
active_cells = np.asarray(mesh.cell_centers[:,2] < z_surface, dtype=bool)
if not active_cells.any() or active_cells.all():
    raise ValueError("La malla comparable debe incluir subsuelo activo y una celda superior inactiva")
if mesh.shape_cells != (nx_core+2*PADDING_CELLS_XY,
                        ny_core+2*PADDING_CELLS_XY,
                        nz_core+PADDING_CELLS_BELOW+1):
    raise RuntimeError("La malla no coincide con el conteo esperado del script 03")
if not (np.all(coords_local[:,0] >= mesh.nodes_x[0]) and
        np.all(coords_local[:,0] <= mesh.nodes_x[-1]) and
        np.all(coords_local[:,1] >= mesh.nodes_y[0]) and
        np.all(coords_local[:,1] <= mesh.nodes_y[-1])):
    raise ValueError("Electrodos fuera de la malla")

core_x = slice(PADDING_CELLS_XY, PADDING_CELLS_XY+nx_core)
core_y = slice(PADDING_CELLS_XY, PADDING_CELLS_XY+ny_core)
n_view = int(round(VIEW_DEPTH_M / CELL_SIZE_M))
if not 1 <= n_view <= nz_core or abs(n_view * CELL_SIZE_M - VIEW_DEPTH_M) > 1e-9:
    raise ValueError("Profundidad de visualización incompatible")
core_z = slice(PADDING_CELLS_BELOW+nz_core-n_view, PADDING_CELLS_BELOW+nz_core)
core_origin = np.array([mesh.nodes_x[core_x.start], mesh.nodes_y[core_y.start],
                        mesh.nodes_z[core_z.start]], dtype=float)
core_shape = (nx_core, ny_core, n_view)
active_flat_indices = np.flatnonzero(active_cells)
assert mesh.nC == 45*45*19 and active_cells.sum() == 45*45*18, (
    "Cambió la discretización de referencia; revisar parámetros antes de comparar")

print("Malla comparable FlashRES 03:", mesh.shape_cells,
      "| total:", mesh.nC, "| activas:", int(active_cells.sum()))
print("Núcleo uniforme:", core_shape,
      "| origen local:", np.round(core_origin, 4))
print("Padding X/Y:", PADDING_CELLS_XY,
      "inferior:", PADDING_CELLS_BELOW, "crecimiento:", PADDING_GROWTH)
_hx_ref = np.r_[pad_xy[::-1], np.ones(29) * CELL_SIZE_M, pad_xy]
_hz_ref = np.r_[pad_bottom[::-1], np.ones(10) * CELL_SIZE_M, CELL_SIZE_M]
assert np.array_equal(mesh.h[0], _hx_ref) and np.array_equal(mesh.h[1], _hx_ref)
assert np.array_equal(mesh.h[2], _hz_ref)
assert np.allclose(mesh.origin, [x_mid-CORE_X_M/2-pad_xy.sum(),
                                  y_mid-CORE_Y_M/2-pad_xy.sum(),
                                  z_surface-CORE_DEPTH_M-pad_bottom.sum()])
assert int(active_cells.sum()) == 36_450
checkpoint(f"MALLA comparable creada: {mesh.nC:,} celdas; {int(active_cells.sum()):,} activas")

import hashlib
with open(XYZ_PATH, "rb") as _f:
    xyz_sha256 = hashlib.sha256(_f.read()).hexdigest()
mesh_metadata = {
    "referencia": "03_FlashRES_Inversion_3D_Mejorada_Superficie.py",
    "job": JOB, "xyz_sha256": xyz_sha256,
    "shape_xyz_total": list(map(int, mesh.shape_cells)),
    "n_total": int(mesh.nC), "n_active": int(active_cells.sum()),
    "core_shape_xyz": list(core_shape), "core_origin_local_m": core_origin.tolist(),
    "mesh_origin_local_m": np.asarray(mesh.origin).tolist(),
    "surface_z_local_m": z_surface,
    "core_size_m": [CORE_X_M, CORE_Y_M, VIEW_DEPTH_M],
    "forward_core_depth_m": CORE_DEPTH_M,
    "cell_m": CELL_SIZE_M,
    "pad_xy_cells_per_side": PADDING_CELLS_XY,
    "pad_below_cells": PADDING_CELLS_BELOW,
    "pad_growth": PADDING_GROWTH,
    "hx": mesh.h[0].tolist(), "hy": mesh.h[1].tolist(), "hz": mesh.h[2].tolist(),
    "crs": "EPSG:9377 (traslación XY a coordenadas locales)",
    "xy_offset_epsg9377_m": xy_offset.tolist(),
    "comparabilidad": "Misma malla, geometría y máscara activa de FlashRES 03",
}
print("Malla y configuración: inspeccionadas en memoria; sin exportar JSON/NPZ")

source_list=[]; ordered_parts=[]
for (aid,bid),group in abmn.groupby(["A_ID","B_ID"],sort=True):
    group=group.sort_values("DATA_ID")
    M = coords_local[group.M_ID.to_numpy(int)-1].copy()
    N = coords_local[group.N_ID.to_numpy(int)-1].copy()
    rx = dc.receivers.Dipole(locations_m=M, locations_n=N, data_type="volt")
    src = dc.sources.Dipole(receiver_list=[rx],
                            location_a=coords_local[int(aid)-1].copy(),
                            location_b=coords_local[int(bid)-1].copy())
    source_list.append(src)
    ordered_parts.append(group)

ordered_abmn = pd.concat(ordered_parts,ignore_index=True)
dobs_np = ordered_abmn["DOBS_V_PER_A"].to_numpy(float)
data_std_np = RELATIVE_DATA_ERROR*np.abs(dobs_np) + ERROR_FLOOR_V_PER_A
checkpoint("ANTES de crear survey ABMN")
survey = dc.survey.Survey(source_list, survey_type="dipole-dipole")
checkpoint(f"Survey creada: {survey.nD:,} observaciones")
if survey.nD != len(dobs_np):
    raise RuntimeError(f"survey.nD={survey.nD} distinto a d_obs={len(dobs_np)}")
if not np.all(np.isfinite(dobs_np)) or np.any(data_std_np <= 0):
    raise ValueError("Datos o desviación estándar inválidos.")

def make_rho_map():
    return maps.InjectActiveCells(mesh, active_cells, 1.0e8) * maps.ExpMap(nP=int(active_cells.sum()))

print("Survey:",survey.nD,"datos,",len(source_list),"fuentes dipolo AB")
print("dobs [V/A] min/max:",dobs_np.min(),dobs_np.max())
print("std [V/A] min/median/max:",data_std_np.min(),np.median(data_std_np),data_std_np.max())
print("SimPEG:",SimPEG.__version__, "discretize:",discretize.__version__)
checkpoint("FIN: MALLA Y SURVEY")


checkpoint("INICIO: FORWARD HOMOGÉNEO")
CHECK_HOMOGENEOUS_FORWARD = False
MAX_CELLS_CPU_FORWARD = 4000   # límite conservador para primer ensayo CPU
PERMITIR_CPU_FORWARD_GRANDE = False
HOMOGENEOUS_RHO_OHM_M = 300.0

if CHECK_HOMOGENEOUS_FORWARD:
    if mesh.nC > MAX_CELLS_CPU_FORWARD and not PERMITIR_CPU_FORWARD_GRANDE:
        raise RuntimeError(
            f"Forward CPU detenido preventivamente: {mesh.nC:,} celdas exceden "
            f"el límite inicial de {MAX_CELLS_CPU_FORWARD:,}. "
            "Para comprobar el solver en una malla pequeña, usa por ejemplo "
            "CELL_SIZE_M=4.0 y reinicia el kernel. Una malla gruesa NO sirve para "
            "validar la precisión de la resistividad aparente. "
            "La ejecución CPU grande necesita evaluación de RAM antes."
        )
    checkpoint("ANTES de construir Simulation3DNodal CPU")
    sample_group = ordered_abmn.loc[
        (ordered_abmn.A_ID == ordered_abmn.A_ID.iloc[0]) &
        (ordered_abmn.B_ID == ordered_abmn.B_ID.iloc[0])
    ].iloc[:min(8,(ordered_abmn.A_ID == ordered_abmn.A_ID.iloc[0]).sum())]
    A = coords_local[int(sample_group.A_ID.iloc[0])-1]; B = coords_local[int(sample_group.B_ID.iloc[0])-1]
    M = coords_local[sample_group.M_ID.to_numpy(int)-1]; N = coords_local[sample_group.N_ID.to_numpy(int)-1]
    rx_h = dc.receivers.Dipole(locations_m=M,locations_n=N,data_type="volt")
    src_h = dc.sources.Dipole(receiver_list=[rx_h],location_a=A,location_b=B)
    survey_h = dc.survey.Survey([src_h],survey_type="dipole-dipole")
    if SIMPEG_CONFIG_DISPONIBLE:
        cfg = SimpegConfig()
        cfg.torch_is_active = False
        cfg.device = "cpu"
        cfg.solver = "superlu"
    sim_h = dc.simulation.Simulation3DNodal(mesh,survey=survey_h,rhoMap=make_rho_map())
    checkpoint("Simulation3DNodal CPU construida; ANTES de dpred CPU")
    try:
        dp_h=np.asarray(sim_h.dpred(np.full(mesh.nC,np.log(HOMOGENEOUS_RHO_OHM_M))),dtype=float)
    except Exception as exc:
        print("No pudo ejecutarse forward homogéneo CPU:",repr(exc))
        raise
    checkpoint("DESPUÉS de dpred CPU")
    expected=HOMOGENEOUS_RHO_OHM_M*sample_group.GEOMETRIC_G_1_PER_M.to_numpy(float)
    corr=np.corrcoef(dp_h,expected)[0,1] if len(dp_h)>1 else np.nan
    scale=np.median(np.abs(dp_h)/(np.abs(expected)+1e-30))
    n_sign=np.sum(np.sign(dp_h)*np.sign(expected) < 0)
    print("Homogéneo: signo opuesto vs G exportado:",n_sign,"de",len(dp_h))
    print("Homogéneo: escala mediana |dpred/(rho*G)|:",scale)
    print("Homogéneo: corr:",corr)
    print("d_simulada:",np.round(dp_h[:8],8))
    print("rho*G ideal:",np.round(expected[:8],8))
    if n_sign:
        raise RuntimeError("Hay signos contradictorios entre forward SimPEG y G procesado. Revisar orden ABMN/polaridad antes de invertir.")
    if not (0.15 <= scale <= 6):
        raise RuntimeError("Forward homogéneo y G difieren demasiado en escala. Revisar malla, bordes y convenciones.")
else:
    print("Forward homogéneo CPU omitido para evitar fallo de RAM en malla 38.475 celdas.")
    print("En smoke/full se verificará la geometría con forward homogéneo GPU antes de entrenar.")
checkpoint("FIN: FORWARD HOMOGÉNEO")


checkpoint("INICIO: OPERADOR GPU")
if RUN_MODE == "prepare":
    print("PREPARACIÓN COMPLETA. Cambia RUN_MODE a 'smoke' para validar GPU en pocas iteraciones.")
else:
    import torch
    import torch.nn.functional as F
    if RUN_MODE == "full" and REQUIRE_SMOKE_BEFORE_FULL:
        stamp_path = RESULTS_DIR/f"Job-{JOB}_smoke_malla03_validado.json"
        if not stamp_path.exists():
            raise RuntimeError("No iniciar FULL: primero ejecutar SMOKE y verificar "
                               "su salida y el sello de validación con esta malla.")
        stamp=json.loads(stamp_path.read_text(encoding="utf-8"))
        if stamp.get("xyz_sha256") != xyz_sha256 or stamp.get("mesh_shape") != list(mesh.shape_cells):
            raise RuntimeError("SMOKE previo pertenece a otros datos o a otra malla")
    if not GPU_ADERT_ROOT.is_dir():
        raise RuntimeError(f"No existe GPU_ADERT en {GPU_ADERT_ROOT}")
    if not OVERLAY_IMPORT_OK:
        raise RuntimeError("GPU_ADERT aún no supera el preflight de importaciones en adert3d")
    if not SIMPEG_CONFIG_DISPONIBLE:
        raise RuntimeError(
            "No se detecta SimPEG.config.SimpegConfig en el entorno activo. "
            "La existencia de GPU_ADERT en el disco NO equivale a instalación del overlay. "
            "Consulta la salida del preflight de importaciones y revisa el instalador "
            "antes de continuar."
        )
    try:
        from solver.pcgsolverGPU import PCGSolverGPU, _pcg_solve
    except ImportError as exc:
        raise RuntimeError(
            "No se pudo importar solver.pcgsolverGPU. "
            f"Se buscó el módulo dentro de {GPU_ADERT_ROOT} y del proyecto. "
            "Revisa la ruta exacta de pcgsolverGPU.py indicada en el preflight."
        ) from exc
    if not torch.cuda.is_available() or not hasattr(PCGSolverGPU,"check_every"):
        raise RuntimeError(
            "CUDA o las extensiones del overlay GPU_ADERT no están disponibles en el entorno activo. "
            "No continuar con smoke/full sin PCGSolverGPU compatible."
        )
    if not (0 <= GPU_INDEX < torch.cuda.device_count()):
        raise RuntimeError(f"GPU {GPU_INDEX} no disponible: se detectaron {torch.cuda.device_count()} GPU CUDA")
    torch.cuda.set_device(GPU_INDEX)
    print("GPU seleccionada:", torch.cuda.get_device_name(GPU_INDEX),
          "| capacidad:", torch.cuda.get_device_capability(GPU_INDEX))
    free_gpu, total_gpu = torch.cuda.mem_get_info(device=GPU_DEVICE)
    print(f"VRAM disponible antes de construir el operador: {free_gpu / 2**30:.2f} / {total_gpu / 2**30:.2f} GiB")
    checkpoint("ANTES de inicializar configuración GPU_ADERT")
    cfg = SimpegConfig()
    cfg.torch_is_active=True
    cfg.device=GPU_DEVICE
    cfg.dtype=torch.float64
    cfg.solver="pcg_gpu"
    PCGSolverGPU.tol=PCG_TOL
    PCGSolverGPU.maxiter=PCG_MAXITER
    PCGSolverGPU.check_every=PCG_CHECK_EVERY
    PCGSolverGPU.raise_on_nonconvergence=True
    _pcg_solve.verbose=False
    checkpoint("ANTES de construir Simulation3DNodal GPU")
    sim_torch=dc.simulation.Simulation3DNodal(mesh,survey=survey,rhoMap=make_rho_map(),bc_type="Robin")
    checkpoint("DESPUÉS de construir Simulation3DNodal GPU")
    print("GPU:", torch.cuda.get_device_name(GPU_INDEX))

    checkpoint("ANTES: dpred homogéneo GPU ABMN")
    m_test = torch.full((int(active_cells.sum()),),
                        float(np.log(300.0)), dtype=torch.float64, device=GPU_DEVICE)
    with torch.no_grad():
        predicted_test = sim_torch.dpred(m_test)
    torch.cuda.synchronize()
    predicted_test_np = np.asarray(predicted_test.detach().cpu().numpy(), float).reshape(-1)
    checkpoint("DESPUÉS: dpred homogéneo GPU ABMN")
    if predicted_test_np.size != survey.nD or not np.isfinite(predicted_test_np).all():
        raise RuntimeError("Forward homogéneo GPU devolvió datos inválidos")
    g_ref = ordered_abmn["GEOMETRIC_G_1_PER_M"].to_numpy(float)
    expected_test = 300.0*g_ref
    meaningful = np.abs(expected_test) >= max(1e-9, np.percentile(np.abs(expected_test), 5))
    if not np.any(meaningful):
        raise RuntimeError("G no es utilizable para evaluar el forward homogéneo")
    opposite = np.mean((predicted_test_np[meaningful]*expected_test[meaningful]) < 0)
    ratio = np.median(np.abs(predicted_test_np[meaningful]) / np.abs(expected_test[meaningful]))
    print(f"Homogéneo GPU: signos contrarios {opposite:.1%}, "
          f"mediana |dpred / (300×G)| = {ratio:.3f}")
    if opposite > 0.05 or not (0.1 <= ratio <= 10.0):
        raise RuntimeError("Forward homogéneo ABMN incompatible en signos/escala: "
                           "revisar convención de corrientes, factor geométrico "
                           "y condiciones de frontera ANTES de invertir")

    class DoubleConv3D(torch.nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.block=torch.nn.Sequential(
                torch.nn.Conv3d(cin,cout,3,padding=1,dtype=torch.float64),torch.nn.SiLU(),
                torch.nn.Conv3d(cout,cout,3,padding=1,dtype=torch.float64),torch.nn.SiLU())
        def forward(self,x): return self.block(x)

    class UNet3DGenerator(torch.nn.Module):
        def __init__(self,cin,channels):
            super().__init__()
            c1,c2,c3,c4=channels
            self.enc1=DoubleConv3D(cin,c1);self.pool1=torch.nn.MaxPool3d(2)
            self.enc2=DoubleConv3D(c1,c2);self.pool2=torch.nn.MaxPool3d(2)
            self.enc3=DoubleConv3D(c2,c3);self.pool3=torch.nn.MaxPool3d(2)
            self.bottleneck=DoubleConv3D(c3,c4)
            self.up3=torch.nn.ConvTranspose3d(c4,c3,2,2,dtype=torch.float64)
            self.dec3=DoubleConv3D(2*c3,c3)
            self.up2=torch.nn.ConvTranspose3d(c3,c2,2,2,dtype=torch.float64)
            self.dec2=DoubleConv3D(2*c2,c2)
            self.up1=torch.nn.ConvTranspose3d(c2,c1,2,2,dtype=torch.float64)
            self.dec1=DoubleConv3D(2*c1,c1)
            self.out_conv=torch.nn.Conv3d(c1,1,1,dtype=torch.float64)
            self.global_shift=torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
            for module in self.modules():
                if isinstance(module,(torch.nn.Conv3d,torch.nn.ConvTranspose3d)):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None: torch.nn.init.zeros_(module.bias)
        def forward(self,z):
            e1=self.enc1(z);e2=self.enc2(self.pool1(e1));e3=self.enc3(self.pool2(e2))
            b=self.bottleneck(self.pool3(e3))
            d3=self.dec3(torch.cat((self.up3(b),e3),dim=1))
            d2=self.dec2(torch.cat((self.up2(d3),e2),dim=1))
            d1=self.dec1(torch.cat((self.up1(d2),e1),dim=1))
            return self.out_conv(d1) + self.global_shift

    torch.manual_seed(UNET_SEED);torch.cuda.manual_seed_all(UNET_SEED)
    unet=UNet3DGenerator(DIP_NOISE_CHANNELS,UNET_CHANNELS).to(GPU_DEVICE)
    with torch.no_grad():
        torch.nn.init.normal_(unet.out_conv.weight, mean=0.0, std=0.01)
        unet.out_conv.bias.zero_()
    gaussian_generator=torch.Generator(device="cpu").manual_seed(DIP_NOISE_SEED)
    m_min,m_max=np.log(RHO_MIN_OHM_M),np.log(RHO_MAX_OHM_M)
    nz,ny,nx=mesh.shape_cells[2],mesh.shape_cells[1],mesh.shape_cells[0]
    if not np.array_equal(active_flat_indices, np.arange(len(active_flat_indices))):
        raise RuntimeError("Máscara activa no contigua; revisar extracción GPU")
    def new_noise():
        return torch.randn((1,DIP_NOISE_CHANNELS,*UNET_NATIVE_SHAPE_ZYX),
                           generator=gaussian_generator,dtype=torch.float64).to(GPU_DEVICE)
    fixed_noise = new_noise()
    with torch.no_grad():
        random_raw = unet(fixed_noise)
        random_ln_rho = m_min+(m_max-m_min)*(0.5+torch.atan(random_raw)/math.pi)
        print(f"Salida de red aleatoria antes de entrenar: "
              f"ρ media={float(torch.exp(random_ln_rho).mean()):.3f} Ωm; "
              f"desv. estándar ln(ρ)={float(random_ln_rho.std()):.4f}; "
              "sin calibración mediante ρa ni modelo de referencia")
    def model_from_generator(noise):
        raw=unet(noise)
        resampled=F.interpolate(raw,size=(nz,ny,nx),mode="trilinear",align_corners=False)
        log_rho_zyx=m_min+(m_max-m_min)*(0.5+torch.atan(resampled[0,0])/math.pi)
        m_activo_zyx = log_rho_zyx[:-1, :, :]
        m_active = m_activo_zyx.contiguous().reshape(-1)
        m_core = log_rho_zyx[core_z, core_y, core_x]
        return m_active, m_core, m_activo_zyx
    dobs_t=torch.tensor(dobs_np,dtype=torch.float64,device=GPU_DEVICE)
    std_t=torch.tensor(data_std_np,dtype=torch.float64,device=GPU_DEVICE)
    print("Parámetros U-Net:",sum(p.numel() for p in unet.parameters()))
    print("U-Net native",UNET_NATIVE_SHAPE_ZYX,"→ malla",(nz,ny,nx))
    print("Número datos comparados:",survey.nD)
checkpoint("FIN: OPERADOR GPU")


# Comparación sobre el sistema eléctrico REAL Job-828. No modifica archivos.
from pathlib import Path
import importlib.util
from statistics import median
import time
import torch

REPETICIONES = 2
USAR_CHECKPOINT_FULL = True
COMPARAR_MINIATURIZACION = False  # prueba independiente y opcional; solo si se acepta su costo

candidate_file = PROJECT_ROOT / "GPU_ERT_PCG_Experimentos" / "pcgsolverGPU_experimental.py"
if not candidate_file.is_file():
    raise FileNotFoundError(f"Copia el módulo experimental aquí: {candidate_file}")
spec=importlib.util.spec_from_file_location("pcgsolverGPU_experimental_run", candidate_file)
experimental=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experimental)
from solver import pcgsolverGPU as base

for module in (base,experimental):
    module.PCGSolverGPU.tol = PCG_TOL
    module.PCGSolverGPU.maxiter = PCG_MAXITER
    module.PCGSolverGPU.check_every = PCG_CHECK_EVERY
    module.PCGSolverGPU.raise_on_nonconvergence = True
experimental.PCGSolverGPU.allow_cpu_for_tests = False

old_unet={k:v.detach().clone() for k,v in unet.state_dict().items()}
try:
    carpeta=PROJECT_ROOT / 'results' / f'job_{JOB}_unet_wls_sin_modelo_inicial_8m'
    rutas=sorted(carpeta.glob(f'Job-{JOB}_full_*_PESOS_MEJOR_UNET.pt'))
    if USAR_CHECKPOINT_FULL and rutas:
        fichero=max(rutas,key=lambda p:p.stat().st_mtime)
        checkpoint_full=torch.load(fichero,map_location='cpu',weights_only=False)
        unet.load_state_dict(checkpoint_full['model_state_dict'])
        ruido=checkpoint_full['input_noise'].to(device=GPU_DEVICE,dtype=torch.float64)
        print('Modelo real FULL:',fichero.name,flush=True)
    else:
        ruido=fixed_noise
        print('Modelo de red sin entrenar; para heterogeneidad real copia los checkpoints FULL.',flush=True)
    with torch.no_grad():
        m0=model_from_generator(ruido)[0].detach()
    sim_torch.model=m0
    A0=sim_torch.getA().to_sparse_coo().coalesce().detach()
    rhs_raw=sim_torch.getRHS()
    B=torch.as_tensor(rhs_raw,device=GPU_DEVICE,dtype=torch.float64).detach().contiguous()
    print('Sistema A:',tuple(A0.shape),'nnz:',A0._nnz(),'RHS:',tuple(B.shape),flush=True)

    # Pequeño cambio del modelo geofísico, únicamente para probar reutilización.
    giro=torch.arange(m0.numel(),device=GPU_DEVICE,dtype=torch.float64)
    m1=m0 + 0.01*torch.sin(giro*0.001)
    sim_torch.model=m1
    A1=sim_torch.getA().to_sparse_coo().coalesce().detach()
    sim_torch.model=m0
    assert torch.equal(A0.indices(),A1.indices()), 'Cambio inesperado en la topología de A.'

    # Medir también las derivadas dL/dA y dL/dB, no solo los potenciales.
    torch.manual_seed(1997)
    probe=torch.randn(B.shape,device=GPU_DEVICE,dtype=torch.float64)
    def evaluar(module,A,pre='jacobi',warm=False):
        Solver=module.PCGSolverGPU
        if hasattr(Solver,'preconditioner'):Solver.preconditioner=pre
        if hasattr(Solver,'use_forward_warm_start'):Solver.use_forward_warm_start=warm
        val=A.values().detach().clone().requires_grad_(True)
        b=B.detach().clone().requires_grad_(True)
        amat=torch.sparse_coo_tensor(A.indices(),val,A.shape,device=A.device).coalesce()
        torch.cuda.synchronize(GPU_DEVICE)
        inicio=time.perf_counter()
        x=Solver.apply(amat,b)
        torch.cuda.synchronize(GPU_DEVICE)
        fwd=time.perf_counter()-inicio
        pcg_f=Solver.last_forward_iterations
        warm_cols=getattr(Solver,'last_forward_warm_columns',0)
        loss=(x*probe).sum()
        loss.backward()
        torch.cuda.synchronize(GPU_DEVICE)
        total=time.perf_counter()-inicio
        pcg_b=Solver.last_backward_iterations
        verdadero=(torch.sparse.mm(A,x.detach())-B).norm(dim=0)/B.norm(dim=0).clamp_min(1e-15)
        return dict(x=x.detach(),ga=val.grad.detach(),gb=b.grad.detach(),
                    fwd=fwd,total=total,bwd=total-fwd,pcg_f=pcg_f,pcg_b=pcg_b,
                    residuo=float(verdadero.max().item()),warm_cols=warm_cols)

    print('\nBASELINE ORIGINAL:',flush=True)
    ref=[evaluar(base,A1) for _ in range(REPETICIONES)]
    re=ref[-1]
    print(f"original: mediana={median(x['total'] for x in ref):.3f}s | "
          f"PCG f/b={re['pcg_f']}/{re['pcg_b']} | residuo={re['residuo']:.2e}",flush=True)
    resultados=[]
    for modo,warm in [('jacobi',False),('poly2',False),('poly3',False),('jacobi',True),('poly2',True)]:
        P=experimental.PCGSolverGPU
        P.clear_warm_start()
        try:
            P.preconditioner=modo
            P.use_forward_warm_start=warm
            repeticiones=[]
            for _ in range(REPETICIONES):
                if warm:
                    evaluar(experimental,A0,modo,True)  # preparar caché con A anterior
                repeticiones.append(evaluar(experimental,A1,modo,warm))
            o=repeticiones[-1]
            def er(a,b):return float((a-b).norm() / b.norm().clamp_min(1e-14))
            errx,errga,errgb=(er(o[k],re[k]) for k in ('x','ga','gb'))
            ok=(errx<2e-6 and errga<2e-5 and errgb<2e-6
                and o['residuo']<=max(2e-8,4*PCG_TOL))
            tiempo=median(z['total'] for z in repeticiones)
            speed=median(z['total'] for z in ref)/tiempo
            print(f"{modo:8s} warm={warm!s:5s} {tiempo:.3f}s | x{speed:.2f} "
                  f"PCG={o['pcg_f']}/{o['pcg_b']} | warm_cols={o['warm_cols']} "
                  f"errores X/A/B={errx:.1e}/{errga:.1e}/{errgb:.1e} "
                  f"residuo={o['residuo']:.1e} | {'PASS' if ok else 'NO PASA'}",flush=True)
            resultados.append((modo,warm,tiempo,speed,ok))
        except Exception as exc:
            print(f'{modo} warm={warm}: FALLÓ ({type(exc).__name__}: {exc})',flush=True)
        finally:
            P.clear_warm_start()
            P.use_forward_warm_start=False

    validos=[x for x in resultados if x[-1]]
    if validos:
        mejor=min(validos,key=lambda x:x[2]);print('\nCANDIDATO MÁS RÁPIDO:',mejor,flush=True)
    else:
        print('\nNINGÚN CANDIDATO APROBADO: CONSERVAR EL SOLVER ORIGINAL.',flush=True)
    print('ADVERTENCIA: es un benchmark del sistema directo/adjunto, no una inversión completa.',flush=True)

    if COMPARAR_MINIATURIZACION:
        print('\nMINIATURIZACIÓN DE FUENTES: prueba opcional y no instalada',flush=True)
        mini=dc.simulation.Simulation3DNodal(
            mesh,survey=survey,rhoMap=make_rho_map(),bc_type='Robin',miniaturize=True)
        with torch.enable_grad():
            mm=m0.clone().requires_grad_(True)
            t=time.perf_counter();d_original=sim_torch.dpred(mm);torch.cuda.synchronize(GPU_DEVICE)
            t_original=time.perf_counter()-t
            g_original=torch.autograd.grad((d_original*d_original.detach()).sum(),mm)[0]
            mm2=m0.clone().requires_grad_(True)
            t=time.perf_counter();d_mini=mini.dpred(mm2);torch.cuda.synchronize(GPU_DEVICE)
            t_mini=time.perf_counter()-t
            g_mini=torch.autograd.grad((d_mini*d_original.detach()).sum(),mm2)[0]
            ed=float((d_original-d_mini).norm()/d_original.norm().clamp_min(1e-15))
            eg=float((g_original-g_mini).norm()/g_original.norm().clamp_min(1e-15))
            print(f'fuentes originales={len(survey.source_list)}; forward original/mini={t_original:.3f}/{t_mini:.3f}s; error V/A={ed:.2e}; error adjunto={eg:.2e}',flush=True)
            if ed>1e-6 or eg>1e-5:print('NO ADOPTAR miniaturize: no pasó equivalencia.',flush=True)
finally:
    unet.load_state_dict(old_unet)
    unet.zero_grad(set_to_none=True)
    experimental.PCGSolverGPU.clear_warm_start()
    print('\nFIN. Ningún archivo creado, ninguna instalación modificada.',flush=True)




