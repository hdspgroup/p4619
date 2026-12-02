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
RESULTS_DIR = PROJECT_ROOT / "results" / "job_828_unet_wls_sin_modelo_inicial_8m"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEBUG_LOG = RESULTS_DIR / "jupyterlab_debug.log"
with DEBUG_LOG.open("w", encoding="utf-8") as f:
    f.write(f"Inicio: {time.strftime('%Y-%m-%d %H:%M:%S')} | modo={RUN_MODE} | python={sys.executable}\n")

def checkpoint(etapa):
    if etapa.startswith("Iteración "):
        return
    mensaje = f"[{time.strftime('%H:%M:%S')}] {etapa}"
    with DEBUG_LOG.open("a", encoding="utf-8") as f:
        f.write(mensaje + "\n")
        f.flush()
    if not etapa.startswith("Iteración "):
        print(mensaje, flush=True)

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
REQUIRE_SMOKE_BEFORE_FULL = True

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
FORWARD_GRADIENT_AUDIT = True  # 2 llamadas GPU extra solo en la primera iteración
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
print("Resultados:", RESULTS_DIR)
print("RUN_MODE:", RUN_MODE, "| etiqueta de salidas:", OUTPUT_TAG)
print("Selección CUDA:", GPU_DEVICE, "(ERT_GPU_INDEX, por defecto 0)")
print(f"Regularización: H1 XY/Z propia; sin modelo inicial físico ni modelo de referencia, núcleo visible {VIEW_DEPTH_M:g} m")
print("Archivo diagnóstico:", DEBUG_LOG)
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


checkpoint("INICIO: PREPARACIÓN DE DATOS")

checkpoint("PREPARACIÓN: antes de figura geometría")
if PLOT_DIAGNOSTICS:
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(xyz[:, 0], xyz[:, 1], "-k", lw=1, alpha=.7, label="Recorrido E1–En")
    ax.scatter(xyz[:, 0], xyz[:, 1], s=15, c=np.arange(len(xyz)), cmap="viridis")
    for k in [0, len(xyz)//4, len(xyz)//2, 3*len(xyz)//4, len(xyz)-1]:
        ax.text(xyz[k,0], xyz[k,1], str(k+1), fontsize=9)
    ax.set(xlabel="X local [m]", ylabel="Y local [m]",
           title="Job-828 — electrodos en planta")
    ax.axis("equal"); ax.grid(alpha=.2); ax.legend()
    fig.savefig(RESULTS_DIR / "Job-828_geometria_diagnostica.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
checkpoint("PREPARACIÓN: figura geometría omitida o guardada")

checkpoint("PREPARACIÓN: antes de selección de ABMN")
if RUN_MODE == "smoke":
    unique_sources = abmn_all[["A_ID", "B_ID"]].drop_duplicates().reset_index(drop=True)
    source_ids = unique_sources.iloc[
        np.unique(np.linspace(0, len(unique_sources)-1,
                              min(SMOKE_MAX_SOURCE_PAIRS, len(unique_sources)), dtype=int))
    ]
    portions = []
    for row in source_ids.itertuples(index=False):
        group = abmn_all[(abmn_all.A_ID == row.A_ID) & (abmn_all.B_ID == row.B_ID)]
        picks = np.unique(np.linspace(0, len(group)-1,
                                      min(SMOKE_MAX_RECEIVERS_PER_SOURCE, len(group)), dtype=int))
        portions.append(group.iloc[picks])
    abmn = pd.concat(portions, ignore_index=True)
else:
    abmn = abmn_all.copy()
checkpoint(f"PREPARACIÓN: selección completada: {len(abmn):,} mediciones")

checkpoint("PREPARACIÓN: antes de cálculo de incertidumbre")
d = abmn["DOBS_V_PER_A"].to_numpy(float)
abs_floor = ERROR_FLOOR_V_PER_A
if not (np.isfinite(abs_floor) and abs_floor > 0):
    raise ValueError("Floor absoluto de incertidumbre inválido.")
std_data = RELATIVE_DATA_ERROR*np.abs(d) + abs_floor
if not np.all(np.isfinite(std_data)):
    raise ValueError("Incertidumbres no finitas")
checkpoint("PREPARACIÓN: incertidumbres calculadas")

if PLOT_DIAGNOSTICS:
    checkpoint("PREPARACIÓN: antes de histogramas")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].hist(np.log10(rho_a), bins=35)
    axs[0].set(xlabel="log10(ρa [Ω m])", ylabel="Recuento",
               title="Resistividad aparente diagnóstica")
    axs[1].scatter(np.abs(d), std_data, s=6, alpha=.4)
    axs[1].set(xlabel="|ΔV/I| [V/A]", ylabel="Desviación estándar [V/A]",
               title="Modelo de error inicial")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "Job-828_datos_diagnostico.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
checkpoint("PREPARACIÓN: histogramas omitidos o guardados")

num_sources = abmn.groupby(["A_ID", "B_ID"]).ngroups
print(f"Datos para {RUN_MODE}: {len(abmn):,} de {len(abmn_all):,}; fuentes AB únicas: {num_sources:,}", flush=True)
checkpoint("FIN: PREPARACIÓN DE DATOS")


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
(RESULTS_DIR / f"Job-{JOB}_mesh_comparabilidad_03.json").write_text(
    json.dumps(mesh_metadata, indent=2, ensure_ascii=False), encoding="utf-8")
np.savez_compressed(RESULTS_DIR / f"Job-{JOB}_malla_comparable_03.npz",
                    hx=mesh.h[0], hy=mesh.h[1], hz=mesh.h[2],
                    origin=np.asarray(mesh.origin), active_cells=active_cells,
                    core_origin=core_origin, core_shape=np.asarray(core_shape),
                    xy_offset_epsg9377=xy_offset)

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
    (RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_forward_homogeneo_GPU.json").write_text(
        json.dumps({"rho_ohm_m":300.0,"n_data":int(survey.nD),
                    "fraction_opposite_sign":float(opposite),
                    "median_ratio":float(ratio),"xyz_sha256":xyz_sha256,
                    "mesh_shape":list(map(int,mesh.shape_cells))},indent=2),
        encoding="utf-8")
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


checkpoint("INICIO: REGULARIZACIÓN CUADRÁTICA PROPIA")
if RUN_MODE != "prepare":
    from scipy.spatial import cKDTree
    spacing = float(np.median(cKDTree(coords_local[:, :2]).query(coords_local[:, :2], k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Espaciamiento de electrodos inválido")
    ell_xy, ell_z = SMOOTH_XY * spacing, SMOOTH_Z * spacing
    nx, ny, nz_total = mesh.shape_cells
    nz_active = int(active_cells.sum()) // (nx * ny)
    active_grid = active_cells.reshape((nz_total, ny, nx))
    if not np.all(active_grid == (np.arange(nz_total)[:, None, None] < nz_active)):
        raise RuntimeError("Máscara activa incompatible con operador WLS")

    gpu = lambda v: torch.as_tensor(np.asarray(v).copy(), dtype=torch.float64, device=GPU_DEVICE)
    vol_np = mesh.cell_volumes[active_cells].reshape(nz_active, ny, nx)
    zone = np.zeros((nz_active, ny, nx), dtype=float)
    p = REG_FOCUS_PADDING_CELLS
    sx0, sx1 = max(0, core_x.start-p), min(nx, core_x.stop+p)
    sy0, sy1 = max(0, core_y.start-p), min(ny, core_y.stop+p)
    sz0, sz1 = max(0, core_z.start-p), min(nz_active, core_z.stop)
    zone[sz0:sz1, sy0:sy1, sx0:sx1] = 1.0
    wc_np = vol_np * (1.0 + (REG_XY_FOCUS_FACTOR-1.0)*zone)
    vol = gpu(vol_np)
    wc = gpu(wc_np)
    wx = 0.5*(wc[:, :, 1:] + wc[:, :, :-1])
    wy = 0.5*(wc[:, 1:, :] + wc[:, :-1, :])
    wz = 0.5*(vol[1:, :, :] + vol[:-1, :, :])
    dx = gpu(np.diff(mesh.cell_centers_x))
    dy = gpu(np.diff(mesh.cell_centers_y))
    dz = gpu(np.diff(mesh.cell_centers_z[:nz_active]))
    weighted_volume = float(wc_np.sum())
    total_volume = float(vol_np.sum())

    def regularizacion_espacial(m):
        gx = (m[:, :, 1:]-m[:, :, :-1])/dx[None, None, :]
        gy = (m[:, 1:, :]-m[:, :-1, :])/dy[None, :, None]
        gz = (m[1:, :, :]-m[:-1, :, :])/dz[:, None, None]
        phi_xy = 0.5*ell_xy**2*(torch.sum(wx*gx.square())+torch.sum(wy*gy.square()))/weighted_volume
        phi_z  = 0.5*ell_z**2*torch.sum(wz*gz.square())/total_volume
        return phi_xy, phi_z

    def misfit(pred):
        return 0.5*torch.mean(((pred-dobs_t)/std_t).square())

    # Pruebas de consistencia física del regularizador, también con gradientes autograd.
    rng = np.random.default_rng(827)
    test = torch.tensor(rng.normal(0.0, 0.05, (nz_active, ny, nx)),
                        dtype=torch.float64, device=GPU_DEVICE, requires_grad=True)
    px, pz = regularizacion_espacial(test)
    (px+pz).backward()
    if test.grad is None or not bool(torch.isfinite(test.grad).all()):
        raise RuntimeError("Gradientes WLS no finitos")
    with torch.no_grad():
        px_shift, pz_shift = regularizacion_espacial(test.detach()+1.0)
        if not torch.allclose(px,px_shift,rtol=1e-10,atol=1e-10):
            raise RuntimeError("Suavidad XY depende de desplazamiento uniforme")
        if not torch.allclose(pz,pz_shift,rtol=1e-10,atol=1e-10):
            raise RuntimeError("Suavidad Z depende de desplazamiento uniforme")
        if any(float(t)<0 for t in (px,pz)):
            raise RuntimeError("WLS no debe producir energía negativa")
    del test,px,pz
    print(f"WLS propia sin modelo de referencia: H1 XY/Z | escalas XY={ell_xy:.2f} m; Z={ell_z:.2f} m")
    print(f"Foco XY={REG_XY_FOCUS_FACTOR}× | volumen ponderado={weighted_volume:.1f} m³")
checkpoint("FIN: REGULARIZACIÓN CUADRÁTICA PROPIA")


checkpoint("INICIO: ENTRENAMIENTO WLS ESTABILIZADO")
history = []
if RUN_MODE == "prepare":
    print("Modo de preparación: sin entrenamiento")
else:
    import copy
    from IPython.display import display, HTML

    def cpu_copy(x):
        if torch.is_tensor(x): return x.detach().cpu().clone()
        if isinstance(x,dict): return {k: cpu_copy(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return type(x)(cpu_copy(v) for v in x)
        return copy.deepcopy(x)

    def save_pt_atomic(obj,path):
        tmp=Path(str(path)+".tmp")
        torch.save(obj,tmp)
        os.replace(tmp,path)

    def create_optimizer(lr):
        return torch.optim.Adam([{"params":[p for name,p in unet.named_parameters() if name!="global_shift"],"lr":lr},
                                 {"params":[unet.global_shift],"lr":lr*GLOBAL_BIAS_LR_MULTIPLIER}])

    optimizer=create_optimizer(LR_INITIAL)
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=LR_DECAY_GAMMA)
    niter=SMOKE_N_ITER if RUN_MODE=="smoke" else FULL_N_ITER
    best_it=None; best_chi2=float("inf"); best_score=float("inf"); best_in_band=False
    best_model_np=best_pred_np=best_state=best_noise_cpu=None
    best_loss=best_beta_xy=best_beta_z=None
    last_model_np=last_pred_np=last_noise_cpu=last_state=None
    beta_xy0=beta_z0=None
    beta_scale=1.0; grad_data_norm=float("nan")
    recovery_count=bad_streak=0; recovery_events=[]
    safe_state=None; safe_chi2=float("inf")
    initial_state=cpu_copy(unet.state_dict())
    last_iter=0
    t0=time.perf_counter()

    def save_training_checkpoint(it,name="progreso"):
        obj=dict(iteration=it,best_iteration=best_it,best_chi2=best_chi2,
                 best_model_state_dict=best_state,best_input_noise=best_noise_cpu,
                 best_model_ln_rho_active=torch.from_numpy(best_model_np.copy()) if best_model_np is not None else None,
                 best_predicted_v_per_a=torch.from_numpy(best_pred_np.copy()) if best_pred_np is not None else None,
                 last_model_state_dict=cpu_copy(unet.state_dict()),optimizer_state_dict=cpu_copy(optimizer.state_dict()),
                 scheduler_state_dict=scheduler.state_dict(),input_noise=fixed_noise.detach().cpu().clone(),
                 history=history,recovery_events=recovery_events,source_sha256=xyz_sha256,
                 regularization="H1 XY Z without physical initial/reference model")
        save_pt_atomic(obj,RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_entrenamiento_{name}.pt")

    def progress(it,chi=0,rpe=0,xy=0,z=0,b=0):
        elapsed=(time.perf_counter()-t0)/max(1,it)
        return HTML(f'<div style="max-width:820px;font-family:system-ui"><b>Job-{JOB} · '
                    f'{it}/{niter}</b><progress value="{it}" max="{niter}" '
                    f'style="width:100%"></progress><small style="display:block">'
                    f'χ²={chi:.3f} · RPE={rpe:.2f}% · H1XY={xy:.3g} · H1Z={z:.3g} · '
                    f'βXY={b:.3g} · mejor={best_it} · {elapsed:.2f}s/it · '
                    f'recuperaciones={recovery_count}</small></div>')

    barra=display(progress(0),display_id=True)
    input_noise=fixed_noise
    for it in range(1,niter+1):
        last_iter=it
        optimizer.zero_grad(set_to_none=True)
        if not FIXED_INPUT_NOISE:
            input_noise=new_noise()
        m_active,_,m_grid=model_from_generator(input_noise)
        pred=sim_torch.dpred(m_active)
        if pred.numel()!=dobs_t.numel():
            raise RuntimeError("Forward y observaciones tienen distintas dimensiones")
        fwd_res=PCGSolverGPU.last_forward_relative_residual
        if fwd_res is None or fwd_res>PCG_TOL:raise RuntimeError(f"PCG forward sin converger: {fwd_res}")
        phi_d=misfit(pred)
        phi_xy,phi_z=regularizacion_espacial(m_grid)

        if it==1 and FORWARD_GRADIENT_AUDIT:
            gmodel=torch.autograd.grad(phi_d,m_active,retain_graph=True)[0]
            dirm=torch.sin(torch.arange(m_active.numel(),device=GPU_DEVICE,dtype=torch.float64)*0.0037)
            dirm=dirm/(torch.linalg.vector_norm(dirm)+1e-30)
            eps=0.2  # perturbación por elemento pequeña; delta medio ~0.001
            with torch.no_grad():
                plus=misfit(sim_torch.dpred(m_active.detach()+eps*dirm))
                minus=misfit(sim_torch.dpred(m_active.detach()-eps*dirm))
            analytic=float(torch.dot(gmodel,dirm)); finite=float((plus-minus)/(2*eps))
            rel_error=abs(analytic-finite)/max(abs(analytic),abs(finite),1e-8)
            print(f"Chequeo derivada forward: analítica={analytic:.5g}; "
                  f"dif. finita={finite:.5g}; error relativo={rel_error:.3%}")
            if rel_error>0.10:
                raise RuntimeError("Autodiff forward incompatible con diferencias finitas; no invertir")
            del gmodel,dirm,plus,minus
            # Restaurar el estado del solver PCG por la nueva llamada de predicción.
            pred=sim_torch.dpred(m_active)
            phi_d=misfit(pred)

        if it==BETA_CALIBRATION_ITER:
            gd=torch.autograd.grad(phi_d,m_grid,retain_graph=True)[0]
            gxy=torch.autograd.grad(phi_xy,m_grid,retain_graph=True)[0]
            gz=torch.autograd.grad(phi_z,m_grid,retain_graph=True)[0]
            grad_data_norm=float(torch.linalg.vector_norm(gd))
            norms=[float(torch.linalg.vector_norm(g)) for g in (gxy,gz)]
            beta_xy0=float(np.clip(BETA_XY_TARGET_GRAD_RATIO*grad_data_norm/max(norms[0],1e-15),BETA_LIMIT_MIN,BETA_LIMIT_MAX))
            beta_z0=float(np.clip(BETA_Z_TARGET_GRAD_RATIO*grad_data_norm/max(norms[1],1e-15),BETA_LIMIT_MIN,BETA_LIMIT_MAX))
            print(f"Calibración iter={it}: βXY={beta_xy0:.4g}, βZ={beta_z0:.4g}, "
                  f"grad_d={grad_data_norm:.4g}")
            del gd,gxy,gz

        # Etapa inicial breve para que la red pueda desarrollar sensibilidad espacial.
        if beta_xy0 is None:
            beta_xy,beta_z=0.02,0.01
        else:
            beta_xy,beta_z=beta_xy0*beta_scale,beta_z0*beta_scale
        loss=phi_d+beta_xy*phi_xy+beta_z*phi_z
        if not bool(torch.isfinite(loss)):raise RuntimeError(f"Loss no finita en iteración {it}")
        loss.backward()
        bwd_res=PCGSolverGPU.last_backward_relative_residual
        if bwd_res is None or bwd_res>PCG_TOL:raise RuntimeError(f"PCG backward sin converger: {bwd_res}")
        grad_norm=float(torch.nn.utils.clip_grad_norm_(unet.parameters(),GRAD_CLIP_NORM))
        if not np.isfinite(grad_norm):raise RuntimeError("Gradiente no finito")

        with torch.no_grad():
            chi=2*float(phi_d)
            rpe=100*float(torch.linalg.vector_norm(pred-dobs_t)/torch.linalg.vector_norm(dobs_t).clamp_min(1e-30))
            band=SATURATION_MARGIN*(m_max-m_min)
            fraction_saturated=float(((m_grid<=m_min+band)|(m_grid>=m_max-band)).to(torch.float32).mean())
            complexity=float((phi_xy+phi_z).detach())
            in_band=CHI2_SELECTION_MIN<=chi<=CHI2_SELECTION_MAX
            score=complexity if in_band else abs(chi-1.0)
            choose=(best_it is None or
                    (in_band and not best_in_band) or
                    (in_band==best_in_band and score<best_score))
            if SELECTION_MODE=="chi_near_one":
                score=abs(chi-1.0)
                choose=best_it is None or score<best_score
            if choose:
                best_in_band=in_band;best_score=score;best_it=it;best_chi2=chi
                best_loss=float(loss.detach());best_beta_xy=beta_xy;best_beta_z=beta_z
                best_model_np=m_active.detach().cpu().numpy().copy()
                best_pred_np=pred.detach().cpu().numpy().copy()
                best_noise_cpu=input_noise.detach().cpu().clone()
                best_state=cpu_copy(unet.state_dict())
            if it==niter:
                last_model_np=m_active.detach().cpu().numpy().copy()
                last_pred_np=pred.detach().cpu().numpy().copy()
                last_noise_cpu=input_noise.detach().cpu().clone()
                last_state=cpu_copy(unet.state_dict())

        good=(np.isfinite(chi) and grad_norm>SAFE_GRAD_NORM_MIN and
              fraction_saturated<0.5 and chi<safe_chi2*0.99)
        if good:
            safe_state=cpu_copy(unet.state_dict());safe_chi2=chi
        bad=(it>=5 and chi>=STALL_CHI2 and
             (grad_norm<=STALL_GRAD_NORM or fraction_saturated>=SATURATION_LIMIT or
              (safe_state is not None and chi>max(20,RECOVERY_CHI_RATIO*safe_chi2))))
        bad_streak=bad_streak+1 if bad else 0
        if bad_streak>=RECOVERY_BAD_PATIENCE:
            if recovery_count>=RECOVERY_MAX:
                save_training_checkpoint(it,"antes_colapso")
                raise RuntimeError(f"Sin recuperación tras {RECOVERY_MAX} intentos. χ²={chi:.3f}, grad={grad_norm:.2e}")
            recovery_count+=1
            prevlr=optimizer.param_groups[0]["lr"]
            nextlr=max(RECOVERY_MIN_LR,prevlr*RECOVERY_LR_FACTOR)
            unet.load_state_dict(safe_state if safe_state is not None else initial_state)
            optimizer=create_optimizer(nextlr)
            scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=LR_DECAY_GAMMA)
            recovery_events.append(dict(iteration=it,chi2=chi,new_lr=nextlr))
            bad_streak=0
            print(f"Recuperación {recovery_count}/{RECOVERY_MAX}: iter={it}, χ²={chi:.3f}, LR={nextlr:.2e}")
            continue

        if it>=BETA_CALIBRATION_ITER and it%BETA_UPDATE_EVERY==0:
            if chi>CHI2_SELECTION_MAX:
                beta_scale=max(BETA_SCALE_MIN,beta_scale*BETA_DECREASE_IF_CHI_HIGH)
            elif chi<CHI2_SELECTION_MIN:
                beta_scale=min(BETA_SCALE_MAX,beta_scale*BETA_INCREASE_IF_CHI_LOW)

        history.append(dict(iteration=it,phi_d=float(phi_d.detach()),chi2=chi,
                            rpe_percent=rpe,loss=float(loss.detach()),phi_xy=float(phi_xy.detach()),
                            phi_z=float(phi_z.detach()),
                            phi_wls=float((phi_xy+phi_z).detach()),
                            beta_xy=beta_xy,beta_z=beta_z,beta_scale=beta_scale,
                            grad_norm=grad_norm,saturation_fraction=fraction_saturated,
                            learning_rate=optimizer.param_groups[0]["lr"],
                            pcg_forward_rel_res=fwd_res,pcg_backward_rel_res=bwd_res))
        optimizer.step();scheduler.step()
        if RUN_MODE=="full" and (it%FULL_SAVE_EVERY==0 or it==niter):
            save_training_checkpoint(it)
            pd.DataFrame(history).to_csv(RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_progreso_historial.csv",index=False)
        if it==1 or it%PROGRESS_UPDATE_EVERY==0 or it==niter:
            barra.update(progress(it,chi,rpe,float(phi_xy.detach()),float(phi_z.detach()),beta_xy))

    if best_it is None:raise RuntimeError("Ningún modelo válido")
    if last_model_np is None:
        with torch.no_grad():
            final_m,_,_=model_from_generator(input_noise)
            last_model_np=final_m.detach().cpu().numpy().copy()
            last_pred_np=sim_torch.dpred(final_m).detach().cpu().numpy().copy()
            last_noise_cpu=input_noise.detach().cpu().clone()
            last_state=cpu_copy(unet.state_dict())
    save_training_checkpoint(last_iter,"final")
    save_pt_atomic(dict(model_state_dict=best_state,input_noise=best_noise_cpu,iteration=best_it,
                        chi2=best_chi2),
                   RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_PESOS_MEJOR_UNET.pt")
    save_pt_atomic(dict(model_state_dict=last_state,input_noise=last_noise_cpu,iteration=last_iter,
                        no_physical_reference_model=True),
                   RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_PESOS_FINAL_EVALUADO_UNET.pt")
    print(f"Terminado {(time.perf_counter()-t0)/60:.1f} min | "
          f"seleccionado it={best_it}, χ²={best_chi2:.4f}, recuperaciones={recovery_count}")
checkpoint("FIN: ENTRENAMIENTO")


checkpoint("INICIO: EXPORTACIÓN")
if RUN_MODE == "prepare":
    print("Malla guardada (JSON y NPZ). No se generó modelo: ejecutar smoke después de validar GPU_ADERT.")
else:
    history_df = pd.DataFrame(history)
    history_df.to_csv(RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_historial.csv", index=False)
    rho_active = np.exp(best_model_np)
    if rho_active.size != int(active_cells.sum()):
        raise RuntimeError("El modelo recuperado no tiene el número de celdas activas esperado")
    rho_full = np.full(mesh.nC, 1.e8, dtype=float)  # celda de aire sobre la superficie
    rho_full[active_cells] = rho_active
    rho_xyz = rho_full.reshape(mesh.shape_cells, order="F")
    rho_core = rho_xyz[core_x, core_y, core_z]
    rho_last_full = np.full(mesh.nC, 1e8, dtype=float)
    rho_last_full[active_cells] = np.exp(last_model_np)
    rho_last_core = rho_last_full.reshape(mesh.shape_cells, order="F")[core_x, core_y, core_z]
    assert rho_core.shape == core_shape and np.isfinite(rho_core).all()
    np.savez_compressed(
        RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_modelo.npz",
        rho_active_ohm_m=rho_active, rho_core_ohm_m=rho_core,
        rho_ultimo_core_ohm_m=rho_last_core,
        selected_iteration=best_it, last_iteration=last_iter,
        mesh_hx=mesh.h[0], mesh_hy=mesh.h[1], mesh_hz=mesh.h[2],
        mesh_origin=np.asarray(mesh.origin), active_cells=active_cells,
        core_origin=core_origin, core_shape=np.asarray(core_shape),
        xy_offset_epsg9377=xy_offset,
        xyz_sha256=xyz_sha256,
        data_ids=ordered_abmn.DATA_ID.to_numpy(int),
        observed_v_per_a=dobs_np, predicted_v_per_a=best_pred_np)
    comparison=ordered_abmn.copy()
    comparison["DPRED_V_PER_A"]=best_pred_np
    comparison["RESIDUO_V_PER_A"]=best_pred_np-dobs_np
    comparison["RESIDUO_NORMALIZADO"]=(best_pred_np-dobs_np)/data_std_np
    comparison.to_csv(RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_observados_predichos.csv",index=False)

    fig, axs=plt.subplots(1,3,figsize=(15,4))
    axs[0].plot(history_df.iteration,history_df.phi_d)
    axs[0].set(xlabel="Iteración",ylabel="Misfit",title="Ajuste ponderado")
    axs[1].plot(history_df.iteration,history_df.chi2)
    axs[1].axhline(1,color="k",ls="--")
    axs[1].set(xlabel="Iteración",title="Chi² medio")
    axs[2].scatter(dobs_np,best_pred_np,s=4,alpha=.35)
    lo=min(dobs_np.min(),best_pred_np.min());hi=max(dobs_np.max(),best_pred_np.max())
    axs[2].plot([lo,hi],[lo,hi],"k--",lw=1)
    axs[2].set(xlabel="Observados V/A",ylabel="Predichos V/A",title="Datos")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_convergencia.png",dpi=170)
    plt.close(fig)

    ncx,ncy,ncz=core_shape
    ox,oy,oz=map(float,core_origin)
    vti=RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_NUCLEO_29x29x8.vti"
    with vti.open("w",encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian">\n')
        f.write(f'<ImageData WholeExtent="0 {ncx} 0 {ncy} 0 {ncz}" Origin="{ox} {oy} {oz}" Spacing="{CELL_SIZE_M} {CELL_SIZE_M} {CELL_SIZE_M}">\n')
        f.write(f'<Piece Extent="0 {ncx} 0 {ncy} 0 {ncz}">\n<CellData Scalars="Resistividad_Ohm_m">\n')
        f.write('<DataArray type="Float64" Name="Resistividad_Ohm_m" format="ascii">\n')
        f.write(' '.join(f'{v:.9g}' for v in rho_core.reshape(-1,order="F")))
        f.write('\n</DataArray>\n</CellData>\n</Piece>\n</ImageData>\n</VTKFile>')
    config_out=dict(job=JOB,mode=RUN_MODE,mesh_reference="FlashRES 03",
                    n_data=len(dobs_np),n_sources=len(source_list),
                    total_mesh_shape=list(mesh.shape_cells),core_shape=list(core_shape),
                    core_origin_local=core_origin.tolist(),xyz_sha256=xyz_sha256,
                    selected_iteration=int(best_it),final_evaluated_iteration=last_iter,
                    selected_chi2=float(best_chi2),selected_total_loss=float(best_loss),
                    selection_criterion=SELECTION_MODE,chi2_selection_band=[CHI2_SELECTION_MIN,CHI2_SELECTION_MAX],
                    activation="atan_random_unet_fixed_input_noise",
                    physical_initial_model=None,physical_reference_model=None,
                    noise_fixed=FIXED_INPUT_NOISE,
                    learning_rate_initial=LR_INITIAL,learning_rate_decay_gamma=LR_DECAY_GAMMA,
                    recovery_count=recovery_count,recovery_events=recovery_events,
                    relative_error=RELATIVE_DATA_ERROR,error_floor_v_per_a=ERROR_FLOOR_V_PER_A,
                    regularization="Own weighted H1 L2 smoothness X/Y/Z, no reference model",
                    beta_xy_initial=beta_xy0,beta_z_initial=beta_z0,
                    beta_xy_selected=best_beta_xy,beta_z_selected=best_beta_z,
                    beta_final_scale=beta_scale,
                    beta_xy_target_ratio=BETA_XY_TARGET_GRAD_RATIO,
                    beta_z_target_ratio=BETA_Z_TARGET_GRAD_RATIO,
                    beta_calibration_iter=BETA_CALIBRATION_ITER,
                    reg_xy_focus_factor=REG_XY_FOCUS_FACTOR,
                    smooth_xy=SMOOTH_XY,smooth_z=SMOOTH_Z,
                    regularization_length_scales_m=[ell_xy,ell_xy,ell_z],
                    forward_gradient_audit=FORWARD_GRADIENT_AUDIT,
                    bc_type="Robin",gradient_autodiff=True)
    (RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_configuracion.json").write_text(
         json.dumps(config_out,indent=2,ensure_ascii=False),encoding="utf-8")
    if RUN_MODE == "smoke":
        (RESULTS_DIR/f"Job-{JOB}_smoke_malla03_validado.json").write_text(
            json.dumps({"job":JOB,"xyz_sha256":xyz_sha256,
                        "mesh_shape":list(mesh.shape_cells),
                        "core_shape":list(core_shape),
                        "n_iterations":len(history_df),
                        "time":time.strftime("%Y-%m-%d %H:%M:%S")},indent=2),
            encoding="utf-8")
    print("Modelo comparable guardado:",vti)
    print("Núcleo:",core_shape,"| padding fuera del VTI")
checkpoint("FIN: EXPORTACIÓN")


from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from IPython.display import display, Image

JOB_VIS = 828
RESULTS_VIS = RESULTS_DIR
MODELO_VIS = OUTPUT_TAG
FILE_MODELO_VIS = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_modelo.npz"
CORTE_DISPONIBLE = FILE_MODELO_VIS.is_file()
if CORTE_DISPONIBLE:
    with np.load(FILE_MODELO_VIS, allow_pickle=False) as f:
        rho_vis = np.array(f["rho_core_ohm_m"], dtype=float, copy=True)
        origin_vis = np.array(f["core_origin"], dtype=float, copy=True)
        shape_vis = tuple(int(v) for v in f["core_shape"])
    if rho_vis.shape != shape_vis or shape_vis != (29, 29, 8):
        raise ValueError("Núcleo incorrecto")
    if not np.all(np.isfinite(rho_vis) & (rho_vis > 0)):
        raise ValueError("Modelo con resistividades no positivas o no finitas")
    CELL_VIS = CELL_SIZE_M
    nxv, nyv, nzv = shape_vis
    xx_nodes = CELL_VIS * np.arange(nxv + 1)
    yy_nodes = CELL_VIS * np.arange(nyv + 1)
    zz_nodes = origin_vis[2] + CELL_VIS * np.arange(nzv + 1)
    depth_centers_vis = zz_nodes[-1] - 0.5 * (zz_nodes[:-1] + zz_nodes[1:])
    depth_edges_vis = zz_nodes[-1] - zz_nodes
    vmin_vis, vmax_vis = np.percentile(rho_vis, [2, 98])
    if vmin_vis == vmax_vis:
        vmin_vis, vmax_vis = float(rho_vis.min()), float(rho_vis.max())
    if vmin_vis == vmax_vis:
        vmax_vis = vmin_vis + 1
    log_min_vis, log_max_vis = np.log10([vmin_vis, vmax_vis])
    print(f"Job-{JOB_VIS} | sin suavizado | {rho_vis.min():.3g}–{rho_vis.max():.3g} Ω·m")
else:
    print("Modelo no generado todavía:", FILE_MODELO_VIS)

if CORTE_DISPONIBLE:
    def graficar_cortes(modelo, escala="lineal", profundidad=5.0, ix=None, iy=None):
        if ix is None: ix = nxv // 2
        if iy is None: iy = nyv // 2
        iz = int(np.argmin(np.abs(depth_centers_vis - profundidad)))
        field = np.log10(modelo) if escala == "log10" else modelo
        norm = Normalize(vmin=log_min_vis, vmax=log_max_vis) if escala == "log10" else Normalize(vmin=vmin_vis, vmax=vmax_vis)
        fig = plt.figure(figsize=(14, 8), layout="constrained")
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, .055])
        axy = fig.add_subplot(gs[:, 0]); axz = fig.add_subplot(gs[0, 1]); ayz = fig.add_subplot(gs[1, 1])
        cax = fig.add_subplot(gs[:, 2])
        kw = dict(origin="lower", interpolation="nearest", cmap="viridis", norm=norm, aspect="equal")
        im = axy.imshow(field[:, :, iz].T, extent=(0, nxv*CELL_VIS, 0, nyv*CELL_VIS), **kw)
        axz.imshow(field[:, iy, :].T, extent=(0, nxv*CELL_VIS, depth_edges_vis[0], depth_edges_vis[-1]), **kw)
        ayz.imshow(field[ix, :, :].T, extent=(0, nyv*CELL_VIS, depth_edges_vis[0], depth_edges_vis[-1]), **kw)
        axy.set(title=f"XY | profundidad={depth_centers_vis[iz]:.1f} m", xlabel="Este local (m)", ylabel="Norte local (m)")
        axz.set(title=f"XZ | Y={(iy+.5)*CELL_VIS:.1f} m", xlabel="Este local (m)", ylabel="Profundidad (m)", ylim=(VIEW_DEPTH_M, 0))
        ayz.set(title=f"YZ | X={(ix+.5)*CELL_VIS:.1f} m", xlabel="Norte local (m)", ylabel="Profundidad (m)", ylim=(VIEW_DEPTH_M, 0))
        fig.colorbar(im, cax=cax, label="log₁₀(ρ / Ω·m)" if escala == "log10" else "Resistividad (Ω·m)", extend="both")
        fig.suptitle(f"Job-{JOB_VIS} | Modelo U-Net directo | {escala}")
        suffix = "" if (profundidad == 5.0 and ix == nxv//2 and iy == nyv//2) else f"_Z{profundidad:g}_X{ix}_Y{iy}"
        filename = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_CORTES_3D_{escala.upper()}_DIRECTO{suffix}.png"
        fig.savefig(filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
        display(Image(filename=str(filename)))
    graficar_cortes(rho_vis, "lineal")
    graficar_cortes(rho_vis, "log10")

if CORTE_DISPONIBLE:
    for escala in ("lineal", "log10"):
        fig, axes = plt.subplots(1, 5, figsize=(17, 4), layout="constrained", sharex=True, sharey=True)
        field = np.log10(rho_vis) if escala == "log10" else rho_vis
        norm = Normalize(vmin=log_min_vis, vmax=log_max_vis) if escala == "log10" else Normalize(vmin=vmin_vis, vmax=vmax_vis)
        for ax, target in zip(axes, [1, 2, 3, 5, 7]):
            iz = int(np.argmin(np.abs(depth_centers_vis - target)))
            im = ax.imshow(field[:, :, iz].T, origin="lower", cmap="viridis", norm=norm,
                           interpolation="nearest", extent=(0, nxv, 0, nyv), aspect="equal")
            ax.set(title=f"{depth_centers_vis[iz]:.1f} m", xlabel="Este (m)")
        axes[0].set_ylabel("Norte (m)")
        fig.colorbar(im, ax=axes, shrink=.78, label="log₁₀(ρ / Ω·m)" if escala == "log10" else "Resistividad (Ω·m)")
        fig.suptitle(f"Job-{JOB_VIS} | Planos XY directos | {escala}")
        filename = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_PLANOS_XY_{escala.upper()}_DIRECTO.png"
        fig.savefig(filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
        display(Image(filename=str(filename)))


if CORTE_DISPONIBLE:
    import pandas as pd
    historico_path = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_historial.csv"
    pred_path = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_observados_predichos.csv"
    if historico_path.exists():
        hh = pd.read_csv(historico_path)
        fig, ax = plt.subplots(1, 4, figsize=(18, 4), layout="constrained")
        ax[0].plot(hh.iteration, hh.phi_d, lw=1.5)
        ax[0].set(title="Ajuste de datos", xlabel="Iteración", ylabel="Φd")
        ax[1].plot(hh.iteration, hh.chi2, lw=1.5)
        ax[1].axhline(1, ls="--", color="black", lw=1)
        ax[1].set(title="Chi² normalizado", xlabel="Iteración", ylabel="χ²")
        ax[2].plot(hh.iteration, hh.loss, lw=1.5)
        ax[2].set(title="Objetivo total", xlabel="Iteración", ylabel="Pérdida")
        ax[3].plot(hh.iteration, hh.phi_xy, label="XY")
        ax[3].plot(hh.iteration, hh.phi_z, label="Z")
        ax[3].legend(fontsize=8)
        ax[3].set(title="Regularización propia", xlabel="Iteración", ylabel="Penalización")
        for aa in ax: aa.grid(alpha=.18)
        p = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_CURVAS_CONVERGENCIA.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        display(Image(filename=str(p)))
    else:
        print("Historial no encontrado:", historico_path)

    if pred_path.exists():
        dd = pd.read_csv(pred_path)
        if not {"RHO_A_OHM_M_DIAG", "GEOMETRIC_G_1_PER_M", "DPRED_V_PER_A"}.issubset(dd.columns):
            raise ValueError("Faltan campos de resistividad aparente para cross-plot")
        rho_obs_vis = dd.RHO_A_OHM_M_DIAG.to_numpy(float)
        rho_pred_vis = dd.DPRED_V_PER_A.to_numpy(float) / dd.GEOMETRIC_G_1_PER_M.to_numpy(float)
        valid_log = np.isfinite(rho_obs_vis) & np.isfinite(rho_pred_vis) & (rho_obs_vis > 0) & (rho_pred_vis > 0)
        fig, ax = plt.subplots(figsize=(7.5, 6.5), layout="constrained")
        if np.any(valid_log):
            ax.scatter(rho_obs_vis[valid_log], rho_pred_vis[valid_log], s=7,
                       alpha=.4, linewidths=0, c="#208278")
            mini = min(rho_obs_vis[valid_log].min(), rho_pred_vis[valid_log].min())
            maxi = max(rho_obs_vis[valid_log].max(), rho_pred_vis[valid_log].max())
            xx = np.geomspace(max(mini*0.85,1e-10),maxi*1.2,150)
            ax.plot(xx,xx,"k--",lw=1.2,label="1:1")
            ax.plot(xx,2*xx,color="0.5",ls=":",lw=1,label="Factor 2")
            ax.plot(xx,xx/2,color="0.5",ls=":",lw=1)
            ax.set(xscale="log",yscale="log", xlim=(xx[0],xx[-1]),ylim=(xx[0],xx[-1]))
            diff_log = np.log10(rho_pred_vis[valid_log])-np.log10(rho_obs_vis[valid_log])
            rmse_log = float(np.sqrt(np.mean(diff_log**2)))
            factor2 = float(100*np.mean(np.abs(diff_log)<=np.log10(2)))
            ax.text(.03,.97,f"N={valid_log.sum():,}/{len(valid_log):,}\nRMSE log10={rmse_log:.3f}\nFactor 2={factor2:.1f}%",
                    transform=ax.transAxes, va="top", fontsize=10,
                    bbox=dict(facecolor="white",edgecolor="0.8",alpha=.9))
            ax.legend(loc="lower right")
        else:
            ax.text(.5,.5,"No hay pares positivos para gráfico logarítmico",
                    ha="center",va="center",transform=ax.transAxes)
        ax.set(xlabel="ρa observada (Ω·m)",ylabel="ρa predicha (Ω·m)",
               title="Job-828 | Cross-plot ABMN")
        ax.grid(alpha=.18,which="both")
        p = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_CROSSPLOT_RHOA.png"
        fig.savefig(p,dpi=180,bbox_inches="tight")
        plt.close(fig)
        display(Image(filename=str(p)))
        print(f"Predicciones no positivas/excluidas de ejes log: {(~valid_log).sum():,}")
    else:
        print("Tabla observados/predichos no encontrada:", pred_path)
else:
    print("Primero genera el modelo para visualizar convergencia y cross-plot.")


if CORTE_DISPONIBLE:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display, Image

    pred_path = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_observados_predichos.csv"

    if pred_path.exists():
        dd = pd.read_csv(pred_path)

        required = {"DOBS_V_PER_A", "DPRED_V_PER_A"}
        if not required.issubset(dd.columns):
            raise ValueError(f"Faltan columnas: {required - set(dd.columns)}")

        obs = dd["DOBS_V_PER_A"].to_numpy(float)
        pred = dd["DPRED_V_PER_A"].to_numpy(float)

        valid = np.isfinite(obs) & np.isfinite(pred)
        obs = obs[valid]
        pred = pred[valid]

        if obs.size == 0:
            raise ValueError("No hay pares V/A válidos")

        residuo = pred - obs

        rms = np.sqrt(np.mean(residuo**2))
        rms_obs = np.sqrt(np.mean(obs**2))
        rms_rel = 100 * rms / rms_obs if rms_obs > 0 else np.nan

        chi2 = np.nan
        if "RESIDUO_NORMALIZADO" in dd.columns:
            rr = dd.loc[valid, "RESIDUO_NORMALIZADO"].to_numpy(float)
            rr = rr[np.isfinite(rr)]
            if rr.size:
                chi2 = np.mean(rr**2)

        lo = min(obs.min(), pred.min())
        hi = max(obs.max(), pred.max())
        margen = 0.05 * (hi - lo) if hi > lo else 1.0
        limites = (lo - margen, hi + margen)

        fig, ax = plt.subplots(
            1, 2,
            figsize=(14, 6),
            layout="constrained"
        )

        ax[0].scatter(
            obs, pred,
            s=8,
            alpha=0.4,
            linewidths=0,
            c="#208278",
            rasterized=True
        )

        ax[0].plot(
            limites, limites,
            "k--",
            lw=1.3,
            label="Relación 1:1"
        )

        ax[0].axhline(0, color="0.6", lw=0.7)
        ax[0].axvline(0, color="0.6", lw=0.7)

        ax[0].set(
            xlim=limites,
            ylim=limites,
            xlabel="V/A observado (V/A)",
            ylabel="V/A predicho (V/A)",
            title=f"Job-{JOB_VIS} | Cross-plot V/A"
        )

        ax[0].set_aspect("equal", adjustable="box")
        ax[0].grid(alpha=0.18)
        ax[0].legend(loc="lower right")

        texto = (
            f"N = {obs.size:,}\n"
            f"RMS = {rms:.5g} V/A\n"
            f"RMS relativo = {rms_rel:.2f}%"
        )

        if np.isfinite(chi2):
            texto += f"\nχ² = {chi2:.4f}"

        ax[0].text(
            0.03, 0.97, texto,
            transform=ax[0].transAxes,
            va="top",
            fontsize=10,
            bbox=dict(
                facecolor="white",
                edgecolor="0.8",
                alpha=0.9
            )
        )

        ax[1].scatter(
            obs, residuo,
            s=8,
            alpha=0.4,
            linewidths=0,
            c="#208278",
            rasterized=True
        )

        ax[1].axhline(
            0,
            color="black",
            ls="--",
            lw=1.2
        )

        ax[1].set(
            xlabel="V/A observado (V/A)",
            ylabel="V/A predicho − observado (V/A)",
            title="Distribución de residuos V/A"
        )

        ax[1].grid(alpha=0.18)

        p = RESULTS_VIS / (
            f"Job-{JOB_VIS}_{MODELO_VIS}_CROSSPLOT_V_PER_A.png"
        )

        fig.savefig(
            p,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)
        display(Image(filename=str(p)))

        print(f"Observaciones válidas: {obs.size:,}")
        print(f"RMS V/A:            {rms:.6g} V/A")
        print(f"RMS relativo V/A:   {rms_rel:.2f}%")
        print(f"Chi² normalizado:   {chi2:.4f}")
        print(f"Figura guardada en: {p}")

    else:
        print("Tabla observados/predichos no encontrada:", pred_path)

else:
    print("Primero ejecuta o carga la inversión del modelo.")



if CORTE_DISPONIBLE:
    PROFUNDIDAD_XY_M = 3.0
    CORTE_X_INDICE = 14
    CORTE_Y_INDICE = 14
    graficar_cortes(rho_vis, escala="lineal", profundidad=PROFUNDIDAD_XY_M,
                   ix=CORTE_X_INDICE, iy=CORTE_Y_INDICE)

if CORTE_DISPONIBLE:
    def rugosidad(r):
        m = np.log(r)
        return float(sum(np.mean(np.diff(m, axis=j)**2) for j in range(3)))
    rug_actual = rugosidad(rho_vis)
    print(f"Rugosidad núcleo WLS XY/Z: {rug_actual:.6g}")
    anterior = PROJECT_ROOT / "results" / "job_828_unet_real_3d" / "Job-828_full_L2GRADUAL_modelo.npz"
    if anterior.exists():
        with np.load(anterior, allow_pickle=False) as f:
            rho_anterior = np.asarray(f["rho_core_ohm_m"], float)
            origen_anterior = np.asarray(f["core_origin"], float)
        if rho_anterior.shape[:2] != rho_vis.shape[:2]:
            raise ValueError("Modelo anterior con otra extensión XY")
        if rho_anterior.shape[2] > rho_vis.shape[2]:
            rho_anterior = rho_anterior[:, :, -rho_vis.shape[2]:]
            origen_anterior = origen_anterior.copy()
            origen_anterior[2] += CELL_VIS * (10 - rho_vis.shape[2])
        if rho_anterior.shape != rho_vis.shape or not np.allclose(origen_anterior, origin_vis):
            raise ValueError("Modelo anterior incompatible con el núcleo visible")
        print(f"Rugosidad núcleo L2 anterior: {rugosidad(rho_anterior):.6g}")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        iz = int(np.argmin(abs(depth_centers_vis - 5)))
        low, high = np.percentile(np.log10(np.r_[rho_anterior.ravel(), rho_vis.ravel()]), [2, 98])
        norm = Normalize(vmin=low, vmax=high)
        for ax, r, title in zip(axes, [rho_anterior, rho_vis], ["L2 anterior", "WLS estabilizada nueva"]):
            im = ax.imshow(np.log10(r[:, :, iz]).T, origin="lower", interpolation="nearest",
                           cmap="viridis", norm=norm, extent=(0, nxv, 0, nyv))
            ax.set(title=title, xlabel="Este (m)", ylabel="Norte (m)")
        fig.colorbar(im, ax=axes, label="log₁₀(ρ / Ω·m)")
        fn = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_COMPARACION_MODELOS_DIRECTOS.png"
        fig.savefig(fn, dpi=180, bbox_inches="tight"); plt.close(fig); display(Image(filename=str(fn)))

if CORTE_DISPONIBLE:
    with np.load(FILE_MODELO_VIS, allow_pickle=False) as f:
        rho_ultima_vis = np.asarray(f["rho_ultimo_core_ohm_m"], float)
        iter_mejor_vis = int(f["selected_iteration"])
        iter_ultima_vis = int(f["last_iteration"])
    iz = int(np.argmin(np.abs(depth_centers_vis - 5)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    norm = Normalize(*np.percentile(np.log10(np.r_[rho_vis.ravel(), rho_ultima_vis.ravel()]), [2, 98]))
    for a, modelo, nombre in zip(ax, (rho_vis, rho_ultima_vis),
                                 (f"Seleccionado, iter. {iter_mejor_vis}", f"Último evaluado, iter. {iter_ultima_vis}")):
        im = a.imshow(np.log10(modelo[:, :, iz]).T, origin="lower", interpolation="nearest",
                      extent=(0, nxv, 0, nyv), cmap="viridis", norm=norm)
        a.set(title=nombre, xlabel="Este (m)", ylabel="Norte (m)")
    fig.colorbar(im, ax=ax, label="log₁₀(ρ / Ω·m)")
    path = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_COMPARACION_SELECCIONADO_ULTIMO.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path)))

if CORTE_DISPONIBLE:
    predfile = RESULTS_VIS / f"Job-{JOB_VIS}_{MODELO_VIS}_observados_predichos.csv"
    df_metrics = pd.read_csv(predfile)
    obs = df_metrics.DOBS_V_PER_A.to_numpy(float)
    pred = df_metrics.DPRED_V_PER_A.to_numpy(float)
    G = df_metrics.GEOMETRIC_G_1_PER_M.to_numpy(float)
    rho_obs, rho_pred = obs/G, pred/G
    def rms_rel(a, b):
        return 100*np.linalg.norm(b-a)/max(np.linalg.norm(a), 1e-30)
    chi2 = np.mean(df_metrics.RESIDUO_NORMALIZADO.to_numpy(float)**2)
    idx = np.argsort((rho_pred-rho_obs)**2)
    clean_idx = idx[:max(1, len(idx)-int(np.ceil(.01*len(idx))))]
    print(f"Job-{JOB_VIS} | N={len(obs)} | RMSE V/A={np.sqrt(np.mean((pred-obs)**2)):.5g}")
    print(f"RMS relativo V/A={rms_rel(obs,pred):.2f}% | χ²={chi2:.4f}")
    print(f"RMS relativo ρa global={rms_rel(rho_obs,rho_pred):.2f}%")
    print(f"RMS relativo ρa sin el 1% extremo={rms_rel(rho_obs[clean_idx],rho_pred[clean_idx]):.2f}%")


if RUN_MODE != "prepare":
    from pathlib import Path
    import numpy as np
    import pandas as pd
    desde_archivo = RESULTS_DIR/f"Job-{JOB}_{OUTPUT_TAG}_observados_predichos.csv"
    dqc = pd.read_csv(desde_archivo)
    observed=dqc.DOBS_V_PER_A.to_numpy(float)
    predicted=dqc.DPRED_V_PER_A.to_numpy(float)
    sigma=RELATIVE_DATA_ERROR*np.abs(observed)+ERROR_FLOOR_V_PER_A
    chi_check=float(np.mean(((predicted-observed)/sigma)**2))
    rpe_check=100*float(np.linalg.norm(predicted-observed)/np.linalg.norm(observed))
    print(f"Auditoría al exportar: N={len(observed)}, χ² medio={chi_check:.5f}, RPE={rpe_check:.3f}%")
    print(f"Piso de incertidumbre domina en {np.mean(ERROR_FLOOR_V_PER_A>RELATIVE_DATA_ERROR*np.abs(observed)):.1%} de datos")
    if abs(chi_check-best_chi2)>1e-5:
        raise RuntimeError("χ² exportado no coincide con el modelo seleccionado")
    if not np.all(np.isfinite(predicted)):
        raise RuntimeError("Predicciones no finitas")
    print("Prueba de exportación y escala física: OK")






