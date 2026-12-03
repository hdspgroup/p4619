# Inversión eléctrica tridimensional diferenciable

Validación del operador, inversión directa, campos neuronales, U-Net 3D y procesamiento/inversión de campo.

**Contenido:** 37 notebooks. 35 con todas las celdas de código ejecutadas y sin errores registrados; 2 sin ejecutar; 0 parcial. El estado no implica convergencia. Todas las salidas existentes permanecen intactas.

## Documentación

- [Monografía científica (PDF)](documentacion/Inversion_TRE_3D.pdf) y [fuente LaTeX](documentacion/latex/main.tex).
- [Inventario y SHA-256 de notebooks](documentacion/INVENTARIO_EXPERIMENTOS.csv), [matriz metodológica](documentacion/MATRIZ_METODOLOGICA.csv), [configuraciones y métricas](documentacion/CONFIGURACIONES_EXPERIMENTOS.json).
- [Limitaciones y requisitos faltantes](documentacion/LIMITACIONES.md).

## Estructura

```text
inversion-3D/
├── README.md
├── documentacion/    # monografía, LaTeX, inventario y matrices
├── sinteticos/      # notebooks, DC_torch, GPU_ADERT, inversión, geometrías
├── reales/          # notebooks, datos, backend, procesamiento
├── validaciones/    # pruebas CPU y diagnósticos GPU
├── CASOS_SINTETICOS.json
└── MANIFEST_SHA256.txt
```

## Instalación y ejecución

1. Usar un entorno aislado. El entorno e2e registrado: Python 3.12.4, PyTorch 2.4.0+cu121, NumPy 1.26.4, SciPy 1.17.1, SimPEG 0.18.1 y discretize 0.10.0 **modificados**, pymatsolver 0.4.0. Consultar `sinteticos/environment-e2e.txt` y `reales/environment-e2e.txt`. No instalar dctorch encima de e2e. La configuración CPU Windows está en `sinteticos/environment-windows.yml` y `sinteticos/setup_windows_cpu.ps1`; no es equivalente al backend CUDA.
2. Revisar `sinteticos/DC_torch/README.md` y `sinteticos/GPU_ADERT/README.md`. Los instaladores de parches modifican paquetes en el entorno; usar copia/entorno aislado, revisar sus comprobaciones y hacer respaldo. No se han instalado en esta entrega.
3. Abrir Jupyter/VS Code desde `sinteticos/` para sus notebooks, y desde `reales/` para campo. Ejecutar primero las celdas de configuración y preflight del notebook elegido. No mezclar las dos ramas en el mismo kernel sin reiniciarlo. Las carpetas `results/` se generan al ejecutar y se excluyen de Git por defecto.
4. Validar el contenido sin inversión: `python validaciones/verificar_notebooks.py`. Las pruebas ligeras requieren numpy, scipy, torch, pandas, nbformat y Pillow: `python validaciones/validar_integracion_cpu.py` y `python validaciones/validar_parametrizaciones_cpu.py`. Los casos ausentes se señalan con SKIP. Ver los JSON de reejecución en la raíz.
5. Para compilar el PDF: desde `documentacion/latex/`, ejecutar `xelatex -interaction=nonstopmode -halt-on-error main.tex` dos veces (TeX Live con fontspec, amsmath, booktabs, longtable, hyperref y TikZ; fuentes Noto Serif, Lato y DejaVu Sans Mono); copiar `main.pdf` al nombre indicado arriba.

Los datos reales V5.0 de seis levantamientos ya están en `reales/datos_v50/`. Los notebooks de procesamiento pueden regenerar datos en su propio flujo; consultar el manual en `reales/procesamiento/`.

## Inventario

### `sinteticos/notebooks/`

| Notebook | Metodología | Estado |
|---|---|---|
| [01_forward_torch_simpeg.ipynb](sinteticos/notebooks/01_forward_torch_simpeg.ipynb) | Validación directa | Ejecutado |
| [02_forward_serpentina_96.ipynb](sinteticos/notebooks/02_forward_serpentina_96.ipynb) | Validación serpentina PP | Ejecutado |
| [03_inversion_tensor_3d_adam.ipynb](sinteticos/notebooks/03_inversion_tensor_3d_adam.ipynb) | Tensor / Adam | Ejecutado |
| [04_tensor_capas_adam.ipynb](sinteticos/notebooks/04_tensor_capas_adam.ipynb) | Tensor / Adam | Ejecutado |
| [05_tensor_capas_inclusion_adam.ipynb](sinteticos/notebooks/05_tensor_capas_inclusion_adam.ipynb) | Tensor / Adam | Ejecutado |
| [06_neural_field_capas_adam.ipynb](sinteticos/notebooks/06_neural_field_capas_adam.ipynb) | MLP / Adam | Ejecutado |
| [07_neural_field_esfera_adam.ipynb](sinteticos/notebooks/07_neural_field_esfera_adam.ipynb) | MLP / Adam | Ejecutado |
| [08_neural_field_capas_huber_lbfgs.ipynb](sinteticos/notebooks/08_neural_field_capas_huber_lbfgs.ipynb) | MLP / HUBER-LBFGS | Ejecutado |
| [09_neural_field_capas_wls_lbfgs.ipynb](sinteticos/notebooks/09_neural_field_capas_wls_lbfgs.ipynb) | MLP / WLS-LBFGS | Ejecutado |
| [10_neural_field_esfera_huber_lbfgs.ipynb](sinteticos/notebooks/10_neural_field_esfera_huber_lbfgs.ipynb) | MLP / HUBER-LBFGS | Ejecutado |
| [11_neural_field_esfera_wls_lbfgs.ipynb](sinteticos/notebooks/11_neural_field_esfera_wls_lbfgs.ipynb) | MLP / WLS-LBFGS | Ejecutado |
| [12_unet_capas_pp_adam.ipynb](sinteticos/notebooks/12_unet_capas_pp_adam.ipynb) | U-Net PP / Adam | Ejecutado |
| [13_unet_capas_dd_adamw_lbfgs.ipynb](sinteticos/notebooks/13_unet_capas_dd_adamw_lbfgs.ipynb) | U-Net DD + corrección / AdamW-LBFGS | Ejecutado |
| [14_unet_esfera_pp_adam.ipynb](sinteticos/notebooks/14_unet_esfera_pp_adam.ipynb) | U-Net PP / Adam | Ejecutado |
| [15_unet_esfera_dd_adamw_lbfgs.ipynb](sinteticos/notebooks/15_unet_esfera_dd_adamw_lbfgs.ipynb) | U-Net DD + corrección / AdamW-LBFGS | Ejecutado |
| [16_unet_capas_pp_huber_lbfgs.ipynb](sinteticos/notebooks/16_unet_capas_pp_huber_lbfgs.ipynb) | U-Net / HUBER-LBFGS | Ejecutado |
| [17_unet_capas_pp_wls_lbfgs.ipynb](sinteticos/notebooks/17_unet_capas_pp_wls_lbfgs.ipynb) | U-Net / WLS-LBFGS | Ejecutado |
| [18_unet_capas_dd_huber_lbfgs.ipynb](sinteticos/notebooks/18_unet_capas_dd_huber_lbfgs.ipynb) | U-Net / HUBER-LBFGS | Ejecutado |
| [19_unet_capas_dd_wls_lbfgs.ipynb](sinteticos/notebooks/19_unet_capas_dd_wls_lbfgs.ipynb) | U-Net / WLS-LBFGS | Ejecutado |
| [20_unet_esfera_pp_huber_lbfgs.ipynb](sinteticos/notebooks/20_unet_esfera_pp_huber_lbfgs.ipynb) | U-Net / HUBER-LBFGS | Ejecutado |
| [21_unet_esfera_pp_wls_lbfgs.ipynb](sinteticos/notebooks/21_unet_esfera_pp_wls_lbfgs.ipynb) | U-Net / WLS-LBFGS | Ejecutado |
| [22_unet_esfera_dd_huber_lbfgs.ipynb](sinteticos/notebooks/22_unet_esfera_dd_huber_lbfgs.ipynb) | U-Net / HUBER-LBFGS | Ejecutado |
| [23_unet_esfera_dd_wls_lbfgs.ipynb](sinteticos/notebooks/23_unet_esfera_dd_wls_lbfgs.ipynb) | U-Net / WLS-LBFGS | Ejecutado |
### `reales/notebooks/`

| Notebook | Metodología | Estado |
|---|---|---|
| [01_job827_huber_lbfgs.ipynb](reales/notebooks/01_job827_huber_lbfgs.ipynb) | Job 827 / U-Net / HUBER-LBFGS | Ejecutado |
| [02_job827_wls_lbfgs.ipynb](reales/notebooks/02_job827_wls_lbfgs.ipynb) | Job 827 / U-Net / WLS-LBFGS | Ejecutado |
| [03_job828_huber_lbfgs.ipynb](reales/notebooks/03_job828_huber_lbfgs.ipynb) | Job 828 / U-Net / HUBER-LBFGS | Ejecutado |
| [04_job828_wls_lbfgs.ipynb](reales/notebooks/04_job828_wls_lbfgs.ipynb) | Job 828 / U-Net / WLS-LBFGS | Ejecutado |
| [05_job829_huber_lbfgs.ipynb](reales/notebooks/05_job829_huber_lbfgs.ipynb) | Job 829 / U-Net / HUBER-LBFGS | Ejecutado |
| [06_job829_wls_lbfgs.ipynb](reales/notebooks/06_job829_wls_lbfgs.ipynb) | Job 829 / U-Net / WLS-LBFGS | Ejecutado |
| [07_job830_huber_lbfgs.ipynb](reales/notebooks/07_job830_huber_lbfgs.ipynb) | Job 830 / U-Net / HUBER-LBFGS | Ejecutado |
| [08_job830_wls_lbfgs.ipynb](reales/notebooks/08_job830_wls_lbfgs.ipynb) | Job 830 / U-Net / WLS-LBFGS | Ejecutado |
| [09_job843_huber_lbfgs.ipynb](reales/notebooks/09_job843_huber_lbfgs.ipynb) | Job 843 / U-Net / HUBER-LBFGS | Ejecutado |
| [10_job843_wls_lbfgs.ipynb](reales/notebooks/10_job843_wls_lbfgs.ipynb) | Job 843 / U-Net / WLS-LBFGS | Ejecutado |
| [11_job844_huber_lbfgs.ipynb](reales/notebooks/11_job844_huber_lbfgs.ipynb) | Job 844 / U-Net / HUBER-LBFGS | Ejecutado |
| [12_job844_wls_lbfgs.ipynb](reales/notebooks/12_job844_wls_lbfgs.ipynb) | Job 844 / U-Net / WLS-LBFGS | Ejecutado |
### `reales/procesamiento/`

| Notebook | Metodología | Estado |
|---|---|---|
| [01_procesamiento_v50_local.ipynb](reales/procesamiento/01_procesamiento_v50_local.ipynb) | Procesamiento V5.0 | Sin ejecutar |
| [02_procesamiento_v50_colab.ipynb](reales/procesamiento/02_procesamiento_v50_colab.ipynb) | Procesamiento V5.0 | Sin ejecutar |

## Integridad y alcance

Los notebooks conservan sus bytes originales. Los nombres de archivo se reorganizan por metodología. Los identificadores de ejecución y las rutas impresas en las salidas se mantienen para preservar la trazabilidad. No se reejecutó ninguna inversión. La licencia de cada componente se conserva donde existe; confirmar derechos de publicación de datos y software.
