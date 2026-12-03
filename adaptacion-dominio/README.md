# Adaptación de dominio en TRE 3D

Transferencia de parámetros neuronales entre problemas inversos sintéticos y levantamientos reales.

**Contenido:** 9 notebooks. 8 con todas las celdas de código ejecutadas y sin errores registrados; 0 sin ejecutar; 1 parcial. El estado no implica convergencia. Todas las salidas existentes permanecen intactas.

## Documentación

- [Monografía científica (PDF)](documentacion/Adaptacion_Dominio_TRE_3D.pdf) y [fuente LaTeX](documentacion/latex/main.tex).
- [Inventario y SHA-256 de notebooks](documentacion/INVENTARIO_EXPERIMENTOS.csv), [matriz metodológica](documentacion/MATRIZ_METODOLOGICA.csv), [configuraciones y métricas](documentacion/CONFIGURACIONES_EXPERIMENTOS.json).
- [Limitaciones y requisitos faltantes](documentacion/LIMITACIONES.md).

## Estructura

```text
adaptacion-dominio/
├── README.md
├── documentacion/    # monografía, LaTeX, inventario y matrices
├── sinteticos/      # notebooks, DC_torch, GPU_ADERT, inversión, geometrías
├── reales/          # notebooks, datos, backend
├── validaciones/    # pruebas CPU
├── CASOS_SINTETICOS.json
└── MANIFEST_SHA256.txt
```

## Instalación y ejecución

1. Usar un entorno aislado. El entorno e2e registrado: Python 3.12.4, PyTorch 2.4.0+cu121, NumPy 1.26.4, SciPy 1.17.1, SimPEG 0.18.1 y discretize 0.10.0 **modificados**, pymatsolver 0.4.0. Consultar `sinteticos/environment-e2e.txt` y `reales/environment-e2e.txt`. No instalar dctorch encima de e2e. La configuración CPU Windows está en `sinteticos/environment-windows.yml` y `sinteticos/setup_windows_cpu.ps1`; no es equivalente al backend CUDA.
2. Revisar `sinteticos/DC_torch/README.md` y `sinteticos/GPU_ADERT/README.md`. Los instaladores de parches modifican paquetes en el entorno; usar copia/entorno aislado, revisar sus comprobaciones y hacer respaldo. No se han instalado en esta entrega.
3. Abrir Jupyter/VS Code desde `sinteticos/` para sus notebooks, y desde `reales/` para campo. Ejecutar primero las celdas de configuración y preflight del notebook elegido. No mezclar las dos ramas en el mismo kernel sin reiniciarlo. Las carpetas `results/` se generan al ejecutar y se excluyen de Git por defecto.
4. Validar el contenido sin inversión: `python validaciones/verificar_notebooks.py`. Las pruebas ligeras requieren numpy, scipy, torch, pandas, nbformat y Pillow: `python validaciones/validar_integracion_cpu.py` y `python validaciones/validar_parametrizaciones_cpu.py`. Los casos ausentes se señalan con SKIP. Ver los JSON de reejecución en la raíz.
5. Para compilar el PDF: desde `documentacion/latex/`, ejecutar `xelatex -interaction=nonstopmode -halt-on-error main.tex` dos veces (TeX Live con fontspec, amsmath, booktabs, longtable, hyperref y TikZ; fuentes Noto Serif, Lato y DejaVu Sans Mono); copiar `main.pdf` al nombre indicado arriba.

Ejecutar 01 fuente Huber antes de 07; 03 fuente WLS antes de 08. Los controles 02 y 04 son inversiones desde cero. Ejecutar 05 antes de 06 si se desea reutilizar su fuente. Los identificadores internos de resultados se mantienen y no se renombran. Para adaptación real, recuperar los cuatro XYZ y coordenadas exactas del protocolo; no reemplazarlos por V5.0.

## Inventario

### `sinteticos/notebooks/`

| Notebook | Metodología | Estado |
|---|---|---|
| [01_fuente_unet_capas_dd_huber_lbfgs.ipynb](sinteticos/notebooks/01_fuente_unet_capas_dd_huber_lbfgs.ipynb) | U-Net DD / Huber-LBFGS | Ejecutado |
| [02_control_unet_esfera_dd_huber_lbfgs.ipynb](sinteticos/notebooks/02_control_unet_esfera_dd_huber_lbfgs.ipynb) | U-Net DD / Huber-LBFGS | Ejecutado |
| [03_fuente_unet_capas_dd_wls_lbfgs.ipynb](sinteticos/notebooks/03_fuente_unet_capas_dd_wls_lbfgs.ipynb) | U-Net DD / WLS-LBFGS | Ejecutado |
| [04_control_unet_esfera_dd_wls_lbfgs.ipynb](sinteticos/notebooks/04_control_unet_esfera_dd_wls_lbfgs.ipynb) | U-Net DD / WLS-LBFGS | Ejecutado |
| [05_transferencia_conjunta_completa.ipynb](sinteticos/notebooks/05_transferencia_conjunta_completa.ipynb) | U-Net + corrección / AdamW-LBFGS / 600 | Ejecutado |
| [06_transferencia_conjunta_reducida.ipynb](sinteticos/notebooks/06_transferencia_conjunta_reducida.ipynb) | U-Net + corrección / AdamW-LBFGS / 300 | Ejecutado |
| [07_transferencia_capas_esfera_dd_huber_lbfgs.ipynb](sinteticos/notebooks/07_transferencia_capas_esfera_dd_huber_lbfgs.ipynb) | U-Net DD / Huber-LBFGS | Ejecutado |
| [08_transferencia_capas_esfera_dd_wls_lbfgs.ipynb](sinteticos/notebooks/08_transferencia_capas_esfera_dd_wls_lbfgs.ipynb) | U-Net DD / WLS-LBFGS | Ejecutado |
### `reales/notebooks/`

| Notebook | Metodología | Estado |
|---|---|---|
| [01_transferencia_real_827_a_828_829_830.ipynb](reales/notebooks/01_transferencia_real_827_a_828_829_830.ipynb) | U-Net / WLS / Adam / fine-tuning | Parcial / KeyboardInterrupt |

## Integridad y alcance

Los notebooks conservan sus bytes originales. Los nombres de archivo se reorganizan por metodología. Los identificadores de ejecución y las rutas impresas en las salidas se mantienen para preservar la trazabilidad. No se reejecutó ninguna inversión. La licencia de cada componente se conserva donde existe; confirmar derechos de publicación de datos y software.
