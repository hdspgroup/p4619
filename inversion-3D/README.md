# Inversión 3D de resistividad eléctrica (TRE)

Código y experimentos de modelamiento e inversión diferenciable de resistividad eléctrica tridimensional. Incluye **todos los notebooks de trabajo contenidos en el paquete fuente**, salvo el notebook de diagnóstico 11, excluido expresamente. Las **salidas ejecutadas de los notebooks** (tablas, métricas, gráficas y registros) se conservan como evidencia histórica de las pruebas. Los archivos externos de resultados y pesos grandes permanecen excluidos.

## Contenido

- `notebooks/`: **43 notebooks**, agrupados en experimentos principales (13), experimentos GPU complementarios (2), benchmarks (7), referencia (1) y versiones recuperadas (20). Incluye pruebas de modelamiento, validación de gradientes, geometrías serpentinas, inversiones sintéticas y Jobs 827–830.
- `datos/`: archivos XYZ ABMN y CSV de electrodos de los cuatro Jobs, junto con el consolidado y su resumen.
- `backend/DC_torch/`: fuentes Python originales de los operadores modificados de SimPEG/discretize y solvers.
- `backend/GPU_ERT/`: parches de CUDA, tests, benchmark y documentación técnica; **no** se incluyen backups.
- `operators/`, `inversion/`, `reference_serpentine/`: implementaciones auxiliares, pérdidas, métricas y geometrías sintéticas.
- `benchmarks/`, `tests/`: utilidades y pruebas del operador.
- `docs/`: inventario y notas de reproducibilidad.

## Instalación reproducible (Windows, GPU CUDA)

Requisitos: Conda, Python 3.10, una GPU NVIDIA compatible con PyTorch CUDA 12.8, y espacio suficiente para instalar dependencias. El entorno que pasó los smoke tests tenía SimPEG 0.18.1, discretize 0.10.0 y PyTorch 2.10.0+cu128. Una tarjeta distinta puede requerir verificar su compatibilidad CUDA.

En PowerShell, desde `inversion-3D/`:

```powershell
.\setup_windows.ps1
conda activate ert3d
python install_backend.py --install
python verify_package.py
jupyter lab
```

`install_backend.py` instala los **19 archivos modificados** en el entorno activo, verifica GPU y ejecuta `check`, `smoke` y validación numérica CPU–GPU. Efectúa respaldo y rollback si algo falla; **no** uses el instalador histórico de otro entorno. Para revisar antes: `python install_backend.py --check`.

Los notebooks principales de inversión trabajan con datos reales en `datos/Job-827` a `Job-830`. **Primero** ejecutar `RUN_MODE = "prepare"`, luego `"smoke"`, después `"full"` por Job. `full` puede durar horas y consumir GPU/RAM: no ejecutar los cuatro simultáneamente.

## Reproducibilidad y límites

- La estructura, fuentes y notebooks pueden comprobarse sin GPU mediante `python verify_package.py`.
- Se revisó la sintaxis y **se restauraron las salidas de Jupyter desde los archivos originales** cuando existían; no se reejecutaron todas las inversiones ni los benchmarks. Las salidas son registros de ejecuciones previas y no prueban reproducibilidad en un equipo nuevo. Los notebooks experimentales pueden necesitar memoria y tiempo superiores a los Jobs reales.
- No están incluidos los crudos de adquisición originales (IV/Q/KML) si no se encontraban en el ZIP fuente. Sí están los ABMN procesados necesarios para las inversiones reales.
- Las figuras incrustadas en notebooks están preservadas; los gráficos exportados y los pesos se regeneran localmente; el directorio `results/` se ignora por Git.
- El proyecto incorpora componentes modificados de SimPEG/discretize. Verificar derechos, atribución y licencias de terceros antes de la publicación; la licencia heredada contiene un marcador provisional de autoría.
- Los CSV de electrodos conservan coordenadas geográficas/proyectadas reales. Confirmar que se autoriza su publicación.

Consulta `docs/INVENTARIO.md` y `docs/VERIFICACION.md` para trazabilidad de archivos y validación.

### Resultados guardados en los notebooks

Se restauraron **740 salidas en 35 notebooks**, incluyendo **230 figuras PNG incrustadas**, sin volver a ejecutar los experimentos. Los resultados son históricos y pueden incluir ejecuciones parciales, advertencias o errores originales. Los textos de rutas personales y nombres anteriores fueron normalizados; las imágenes originales se conservan sin alterar los píxeles. Consulta `docs/SALIDAS_GUARDADAS.md` para el inventario detallado.
