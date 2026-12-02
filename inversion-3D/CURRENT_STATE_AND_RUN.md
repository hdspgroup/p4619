# ADERT 3D — ESTADO ACTUAL DEL PROYECTO

Fecha de consolidación: 2026-09-15

Este ZIP parte del proyecto completo actualizado y agrega el trabajo actual de
Linux, los notebooks physics-guided y el backend experimental `GPU_ADERT`.

## 1. Lo que se conserva

Se conserva el proyecto base completo:

- `DC_torch/`: código ADERT / SimPEG modificado original del proyecto.
- `inversion/`: pérdidas, métricas, regularización y utilidades de inversión.
- `operators/`: operadores desarrollados para las comparaciones.
- `benchmarks/operator_comparison/`: benchmarks ADERT vs FV.
- `reference_serpentine/`: scripts de referencia.
- `results/` y demás resultados que ya estaban en el proyecto actualizado.
- notebooks 01–05.
- notebooks 06/07 CPU y fallback híbrido.

No se incluyen `__pycache__`, `.pyc` ni `.ipynb_checkpoints`, porque son
archivos generados y no forman parte del código científico.

## 2. Stack Linux e2e confirmado

La máquina Linux donde se está trabajando tiene:

- Python 3.12.4
- NumPy 1.26.4
- SciPy 1.17.1
- Matplotlib 3.9.1
- SimPEG 0.18.1
- discretize 0.10.0
- empymod 2.3.1
- pymatsolver 0.4.0
- PyTorch 2.4.0+cu121
- CUDA disponible
- GPU NVIDIA GeForce RTX 4090
- utm 0.7.0

La instalación base ADERT en `e2e` ya fue comprobada con:

- `Simulation3DNodal`: PASS
- `SuperLUBatch` forward: PASS
- `SuperLUBatch` backward: PASS
- CUDA PyTorch: PASS

## 3. Notebooks principales

### Referencia / desarrollo previo

- `01_compare_3d_torch_vs_vanilla.ipynb`
- `02_compare_serpentine_pole_pole_96.ipynb`
- `03_tensor_inversion_3d.ipynb`
- `04_tensor_inversion_3d_layered_model.ipynb`
- `05_tensor_inversion_3d_layered_block_model_aggressive_lr.ipynb`

### Physics-guided CPU

- `06_physics_guided_coordinate_neural_field_layered_random_weights_decay.ipynb`
- `07_physics_guided_coordinate_neural_field_layered_sphere_random_weights_decay.ipynb`

Estos mantienen:

- inicialización Xavier/Glorot aleatoria;
- seed 20260915 solo para reproducibilidad;
- sin modelo geofísico inicial impuesto;
- `ExponentialLR` progresivo después de cada actualización.

### Fallback híbrido Linux

- `06_physics_guided_coordinate_neural_field_layered_linux_e2e_hybrid_gpu_decay.ipynb`
- `07_physics_guided_coordinate_neural_field_layered_sphere_linux_e2e_hybrid_gpu_decay.ipynb`

En el modo híbrido:

- MLP / positional encoding: GPU;
- ADERT / SuperLU: CPU.

El import de `Circle` faltante en 07 está corregido en este ZIP.

### GPU_ADERT completo — versión auditada

- `06_GPU_ADERT_coordinate_neural_field_layered_decay_FULL_AUDITED.ipynb`
- `07_GPU_ADERT_coordinate_neural_field_layered_sphere_decay_FULL_AUDITED.ipynb`

En estos notebooks, la primera celda de código crea y valida explícitamente el
core geométrico necesario para evitar dependencias ocultas entre celdas.

El backend GPU está en:

`GPU_ADERT/`

## 4. GPU_ADERT

`GPU_ADERT` intenta mantener en CUDA el camino dependiente del modelo:

m -> rho/sigma -> A(sigma) -> PCG GPU -> campos -> dpred -> loss
-> PCG adjunto GPU -> gradientes -> MLP.

Los objetos geométricos fijos pueden construirse inicialmente en CPU y
subirse/cachearse después en GPU. No son parámetros de inversión.

### Instalar el overlay GPU

En Linux:

```bash
conda activate e2e
cd ~/Downloads/ADERT_3D_Original_Forward_Windows

python GPU_ADERT/install_gpu_adert.py
```

El instalador hace backup y rollback automático si falla.

### Validación científica obligatoria

Después de instalar:

```bash
python GPU_ADERT/validate_gpu_adert.py
```

No usar los notebooks GPU para resultados científicos hasta obtener:

```text
VALIDATION              : PASS
```

### Benchmark del tamaño real 06/07

```bash
python GPU_ADERT/benchmark_full_50x50x10.py
```

Caso:

- 50 x 50 x 10 = 25,000 celdas;
- 96 electrodos;
- 96 fuentes Pole;
- 95 receptores por fuente;
- 9,120 datos.

## 5. Estado científico

La ruta CPU/SuperLU continúa siendo la referencia numérica.

El backend GPU no cambia la física DC. Cambia el backend del solve lineal y su
adjunto, por lo que debe compararse contra CPU/SuperLU antes de usarse como
resultado definitivo.

Las pruebas suministradas comparan:

- forward relativo L2;
- gradiente relativo L2;
- coseno entre gradientes;
- diferencia finita direccional;
- residual PCG forward;
- residual PCG adjunto.

## 6. Orden recomendado

Para continuar en la RTX 4090:

1. Activar `e2e`.
2. Instalar `GPU_ADERT`.
3. Ejecutar `GPU_ADERT/validate_gpu_adert.py`.
4. Si da `PASS`, ejecutar primero el 06 GPU auditado.
5. Después ejecutar el 07 GPU auditado.
6. Ejecutar el benchmark completo para medir aceleración real.
7. Conservar CPU/SuperLU como referencia de control.

## 7. Corrección Linux GPU_ADERT v5

El smoke test anterior detectó un problema de **orden de importación** en un
proceso Python fresco:

```text
discretize -> matrix_utils -> SimPEG.config -> SimPEG.__init__
-> discretize.tests -> discretize.utils parcialmente inicializado
```

El rollback automático restauró correctamente la instalación anterior.

GPU_ADERT v5 corrige esto imponiendo en todos los entry points:

```python
import SimPEG
from SimPEG import maps

from discretize import TensorMesh
```

es decir, `SimPEG` se inicializa antes que `discretize`.

La corrección está aplicada a:

- `smoke_gpu_adert.py`
- `validate_gpu_adert.py`
- `benchmark_full_50x50x10.py`

Los notebooks 06/07 GPU ya usaban el orden correcto.

Para instalar v5:

```bash
conda activate e2e
cd ~/Downloads/ADERT_3D_Original_Forward_Windows
python GPU_ADERT/install_gpu_adert.py
```


## 8. Corrección GPU_ADERT v6: geometría fija SciPy antes del modelo Torch

El smoke test v5 superó:

- import-order bootstrap;
- auditoría de instalación;
- PCG CUDA directo 2x2.

Después falló antes del ensamblaje del PDE 3D porque la versión modificada de
`discretize` usa un estado thread-local (`scipy` / `torch`) que cambia a
`torch` cuando `mkvc` recibe un tensor Torch. Si `mesh.aveE2CC` todavía no
estaba cacheado, `av()` y `speye()` devolvían tensores sparse Torch, mientras
`kron3()` seguía llamando `scipy.sparse.kron`, generando el error:

`TypeError: can't convert Sparse layout tensor to numpy`

GPU_ADERT v6 corrige esto sin modificar el árbol fuente `DC_torch/`.

`Simulation3DNodal` ahora materializa una sola vez la geometría fija con el
framework explícitamente en SciPy:

- `mesh.aveE2CC`
- `mesh.nodal_gradient`
- `mesh.average_node_to_face`
- `mesh.average_cell_to_face`
- `mesh.project_face_to_boundary_face`

Después restaura el framework anterior. Los operadores fijos SciPy se suben y
cachean en CUDA mediante el bridge GPU_ADERT ya existente. Las variables
dependientes del modelo continúan en Torch/CUDA.

El smoke test v6 también fuerza deliberadamente el framework a `torch` antes
de crear `Simulation3DNodal` para comprobar que esta regresión quedó cerrada.


## 9. Corrección GPU_ADERT v7: doble control SciPy/Torch

El smoke test v6 confirmó que:

- CUDA y PyTorch funcionan;
- el PCG GPU forward/backward directo funciona;
- el import-order bootstrap funciona;
- el instalador y rollback funcionan.

El fallo v6 apareció al precalcular `mesh.nodal_gradient`. La versión ADERT de
`discretize` controla el backend mediante dos mecanismos independientes:

1. `matrix_utils.set_framework("scipy" / "torch")`
2. `SimpegConfig().torch_is_active`

V6 solo forzaba el primero a SciPy. Por eso `nodal_gradient` seguía entrando en
su rama Torch y ejecutaba `G.indices()` sobre una matriz SciPy, produciendo:

`TypeError: 'numpy.ndarray' object is not callable`

V7 pone temporalmente ambos controles en modo CPU/SciPy para construir
exclusivamente la geometría fija:

```python
cfg.torch_is_active = False
set_framework("scipy")
```

y restaura los dos valores originales inmediatamente después. El mismo guard se
aplica a `setBC()`.

La ruta dependiente del modelo permanece en Torch/CUDA.
