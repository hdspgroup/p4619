# GPU_ADERT — 3-D DC resistivity CUDA overlay

`GPU_ADERT` completes and hardens the CUDA route of the PyTorch-modified
ADERT 3-D stack while leaving the project source tree `DC_torch/` untouched.
The overlay is installed only into the active Linux conda environment `e2e`.

The original ADERT repository already contained an experimental differentiable
GPU PCG solver. This overlay completes the device plumbing required by the 3-D
nodal DC path, strengthens the multi-RHS PCG implementation, and adds explicit
scientific CPU-vs-GPU validation.

## What is actually on CUDA

With:

```python
cfg = SimpegConfig()
cfg.torch_is_active = True
cfg.device = "cuda:0"
cfg.dtype = torch.float64
cfg.solver = "pcg_gpu"
```

the **model-dependent forward/backward path** is intended to remain on CUDA:

`MLP -> m=log(rho) -> rho/sigma -> sparse A(sigma) -> GPU PCG -> fields -> receiver projection -> dpred -> loss -> adjoint GPU PCG -> gradients -> MLP`.

Mesh/electrode geometry and some fixed SciPy interpolation structures are built
initially on CPU because they are not optimization variables. The required fixed
sparse operators are then uploaded/cached on CUDA. This does not break
differentiation with respect to the resistivity model or neural-network weights.

## Overlay changes

- `Simulation3DNodal.scipy_sparse_to_torch`: device-aware sparse conversion.
- Nodal-gradient and Robin fixed sparse operators: cached on the configured GPU.
- `InjectActiveCells`: projection, active model and inactive values use the configured device.
- `Data`: Torch predicted-data storage uses the configured device.
- `SolverWrapD`: explicit `pcg_gpu` CUDA routing; accidental GPU+SuperLU is rejected.
- `PCGSolverGPU`:
  - Jacobi-preconditioned multi-RHS CG on CUDA;
  - implicit adjoint solve in `backward`;
  - converged RHS columns are frozen at residual checkpoints;
  - invalid search directions are frozen until a checkpoint and then rejected if still unconverged;
  - non-finite/SPD-breakdown checks;
  - independent forward/backward iteration and residual statistics;
  - chunked sparse `dL/dA` evaluation to control VRAM.
- Current GPU route is deliberately restricted to **Robin/Mixed** boundary conditions.

## Install on the Linux RTX machine

Put this folder inside:

`~/Downloads/ADERT_3D_Original_Forward_Windows/GPU_ADERT`

Then run:

```bash
conda activate e2e
cd ~/Downloads/ADERT_3D_Original_Forward_Windows
python GPU_ADERT/install_gpu_adert.py
```

The installer is **transactional**. It:

1. backs up the installed ADERT modules;
2. applies the GPU overlay;
3. runs a fresh-process installation audit;
4. runs a real 3-D `Simulation3DNodal` CUDA forward/backward smoke test;
5. automatically restores the previous installed files if any post-patch step fails.

## Scientific validation gate

After installation:

```bash
python GPU_ADERT/validate_gpu_adert.py
```

This compares CUDA/PCG with CPU/SuperLU for two 3-D models and checks:

- forward relative L2;
- gradient relative L2;
- gradient cosine;
- directional finite difference;
- forward and adjoint PCG convergence;
- CUDA residency of predicted data and model gradients.

Do **not** use the GPU notebooks for scientific comparisons until it prints:

```text
VALIDATION              : PASS
```

## Full 06/07-size benchmark

```bash
python GPU_ADERT/benchmark_full_50x50x10.py
```

The benchmark now matches the main 06/07 size:

- `50 x 50 x 10 = 25,000` active cells;
- `96` electrodes;
- `96` pole sources x `95` receivers;
- `9,120` voltage data.

It reports CPU/SuperLU time, GPU/PCG time, speedup, forward error, gradient
error, and separate forward/backward PCG diagnostics.

**Important:** an RTX 4090 has excellent general CUDA throughput but relatively
weak FP64 throughput compared with datacenter GPUs. Speedup must therefore be
measured rather than assumed.

## GPU notebooks

- `notebooks/06_GPU_ADERT_coordinate_neural_field_layered_decay.ipynb`
- `notebooks/07_GPU_ADERT_coordinate_neural_field_layered_sphere_decay.ipynb`

Both notebooks:

- use random Xavier/Glorot initialization;
- do not impose a geophysical starting model;
- use progressive `ExponentialLR` decay after every optimizer update;
- keep the neural field and the model-dependent ADERT forward/adjoint path on CUDA;
- run a theta0 CUDA forward/backward gate before training;
- verify PCG tolerance on every inversion iteration;
- log forward/backward PCG iterations and residuals.

A previous theta0-cell bug in which the graph was deleted before `loss0.backward()`
has been corrected.

## Restore the previous ADERT installation

```bash
python GPU_ADERT/uninstall_gpu_adert.py
```

Only a successfully installed overlay becomes the `LATEST_BACKUP.txt` uninstall
target, so a failed transactional installation does not replace the last valid
backup pointer.

## Numerical policy

CPU ADERT/SuperLU remains the numerical reference. `GPU_ADERT` is a backend
change, not a change in DC physics.

Default inversion PCG tolerance: `1e-8`.

Scientific validation PCG tolerance: `1e-10`.

The supplied validation must pass on the actual Linux/RTX machine before the GPU
results are treated as scientifically equivalent to the CPU reference.

## Notebook execution hardening — v4

The 06/07 notebooks now initialize the complete fixed core problem in the
**first code cell**: topography, survey, TensorMesh, active cells, cell centers
and true model. Sections 2–5 are diagnostics rather than hidden prerequisites.

This removes the previous `active_centers` / `mesh` / `active_cells` dependency
failure when a later model cell is executed after only the imports cell.

Both notebooks were audited for:

- Python syntax in every code cell;
- sequential top-level name dependencies;
- geometry/model invariants;
- GPU_ADERT forward/backward PCG diagnostics;
- theta0 `backward()` before graph cleanup;
- plotting imports including `Circle`.

## Linux import-order bootstrap

The ADERT-modified `discretize/utils/matrix_utils.py` imports
`SimPEG.config` during `discretize` initialization. In a **fresh Python
process**, importing `discretize` before `SimPEG` can therefore create a
circular import:

```text
discretize -> matrix_utils -> SimPEG.config -> SimPEG.__init__
-> discretize.tests -> discretize.utils (partially initialized)
```

All GPU_ADERT entry-point scripts now explicitly use this safe order:

```python
import SimPEG
from SimPEG import maps

from discretize import TensorMesh
from discretize.utils import active_from_xyz, mkvc
```

The GPU notebooks already used this order. This is an initialization-order
compatibility requirement of the modified ADERT stack; it does not change the
DC physics or autograd path.

## Geometry-framework prewarm — v6

A Linux smoke test exposed a second ADERT-specific interaction.  The modified
`discretize.utils.matrix_utils.mkvc` changes a thread-local sparse framework to
`torch` whenever it receives a `torch.Tensor`.  Later, a previously uncached
mesh operator such as `mesh.aveE2CC` could then be assembled from Torch sparse
`av(...)` / `speye(...)`, while `kron3(...)` still invokes
`scipy.sparse.kron`.  The mixed backend fails before the PDE matrix is formed.

GPU_ADERT v6 fixes this without changing `DC_torch/` or the DC equations:
`Simulation3DNodal` materializes all fixed geometry operators once with the
framework explicitly set to SciPy:

- `mesh.aveE2CC`
- `mesh.nodal_gradient`
- `mesh.average_node_to_face`
- `mesh.average_cell_to_face`
- `mesh.project_face_to_boundary_face`

The previous framework is restored immediately afterwards.  Model-dependent
quantities (`rho`, `sigma`, `MeSigma`, `A`, fields, data and adjoint gradients)
remain on Torch/CUDA.  The fixed SciPy geometry is uploaded/cached on CUDA by
the existing GPU_ADERT conversion path.

## Dual-switch geometry guard — v7

The v6 runtime test exposed that ADERT's modified `discretize` does not use
only the thread-local sparse framework. `mesh.nodal_gradient` also branches on
`SimpegConfig().torch_is_active`.

Therefore a fixed operator could be built as SciPy while the nodal-gradient
code still entered its Torch branch and called:

```python
G.indices()
```

on a SciPy sparse matrix, where `.indices` is an ndarray attribute rather than
the PyTorch sparse method.

GPU_ADERT v7 now temporarily sets **both** controls to CPU/SciPy while
materializing fixed geometry:

```python
cfg.torch_is_active = False
set_framework("scipy")
```

and restores both original values immediately afterwards. The same guard is
used around Robin `setBC()`.

This does not move any model-dependent calculation back to CPU. Fixed geometry
is constructed once in SciPy and the existing GPU_ADERT path uploads/caches it
on CUDA for the forward and adjoint solve.
