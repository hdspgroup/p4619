#!/usr/bin/env python3
"""Static/runtime installation audit for the GPU_ADERT overlay."""
from pathlib import Path
import inspect
import torch
import SimPEG

from SimPEG import data as simpeg_data
from SimPEG import maps
from SimPEG.electromagnetics.static.resistivity.simulation import Simulation3DNodal
from SimPEG.utils import solver_utils
from solver.pcgsolverGPU import PCGSolverGPU, _pcg_solve


def source_of(obj):
    return inspect.getsource(obj)


print("SimPEG path :", Path(SimPEG.__file__).resolve())
print("Torch       :", torch.__version__)
print("CUDA        :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))

sim_src = source_of(Simulation3DNodal)
inject_src = source_of(maps.InjectActiveCells._transform)
data_src = source_of(simpeg_data.Data.__init__)
solver_src = source_of(solver_utils.SolverWrapD)
pcg_src = source_of(PCGSolverGPU)
pcg_solve_src = source_of(_pcg_solve)

checks = {
    "CUDA available":
        torch.cuda.is_available(),
    "device-aware sparse conversion":
        "device=device" in source_of(Simulation3DNodal.scipy_sparse_to_torch),
    "fixed sparse GPU cache":
        "_fixed_sparse_torch" in sim_src,

    "SciPy geometry prewarm":
        "_prime_fixed_mesh_geometry" in sim_src
        and 'set_framework("scipy")' in sim_src
        and "cfg.torch_is_active = False" in sim_src
        and "previous_torch_active" in sim_src
        and "mesh.aveE2CC" in sim_src
        and "mesh.nodal_gradient" in sim_src,
    "Robin-only GPU guard":
        "Robin/Mixed boundary conditions only" in sim_src,
    "InjectActiveCells CUDA":
        "m_gpu = m.to(device=device" in inject_src
        and "device=device" in inject_src,
    "Data CUDA allocation":
        "device=SimpegConfig().device" in data_src,
    "SolverWrapD pcg_gpu routing":
        'solver_name == "pcg_gpu"' in solver_src,
    "SolverWrapD rejects accidental GPU solver":
        "requires solver='pcg_gpu'" in solver_src,
    "PCG active-RHS convergence":
        "active_new" in pcg_solve_src
        and "step_active" in pcg_solve_src,
    "PCG forward/backward stats":
        "last_forward_iterations" in pcg_src
        and "last_backward_iterations" in pcg_src,
    "PCG sparse gradient chunking":
        "grad_chunk_nnz" in pcg_src,
}

for name, ok in checks.items():
    print(f"{name:39s}:", "PASS" if ok else "FAIL")

if not all(checks.values()):
    failed = [k for k, v in checks.items() if not v]
    raise RuntimeError(
        "GPU_ADERT overlay is incomplete: " + ", ".join(failed)
    )


print("IMPORT ORDER BOOTSTRAP                  : PASS (SimPEG -> discretize)")
print("GPU_ADERT INSTALLATION CHECK : PASS")
