#!/usr/bin/env python3
"""
GPU_ADERT CUDA smoke test.

Checks:
1) raw differentiable GPU PCG;
2) genuine 3-D Simulation3DNodal forward;
3) receiver projection and Data allocation on CUDA;
4) backward all the way to m=log(rho).
"""
import numpy as np
import torch

# IMPORTANT: ADERT-modified discretize imports SimPEG.config during
# initialization. Import SimPEG first to avoid a circular import in
# a fresh Python process.
import SimPEG
from SimPEG import maps
from discretize import TensorMesh
from discretize.utils.matrix_utils import get_framework, set_framework
from SimPEG.config import SimpegConfig
from SimPEG.electromagnetics.static import resistivity as dc
from solver.pcgsolverGPU import PCGSolverGPU, _pcg_solve


def configure_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    cfg = SimpegConfig()
    cfg.torch_is_active = True
    cfg.device = "cuda:0"
    cfg.dtype = torch.float64
    cfg.solver = "pcg_gpu"

    PCGSolverGPU.tol = 1e-10
    PCGSolverGPU.maxiter = 5000
    PCGSolverGPU.check_every = 2
    PCGSolverGPU.raise_on_nonconvergence = True
    _pcg_solve.verbose = False


def raw_solver_test():
    device = torch.device("cuda:0")

    idx = torch.tensor(
        [[0, 0, 1, 1], [0, 1, 0, 1]],
        dtype=torch.long,
        device=device,
    )
    vals = torch.tensor(
        [4.0, -1.0, -1.0, 3.0],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    A = torch.sparse_coo_tensor(
        idx,
        vals,
        (2, 2),
        device=device,
    ).coalesce()
    B = torch.tensor(
        [[1.0], [2.0]],
        dtype=torch.float64,
        device=device,
    )

    X = PCGSolverGPU.apply(A, B)
    loss = (X ** 2).sum()
    loss.backward()

    if vals.grad is None:
        raise RuntimeError("Raw GPU PCG backward produced no gradient.")
    if not vals.grad.is_cuda:
        raise RuntimeError("Raw GPU PCG gradient is not on CUDA.")
    if not torch.isfinite(vals.grad).all():
        raise RuntimeError("Raw GPU PCG gradient is non-finite.")

    residual = (
        torch.linalg.vector_norm(
            torch.sparse.mm(A.detach(), X.detach()) - B
        )
        / torch.linalg.vector_norm(B)
    )

    if float(residual) > 1e-9:
        raise RuntimeError(
            f"Raw GPU PCG residual too large: {float(residual):.3e}"
        )

    print("RAW GPU PCG forward/backward : PASS")
    print("  residual                   :", float(residual))


def build_tiny_ert_problem():
    mesh = TensorMesh(
        [np.ones(4), np.ones(4), np.ones(3)],
        origin=np.r_[-2.0, -2.0, -3.0],
    )

    active = np.ones(mesh.nC, dtype=bool)

    electrodes = np.array(
        [
            [-1.5, -1.5, 0.0],
            [ 0.0, -1.5, 0.0],
            [ 1.5, -1.5, 0.0],
            [-1.5,  1.5, 0.0],
            [ 1.5,  1.5, 0.0],
        ],
        dtype=float,
    )

    source_list = []

    for ia in range(electrodes.shape[0]):
        rx_locations = np.delete(electrodes, ia, axis=0)
        rx = dc.receivers.Pole(
            locations=rx_locations,
            data_type="volt",
        )
        src = dc.sources.Pole(
            receiver_list=[rx],
            location=electrodes[ia],
        )
        source_list.append(src)

    survey = dc.survey.Survey(
        source_list,
        survey_type="pole-pole",
    )

    z = mesh.cell_centers[:, 2]
    rho = np.where(
        z >= -1.0,
        800.0,
        np.where(z >= -2.0, 350.0, 150.0),
    )
    m_np = np.log(rho).astype(np.float64)

    def rho_map():
        return (
            maps.InjectActiveCells(mesh, active, 1e8)
            * maps.ExpMap(nP=int(active.sum()))
        )

    return mesh, survey, m_np, rho_map



def geometry_framework_regression_test():
    """
    Reproduce the exact failure mode seen on Linux:
    force ADERT's matrix_utils framework to ``torch`` before the simulation is
    created. Simulation3DNodal must still build fixed geometry as SciPy.
    """
    previous = get_framework()

    try:
        set_framework("torch")

        mesh, survey, m_np, rho_map = build_tiny_ert_problem()

        sim = dc.simulation.Simulation3DNodal(
            mesh,
            survey=survey,
            rhoMap=rho_map(),
            bc_type="Robin",
        )

        # Fixed geometry must remain SciPy-backed even though the caller
        # deliberately entered with the framework set to Torch.
        ave = mesh.aveE2CC
        grad = mesh.nodal_gradient

        if isinstance(ave, torch.Tensor):
            raise RuntimeError(
                "Geometry prewarm failed: mesh.aveE2CC is a Torch tensor."
            )

        if isinstance(grad, torch.Tensor):
            raise RuntimeError(
                "Geometry prewarm failed: mesh.nodal_gradient is a Torch tensor."
            )

        # GPU mode must be restored after the temporary SciPy construction.
        if not SimpegConfig().torch_is_active:
            raise RuntimeError(
                "Geometry prewarm failed to restore torch_is_active=True."
            )

        if get_framework() != "torch":
            raise RuntimeError(
                "Geometry prewarm failed to restore the caller's Torch framework."
            )

        print("GEOMETRY SCIPY MODE PREWARM   : PASS")

    finally:
        set_framework(previous)



def full_adert_test():
    mesh, survey, m_np, rho_map = build_tiny_ert_problem()

    sim = dc.simulation.Simulation3DNodal(
        mesh,
        survey=survey,
        rhoMap=rho_map(),
        bc_type="Robin",
    )

    m = torch.tensor(
        m_np,
        dtype=torch.float64,
        device="cuda:0",
        requires_grad=True,
    )

    d = sim.dpred(m)

    if not isinstance(d, torch.Tensor):
        raise RuntimeError(
            f"Simulation3DNodal returned {type(d)}, expected torch.Tensor."
        )
    if not d.is_cuda:
        raise RuntimeError("Simulation3DNodal predicted data are not on CUDA.")
    if not d.requires_grad:
        raise RuntimeError("Simulation3DNodal predicted data lost autograd.")
    if not torch.isfinite(d).all():
        raise RuntimeError("Simulation3DNodal predicted data are non-finite.")

    forward_iters = PCGSolverGPU.last_forward_iterations
    forward_res = PCGSolverGPU.last_forward_relative_residual

    weights = torch.linspace(
        0.7,
        1.3,
        d.numel(),
        device=d.device,
        dtype=d.dtype,
    )
    loss = torch.dot(d.reshape(-1), weights) / d.numel()
    loss.backward()

    if m.grad is None:
        raise RuntimeError("Full GPU_ADERT backward produced no gradient w.r.t. m.")
    if not m.grad.is_cuda:
        raise RuntimeError("Full GPU_ADERT model gradient is not on CUDA.")
    if not torch.isfinite(m.grad).all():
        raise RuntimeError("Full GPU_ADERT model gradient is non-finite.")
    if float(torch.linalg.vector_norm(m.grad)) == 0.0:
        raise RuntimeError("Full GPU_ADERT model gradient is identically zero.")

    backward_iters = PCGSolverGPU.last_backward_iterations
    backward_res = PCGSolverGPU.last_backward_relative_residual

    if forward_res is None or forward_res > PCGSolverGPU.tol:
        raise RuntimeError("Full GPU_ADERT forward PCG did not meet tolerance.")
    if backward_res is None or backward_res > PCGSolverGPU.tol:
        raise RuntimeError("Full GPU_ADERT adjoint PCG did not meet tolerance.")

    print("FULL Simulation3DNodal CUDA   : PASS")
    print("  mesh cells / nodes          :", mesh.nC, "/", mesh.nN)
    print("  data                        :", d.numel())
    print("  d device                    :", d.device)
    print("  m.grad device               :", m.grad.device)
    print("  forward PCG iters/res       :", forward_iters, forward_res)
    print("  backward PCG iters/res      :", backward_iters, backward_res)


def main():
    configure_gpu()

    print("=" * 80)
    print("GPU_ADERT CUDA SMOKE")
    print("=" * 80)
    print("GPU                         :", torch.cuda.get_device_name(0))
    print("Torch                       :", torch.__version__)
    print("CUDA runtime                :", torch.version.cuda)

    raw_solver_test()
    geometry_framework_regression_test()
    full_adert_test()

    print("=" * 80)
    print("GPU_ADERT END-TO-END SMOKE : PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
