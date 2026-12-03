#!/usr/bin/env python3
"""
Scientific validation of GPU_ADERT (CUDA PCG) against CPU ADERT (SuperLU).

Gates:
- two genuinely 3-D models;
- forward relative L2;
- model-gradient relative L2 and cosine;
- directional finite differences on the localized-anomaly case;
- CUDA residency of data and model gradients;
- independent forward/backward PCG convergence diagnostics.
"""
import time
import numpy as np
import torch

# IMPORTANT: initialize SimPEG before discretize in fresh processes.
# The ADERT-modified discretize.matrix_utils imports SimPEG.config.
import SimPEG
from SimPEG import maps
from discretize import TensorMesh
from SimPEG.config import SimpegConfig
from SimPEG.electromagnetics.static import resistivity as dc
from solver.pcgsolverGPU import PCGSolverGPU, _pcg_solve


FORWARD_REL_L2_MAX = 1e-7
GRADIENT_REL_L2_MAX = 2e-5
GRADIENT_COSINE_MIN = 0.99999
FD_REL_ERROR_MAX = 2e-4


def rel_l2(a, b):
    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b).clamp_min(1e-30)
    )


def cosine(a, b):
    return (
        torch.dot(a.flatten(), b.flatten())
        / (
            torch.linalg.vector_norm(a).clamp_min(1e-30)
            * torch.linalg.vector_norm(b).clamp_min(1e-30)
        )
    )


def build_problem(model_kind):
    mesh = TensorMesh(
        [np.ones(8), np.ones(8), np.ones(5)],
        origin=np.r_[-4.0, -4.0, -5.0],
    )
    active = np.ones(mesh.nC, dtype=bool)

    electrodes = np.array(
        [
            [-3.0, -2.0, 0.0],
            [-1.0, -2.0, 0.0],
            [ 1.0, -2.0, 0.0],
            [ 3.0, -2.0, 0.0],
            [-3.0,  2.0, 0.0],
            [-1.0,  2.0, 0.0],
            [ 1.0,  2.0, 0.0],
            [ 3.0,  2.0, 0.0],
        ],
        dtype=float,
    )

    source_list = []

    for ia in range(len(electrodes)):
        rx_locs = np.delete(electrodes, ia, axis=0)
        rx = dc.receivers.Pole(
            locations=rx_locs,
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

    centers = mesh.cell_centers
    z = centers[:, 2]

    rho = np.where(
        z >= -2.0,
        800.0,
        np.where(z >= -4.0, 300.0, 120.0),
    ).astype(np.float64)

    if model_kind == "layered_anomaly":
        center = np.r_[0.5, -0.5, -2.5]
        radius = 1.6
        mask = (
            np.sum(
                (centers - center[None, :]) ** 2,
                axis=1,
            )
            <= radius ** 2
        )
        rho[mask] = 45.0

    elif model_kind != "layered":
        raise ValueError(model_kind)

    m_np = np.log(rho).astype(np.float64)

    def rho_map():
        return (
            maps.InjectActiveCells(mesh, active, 1e8)
            * maps.ExpMap(nP=int(active.sum()))
        )

    return mesh, survey, m_np, rho_map


def objective_from_data(d):
    # Non-uniform deterministic weights avoid an accidental nearly-zero
    # model gradient caused by symmetry.
    w = torch.linspace(
        0.65,
        1.35,
        d.numel(),
        device=d.device,
        dtype=d.dtype,
    )
    return torch.dot(d.reshape(-1), w) / d.numel()


def run_cpu(mesh, survey, m_np, rho_map):
    cfg = SimpegConfig()
    cfg.torch_is_active = True
    cfg.device = "cpu"
    cfg.dtype = torch.float64
    cfg.solver = "superlu"

    sim = dc.simulation.Simulation3DNodal(
        mesh,
        survey=survey,
        rhoMap=rho_map(),
        bc_type="Robin",
    )

    m = torch.tensor(
        m_np,
        dtype=torch.float64,
        requires_grad=True,
    )

    t0 = time.perf_counter()
    d = sim.dpred(m)
    loss = objective_from_data(d)
    loss.backward()
    elapsed = time.perf_counter() - t0

    return (
        d.detach().clone(),
        m.grad.detach().clone(),
        float(loss.detach()),
        elapsed,
    )


def run_gpu(mesh, survey, m_np, rho_map):
    cfg = SimpegConfig()
    cfg.torch_is_active = True
    cfg.device = "cuda:0"
    cfg.dtype = torch.float64
    cfg.solver = "pcg_gpu"

    PCGSolverGPU.tol = 1e-10
    PCGSolverGPU.maxiter = 10000
    PCGSolverGPU.check_every = 5
    PCGSolverGPU.raise_on_nonconvergence = True
    _pcg_solve.verbose = False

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

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    d = sim.dpred(m)

    forward_stats = {
        "iterations": PCGSolverGPU.last_forward_iterations,
        "residual": PCGSolverGPU.last_forward_relative_residual,
    }

    loss = objective_from_data(d)
    loss.backward()

    backward_stats = {
        "iterations": PCGSolverGPU.last_backward_iterations,
        "residual": PCGSolverGPU.last_backward_relative_residual,
    }

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if not d.is_cuda:
        raise RuntimeError("GPU predicted data left CUDA.")
    if m.grad is None or not m.grad.is_cuda:
        raise RuntimeError("GPU model gradient is missing or not on CUDA.")
    if not torch.isfinite(d).all():
        raise RuntimeError("GPU predicted data contain non-finite values.")
    if not torch.isfinite(m.grad).all():
        raise RuntimeError("GPU model gradient contains non-finite values.")

    return (
        sim,
        d.detach().clone(),
        m.grad.detach().clone(),
        float(loss.detach()),
        elapsed,
        m.detach(),
        forward_stats,
        backward_stats,
    )


def validate_case(model_kind):
    mesh_cpu, survey_cpu, m_np, rho_map_cpu = build_problem(model_kind)

    d_cpu, g_cpu, loss_cpu, t_cpu = run_cpu(
        mesh_cpu,
        survey_cpu,
        m_np,
        rho_map_cpu,
    )

    # Fresh objects avoid cross-backend mutable-cache contamination.
    mesh_gpu, survey_gpu, m_np_gpu, rho_map_gpu = build_problem(model_kind)

    (
        sim_gpu,
        d_gpu,
        g_gpu,
        loss_gpu,
        t_gpu,
        m0_gpu,
        forward_stats,
        backward_stats,
    ) = run_gpu(
        mesh_gpu,
        survey_gpu,
        m_np_gpu,
        rho_map_gpu,
    )

    d_ref = d_cpu.to("cuda:0")
    g_ref = g_cpu.to("cuda:0")

    return {
        "model_kind": model_kind,
        "n_data": int(d_gpu.numel()),
        "forward_rel_l2": float(rel_l2(d_gpu, d_ref)),
        "gradient_rel_l2": float(rel_l2(g_gpu, g_ref)),
        "gradient_cosine": float(cosine(g_gpu, g_ref)),
        "cpu_time_s": t_cpu,
        "gpu_time_s": t_gpu,
        "loss_cpu": loss_cpu,
        "loss_gpu": loss_gpu,
        "sim_gpu": sim_gpu,
        "m0_gpu": m0_gpu,
        "g_gpu": g_gpu,
        "forward_stats": forward_stats,
        "backward_stats": backward_stats,
    }


def directional_fd(sim_gpu, m0_gpu, g_gpu):
    torch.manual_seed(20260915)
    torch.cuda.manual_seed_all(20260915)

    v = torch.randn_like(m0_gpu)
    v = v / torch.linalg.vector_norm(v)
    eps = 1e-5

    def objective_no_grad(m):
        with torch.no_grad():
            d = sim_gpu.dpred(m)
            return objective_from_data(d)

    fp = objective_no_grad(m0_gpu + eps * v)
    fm = objective_no_grad(m0_gpu - eps * v)
    fd = (fp - fm) / (2.0 * eps)
    ad = torch.dot(g_gpu, v)

    fd_rel = float(
        torch.abs(fd - ad)
        / torch.maximum(
            torch.abs(fd),
            torch.abs(ad),
        ).clamp_min(1e-30)
    )

    return float(fd), float(ad), fd_rel


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("=" * 92)
    print("GPU_ADERT SCIENTIFIC VALIDATION")
    print("=" * 92)
    print("GPU:", torch.cuda.get_device_name(0))

    cases = []

    for model_kind in ("layered", "layered_anomaly"):
        result = validate_case(model_kind)
        cases.append(result)

        print()
        print(f"CASE: {model_kind}")
        print("  data                    :", result["n_data"])
        print("  CPU SuperLU time [s]    :", result["cpu_time_s"])
        print("  GPU PCG time [s]        :", result["gpu_time_s"])
        print(
            "  forward relL2 GPU/CPU   :",
            f"{result['forward_rel_l2']:.6e}",
        )
        print(
            "  gradient relL2 GPU/CPU  :",
            f"{result['gradient_rel_l2']:.6e}",
        )
        print(
            "  gradient cosine         :",
            f"{result['gradient_cosine']:.12f}",
        )
        print("  forward PCG iters/res   :", result["forward_stats"])
        print("  backward PCG iters/res  :", result["backward_stats"])

    hard = cases[-1]
    fd_value, ad_value, fd_rel = directional_fd(
        hard["sim_gpu"],
        hard["m0_gpu"],
        hard["g_gpu"],
    )

    print()
    print("DIRECTIONAL FINITE DIFFERENCE")
    print("  FD derivative           :", f"{fd_value:.12e}")
    print("  AD derivative           :", f"{ad_value:.12e}")
    print("  relative error          :", f"{fd_rel:.6e}")

    passed = True

    for result in cases:
        passed = (
            passed
            and result["forward_rel_l2"] < FORWARD_REL_L2_MAX
            and result["gradient_rel_l2"] < GRADIENT_REL_L2_MAX
            and result["gradient_cosine"] > GRADIENT_COSINE_MIN
            and result["forward_stats"]["residual"] <= PCGSolverGPU.tol
            and result["backward_stats"]["residual"] <= PCGSolverGPU.tol
        )

    passed = passed and fd_rel < FD_REL_ERROR_MAX

    print()
    print("VALIDATION              :", "PASS" if passed else "FAIL")

    if not passed:
        raise RuntimeError(
            "GPU_ADERT scientific validation failed; "
            "do not run 06/07 scientifically yet."
        )


if __name__ == "__main__":
    main()
