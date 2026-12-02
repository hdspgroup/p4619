#!/usr/bin/env python3
"""
Optional full-size 50x50x10 / 96-electrode CPU-vs-GPU benchmark.

Matches the principal 06/07 problem size:
- 25,000 active cells;
- 96 pole sources;
- 95 pole receivers per source;
- 9,120 voltage data.
"""
import time
import numpy as np
import torch

# IMPORTANT: initialize SimPEG before discretize in fresh processes.
# This avoids the ADERT discretize <-> SimPEG.config circular import.
import SimPEG
from SimPEG import maps
from discretize import TensorMesh
from discretize.utils import active_from_xyz, mkvc
from SimPEG.config import SimpegConfig
from SimPEG.electromagnetics.static import resistivity as dc
from solver.pcgsolverGPU import PCGSolverGPU, _pcg_solve


N_ELECTRODES = 96
N_PASSES = 5


def build():
    xh = yh = 25.0

    xt, yt = np.meshgrid(
        np.linspace(-xh, xh, 61),
        np.linspace(-yh, yh, 61),
    )
    topo = np.c_[
        mkvc(xt),
        mkvc(yt),
        np.zeros(xt.size),
    ]

    mesh = TensorMesh(
        [np.ones(50), np.ones(50), np.ones(10)],
        origin=np.r_[-25.0, -25.0, -10.0],
    )

    active = active_from_xyz(mesh, topo)

    ymin, ymax = -25.0, 25.0
    xmin, xmax = -25.0, 25.0
    y_levels = np.linspace(ymax, ymin, N_PASSES)

    def line(p0, p1, n):
        t = np.linspace(0.0, 1.0, n)
        return np.c_[
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
        ]

    parts = []

    for k, yk in enumerate(y_levels):
        if k % 2 == 0:
            parts.append(line((xmin, yk), (xmax, yk), 400))
        else:
            parts.append(line((xmax, yk), (xmin, yk), 400))

        if k < len(y_levels) - 1:
            yn = y_levels[k + 1]
            if k % 2 == 0:
                parts.append(line((xmax, yk), (xmax, yn), 120))
            else:
                parts.append(line((xmin, yk), (xmin, yn), 120))

    path = np.vstack(
        [seg if i == 0 else seg[1:] for i, seg in enumerate(parts)]
    )

    ds = np.sqrt(np.sum(np.diff(path, axis=0) ** 2, axis=1))
    arc = np.r_[0.0, np.cumsum(ds)]
    su = np.linspace(0.0, arc[-1], N_ELECTRODES)

    electrodes = np.c_[
        np.interp(su, arc, path[:, 0]),
        np.interp(su, arc, path[:, 1]),
        np.zeros(N_ELECTRODES),
    ]

    srcs = []

    for ia in range(N_ELECTRODES):
        rxloc = np.delete(electrodes, ia, axis=0)
        rx = dc.receivers.Pole(
            locations=rxloc,
            data_type="volt",
        )
        srcs.append(
            dc.sources.Pole(
                receiver_list=[rx],
                location=electrodes[ia],
            )
        )

    survey = dc.survey.Survey(
        srcs,
        survey_type="pole-pole",
    )
    survey.drape_electrodes_on_topography(
        mesh,
        active,
    )

    centers = mesh.cell_centers[active]
    z = centers[:, 2]
    rho = np.where(
        z >= -2.0,
        1000.0,
        np.where(z >= -5.0, 600.0, 300.0),
    )
    m = np.log(rho).astype(np.float64)

    def rho_map():
        return (
            maps.InjectActiveCells(mesh, active, 1e8)
            * maps.ExpMap(nP=int(active.sum()))
        )

    return mesh, survey, m, rho_map


def run(device, solver):
    mesh, survey, m_np, rho_map = build()

    cfg = SimpegConfig()
    cfg.torch_is_active = True
    cfg.device = device
    cfg.dtype = torch.float64
    cfg.solver = solver

    sim = dc.simulation.Simulation3DNodal(
        mesh,
        survey=survey,
        rhoMap=rho_map(),
        bc_type="Robin",
    )

    m = torch.tensor(
        m_np,
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    if device != "cpu":
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    d = sim.dpred(m)

    forward_stats = None
    if device != "cpu":
        forward_stats = {
            "iterations": PCGSolverGPU.last_forward_iterations,
            "residual": PCGSolverGPU.last_forward_relative_residual,
        }

    loss = 0.5 * torch.mean(d * d)
    loss.backward()

    backward_stats = None
    if device != "cpu":
        backward_stats = {
            "iterations": PCGSolverGPU.last_backward_iterations,
            "residual": PCGSolverGPU.last_backward_relative_residual,
        }
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0

    return (
        d.detach().cpu(),
        m.grad.detach().cpu(),
        elapsed,
        float(loss.detach()),
        int(survey.nD),
        forward_stats,
        backward_stats,
    )


def rel(a, b):
    return float(
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b).clamp_min(1e-30)
    )


def cos(a, b):
    return float(
        torch.dot(a, b)
        / (
            torch.linalg.vector_norm(a)
            * torch.linalg.vector_norm(b)
        ).clamp_min(1e-30)
    )


if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

PCGSolverGPU.tol = 1e-8
PCGSolverGPU.maxiter = 10000
PCGSolverGPU.check_every = 10
PCGSolverGPU.raise_on_nonconvergence = True
_pcg_solve.verbose = False

print("Running CPU SuperLU reference...")

(
    d_cpu,
    g_cpu,
    t_cpu,
    loss_cpu,
    n_data_cpu,
    _,
    _,
) = run("cpu", "superlu")

print("Running GPU PCG...")

(
    d_gpu,
    g_gpu,
    t_gpu,
    loss_gpu,
    n_data_gpu,
    forward_stats,
    backward_stats,
) = run("cuda:0", "pcg_gpu")

if n_data_cpu != 9120 or n_data_gpu != 9120:
    raise RuntimeError(
        f"Expected 9120 data, got CPU={n_data_cpu}, GPU={n_data_gpu}"
    )

print("=" * 80)
print("FULL 50x50x10 / 96-ELECTRODE BENCHMARK")
print("=" * 80)
print("GPU                  :", torch.cuda.get_device_name(0))
print("cells                :", 25000)
print("electrodes           :", N_ELECTRODES)
print("data                 :", n_data_gpu)
print("CPU time [s]         :", t_cpu)
print("GPU time [s]         :", t_gpu)
print("speedup CPU/GPU      :", t_cpu / t_gpu)
print("forward relL2        :", rel(d_gpu, d_cpu))
print("gradient relL2       :", rel(g_gpu, g_cpu))
print("gradient cosine      :", cos(g_gpu, g_cpu))
print("forward PCG          :", forward_stats)
print("backward PCG         :", backward_stats)
