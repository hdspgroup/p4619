
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from operators.fv_cell_centered import (
    TensorFVGeometry,
    ABMNSurvey,
    FVCellCenteredERT3D,
)


def build_case():
    geometry = TensorFVGeometry(
        dx=2.0 * np.ones(10),
        dy=2.0 * np.ones(10),
        dz=2.0 * np.ones(6),
    )

    A = np.array([[7.0, 9.0, 1.0]])
    B = np.array([[3.0, 9.0, 1.0]])
    M = np.array([[13.0, 9.0, 1.0]])
    N = np.array([[17.0, 9.0, 1.0]])

    survey = ABMNSurvey.from_xyz(
        geometry,
        A_xyz=A,
        B_xyz=B,
        M_xyz=M,
        N_xyz=N,
        current=1.0,
    )

    return geometry, survey


geometry, survey = build_case()

assert FVCellCenteredERT3D(
    geometry,
    survey,
).boundary_mode == "robin"

assert FVCellCenteredERT3D(
    geometry,
    survey,
    boundary_mode="dirichlet_zero",
).boundary_mode == "dirichlet_zero"

fv = FVCellCenteredERT3D(
    geometry,
    survey,
    boundary_mode="robin",
)

m_np = np.full(
    geometry.nC,
    np.log(100.0),
    dtype=np.float64,
)

m = torch.tensor(
    m_np,
    dtype=torch.float64,
    requires_grad=True,
)

d = fv.torch_forward(m)

v = torch.ones_like(d)
scalar = torch.dot(d.reshape(-1), v)
scalar.backward()

g = m.grad.detach().cpu().numpy()

rng = np.random.default_rng(20260909)
direction = rng.normal(size=geometry.nC)
direction /= np.linalg.norm(direction)

eps = 1e-5

d_plus = fv.forward_logrho(
    m_np + eps * direction
)

d_minus = fv.forward_logrho(
    m_np - eps * direction
)

fd = (
    np.dot(np.ones(survey.nD), d_plus)
    - np.dot(np.ones(survey.nD), d_minus)
) / (2.0 * eps)

adj = float(
    np.dot(g, direction)
)

rel_error = abs(fd - adj) / max(
    abs(fd),
    abs(adj),
    1e-30,
)

print("boundary mode      :", fv.boundary_mode)
print("nC                 :", geometry.nC)
print("nD                 :", survey.nD)
print("requires_grad      :", d.requires_grad)
print("gradient finite    :", np.all(np.isfinite(g)))
print("FD directional     :", fd)
print("adjoint/autograd   :", adj)
print("relative error     :", rel_error)

assert d.requires_grad
assert np.all(np.isfinite(g))
assert rel_error < 1e-4

print("PASS")
