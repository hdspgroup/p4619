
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
    FVVertexCenteredERT3D,
)


def build_case():
    geometry = TensorFVGeometry(
        dx=2.0 * np.ones(20),
        dy=2.0 * np.ones(20),
        dz=2.0 * np.ones(10),
    )

    x_pass = np.array(
        [13.0, 17.0, 21.0, 25.0, 29.0]
    )

    y_levels = np.array(
        [13.0, 17.0, 21.0, 25.0]
    )

    electrodes = []

    for ipass, yy in enumerate(y_levels):
        xs = (
            x_pass
            if ipass % 2 == 0
            else x_pass[::-1]
        )

        for xx in xs:
            electrodes.append(
                [xx, yy, 1.0]
            )

    electrodes = np.asarray(electrodes)

    B = np.array(
        [3.0, 19.0, 1.0]
    )

    N = np.array(
        [37.0, 21.0, 1.0]
    )

    A_xyz = []
    B_xyz = []
    M_xyz = []
    N_xyz = []

    for ia in range(len(electrodes)):
        for im in range(
            ia + 1,
            len(electrodes),
        ):
            A_xyz.append(electrodes[ia])
            B_xyz.append(B)
            M_xyz.append(electrodes[im])
            N_xyz.append(N)

    survey = ABMNSurvey.from_xyz(
        geometry,
        np.asarray(A_xyz),
        np.asarray(B_xyz),
        np.asarray(M_xyz),
        np.asarray(N_xyz),
        current=1.0,
    )

    m = np.full(
        geometry.nC,
        np.log(100.0),
        dtype=np.float64,
    )

    return geometry, survey, m


def point_halfspace(
    receiver,
    source,
    rho,
    current,
):
    receiver = np.asarray(receiver)
    source = np.asarray(source)

    image = source.copy()
    image[..., 2] *= -1.0

    r1 = np.linalg.norm(
        receiver - source,
        axis=-1,
    )

    r2 = np.linalg.norm(
        receiver - image,
        axis=-1,
    )

    return (
        rho
        * current
        / (4.0 * np.pi)
        * (
            1.0 / r1
            + 1.0 / r2
        )
    )


geometry, survey, m_np = build_case()

fv = FVVertexCenteredERT3D(
    geometry,
    survey,
)

# Auditoría de interpolación.
row = fv._P_A.getrow(0)

print("nC                    :", geometry.nC)
print("nN                    :", fv.nN)
print("nD                    :", survey.nD)
print("source interpolation nnz:", row.nnz)
print("source weight sum     :", row.sum())

assert row.nnz == 8
assert np.isclose(row.sum(), 1.0)

# Analítico.
e = survey.effective_xyz(
    geometry
)

I = survey.current

d_ana = (
    point_halfspace(
        e["M"],
        e["A"],
        100.0,
        +I,
    )
    + point_halfspace(
        e["M"],
        e["B"],
        100.0,
        -I,
    )
    - point_halfspace(
        e["N"],
        e["A"],
        100.0,
        +I,
    )
    - point_halfspace(
        e["N"],
        e["B"],
        100.0,
        -I,
    )
)

d_fv = fv.forward_logrho(
    m_np
)

analytic_error = (
    np.linalg.norm(
        d_fv - d_ana
    )
    / np.linalg.norm(d_ana)
)

print("analytic relative L2 :", analytic_error)

# Gradiente.
m = torch.tensor(
    m_np,
    dtype=torch.float64,
    requires_grad=True,
)

d = fv.torch_forward(m)

v_np = (
    0.75
    + 0.25
    * np.cos(
        np.linspace(
            0.0,
            6.0 * np.pi,
            survey.nD,
        )
    )
)

v_np /= np.linalg.norm(
    v_np
)

v = torch.tensor(
    v_np,
    dtype=torch.float64,
)

torch.dot(
    d,
    v,
).backward()

g = (
    m.grad.detach()
    .cpu()
    .numpy()
)

rng = np.random.default_rng(
    20260909
)

direction = rng.normal(
    size=geometry.nC
)

direction /= np.linalg.norm(
    direction
)

eps = 1e-5

d_plus = fv.forward_logrho(
    m_np
    + eps * direction
)

d_minus = fv.forward_logrho(
    m_np
    - eps * direction
)

fd = (
    np.dot(v_np, d_plus)
    - np.dot(v_np, d_minus)
) / (
    2.0 * eps
)

adj = float(
    np.dot(
        g,
        direction,
    )
)

fd_error = (
    abs(fd - adj)
    / max(
        abs(fd),
        abs(adj),
        1e-30,
    )
)

print("requires_grad          :", d.requires_grad)
print("gradient finite        :", np.all(np.isfinite(g)))
print("FD directional         :", fd)
print("adjoint/autograd       :", adj)
print("FD relative error      :", fd_error)

assert analytic_error < 0.20
assert d.requires_grad
assert np.all(np.isfinite(g))
assert fd_error < 1e-4

print("FV VERTEX TEST: PASS")
