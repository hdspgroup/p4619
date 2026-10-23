from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from operators.fv_cell_centered import FVCellCenteredERT3D
from benchmarks.operator_comparison.common_case import build_common_case


def main():
    case = build_common_case()

    geometry = case["geometry"]
    survey = case["survey"]
    m_np = case["m"]

    op = FVCellCenteredERT3D(
        geometry,
        survey,
    )

    rng = np.random.default_rng(
        20260909
    )

    v = rng.normal(
        size=survey.nD
    )
    v /= np.linalg.norm(v)

    direction = rng.normal(
        size=geometry.nC
    )
    direction /= np.linalg.norm(
        direction
    )

    m_t = torch.tensor(
        m_np,
        dtype=torch.float64,
        requires_grad=True,
    )

    d_t = op.torch_forward(
        m_t
    )

    v_t = torch.tensor(
        v,
        dtype=torch.float64,
    )

    scalar = torch.dot(
        d_t,
        v_t,
    )

    scalar.backward()

    g = (
        m_t.grad
        .detach()
        .cpu()
        .numpy()
    )

    eps = 1e-5

    plus = np.dot(
        v,
        op.forward_logrho(
            m_np + eps * direction
        ),
    )

    minus = np.dot(
        v,
        op.forward_logrho(
            m_np - eps * direction
        ),
    )

    fd = (
        plus - minus
    ) / (2.0 * eps)

    adj = np.dot(
        g,
        direction,
    )

    rel = abs(
        fd - adj
    ) / max(
        abs(fd),
        abs(adj),
        1e-30,
    )

    print(
        "nC                :",
        geometry.nC,
    )
    print(
        "nD                :",
        survey.nD,
    )
    print(
        "requires_grad     :",
        d_t.requires_grad,
    )
    print(
        "gradient finite   :",
        np.all(
            np.isfinite(g)
        ),
    )
    print(
        "FD directional    :",
        fd,
    )
    print(
        "adjoint/autograd  :",
        adj,
    )
    print(
        "relative error    :",
        rel,
    )

    if not d_t.requires_grad:
        raise RuntimeError(
            "La salida FV no requiere gradiente."
        )

    if not np.all(
        np.isfinite(g)
    ):
        raise RuntimeError(
            "El gradiente FV contiene valores no finitos."
        )

    if rel >= 1e-4:
        raise RuntimeError(
            "El gradiente FV no pasó la diferencia finita."
        )

    print("PASS")


if __name__ == "__main__":
    main()
