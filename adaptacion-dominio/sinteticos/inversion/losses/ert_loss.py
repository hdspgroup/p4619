import torch

from inversion.operators.spatial_regularization import sparse_apply


def data_standard_deviation(
    dobs,
    relative_error=0.02,
    absolute_floor_fraction=0.01,
):
    abs_d = torch.abs(dobs)
    median_abs = torch.median(abs_d)

    s_abs = absolute_floor_fraction * torch.clamp(
        median_abs,
        min=torch.finfo(dobs.dtype).eps,
    )

    return torch.sqrt(
        s_abs**2
        + (relative_error * abs_d) ** 2
    )


def _penalty(values, mode="l2", epsilon=0.03):
    mode = str(mode).lower()

    if mode == "l2":
        return 0.5 * torch.mean(values**2)

    if mode in {"charbonnier", "robust", "tv"}:
        eps = torch.as_tensor(
            float(epsilon),
            dtype=values.dtype,
            device=values.device,
        )

        return torch.mean(
            torch.sqrt(values**2 + eps**2)
            - eps
        )

    raise ValueError(
        f"Regularization mode not recognized: {mode}"
    )


def objective_terms(
    dpred,
    dobs,
    data_std,
    m,
    m_ref,
    gradient_ops,
    h_ref,
    m_scale,
    beta_smallness=0.01,
    beta_smoothness=0.05,
    smoothness_weights=(1.0, 1.0, 1.0),
    smallness_mode="l2",
    smoothness_mode="l2",
    robust_epsilon=0.03,
):
    residual_w = (dpred - dobs) / data_std
    phi_d = 0.5 * torch.mean(residual_w**2)

    dm = (m - m_ref) / m_scale

    phi_s = _penalty(
        dm,
        mode=smallness_mode,
        epsilon=robust_epsilon,
    )

    Gx, Gy, Gz = gradient_ops
    wx, wy, wz = [float(v) for v in smoothness_weights]

    gx = (h_ref / m_scale) * sparse_apply(Gx, m)
    gy = (h_ref / m_scale) * sparse_apply(Gy, m)
    gz = (h_ref / m_scale) * sparse_apply(Gz, m)

    phi_gx = _penalty(
        gx,
        mode=smoothness_mode,
        epsilon=robust_epsilon,
    )
    phi_gy = _penalty(
        gy,
        mode=smoothness_mode,
        epsilon=robust_epsilon,
    )
    phi_gz = _penalty(
        gz,
        mode=smoothness_mode,
        epsilon=robust_epsilon,
    )

    phi_g = (
        wx * phi_gx
        + wy * phi_gy
        + wz * phi_gz
    )

    weighted_smallness = beta_smallness * phi_s
    weighted_smoothness = beta_smoothness * phi_g

    total = (
        phi_d
        + weighted_smallness
        + weighted_smoothness
    )

    return {
        "total": total,
        "data": phi_d,
        "smallness": phi_s,
        "smoothness": phi_g,
        "smoothness_x": phi_gx,
        "smoothness_y": phi_gy,
        "smoothness_z": phi_gz,
        "weighted_smallness": weighted_smallness,
        "weighted_smoothness": weighted_smoothness,
    }
