import numpy as np
import torch

def scipy_to_torch_coo(matrix, dtype=torch.float64, device="cpu"):
    coo = matrix.tocoo()
    indices = torch.tensor(
        np.vstack([coo.row, coo.col]),
        dtype=torch.long,
        device=device,
    )
    values = torch.tensor(
        coo.data,
        dtype=dtype,
        device=device,
    )
    return torch.sparse_coo_tensor(
        indices,
        values,
        size=coo.shape,
        dtype=dtype,
        device=device,
    ).coalesce()

def _restrict_gradient_to_active_cells(G_full, active_cells):
    G_full = G_full.tocsr()
    active_cells = np.asarray(active_cells, dtype=bool)
    G_active = G_full[:, active_cells].tocsr()

    nnz_full = np.diff(G_full.indptr)
    nnz_active = np.diff(G_active.indptr)

    keep = (nnz_active == nnz_full) & (nnz_active >= 2)
    return G_active[keep, :].tocsr()

def build_active_gradient_operators(
    mesh,
    active_cells,
    dtype=torch.float64,
    device="cpu",
):
    Gx_sp = _restrict_gradient_to_active_cells(
        mesh.cell_gradient_x, active_cells
    )
    Gy_sp = _restrict_gradient_to_active_cells(
        mesh.cell_gradient_y, active_cells
    )
    Gz_sp = _restrict_gradient_to_active_cells(
        mesh.cell_gradient_z, active_cells
    )

    Gx = scipy_to_torch_coo(Gx_sp, dtype=dtype, device=device)
    Gy = scipy_to_torch_coo(Gy_sp, dtype=dtype, device=device)
    Gz = scipy_to_torch_coo(Gz_sp, dtype=dtype, device=device)

    active_volumes = np.asarray(mesh.cell_volumes)[
        np.asarray(active_cells, dtype=bool)
    ]
    h_ref = float(np.median(active_volumes) ** (1.0 / 3.0))

    info = {
        "Gx_shape": tuple(Gx.shape),
        "Gy_shape": tuple(Gy.shape),
        "Gz_shape": tuple(Gz.shape),
        "h_ref_m": h_ref,
    }

    return (Gx, Gy, Gz), h_ref, info

def sparse_apply(G, vector):
    return torch.sparse.mm(
        G,
        vector.reshape(-1, 1),
    ).reshape(-1)
