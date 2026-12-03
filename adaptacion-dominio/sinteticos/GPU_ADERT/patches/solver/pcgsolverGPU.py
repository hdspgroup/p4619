"""
GPU_ADERT PCGSolverGPU
======================
Differentiable Jacobi-preconditioned conjugate gradient for the symmetric
positive-definite 3-D nodal DC system.

The forward solve and the implicit adjoint solve stay on CUDA.  The solver
supports multiple right-hand sides, freezes converged RHS columns at residual
checkpoints, and exposes independent forward/backward convergence statistics.
"""
import torch


def _sparse_diagonal(A):
    A = A.to_sparse_coo().coalesce()
    idx = A.indices()
    vals = A.values()
    mask = idx[0] == idx[1]
    diag = torch.zeros(
        A.shape[0],
        device=A.device,
        dtype=A.dtype,
    )
    diag.scatter_add_(
        0,
        idx[0][mask],
        vals[mask],
    )
    return diag


def _record_stats(slot, n_iter, rel_res):
    """Store solver diagnostics without changing the public solve result."""
    PCGSolverGPU.last_iterations = int(n_iter)
    PCGSolverGPU.last_relative_residual = float(rel_res)

    if slot == "forward":
        PCGSolverGPU.last_forward_iterations = int(n_iter)
        PCGSolverGPU.last_forward_relative_residual = float(rel_res)
    elif slot == "backward":
        PCGSolverGPU.last_backward_iterations = int(n_iter)
        PCGSolverGPU.last_backward_relative_residual = float(rel_res)


@torch.no_grad()
def _pcg_solve(
    A,
    B,
    M_inv,
    tol=1e-8,
    maxiter=10000,
    check_every=10,
    stats_slot=None,
):
    """
    Jacobi-preconditioned CG for one or many RHS columns.

    Convergence is evaluated per RHS.  Columns that meet tolerance at a
    checkpoint are frozen, preventing already-converged columns from being
    perturbed while harder columns continue iterating.
    """
    A = A.to_sparse_coo().coalesce()

    single = B.dim() == 1
    if single:
        B = B.unsqueeze(1)

    if B.dim() != 2:
        raise ValueError(
            f"PCG expects B with shape [n] or [n,nrhs], got {tuple(B.shape)}"
        )
    if A.shape[0] != A.shape[1]:
        raise ValueError("PCG requires a square system matrix.")
    if A.shape[0] != B.shape[0]:
        raise ValueError(
            f"A/B shape mismatch: A={tuple(A.shape)}, B={tuple(B.shape)}"
        )
    if tol <= 0.0:
        raise ValueError("PCG tolerance must be positive.")
    if maxiter < 1:
        raise ValueError("PCG maxiter must be >= 1.")
    if check_every < 1:
        raise ValueError("PCG check_every must be >= 1.")

    n, nrhs = B.shape
    X = torch.zeros(
        (n, nrhs),
        device=B.device,
        dtype=B.dtype,
    )

    R = B.clone()
    b_norm = torch.linalg.vector_norm(B, dim=0)
    eps = torch.finfo(B.dtype).eps
    tiny = torch.finfo(B.dtype).tiny

    zero_rhs = b_norm <= eps
    b_scale = torch.where(
        zero_rhs,
        torch.ones_like(b_norm),
        b_norm,
    )

    # Relative residual of x0=0.
    rel = torch.linalg.vector_norm(R, dim=0) / b_scale
    rel = torch.where(
        zero_rhs,
        torch.zeros_like(rel),
        rel,
    )

    active = (~zero_rhs) & (rel > tol)

    if not bool(active.any().item()):
        rel_res_value = float(rel.max().item()) if rel.numel() else 0.0
        _record_stats(stats_slot, 0, rel_res_value)
        return X.squeeze(1) if single else X

    Z = M_inv[:, None] * R
    P = torch.where(
        active[None, :],
        Z,
        torch.zeros_like(Z),
    )
    rz = (R * Z).sum(dim=0)

    rel_res_value = float(rel.max().item())
    n_iter = 0

    for it in range(maxiter):
        AP = torch.sparse.mm(A, P)
        pAp = (P * AP).sum(dim=0)

        # Never let an invalid denominator poison the tensor state.
        pAp_valid = torch.isfinite(pAp) & (pAp > tiny)
        step_active = active & pAp_valid

        alpha = torch.where(
            step_active,
            rz / torch.where(
                pAp_valid,
                pAp,
                torch.ones_like(pAp),
            ),
            torch.zeros_like(rz),
        )

        X = X + alpha[None, :] * P
        R = R - alpha[None, :] * AP
        n_iter = it + 1

        checkpoint = (
            n_iter == 1
            or n_iter % check_every == 0
            or n_iter == maxiter
        )

        if checkpoint:
            rel = torch.linalg.vector_norm(R, dim=0) / b_scale
            rel = torch.where(
                zero_rhs,
                torch.zeros_like(rel),
                rel,
            )

            if not bool(torch.isfinite(rel).all().item()):
                raise RuntimeError(
                    "GPU PCG produced a non-finite relative residual."
                )

            active_new = (~zero_rhs) & (rel > tol)

            # A non-positive/non-finite p^T A p is a genuine breakdown only
            # for a RHS that is still unconverged.
            unresolved_breakdown = (
                active_new
                & (~pAp_valid)
            )
            if bool(unresolved_breakdown.any().item()):
                bad = torch.nonzero(
                    unresolved_breakdown,
                    as_tuple=False,
                ).flatten().detach().cpu().tolist()
                raise RuntimeError(
                    "GPU PCG breakdown: non-positive or non-finite p^T A p "
                    f"for unconverged RHS columns {bad[:12]}."
                )

            active = active_new
            rel_res_value = float(rel.max().item())

            if not bool(active.any().item()):
                break

        Z = M_inv[:, None] * R
        rz_new = (R * Z).sum(dim=0)

        if checkpoint and not bool(torch.isfinite(rz_new).all().item()):
            raise RuntimeError(
                "GPU PCG produced a non-finite preconditioned residual."
            )

        rz_valid = torch.isfinite(rz) & (rz.abs() > tiny)
        beta = torch.where(
            step_active & rz_valid,
            rz_new / torch.where(
                rz_valid,
                rz,
                torch.ones_like(rz),
            ),
            torch.zeros_like(rz_new),
        )

        P_candidate = Z + beta[None, :] * P
        P = torch.where(
            step_active[None, :],
            P_candidate,
            torch.zeros_like(P_candidate),
        )
        rz = torch.where(
            step_active,
            rz_new,
            torch.zeros_like(rz_new),
        )

    # Always compute a final trustworthy residual, including when maxiter is
    # not a residual checkpoint.
    rel = torch.linalg.vector_norm(R, dim=0) / b_scale
    rel = torch.where(
        zero_rhs,
        torch.zeros_like(rel),
        rel,
    )
    if not bool(torch.isfinite(rel).all().item()):
        raise RuntimeError("GPU PCG ended with a non-finite residual.")

    rel_res_value = float(rel.max().item())
    converged = rel_res_value <= tol

    if _pcg_solve.verbose:
        status = "converged" if converged else "NOT CONVERGED"
        print(
            f"    GPU-PCG: {n_iter} iters, "
            f"max_rel_res={rel_res_value:.3e}, "
            f"n={n}, rhs={nrhs} [{status}]"
        )

    _record_stats(
        stats_slot,
        n_iter,
        rel_res_value,
    )

    if (not converged) and PCGSolverGPU.raise_on_nonconvergence:
        raise RuntimeError(
            "GPU PCG did not converge: "
            f"max_rel_res={rel_res_value:.3e} > tol={tol:.3e} "
            f"after {n_iter} iterations."
        )

    return X.squeeze(1) if single else X


_pcg_solve.verbose = False


class PCGSolverGPU(torch.autograd.Function):
    """
    Implicitly differentiated sparse CUDA solve for SPD A.

    For A X = B, backward solves A^T Lambda = dL/dX.  The DC nodal
    Robin system is symmetric, so the same PCG operator is used for the
    adjoint solve.
    """

    tol = 1e-8
    maxiter = 10000
    check_every = 10
    raise_on_nonconvergence = True

    # Backward-compatible "last solve" diagnostics.
    last_iterations = None
    last_relative_residual = None

    # Independent diagnostics for scientific logging.
    last_forward_iterations = None
    last_forward_relative_residual = None
    last_backward_iterations = None
    last_backward_relative_residual = None

    # Bound peak VRAM during dL/dA evaluation.
    grad_chunk_nnz = 100000

    @staticmethod
    def forward(ctx, A, B):
        if not A.is_cuda or not B.is_cuda:
            raise RuntimeError(
                "GPU_ADERT PCGSolverGPU requires A and B on CUDA."
            )

        A = A.to_sparse_coo().coalesce()

        if not A.dtype.is_floating_point:
            raise TypeError(
                f"GPU_ADERT PCG expects a real floating dtype, got {A.dtype}."
            )

        if A.dtype != B.dtype:
            B = B.to(dtype=A.dtype)

        if not torch.isfinite(A.values()).all():
            raise RuntimeError(
                "Non-finite values in GPU_ADERT system matrix."
            )
        if not torch.isfinite(B).all():
            raise RuntimeError(
                "Non-finite values in GPU_ADERT right-hand side."
            )

        diag = _sparse_diagonal(A)

        if not torch.isfinite(diag).all():
            raise RuntimeError(
                "Non-finite diagonal in GPU_ADERT system matrix."
            )

        if bool((diag <= 0).any().item()):
            raise RuntimeError(
                "GPU_ADERT PCG requires a positive diagonal / SPD system. "
                "Use Robin/Mixed BC and validate the assembled matrix."
            )

        M_inv = diag.reciprocal()

        X = _pcg_solve(
            A,
            B,
            M_inv,
            tol=PCGSolverGPU.tol,
            maxiter=PCGSolverGPU.maxiter,
            check_every=PCGSolverGPU.check_every,
            stats_slot="forward",
        )

        ctx.save_for_backward(
            A,
            X,
            M_inv,
        )
        return X

    @staticmethod
    def backward(ctx, grad_output):
        A, X, M_inv = ctx.saved_tensors

        if not grad_output.is_cuda:
            raise RuntimeError(
                "GPU_ADERT adjoint gradient unexpectedly left CUDA."
            )

        Lambda = _pcg_solve(
            A,
            grad_output,
            M_inv,
            tol=PCGSolverGPU.tol,
            maxiter=PCGSolverGPU.maxiter,
            check_every=PCGSolverGPU.check_every,
            stats_slot="backward",
        )

        A = A.coalesce()
        rows, cols = A.indices()

        if Lambda.dim() == 1:
            grad_vals = -(
                Lambda[rows]
                * X[cols].conj()
            )
        else:
            # Vectorize over RHS and chunk only over nnz to bound VRAM.
            grad_vals = torch.empty_like(
                A.values()
            )
            chunk = int(
                PCGSolverGPU.grad_chunk_nnz
            )

            for start in range(
                0,
                rows.numel(),
                chunk,
            ):
                stop = min(
                    start + chunk,
                    rows.numel(),
                )
                rr = rows[start:stop]
                cc = cols[start:stop]

                grad_vals[start:stop] = -(
                    Lambda[rr, :]
                    * X[cc, :].conj()
                ).sum(dim=1)

        if not torch.isfinite(grad_vals).all():
            raise RuntimeError(
                "GPU_ADERT produced non-finite sparse matrix gradients."
            )

        grad_A = torch.sparse_coo_tensor(
            A.indices(),
            grad_vals,
            A.shape,
            device=A.device,
            dtype=A.dtype,
        ).coalesce()

        return grad_A, Lambda
