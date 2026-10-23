# FV cell-centered ERT 3D operator

This directory contains a modularized version of the forward-physics core from the
user-provided `Notebook_operador_TRE3D_Serpentina.ipynb`.

The original notebook is preserved unchanged under:

`references/fv_cell_centered/Notebook_operador_TRE3D_Serpentina_original.ipynb`

## Parameterization

The model variable is

`m = log(rho)`

so that

`rho = exp(m)` and `sigma = exp(-m)`.

## Forward physics

The operator uses a cell-centered finite-volume discretization with:

- harmonic interface conductances;
- homogeneous Neumann condition at the surface;
- far-field Dirichlet conditions on lateral and bottom boundaries;
- finite A-B current pairs;
- finite M-N voltage pairs;
- SciPy sparse LU for the linear solve.

The output is voltage difference:

`d = phi(M) - phi(N)`.

## Differentiability

The original notebook is NumPy/SciPy and is not a native PyTorch autograd graph.

`FVCellCenteredERT3D.torch_forward()` adds a custom PyTorch backward based on the
adjoint-state derivative of the same FV system. It does not replace the forward
physics with a neural approximation.

The gradient is with respect to `m = log(rho)`.

Use the benchmark and finite-difference directional test before using this operator
inside an inversion.
