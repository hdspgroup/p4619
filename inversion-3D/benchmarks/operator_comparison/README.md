# Operator comparison benchmark

Run:

`01_forward_gradient_ert_vs_fv.ipynb`

This first benchmark is intentionally small. Its purpose is to validate the operator
interfaces and gradients before attempting the full FIELD96 or the inversion notebooks.

The same benchmark supplies both operators with:

- the same physical cell widths;
- the same `m = log(rho)` model;
- the same finite ABMN measurement list;
- the same data-space vector used for `J^T v`.

The two forward responses are not expected to be identical to machine precision because
their internal discretizations and boundary/source implementations are different.

Differentiability is therefore tested independently for each operator using a central
finite-difference directional derivative.

After both pass, the next benchmark should scale the comparison to the full serpentine
geometry.
