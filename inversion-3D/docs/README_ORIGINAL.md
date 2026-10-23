# 3D Differentiable Resistivity Inversion

Development repository for three-dimensional electrical resistivity
forward modelling and inversion using differentiable tensor operators
in PyTorch.

## Structure

- `DC_torch/`: differentiable 3D forward operator.
- `reference_serpentine/`: reference geometries and forward configurations.
- `inversion/`: components of the 3D inversion workflow.
- `notebooks/`: validation and inversion experiments.

## Notebooks

- `01_compare_3d_torch_vs_vanilla.ipynb`: forward and gradient validation.
- `02_compare_serpentine_pole_pole_96.ipynb`: FIELD96 validation.
- `03_tensor_inversion_3d.ipynb`: differentiable inversion of FIELD96.
- `04_tensor_inversion_3d_layered_model.ipynb`: inversion of a three-layer model.
- `05_tensor_inversion_3d_layered_block_model.ipynb`: inversion of layers with a conductive block.

## Inversion

The inversion parameter is:

$$
m = \log(\rho)
$$

The differentiable workflow is:

$$
m
\rightarrow
\rho
\rightarrow
F_{3D}
\rightarrow
d_{\mathrm{pred}}
\rightarrow
\Phi
\rightarrow
\mathrm{autograd}
$$

## Environment

- Python 3.10
- SimPEG 0.18.1
- discretize 0.10.0
- PyTorch 2.5.1+cpu

## Run

Activate the environment and open Jupyter Lab from the repository root.
