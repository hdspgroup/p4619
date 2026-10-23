# Preparación reproducible con CUDA para Windows + conda.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)
conda env create -f environment-windows.yml
if ($LASTEXITCODE -ne 0) { throw 'No se pudo crear el entorno conda.' }
conda run -n ert3d python -m pip install --no-deps 'discretize==0.10.0'
if ($LASTEXITCODE -ne 0) { throw 'No fue posible fijar discretize 0.10.0.' }
conda run -n ert3d python -m pip install 'torch==2.10.0' --index-url 'https://download.pytorch.org/whl/cu128'
if ($LASTEXITCODE -ne 0) { throw 'No se pudo instalar PyTorch cu128.' }
conda run -n ert3d python -m ipykernel install --user --name ert3d --display-name 'Python (ert3d)'
if ($LASTEXITCODE -ne 0) { throw 'No se pudo registrar el kernel.' }
conda run -n ert3d python verify_package.py
if ($LASTEXITCODE -ne 0) { throw 'No pasó la verificación estructural.' }
conda run -n ert3d python install_backend.py --check
if ($LASTEXITCODE -ne 0) { throw 'No pasó el check del operador.' }
Write-Host 'Entorno listo para instalar el operador:'
Write-Host 'conda run -n ert3d python install_backend.py --install'
