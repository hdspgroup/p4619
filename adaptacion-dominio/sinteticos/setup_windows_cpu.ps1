param(
    [string]$EnvName = "adert3d"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " ADERT 3D Torch - instalacion Windows CPU / SuperLU" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check conda
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "No se encontro 'conda'. Ejecuta este script desde Anaconda PowerShell Prompt."
}

# Create or update environment without deleting an existing one.
$envInfo = conda env list --json | ConvertFrom-Json
$exists = $false
foreach ($p in $envInfo.envs) {
    if ((Split-Path $p -Leaf) -eq $EnvName) {
        $exists = $true
        break
    }
}

if ($exists) {
    Write-Host "El ambiente '$EnvName' ya existe. Se actualizara con environment-windows.yml." -ForegroundColor Yellow
    conda env update -n $EnvName -f environment-windows.yml --prune
} else {
    Write-Host "Creando ambiente '$EnvName'..." -ForegroundColor Green
    conda env create -n $EnvName -f environment-windows.yml
}

Write-Host "Instalando PyTorch 2.5.1 CPU..." -ForegroundColor Green
conda run -n $EnvName python -m pip install --upgrade pip
conda run -n $EnvName python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

Write-Host "Aplicando, sin modificar, el parche original DC_torch del repositorio..." -ForegroundColor Green
conda run -n $EnvName python install.py

Write-Host "Registrando kernel de Jupyter..." -ForegroundColor Green
conda run -n $EnvName python -m ipykernel install --user --name $EnvName --display-name "Python (ADERT 3D Torch)"

Write-Host "Verificando instalacion..." -ForegroundColor Green
conda run -n $EnvName python scripts/verify_install.py

Write-Host "" 
Write-Host "Instalacion terminada." -ForegroundColor Cyan
Write-Host "Ahora ejecuta:" -ForegroundColor Cyan
Write-Host "  conda activate $EnvName"
Write-Host "  jupyter lab notebooks/01_compare_3d_torch_vs_vanilla.ipynb"
