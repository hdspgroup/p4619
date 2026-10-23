#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild the matching ERT + GPU_ERT overlay in conda environment ert3d.

V5 restores the missing ERT CPU differentiable solver modules in addition
to all prior GPU and core ERT modules. The v4 CUDA smoke test passed, but
CPU/GPU scientific validation failed on import solver.superLUbatch. This
installer supplies both superLUbatch.py and pardisobatch.py from DC_torch.
No data files or notebooks are modified.

This installer deliberately refuses to overlay the original discretize 0.10.0
source onto a different installed discretize version. It performs backups,
subprocess audits, CUDA forward/backward smoke and scientific CPU/GPU validation,
with automatic rollback on any failing stage.

Usage (from ERT_3D root):
    python install_backend.py --check
    python install_backend.py --install
"""
from __future__ import annotations
import argparse
import datetime as dt
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

EXPECTED_ENV = "ert3d"
SIMPEG_VERSION = "0.18.1"
DISCRETIZE_VERSION = "0.10.0"


def fail(msg):
    raise RuntimeError(msg)


def get_inventory(root):
    import torch
    import SimPEG
    import discretize

    if Path(sys.prefix).name.lower() != EXPECTED_ENV:
        fail(f"Conda env incorrecto: {sys.prefix} (se necesita {EXPECTED_ENV}).")
    if not torch.cuda.is_available():
        fail("CUDA no esta disponible para PyTorch.")

    sv = importlib.metadata.version("SimPEG")
    dv = importlib.metadata.version("discretize")
    torchver = torch.__version__
    root_s = Path(SimPEG.__file__).resolve().parent
    root_d = Path(discretize.__file__).resolve().parent
    site = root_s.parent
    if root_d.parent != site:
        fail(f"SimPEG/discretize estan en ubicaciones diferentes: {root_s} / {root_d}")

    src_d = root / "backend/DC_torch" / "discretize"
    src_s = root / "backend/DC_torch" / "SimPEG"
    patches = root / "backend/GPU_ERT" / "patches"
    src_solver = root / "backend/DC_torch" / "solver"
    mapping = {
        # ERT-modified discretize files: all five are needed.
        src_d / "utils" / "matrix_utils.py": root_d / "utils" / "matrix_utils.py",
        src_d / "base" / "base_tensor_mesh.py": root_d / "base" / "base_tensor_mesh.py",
        src_d / "operators" / "differential_operators.py": root_d / "operators" / "differential_operators.py",
        src_d / "operators" / "inner_products.py": root_d / "operators" / "inner_products.py",
        src_d / "tensor_mesh.py": root_d / "tensor_mesh.py",
        # Core ERT modules that GPU overlay presupposes. These were present
        # in the original DC_torch environment but were omitted from v3.
        src_s / "config.py": root_s / "config.py",
        src_s / "utils" / "code_utils.py": root_s / "utils" / "code_utils.py",
        src_s / "base" / "pde_simulation.py": root_s / "base" / "pde_simulation.py",
        src_s / "fields.py": root_s / "fields.py",
        src_s / "simulation.py": root_s / "simulation.py",
        src_s / "electromagnetics" / "static" / "resistivity" / "receivers.py": (
            root_s / "electromagnetics" / "static" / "resistivity" / "receivers.py"
        ),
        src_s / "electromagnetics" / "static" / "utils" / "static_utils.py": (
            root_s / "electromagnetics" / "static" / "utils" / "static_utils.py"
        ),
        patches / "SimPEG" / "electromagnetics" / "static" / "resistivity" / "simulation.py": (
            root_s / "electromagnetics" / "static" / "resistivity" / "simulation.py"
        ),
        patches / "SimPEG" / "maps.py": root_s / "maps.py",
        patches / "SimPEG" / "data.py": root_s / "data.py",
        patches / "SimPEG" / "utils" / "solver_utils.py": root_s / "utils" / "solver_utils.py",
        patches / "solver" / "pcgsolverGPU.py": site / "solver" / "pcgsolverGPU.py",
        # Required by solver_utils when SimpegConfig().solver="superlu" (CPU
        # reference of validate_gpu_ert.py); also provide the original Pardiso
        # option so ERT's CPU backends are reconstructed together.
        src_solver / "superLUbatch.py": site / "solver" / "superLUbatch.py",
        src_solver / "pardisobatch.py": site / "solver" / "pardisobatch.py",
    }
    # Package init is intentionally created separately, only if needed.
    print("Proyecto:", root)
    print("Python:", sys.executable)
    print("Entorno:", Path(sys.prefix).name)
    print("PyTorch:", torchver, "CUDA runtime:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("SimPEG:", sv, "en", root_s)
    print("discretize:", dv, "en", root_d)
    print("Archivos de overlay:", len(mapping), "+ init de solver cuando corresponda")

    issues = []
    if sv != SIMPEG_VERSION:
        issues.append(f"SimPEG instalado {sv}, esperado {SIMPEG_VERSION}.")
    if dv != DISCRETIZE_VERSION:
        issues.append(
            f"discretize instalado {dv}, pero los fuentes originales fueron probados con "
            f"{DISCRETIZE_VERSION}. No mezclar directamente versiones."
        )
    for source, target in mapping.items():
        if not source.is_file():
            issues.append(f"Falta archivo fuente {source}")
        if not target.exists() and target not in (
            root_s / "config.py",
            site / "solver" / "pcgsolverGPU.py",
            site / "solver" / "superLUbatch.py",
            site / "solver" / "pardisobatch.py",
        ):
            issues.append(f"Falta archivo destino base {target}")
        print(f"{'OK' if source.is_file() else 'FALTA'} {source.relative_to(root)} -> {target}")

    textfile = src_d / "utils" / "matrix_utils.py"
    if textfile.exists():
        text = textfile.read_text(encoding="utf-8", errors="replace")
        if "def get_framework(" not in text or "def set_framework(" not in text:
            issues.append("matrix_utils.py de DC_torch no declara get_framework/set_framework")

    # Reject an incomplete source file. No runtime patching of the validator.
    code_src = src_s / "utils" / "code_utils.py"
    if code_src.is_file():
        body = code_src.read_text(encoding="utf-8", errors="replace")
        validator = body.split("def validate_ndarray_with_shape(", 1)
        if len(validator) != 2 or "isinstance(var, torch.Tensor)" not in validator[1]:
            issues.append("La version ERT de code_utils.py no admite torch.Tensor en el modelo")
    for test in ("check_gpu_ert.py", "smoke_gpu_ert.py", "validate_gpu_ert.py"):
        if not (root / "backend/GPU_ERT" / test).is_file():
            issues.append(f"Falta GPU_ERT/{test}")

    return mapping, site, issues


def apply_install(root, mapping, site):
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backups = root / "backend/GPU_ERT" / "backups_ert3d" / ("v5_" + stamp)
    backups.mkdir(parents=True, exist_ok=False)
    init_path = site / "solver" / "__init__.py"
    files = []
    for source, target in mapping.items():
        old = target.exists()
        backup = backups / target.relative_to(site) if old else None
        if old:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
        files.append({"source": str(source), "target": str(target),
                      "backup": str(backup) if backup else None,
                      "existed": old})
    if not init_path.exists():
        files.append({"source": None, "target": str(init_path),
                      "backup": None, "existed": False})
    manifest_path = backups / "manifest.json"
    manifest = {"status": "backed_up", "python": sys.executable, "files": files}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    changed = []
    try:
        for item in files:
            dst = Path(item["target"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if item["source"]:
                shutil.copy2(item["source"], dst)
            else:
                dst.write_text("# GPU_ERT solver package\n", encoding="utf-8")
            changed.append(item)
        for item in files:
            dest = Path(item["target"])
            cache = dest.parent / "__pycache__"
            if cache.is_dir():
                for bytecode in cache.glob(dest.stem + ".*.pyc"):
                    try:
                        bytecode.unlink()
                    except OSError:
                        pass
        # Check that the model validator keeps the original CUDA tensor and
        # its autograd graph, rather than coercing it to a NumPy ndarray.
        print("\nComprobando validador ERT de modelos Torch...", flush=True)
        probe = (
            "import SimPEG, torch; "
            "from SimPEG.utils.code_utils import validate_ndarray_with_shape; "
            "m=torch.tensor([2.,3.],device='cuda:0',dtype=torch.float64,requires_grad=True); "
            "r=validate_ndarray_with_shape('model',m,shape=('*',),dtype=float); "
            "assert r is m and r.requires_grad and r.is_cuda; "
            "print('VALIDADOR TORCH + AUTOGRAD: PASS')"
        )
        subprocess.run([sys.executable, "-B", "-c", probe], cwd=str(root), check=True)
        # Verify the CPU solver's real differentiable solve independently.
        # This is the exact dependency that caused v4 scientific validation
        # to abort before it could compare CPU and GPU predictions.
        print("\nProbando SuperLU CPU diferenciable...", flush=True)
        cpu_probe = r"""
import torch
from solver.superLUbatch import SuperLUBatch
indices = torch.tensor([[0,0,1,1],[0,1,0,1]], dtype=torch.long)
values = torch.tensor([4.,-1.,-1.,3.], dtype=torch.float64, requires_grad=True)
A = torch.sparse_coo_tensor(indices, values, (2,2)).coalesce()
b = torch.tensor([[1.],[2.]], dtype=torch.float64)
x = SuperLUBatch.apply(A, b)
assert torch.allclose(x.detach().flatten(), torch.tensor([5/11,9/11], dtype=x.dtype), atol=1e-10)
(x*x).sum().backward()
assert values.grad is not None and torch.isfinite(values.grad).all()
print('SUPERLU CPU + AUTOGRAD: PASS')
"""
        subprocess.run([sys.executable, "-B", "-c", cpu_probe], cwd=str(root), check=True)
        for script in ("check_gpu_ert.py", "smoke_gpu_ert.py", "validate_gpu_ert.py"):
            print("\nEjecutando:", script, flush=True)
            cmd = [sys.executable, "-B", str(root / "backend/GPU_ERT" / script)]
            subprocess.run(cmd, cwd=str(root), check=True)
        manifest["status"] = "installed_and_validated"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (root / "backend/GPU_ERT" / "LATEST_BACKUP_ERT3D_V5.txt").write_text(str(backups), encoding="utf-8")
        print("\nGPU_ERT: auditoria, smoke y validacion cientifica aprobados.")
        print("Backup:", backups)
    except BaseException as exc:
        print("\nFallo durante la instalacion/pruebas, restaurando archivos originales...")
        rollback_errors = []
        for item in reversed(changed):
            dst = Path(item["target"])
            try:
                if item["existed"]:
                    shutil.copy2(Path(item["backup"]), dst)
                elif dst.exists():
                    dst.unlink()
            except Exception as rollback_exc:
                rollback_errors.append(f"{dst}: {rollback_exc}")
        # Remove bytecode from the attempted overlay after restoring the
        # previous files, ensuring a fresh process cannot import stale code.
        for item in changed:
            dst = Path(item["target"])
            cache = dst.parent / "__pycache__"
            if cache.is_dir():
                for pyc in cache.glob(dst.stem + ".*.pyc"):
                    try:
                        pyc.unlink()
                    except OSError as e:
                        rollback_errors.append(f"Bytecode {pyc}: {e}")
        manifest["status"] = "rollback_failed" if rollback_errors else "rolled_back"
        manifest["exception"] = repr(exc)
        manifest["rollback_errors"] = rollback_errors
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if rollback_errors:
            fail("Rollback INCOMPLETO:\n" + "\n".join(rollback_errors))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Solo lectura; no modifica archivos")
    group.add_argument("--install", action="store_true", help="Instala con backups y validaciones")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    mapping, site, issues = get_inventory(root)
    if issues:
        print("\nPRECHECK NO APROBADO:")
        for issue in issues:
            print(" -", issue)
        if any("discretize instalado" in x for x in issues):
            print("\nPara alinear el entorno, primero respalda sus paquetes y evalua:")
            print(' python -m pip install "discretize==0.10.0"')
            print("Reinicia JupyterLab despues de un cambio de paquete.")
        if args.install:
            fail("Instalacion cancelada: precheck no aprobado. No se modifico nada.")
        return
    print("\nCHECK OK: fuentes completas, incluyendo CPU SuperLU/Pardiso, y versiones alineadas.")
    if args.install:
        apply_install(root, mapping, site)
    else:
        print("No se modifico ningun archivo. Para instalar: --install")


if __name__ == "__main__":
    main()
