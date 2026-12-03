#!/usr/bin/env python3
"""
Transactional installer for GPU_ADERT.

The project source tree DC_torch/ is never edited.  Only the ADERT modules
already installed in the active e2e site-packages are overlaid.

If the post-install audit or CUDA smoke test fails, the previous installed
files are restored automatically.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys


def clear_bytecode(paths):
    for dst in paths:
        pycache = dst.parent / "__pycache__"
        if not pycache.exists():
            continue
        for f in pycache.glob(dst.stem + ".*.pyc"):
            try:
                f.unlink()
            except OSError:
                pass


def restore_manifest(manifest):
    errors = []

    for item in manifest["files"]:
        src = Path(item["backup"])
        dst = Path(item["target"])

        try:
            if not src.exists():
                raise FileNotFoundError(src)
            shutil.copy2(src, dst)
            print("  restored:", dst)
        except Exception as exc:
            errors.append(f"{dst}: {exc}")

    if errors:
        raise RuntimeError(
            "Rollback incomplete:\n" + "\n".join(errors)
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--no-smoke",
        action="store_true",
        help=(
            "Install and run the static audit, but skip the real "
            "Simulation3DNodal CUDA smoke test."
        ),
    )
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    patches = here / "patches"

    env_name = Path(sys.prefix).name

    if env_name != "e2e":
        raise RuntimeError(
            "GPU_ADERT must be installed inside conda env 'e2e'; "
            f"got {env_name!r}"
        )

    import torch
    import SimPEG
    import discretize
    import solver.pcgsolverGPU as installed_pcg_module

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in the active e2e environment."
        )

    simpeg_root = Path(SimPEG.__file__).resolve().parent
    solver_root = Path(installed_pcg_module.__file__).resolve().parent
    site_packages = simpeg_root.parent

    print("=" * 80)
    print("GPU_ADERT INSTALLER")
    print("=" * 80)
    print("Python       :", sys.version.split()[0])
    print("Environment  :", env_name)
    print("Torch        :", torch.__version__)
    print("CUDA runtime :", torch.version.cuda)
    print("GPU          :", torch.cuda.get_device_name(0))
    print("SimPEG       :", SimPEG.__version__)
    print("discretize   :", discretize.__version__)
    print("site-packages:", site_packages)

    mapping = {
        patches / "SimPEG" / "electromagnetics" / "static" / "resistivity" / "simulation.py":
            simpeg_root / "electromagnetics" / "static" / "resistivity" / "simulation.py",
        patches / "SimPEG" / "maps.py":
            simpeg_root / "maps.py",
        patches / "SimPEG" / "data.py":
            simpeg_root / "data.py",
        patches / "SimPEG" / "utils" / "solver_utils.py":
            simpeg_root / "utils" / "solver_utils.py",
        patches / "solver" / "pcgsolverGPU.py":
            solver_root / "pcgsolverGPU.py",
    }

    for src, dst in mapping.items():
        if not src.exists():
            raise FileNotFoundError(src)
        if not dst.exists():
            raise FileNotFoundError(dst)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = here / "backups" / stamp
    backup_root.mkdir(parents=True, exist_ok=False)

    manifest = {
        "created_at": stamp,
        "status": "backup_created",
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "files": [],
    }

    print("\nBacking up installed ADERT files...")

    for src, dst in mapping.items():
        rel = dst.relative_to(site_packages)
        backup = backup_root / rel
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, backup)

        manifest["files"].append(
            {
                "target": str(dst),
                "backup": str(backup),
                "patch": str(src),
            }
        )
        print("  backup:", rel)

    manifest_path = backup_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    try:
        print("\nInstalling GPU_ADERT overlay...")

        for src, dst in mapping.items():
            shutil.copy2(src, dst)
            print("  patched:", dst.relative_to(site_packages))

        clear_bytecode(mapping.values())

        print("\nRunning installation audit in a fresh process...")
        subprocess.check_call(
            [
                sys.executable,
                "-B",
                str(here / "check_gpu_adert.py"),
            ]
        )

        if not args.no_smoke:
            print(
                "\nRunning real Simulation3DNodal CUDA "
                "forward/backward smoke test..."
            )
            subprocess.check_call(
                [
                    sys.executable,
                    "-B",
                    str(here / "smoke_gpu_adert.py"),
                ]
            )

    except Exception:
        print("\n" + "!" * 80)
        print("GPU_ADERT INSTALLATION FAILED — AUTOMATIC ROLLBACK")
        print("!" * 80)

        restore_manifest(manifest)
        clear_bytecode(mapping.values())

        manifest["status"] = "rolled_back_after_failure"
        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        print("Previous ADERT installation restored.")
        raise

    manifest["status"] = (
        "installed_without_smoke"
        if args.no_smoke
        else "installed_and_smoke_passed"
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    # Only a successful installation becomes the uninstall target.
    (here / "LATEST_BACKUP.txt").write_text(
        str(backup_root),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("GPU_ADERT : READY")
    print("=" * 80)
    print("Backup     :", backup_root)
    print(
        "Use SimpegConfig(): "
        "torch_is_active=True, device='cuda:0', solver='pcg_gpu'."
    )
    print(
        "Next scientific gate: "
        "python GPU_ADERT/validate_gpu_adert.py"
    )


if __name__ == "__main__":
    main()
