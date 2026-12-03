#!/usr/bin/env python3
"""Restore the ADERT files backed up by the latest GPU_ADERT installation."""
from pathlib import Path
import json
import shutil

here = Path(__file__).resolve().parent
latest = here / 'LATEST_BACKUP.txt'
if not latest.exists():
    raise RuntimeError('No GPU_ADERT backup was recorded.')
backup_root = Path(latest.read_text(encoding='utf-8').strip())
manifest_path = backup_root / 'manifest.json'
if not manifest_path.exists():
    raise RuntimeError(f'Missing manifest: {manifest_path}')
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
for item in manifest['files']:
    src = Path(item['backup'])
    dst = Path(item['target'])
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copy2(src, dst)
    print('restored:', dst)
print('GPU_ADERT overlay removed; previous ADERT files restored.')
