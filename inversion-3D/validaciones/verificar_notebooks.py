from pathlib import Path
import csv, hashlib, json
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'documentacion/INVENTARIO_EXPERIMENTOS.csv').open(encoding='utf-8-sig')))
actual={str(p.relative_to(root)).replace('\\','/') for p in root.rglob('*.ipynb')}
assert actual=={r['ruta'] for r in rows}, 'Inventario distinto'
for r in rows:
 p=root/r['ruta']; b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()==r['sha256'],p
 nb=json.loads(b); cells=[c for c in nb['cells'] if c['cell_type']=='code']; assert len(cells)==int(r['celdas_codigo']); assert sum(len(c.get('outputs',[])) for c in cells)==int(r['outputs'])
print(f'PASS: {len(rows)} notebooks; SHA-256, celdas y outputs íntegros.')
