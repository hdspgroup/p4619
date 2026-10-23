from pathlib import Path
import sys, json, ast, hashlib
ROOT=Path(__file__).resolve().parent
names=sorted((ROOT/'notebooks').rglob('*.ipynb'))
assert len(names)==43, f'Se esperaban 43 notebooks, aparecen {len(names)}'
total_salidas = 0
notebooks_ejecutados = 0
for nbpath in names:
    nb=json.loads(nbpath.read_text(encoding='utf-8'))
    salidas_nb = 0
    for i,c in enumerate(nb.get('cells',[])):
        if c['cell_type']=='code':
            salidas_nb += len(c.get('outputs',[]))
            ast.parse(''.join(c.get('source',[])),filename=f'{nbpath.name}:{i}')
    total_salidas += salidas_nb
    notebooks_ejecutados += bool(salidas_nb)
    assert nb.get('metadata',{}).get('kernelspec',{}).get('name')=='ert3d'
assert total_salidas > 0 and notebooks_ejecutados > 0, 'Faltan las salidas historicas de Jupyter'
for job in (827,828,829,830):
    for suffix in ('ABMN_Q5_RHO_0_1000.xyz','ELECTRODOS_EPSG9377.csv'):
        path=ROOT/'datos'/f'Job-{job}'/f'Job-{job}_{suffix}'
        assert path.is_file() and path.stat().st_size, path
for p in [ROOT/'install_backend.py',ROOT/'backend'/'GPU_ERT'/'smoke_gpu_ert.py',ROOT/'backend'/'DC_torch'/'SimPEG'/'config.py']:
    assert p.exists(),p
assert not any(('A' + 'DERT').lower() in str(x).lower() for x in ROOT.rglob('*'))
print(f'OK: {len(names)} notebooks ({notebooks_ejecutados} con salidas, {total_salidas} salidas historicas), 4 jobs, fuentes y scripts verificados.')
print('Nota: esta prueba estructural no ejecuta CUDA ni los experimentos.')
