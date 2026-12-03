#!/usr/bin/env python3
"""Comprobación sin instalar ni modificar paquetes."""
import importlib, sys, json, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
modules=['torch','SimPEG','discretize','numpy','scipy','pandas','matplotlib','IPython','solver.pcgsolverGPU']
report={'python':sys.version,'executable':sys.executable,'modules':{},'checks':{}}
for name in modules:
    mod=importlib.import_module(name)
    report['modules'][name]={'version':getattr(mod,'__version__',None),'path':str(getattr(mod,'__file__',None))}
import torch
from SimPEG.config import SimpegConfig
from solver.pcgsolverGPU import PCGSolverGPU
report['checks']['cuda_available']=torch.cuda.is_available()
report['checks']['pcg_overlay_interface']=hasattr(PCGSolverGPU,'check_every') and hasattr(PCGSolverGPU,'last_forward_relative_residual')
installed=Path(report['modules']['solver.pcgsolverGPU']['path'])
reference=root/'GPU_ADERT/patches/solver/pcgsolverGPU.py'
report['installed_pcg_sha256']=hashlib.sha256(installed.read_bytes()).hexdigest()
report['bundled_pcg_sha256']=hashlib.sha256(reference.read_bytes()).hexdigest()
report['pcg_hash_matches']=report['installed_pcg_sha256']==report['bundled_pcg_sha256']
if torch.cuda.is_available():
    report['gpu']=torch.cuda.get_device_name(0)
    x=torch.tensor([1.,2.],device='cuda:0',dtype=torch.float64,requires_grad=True)
    a=torch.sparse_coo_tensor([[0,1],[0,1]],[2.,3.],(2,2),device=x.device,dtype=x.dtype).coalesce()
    v=torch.sparse.mm(a,x[:,None]).square().sum();v.backward();torch.cuda.synchronize()
    report['checks']['fp64_sparse_autograd']=bool(torch.isfinite(x.grad).all())
print(json.dumps(report,indent=2))
if not all(report['checks'].values()): raise SystemExit('No ejecutar inversión: preflight incompleto')
if not report['pcg_hash_matches']: print('AVISO: el PCG instalado difiere del incluido; no reinstalar automáticamente. Revisar el backend antes de comparar resultados.')
print('Preflight PASS. Cada notebook realiza además sus propias comprobaciones físicas.')
