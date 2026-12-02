from pathlib import Path
import importlib.util, time, sys, warnings
import numpy as np
import torch
from scipy import sparse

# Diagnóstico independiente: no crea archivos, carpetas ni checkpoints.
# Primero verificar con un tamaño reducido; después comparar con 48 o 160 RHS.
NX, NY, NZ = 30, 30, 16
N_RHS = 48
REPETICIONES = 2
TOL = 1e-8
MAXITER = 1500
CHECK_EVERY = 10
SEED = 20261029

assert torch.cuda.is_available(), "Se requiere GPU CUDA compatible"
device = torch.device("cuda:0")
print("CUDA:",torch.cuda.get_device_name(0),"| PyTorch:",torch.__version__)
print("Malla benchmark:", (NX,NY,NZ), "| RHS:",N_RHS)

from solver import pcgsolverGPU as original

folders = [Path.cwd(), Path.cwd()/"GPU_ERT_Optimizacion_PCG_Linux", Path.cwd().parent/"GPU_ERT_Optimizacion_PCG_Linux"]
files = [p/"pcgsolverGPU_optimizado.py" for p in folders]
file = next((f for f in files if f.is_file()),None)
if file is None:
    raise FileNotFoundError("Coloca el notebook junto a pcgsolverGPU_optimizado.py")
spec=importlib.util.spec_from_file_location("pcg_candidato_benchmark",file)
candidato=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=candidato
spec.loader.exec_module(candidato)
print("Original instalado:",original.__file__)
print("Candidato SIN instalar:",file)



rng=np.random.default_rng(SEED)
index=np.arange(NX*NY*NZ,dtype=np.int64).reshape(NZ,NY,NX)
links=[]
for a,b in ((index[:,:,:-1],index[:,:,1:]),
            (index[:,:-1,:],index[:,1:,:]),
            (index[:-1,:,:],index[1:,:,:])):
    links.append((a.ravel(),b.ravel()))
rows=[];cols=[];data=[]
for i,j in links:
    w=rng.lognormal(mean=0.0,sigma=1.2,size=i.size)
    rows.extend((i,j,i,j))
    cols.extend((j,i,i,j))
    data.extend((-w,-w,w,w))
n=int(index.size)
rows=np.concatenate(rows+[np.arange(n)])
cols=np.concatenate(cols+[np.arange(n)])
data=np.concatenate(data+[np.full(n,0.001)])
A_cpu=sparse.coo_matrix((data,(rows,cols)),shape=(n,n)).tocsr().tocoo()
A_idx=torch.tensor(np.stack([A_cpu.row,A_cpu.col]),device=device,dtype=torch.int64)
A_vals=torch.tensor(A_cpu.data,device=device,dtype=torch.float64)
torch.manual_seed(SEED)
B=torch.randn((n,N_RHS),dtype=torch.float64,device=device)
weights=torch.randn_like(B)

# Matriz SPD con pesos de arista variables: experimento de rendimiento.
# NO sustituye una validación física de Simulation3DNodal.
print("Matriz:", A_cpu.shape,"| NNZ:",len(A_cpu.data),"| RHS:",N_RHS)



def evaluar(module,fmt):
    Solver=module.PCGSolverGPU
    Solver.tol=TOL
    Solver.maxiter=MAXITER
    Solver.check_every=CHECK_EVERY
    Solver.raise_on_nonconvergence=True
    if hasattr(Solver,'spmv_format'):
        Solver.spmv_format=fmt
    torch.cuda.synchronize()
    vals=A_vals.detach().clone().requires_grad_(True)
    rhs=B.detach().clone().requires_grad_(True)
    A=torch.sparse_coo_tensor(A_idx,vals,(n,n),device=device).coalesce()
    t0=time.perf_counter()
    x=Solver.apply(A,rhs)
    torch.cuda.synchronize()
    forward=time.perf_counter()-t0
    fi=Solver.last_forward_iterations
    fr=Solver.last_forward_relative_residual
    t0=time.perf_counter()
    (x*weights).sum().div(x.numel()).backward()
    torch.cuda.synchronize()
    backward=time.perf_counter()-t0
    bi=Solver.last_backward_iterations
    br=Solver.last_backward_relative_residual
    if vals.grad is None or rhs.grad is None:
        raise RuntimeError('Gradiente ausente')
    return dict(x=x.detach(),ga=vals.grad.detach(),gb=rhs.grad.detach(),
                forward=forward,backward=backward,total=forward+backward,
                fi=fi,bi=bi,fr=fr,br=br)

# Calentamiento obligatorio para no confundir inicialización CUDA con PCG.
modos_disponibles=['ORIGINAL_COO','OPT_COO']
for nombre,module,fmt in (("ORIGINAL_COO",original,'coo'),("OPT_COO",candidato,'coo'),("OPT_CSR",candidato,'csr')):
    try:
        resultado=evaluar(module,fmt)
        print('Calentamiento',nombre,'PCG',resultado['fi'],'/',resultado['bi'],
              '| residuos',f"{resultado['fr']:.2e}",f"{resultado['br']:.2e}")
        if nombre=='OPT_CSR':
            modos_disponibles.append(nombre)
    except Exception as exc:
        if nombre != 'OPT_CSR':
            raise
        print('CSR no disponible en esta instalación CUDA:',type(exc).__name__,str(exc)[:300])



pruebas={}
for nombre,module,fmt in (
    ('ORIGINAL_COO',original,'coo'),
    ('OPT_COO',candidato,'coo'),
    ('OPT_CSR',candidato,'csr'),
):
    if nombre not in modos_disponibles:
        continue
    resultados=[]
    for _ in range(REPETICIONES):
        resultados.append(evaluar(module,fmt))
    pruebas[nombre]=resultados
    print(f"{nombre:16s} | total={np.median([r['total'] for r in resultados]):.4f} s | "
          f"forward={np.median([r['forward'] for r in resultados]):.4f} s | "
          f"backward={np.median([r['backward'] for r in resultados]):.4f} s | "
          f"PCG={resultados[-1]['fi']}/{resultados[-1]['bi']}")

ref=pruebas['ORIGINAL_COO'][-1]
print('\nEQUIVALENCIA RESPECTO AL SOLVER ORIGINAL')
for nombre in [k for k in ('OPT_COO','OPT_CSR') if k in pruebas]:
    x=pruebas[nombre][-1]
    def rel(a,b):
        return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b).clamp_min(1e-30))
    errs=(rel(x['x'],ref['x']),rel(x['ga'],ref['ga']),rel(x['gb'],ref['gb']))
    print(nombre,'error X / grad A / grad B:',*[f'{v:.3e}' for v in errs],
          '| residuos PCG:',f"{x['fr']:.2e}",f"{x['br']:.2e}")
    assert max(errs)<1e-6 and x['fr']<=TOL and x['br']<=TOL, f"Equivalencia no superada: {nombre}"

base=np.median([r['total'] for r in pruebas['ORIGINAL_COO']])
mejores=[]
for nombre in [k for k in ('OPT_COO','OPT_CSR') if k in pruebas]:
    t=np.median([r['total'] for r in pruebas[nombre]])
    ganancia=base/t
    print(f'Velocidad {nombre} frente a original: {ganancia:.2f}x ({(1-t/base)*100:+.1f}% tiempo)')
    mejores.append((ganancia,nombre))
mas_rapido=max(mejores)
print('CANDIDATO MÁS RÁPIDO:',mas_rapido[1])
if mas_rapido[0] < 1.05:
    print('RESULTADO: no hay mejora clara (>=5%) en esta matriz. Conservar solver original.')
else:
    print('RESULTADO: mejora preliminar numéricamente equivalente; falta validación SimPEG 3D del instalador.')
print('No se escribieron archivos ni se modificó el entorno.')

