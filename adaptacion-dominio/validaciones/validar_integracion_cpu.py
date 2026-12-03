from pathlib import Path
import sys, json, ast, math, types, hashlib, tempfile, io, re, contextlib, os
import numpy as np
import scipy.sparse as sp
import torch, nbformat
from PIL import Image
R=Path(__file__).resolve().parents[1];S=R/'sinteticos';sys.path.insert(0,str(S))
torch.set_num_threads(2)
from inversion.ert_sintetico import IndexedReciprocalDC
from inversion.regularizacion_estable import ModelRegularizer
from inversion import casos_sinteticos as cases

def relative(x,y):return float(torch.linalg.norm(x-y)/torch.linalg.norm(y).clamp_min(1e-30))
# CPU matrix test: arbitrary SPD A(sigma) linear in cell conductivities. Exact finite differences.
rng=np.random.default_rng(382);n=9;k=4;nc=5
C=rng.normal(size=(nc,n,n));As=np.stack([a.T@a+np.eye(n)*.5 for a in C],axis=-1);A0=sp.csr_matrix(As.sum(-1));rows,cols=A0.nonzero();L=sp.csr_matrix(As[rows,cols]);dp=np.array([A0.indptr[i]+np.where(A0.indices[A0.indptr[i]:A0.indptr[i+1]]==i)[0][0] for i in range(n)])
E=sp.csr_matrix(rng.normal(size=(n,k)));pairs=np.array([[0,-1,2,-1],[1,-1,0,-1],[0,1,2,3],[2,3,0,1],[0,2,1,3],[1,3,2,0]])
engine=IndexedReciprocalDC(L,A0,dp,E,pairs,np.ones(nc,bool),'cpu',2,1e-11)
m=torch.tensor(rng.normal(size=nc),dtype=torch.float64);v=torch.tensor(rng.normal(size=nc),dtype=torch.float64);w=torch.tensor(rng.normal(size=len(pairs)),dtype=torch.float64)
p,_=engine.forward(m,False);g=engine.vjp(w);j=engine.jvp(v)
A=np.einsum('ijk,k->ij',As,np.exp(-m.numpy()));T=E.T@np.linalg.solve(A,E.toarray());T=np.pad(T,((0,1),(0,1)));a,b,c,d=pairs.T;pr=torch.tensor(T[c,a]-T[d,a]-T[c,b]+T[d,b],dtype=torch.float64)
h=1e-5;pm,_=engine.forward(m-h*v,False);pp,_=engine.forward(m+h*v,False);jfd=(pp-pm)/(2*h)
errs=dict(prediction=relative(p,pr),jvp_fd=relative(j,jfd),duality=abs(float(w@j-g@v))/max(abs(float(w@j)),1e-30))
assert max(errs.values())<1e-6,errs
print('operator',errs)
# Check same regularization, loss algebra and parameter gradients.
vol=torch.ones((4,5,6),dtype=torch.float64);dx=torch.ones((1,1,5),dtype=torch.float64);dy=torch.ones((1,4,1),dtype=torch.float64);dz=torch.ones((3,1,1),dtype=torch.float64)
reg=ModelRegularizer(vol,dx,dy,dz,vol.bool(),4.,2.5,torch.ones_like(vol));x=torch.randn_like(vol,requires_grad=True);g=torch.autograd.grad(reg(x),x)[0];regerr=relative(g,reg.hvp(x.detach()));assert regerr<1e-12
# Actual loss functions extracted from standardized notebooks.
for method in ['HUBER','WLS']:
    nb=nbformat.read(S/'notebooks'/{'HUBER':'01_fuente_unet_capas_dd_huber_lbfgs.ipynb','WLS':'03_fuente_unet_capas_dd_wls_lbfgs.ipynb'}[method],4);source=nb.cells[3].source; tree=ast.parse(source);fn=next(t for t in tree.body if isinstance(t,ast.FunctionDef) and t.name=='loss_terms');ns={'torch':torch,'HUBER_DELTA':1.};exec(ast.get_source_segment(source,fn),ns)
    r=torch.linspace(-6,6,121,dtype=torch.float64,requires_grad=True);val,psi,w0=ns['loss_terms'](r,method);actual=torch.autograd.grad(val.sum(),r)[0];assert torch.allclose(actual,psi,rtol=1e-14,atol=1e-14)
# Mock geometry-only API (NOT SimPEG): validates original arithmetic and ordering of all cases.
class Rx:
 def __init__(self,locations=None,locations_m=None,locations_n=None,data_type=None):
  self.locations=locations;self.locations_m=locations_m;self.locations_n=locations_n;self.nD=len(locations if locations is not None else locations_m)
class Src:
 def __init__(self,receiver_list,location=None,location_a=None,location_b=None):
  self.receiver_list=receiver_list;self.location=location;self.location_a=location_a;self.location_b=location_b;self.nD=sum(r.nD for r in receiver_list)
class Survey:
 def __init__(self,source_list,survey_type=None):self.source_list=source_list;self.nD=sum(x.nD for x in source_list)
 def drape_electrodes_on_topography(self,*a,**kw):pass
class Mesh:
 def __init__(self,h,origin):
  self.h=list(map(np.asarray,h));self.origin=np.asarray(origin);self.shape_cells=tuple(map(len,self.h));self.nC=int(np.prod(self.shape_cells));self.nN=int(np.prod(np.array(self.shape_cells)+1));nodes=[np.r_[v,v+np.cumsum(a)] for v,a in zip(self.origin,self.h)];self.nodes_x,self.nodes_y,self.nodes_z=nodes;centers=[(a[:-1]+a[1:])/2 for a in nodes];self.cell_centers=np.column_stack([a.ravel(order='F') for a in np.meshgrid(*centers,indexing='ij')])
DC=types.SimpleNamespace(receivers=types.SimpleNamespace(Pole=Rx,Dipole=Rx),sources=types.SimpleNamespace(Pole=Src,Dipole=Src),survey=types.SimpleNamespace(Survey=Survey))
# Extract two functions from original reference script for case 03 without importing SimPEG.
module=types.ModuleType('run_forward_serpentine_pp_96');module.__dict__.update(np=np,dc=DC)
source=(S/'reference_serpentine/run_forward_serpentine_pp_96.py').read_text();tree=ast.parse(source)
for fn in tree.body:
 if isinstance(fn,ast.FunctionDef) and fn.name in ('build_serpentine_96','build_pole_pole_survey'):exec(ast.get_source_segment(source,fn),module.__dict__)
sys.modules[module.__name__]=module
entries=json.loads((R/'CASOS_SINTETICOS.json').read_text());geo={}
for label,entry in entries.items():
    with contextlib.redirect_stdout(io.StringIO()):state=getattr(cases,entry['fn'])(DC,None,Mesh,lambda m,t:np.ones(m.nC,bool),lambda x:x.ravel(order='F'))
    mesh=state['mesh'];a=np.asarray(state['pair_A']);m=np.asarray(state['pair_M']);b=np.asarray(state.get('pair_B',np.full_like(a,-1)));n=np.asarray(state.get('pair_N',np.full_like(a,-1)));abmn=np.column_stack([a,b,m,n]);assert len(abmn)==state['survey'].nD;coords=np.asarray(state['electrodes']);assert len(state['rho_true'])==mesh.nC
    for src in state['survey'].source_list:
        assert src.nD>0
    geo[label]=dict(n_data=len(a),n_electrodes=len(coords),cells=mesh.nC,shape=mesh.shape_cells,truth_unique=np.unique(state['rho_true']).tolist(),geometry_digest=hashlib.sha256(coords.tobytes()+abmn.tobytes()).hexdigest())
    print(label,geo[label])
assert geo['08b_unet_capas_dd']['geometry_digest']==geo['09b_unet_esfera_dd']['geometry_digest']
# El par directo L-BFGS no está incluido; esta prueba se habilita al aportar ambos notebooks.
validation_trainer=[]
if all((S/'notebooks'/f'04_tensor_capas_{mode}_LBFGS.ipynb').exists() for mode in ('WLS','HUBER')):
    # Reuse actual trainer on a tiny deterministic linear problem, not the ERT PDE.
    from scipy.ndimage import median_filter
    p=S/'notebooks/04_tensor_capas_WLS_LBFGS.ipynb';nb=nbformat.read(p,4);trainer=nb.cells[7].source
    # exact hyperparameters from the config; safe eval only numeric assignments
    conf=nb.cells[1].source;params={}
    for node in ast.parse(conf).body:
     if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
      try:params[node.targets[0].id]=ast.literal_eval(node.value)
      except:pass
    from inversion.parametrizaciones_sinteticas import CoordinateNeuralField,positional_encoding_3d
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    import time,shutil,pandas as pd
    validation_trainer=[]
    for mode in ('WLS','HUBER'):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            p=S/'notebooks'/f'04_tensor_capas_{mode}_LBFGS.ipynb';nb=nbformat.read(p,4)
            ns=dict(params);ns.update(np=np,torch=torch,pd=pd,math=math,json=json,time=time,shutil=shutil,os=os,Path=Path,DATA_OBJECTIVE=mode,HUBER_DELTA=1.,CASE='mock',ARCHITECTURE='DIRECTO',GPU_DEVICE='cpu',FULL_N_ITER=16,MAX_PHYSICS_EVALS=80,RESULTS_DIR=Path(tmp),sync=lambda:None,geometry_sha256='test',xyz_sha256='test',uncertainty_sha256='test',RHO_MIN_OHM_M=1.,RHO_MAX_OHM_M=1500.,initial_rho=100.,UNET_SEED=100,DIP_NOISE_SEED=200,na=4,ny=5,nx=6,core_x=slice(0,6),core_y=slice(0,5),core_z=slice(0,4),CELL_SIZE_M=1.,z_surface=0.,mesh=types.SimpleNamespace(cell_centers_z=np.arange(-3.5,0.,1.)),gpu=lambda v:torch.as_tensor(np.asarray(v),dtype=torch.float64),checkpoint=lambda x:None)
            nobs=18;N=120;rr=np.random.default_rng(50);mat=torch.tensor(rr.normal(size=(nobs,N))*.1,dtype=torch.float64);target=torch.full((N,),np.log(100.),dtype=torch.float64)+torch.tensor(rr.normal(size=N)*.5,dtype=torch.float64);obs=(mat@target);std=torch.full_like(obs,.1);ns.update(N=nobs,dobs=obs.numpy(),sigma=std.numpy(),obs=obs,sd=std,ordered=pd.DataFrame({'DATA_ID':np.arange(1,nobs+1)}),pattern=torch.tensor(rr.normal(size=(4,5,6))*.1,dtype=torch.float64),vol=vol,diag=torch.ones_like(vol))
            src=nb.cells[3].source;start=src.index('def metrics');end=src.index('def physical');exec(src[start:end],ns);exec(nb.cells[4].source,ns)
            def physical(c,need_grad=True,warm=True):
                p=mat@c.reshape(-1);e=(p-obs)/std;vals,psi,_=ns['loss_terms'](e,mode);g=mat.T@(psi/std/nobs);return p,float(vals.mean()),g,dict(seconds=0.)
            ns.update(physical=physical,reg_model=reg,BETA_SMOOTH=.1,beta_stage=0,beta_events=[dict(iteration=0,beta=.1,stage=0,reason='test')],initial_rho=100.)
            # Use exact compose/evaluate logic, initialize cur.
            s=nb.cells[6].source;seg=s[s.index('def compose'):s.index('cur=compose')];exec(seg,ns);ns['cur']=ns['evaluate'](ns['model_fine']().detach());exec(nb.cells[7].source,ns)
            state=json.loads((Path(tmp)/'estado.json').read_text());assert state['accepted']>0
            h=pd.read_csv(Path(tmp)/'historial_aceptado.csv');assert h['data_loss'].iloc[-1]<h['data_loss'].iloc[0]
            validation_trainer.append(dict(mode=mode,accepted=state['accepted'],physics=state['physical_evaluations'],initial_loss=float(h['data_loss'].iloc[0]),final_loss=float(h['data_loss'].iloc[-1])))
    print('trainer',validation_trainer)
else:
    print('SKIP: par tensorial directo L-BFGS no disponible')
result=dict(indexed_operator_cpu=errs,regularization_gradient_relative=regerr,geometry_mock=geo,trainer_linear_cpu=validation_trainer,limits='No SimPEG/discretize/CUDA available in this runtime. Mock geometry verifies indices and model arrays, not actual drape or assembly. No real ERT run performed.')
(R/'VALIDACION_CPU_REEJECUCION.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
