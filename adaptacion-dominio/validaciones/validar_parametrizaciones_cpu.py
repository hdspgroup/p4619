from pathlib import Path
import sys,types,json,math,numpy as np,torch,nbformat
R=Path(__file__).resolve().parents[1];S=R/'sinteticos';sys.path.insert(0,str(S));torch.set_num_threads(2)
shape=(10,50,50);x,y,z=np.meshgrid(np.arange(50)+.5,np.arange(50)+.5,np.arange(10)+.5,indexing='ij');coords=np.c_[x.ravel(order='F'),y.ravel(order='F'),z.ravel(order='F')]
mesh=types.SimpleNamespace(cell_centers=coords,nC=len(coords),shape_cells=(50,50,10));active=np.ones(len(coords),bool);electrodes=np.c_[np.linspace(0,49,96),np.zeros(96),np.zeros(96)]
res=[]
for name,arch,bands,width in [('04_tensor_capas','DIRECTO',4,128),('06_neural_field_capas','MLP',4,128),('07_neural_field_esfera','MLP',8,192),('08b_unet_capas_dd','UNET',4,128)]:
 filename={'04_tensor_capas':'04_tensor_capas_HUBER_LBFGS.ipynb','06_neural_field_capas':'08_neural_field_capas_huber_lbfgs.ipynb','07_neural_field_esfera':'10_neural_field_esfera_huber_lbfgs.ipynb','08b_unet_capas_dd':'01_fuente_unet_capas_dd_huber_lbfgs.ipynb'}[name]
 if not (S/'notebooks'/filename).exists():
  print('SKIP: notebook no disponible:',filename);continue
 nb=nbformat.read(S/'notebooks'/filename,4);ns=dict(np=np,torch=torch,math=math,ARCHITECTURE=arch,na=10,ny=50,nx=50,mesh=mesh,active=active,coords_local=electrodes,CELL_SIZE_M=1.,NOISE_SIGMA_SPACINGS=.5,DIP_NOISE_CHANNELS=8,UNET_CHANNELS=(16,32,64,128),UNET_DTYPE=torch.float32,PHYSICS_DTYPE=torch.float64,UNET_SEED=20260916,DIP_NOISE_SEED=20260915,GPU_DEVICE='cpu',initial_rho=600.,RHO_MIN_OHM_M=1.,RHO_MAX_OHM_M=3000.,FOURIER_BANDS=bands,NETWORK_WIDTH=width,gpu=lambda v:torch.tensor(v,dtype=torch.float64))
 exec(nb.cells[4].source,ns);pred=ns['model_fine']();assert pred.shape==shape;pred.mean().backward();ps=list(ns['unet'].parameters());assert all(p.grad is None or torch.isfinite(p.grad).all() for p in ps)
 res.append(dict(architecture=arch,case=name,parameters=sum(p.numel() for p in ps),shape=list(pred.shape),initial_logrho_max_error=float((pred.detach()-math.log(600.)).abs().max())))
 print(res[-1])
p=R/'VALIDACION_PARAMETRIZACIONES_REEJECUCION.json';v={'parameterizations_cpu_actual_shape':res};p.write_text(json.dumps(v,indent=2,ensure_ascii=False))
