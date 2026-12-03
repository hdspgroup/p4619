"""Exact reciprocal nodal DC operator. No approximation to the discretization.
Fixed assembly inspired by SimPEG_DC_Torch/dctorch/simulation3d.py (see provenance).
All arithmetic in the physical operator is float64. Model m = ln(rho).
"""
import time, numpy as np, scipy.sparse as sp, torch


def assembly_map(G, Qe, B, A0):
    """A.values = L @ sigma, A = G.T diag(Qe sigma) G + diag(B sigma)."""
    G=sp.csr_matrix(G); A0=sp.csr_matrix(A0); A0.sort_indices()
    n=A0.shape[0]; co=A0.tocoo(); keys=co.row.astype(np.int64)*n+co.col
    def pos(r,c):
        k=np.asarray(r,dtype=np.int64)*n+c; p=np.searchsorted(keys,k)
        if np.any(p>=len(keys)) or not np.array_equal(keys[p],k): raise ValueError('Patrón de A incompleto')
        return p
    rr=[];cc=[];vv=[];ee=[]
    counts=np.diff(G.indptr)
    for k in np.unique(counts):
        if k==0: continue
        ids=np.flatnonzero(counts==k); gather=G.indptr[ids,None]+np.arange(k)[None,:]
        I=G.indices[gather]; V=G.data[gather]; a=np.repeat(np.arange(k),k); b=np.tile(np.arange(k),k)
        rr.append(I[:,a].ravel()); cc.append(I[:,b].ravel()); vv.append((V[:,a]*V[:,b]).ravel()); ee.append(np.repeat(ids,k*k))
    T=sp.coo_matrix((np.concatenate(vv),(pos(np.concatenate(rr),np.concatenate(cc)),np.concatenate(ee))),shape=(A0.nnz,G.shape[0])).tocsr()
    dp=pos(np.arange(n),np.arange(n)); D=sp.coo_matrix((np.ones(n),(dp,np.arange(n))),shape=(A0.nnz,n)).tocsr()
    L=(T@Qe+D@B).tocsr(); L.sort_indices()
    return L,A0,dp


def csr(M,device):
    M=sp.csr_matrix(M);M.sort_indices()
    return torch.sparse_csr_tensor(torch.as_tensor(M.indptr.astype(np.int32),device=device),torch.as_tensor(M.indices.astype(np.int32),device=device),torch.as_tensor(M.data,dtype=torch.float64,device=device),size=M.shape,device=device)


def mv(A,x): return torch.sparse.mm(A,x[:,None]).reshape(-1)

@torch.no_grad()
def pcg(A,b,diag,x0=None,tol=1e-8,maxiter=10000,check_every=20):
    """Jacobi PCG, independent RHS; warm start accepted only if it reduces residual.
    Explicit residual is checked at termination, not just the recurrence.
    """
    if not bool((torch.isfinite(diag)&(diag>0)).all()): raise RuntimeError('Diagonal SPD inválida')
    scale=b.norm(dim=0); zero=scale==0; scale=torch.where(zero,torch.ones_like(scale),scale)
    x=torch.zeros_like(b) if x0 is None else x0.clone()
    r=b.clone() if x0 is None else b-torch.sparse.mm(A,x)
    bad=(r.norm(dim=0)>scale)|zero
    x[:,bad]=0.;r[:,bad]=b[:,bad]
    rel=r.norm(dim=0)/scale; done=(rel<=tol)|zero
    r[:,done]=0.;z=r/diag[:,None];p=z.clone();rz=(r*z).sum(0)
    tiny=torch.finfo(b.dtype).tiny
    for k in range(maxiter+1):
        if k%check_every==0 or k==maxiter:
            rel=r.norm(dim=0)/scale
            if bool((rel<=tol).all()) or k==maxiter:
                true=b-torch.sparse.mm(A,x); reltrue=true.norm(dim=0)/scale
                if bool(torch.isfinite(reltrue).all()) and float(reltrue.max())<=tol:
                    return x,k,float(reltrue.max())
                if k==maxiter: raise RuntimeError(f'PCG no convergió: residuo explícito {float(reltrue.max()):.3e}')
                # Restart if recursive residual drifted from the true residual.
                r=true;done=(reltrue<=tol)|zero;r[:,done]=0.;z=r/diag[:,None];p=z.clone();rz=(r*z).sum(0)
            else:
                done=(rel<=tol)|zero;r[:,done]=0.;p[:,done]=0.;rz[done]=0.
        ap=torch.sparse.mm(A,p); den=(p*ap).sum(0)
        valid=(den>tiny)&torch.isfinite(den)&(~done)
        alpha=torch.where(valid,rz/torch.where(valid,den,torch.ones_like(den)),torch.zeros_like(rz))
        x.add_(p*alpha);r.sub_(ap*alpha)
        z=r/diag[:,None];rzn=(r*z).sum(0)
        good=valid&(rz.abs()>tiny)&torch.isfinite(rzn)
        beta=torch.where(good,rzn/torch.where(good,rz,torch.ones_like(rz)),torch.zeros_like(rz))
        p=z+p*beta; p[:,done]=0.;rz=rzn
    raise RuntimeError('PCG agotado')

class ReciprocalDC:
    """E = electrode dipole basis to a common reference, U=A^-1 E.
    Observations are c_i^T E^T U b_i. For symmetric A, the same U gives
    exact adjoints for every voltage dipole, without another linear solve.
    """
    def __init__(self,L,A0,diag_pos,E,abmn,active,device='cuda:0',batch=24,tol=1e-8):
        self.device=torch.device(device);self.batch=batch;self.tol=tol
        self.L=csr(L,self.device);self.Lt=csr(L.T,self.device)
        self.crow=torch.as_tensor(A0.indptr.astype(np.int32),device=device);self.col=torch.as_tensor(A0.indices.astype(np.int32),device=device)
        self.rows=torch.as_tensor(np.repeat(np.arange(A0.shape[0]),np.diff(A0.indptr)),dtype=torch.long,device=device)
        self.cols=self.col.long();self.dp=torch.as_tensor(diag_pos,dtype=torch.long,device=device)
        self.E=csr(E,self.device);self.Et=csr(E.T,self.device);self.n=A0.shape[0]; self.k=E.shape[1]
        # Only the RHS basis is dense, not the sensitivity matrix.
        self.q=self.E.to_dense();self.active=torch.as_tensor(active,dtype=torch.bool,device=device)
        self.abmn=torch.as_tensor(abmn,dtype=torch.long,device=device); self.Uprev=None
        nobs=len(abmn); b=torch.zeros((nobs,self.k+1),device=device,dtype=torch.float64);c=b.clone()
        i=torch.arange(nobs,device=device);b[i,self.abmn[:,0]]=1;b[i,self.abmn[:,1]]=-1;c[i,self.abmn[:,2]]=1;c[i,self.abmn[:,3]]=-1
        self.b=b[:,:self.k].contiguous();self.c=c[:,:self.k].contiguous()
        self.T=None;self.U=None;self.sig=None
    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
    @torch.no_grad()
    def forward(self,m,warm=True):
        self.sync(); t=time.perf_counter(); m=torch.as_tensor(m,dtype=torch.float64,device=self.device).reshape(-1)
        sig=torch.full((len(self.active),),1e-8,device=self.device,dtype=torch.float64);sig[self.active]=torch.exp(-m)
        v=mv(self.L,sig); A=torch.sparse_csr_tensor(self.crow,self.col,v,size=(self.n,self.n),device=self.device)
        diag=v[self.dp];self.sync(); assemble=time.perf_counter()-t;t=time.perf_counter()
        U=torch.empty_like(self.q); iterations=[]; residuals=[]
        # Free previous fields only after successfully solving all blocks.
        for j in range(0,self.k,self.batch):
            sl=slice(j,min(j+self.batch,self.k)); x0=self.Uprev[:,sl] if warm and self.Uprev is not None else None
            u,it,res=pcg(A,self.q[:,sl].contiguous(),diag,x0,tol=self.tol)
            U[:,sl]=u;iterations.append(it);residuals.append(res)
        self.sync(); solve=time.perf_counter()-t;t=time.perf_counter()
        T=torch.sparse.mm(self.Et,U); pred=((self.c@T)*self.b).sum(1)
        reciprocity=float((T-T.T).norm()/T.norm().clamp_min(1e-30))
        if reciprocity>5e-6: raise RuntimeError(f'Reciprocidad discreta incompatible {reciprocity:.3e}')
        self.Uprev=U;self.U=U;self.T=T;self.sig=sig
        self.sync(); return pred,dict(assembly_s=assemble,solve_s=solve,projection_s=time.perf_counter()-t,pcg_iterations=iterations,pcg_residual=max(residuals),reciprocity_relative=reciprocity)
    @torch.no_grad()
    def vjp(self,w):
        if self.U is None: raise RuntimeError('Primero ejecutar forward')
        w=torch.as_tensor(w,dtype=torch.float64,device=self.device).reshape(-1)
        if len(w)!=len(self.b): raise ValueError('Vector dual incompatible')
        K=self.c.T@(w[:,None]*self.b); K=(K+K.T)*.5
        V=self.U@K; ga=torch.empty(len(self.rows),device=self.device,dtype=torch.float64)
        # Derivada de los valores almacenados de A: -[U K U^T]_ij.
        chunk=max(1,4_000_000//self.k)
        for j in range(0,len(ga),chunk):
            sl=slice(j,j+chunk);ga[sl]=-(V[self.rows[sl]]*self.U[self.cols[sl]]).sum(1)
        gm=-self.sig*mv(self.Lt,ga)
        return gm[self.active]


def from_legacy(mesh,active,coords,abmn,dc,maps,cfg,device,batch=24,tol=1e-8):
    """Use actual legacy SimPEG matrices, not a replacement discretization.
    Validate A at two conductivity models and source/receiver interpolation.
    """
    from discretize.utils.matrix_utils import get_framework,set_framework
    old=get_framework();ta=cfg.torch_is_active
    try:
        cfg.torch_is_active=False;set_framework('scipy')
        ids=np.unique(abmn); local=np.searchsorted(ids,abmn); xyz=coords[ids-1]
        P=sp.csr_matrix(mesh.get_interpolation_matrix(xyz,location_type='N'))
        E=(P[:-1]-sp.vstack([P[-1]]*(len(ids)-1))).T.tocsr()
        a,b,m,n=abmn[0]-1
        rx=dc.receivers.Dipole(locations_m=coords[[m]],locations_n=coords[[n]],data_type='volt')
        src=dc.sources.Dipole(receiver_list=[rx],location_a=coords[a],location_b=coords[b]);survey=dc.survey.Survey([src],survey_type='dipole-dipole')
        ext=dc.simulation.Simulation3DNodal(mesh,survey=survey,sigmaMap=maps.IdentityMap(nP=mesh.nC),bc_type='Robin')
        aa,bb,mm,nn=local[0]; q=np.asarray(src.eval(ext)).reshape(-1); qr=(P[aa]-P[bb]).toarray().ravel();pr=sp.csr_matrix(rx.getP(mesh,'N')); rr=P[mm]-P[nn]
        if not np.allclose(q,qr,rtol=1e-12,atol=1e-12) or (pr-rr).nnz and np.max(np.abs((pr-rr).data))>1e-12:raise RuntimeError('Convención fuente/receptor incompatible')
        sig=np.full(mesh.nC,.01);sig[~active]=1e-8;ext.model=sig;A0=sp.csr_matrix(ext.getA());A0.sort_indices()
        G=sp.csr_matrix(mesh.nodal_gradient); M=sp.csr_matrix(mesh.get_edge_inner_product(sig));off=M-sp.diags(M.diagonal());off.eliminate_zeros()
        if off.nnz:raise RuntimeError('Producto de aristas no diagonal')
        Qe=sp.csr_matrix(mesh.get_edge_inner_product_deriv(np.ones(mesh.nC))(np.ones(G.shape[0])))
        L,A0,dp=assembly_map(G,Qe,sp.csr_matrix(ext._AvgBC),A0)
        errors=[]; rng=np.random.default_rng(827)
        for s in (sig,np.where(active,.01*np.exp(.5*rng.normal(size=mesh.nC)),1e-8)):
            ext.model=s; ref=sp.csr_matrix(ext.getA());ref.sort_indices()
            if not np.array_equal(A0.indptr,ref.indptr) or not np.array_equal(A0.indices,ref.indices):raise RuntimeError('Patrón de A varía con el modelo')
            err=np.linalg.norm(L@s-ref.data)/np.linalg.norm(ref.data);errors.append(float(err))
            if err>1e-10:raise RuntimeError(f'Ensamblaje no equivalente {err:.3e}')
            asym=ref-ref.T
            if asym.nnz and np.linalg.norm(asym.data)/np.linalg.norm(ref.data)>1e-12:raise RuntimeError('A no simétrica')
        return ReciprocalDC(L,A0,dp,E,local,active,device,batch,tol),dict(assembly_relative=errors,electrodes=len(ids),basis_rhs=len(ids)-1,source_receiver_parity=True)
    finally:
        cfg.torch_is_active=ta;set_framework(old)
