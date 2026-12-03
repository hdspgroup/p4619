"""Extensión PP/DD de la base recíproca V3, con índices dispersos por dato.
Convención: -1 representa el retorno remoto de un polo (no un electrodo).
La matriz nodal y el PCG son los mismos que en ert_reciproco.py.
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import torch
from .ert_reciproco import assembly_map, csr, mv, pcg

class IndexedReciprocalDC:
    def __init__(self,L,A0,dp,E,abmn,active,device='cuda:0',batch=24,tol=1e-8):
        self.device=torch.device(device);self.batch=batch;self.tol=tol
        self.L=csr(L,self.device);self.Lt=csr(L.T,self.device)
        self.crow=torch.as_tensor(A0.indptr.astype(np.int32),device=device);self.col=torch.as_tensor(A0.indices.astype(np.int32),device=device)
        self.rows=torch.as_tensor(np.repeat(np.arange(A0.shape[0]),np.diff(A0.indptr)),dtype=torch.long,device=device)
        self.cols=self.col.long();self.dp=torch.as_tensor(dp,dtype=torch.long,device=device)
        self.E=csr(E,self.device);self.Et=csr(E.T,self.device);self.n=A0.shape[0];self.k=E.shape[1]
        self.q=self.E.to_dense();self.active=torch.as_tensor(active,dtype=torch.bool,device=device)
        abmn=np.asarray(abmn,int)
        if abmn.ndim!=2 or abmn.shape[1]!=4 or (abmn<-1).any() or (abmn>=self.k).any() or (abmn[:,[0,2]]<0).any():raise ValueError('Índices PP/DD inválidos')
        self.indices=torch.as_tensor(np.where(abmn<0,self.k,abmn),dtype=torch.long,device=device)
        self.Uprev=self.U=self.T=self.sig=None
    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
    def project(self,T):
        # E^T A^-1 E; T[M,A]-T[N,A]-T[M,B]+T[N,B]. Polo remoto = cero.
        a,b,m,n=self.indices.T; P=torch.nn.functional.pad(T,(0,1,0,1))
        return P[m,a]-P[n,a]-P[m,b]+P[n,b]
    @torch.no_grad()
    def forward(self,m,warm=True):
        self.sync();t=time.perf_counter();m=torch.as_tensor(m,dtype=torch.float64,device=self.device).reshape(-1)
        sig=torch.full((len(self.active),),1e-8,device=self.device,dtype=torch.float64);sig[self.active]=torch.exp(-m)
        v=mv(self.L,sig);A=torch.sparse_csr_tensor(self.crow,self.col,v,size=(self.n,self.n),device=self.device)
        diag=v[self.dp];self.sync();assemble=time.perf_counter()-t;t=time.perf_counter()
        U=torch.empty_like(self.q);iterations=[];residuals=[]
        for j in range(0,self.k,self.batch):
            sl=slice(j,min(j+self.batch,self.k));x0=self.Uprev[:,sl] if warm and self.Uprev is not None else None
            u,it,res=pcg(A,self.q[:,sl].contiguous(),diag,x0,tol=self.tol)
            U[:,sl]=u;iterations.append(it);residuals.append(res)
        self.sync();solve=time.perf_counter()-t;t=time.perf_counter()
        T=torch.sparse.mm(self.Et,U);pred=self.project(T)
        reciprocity=float((T-T.T).norm()/T.norm().clamp_min(1e-30))
        if reciprocity>5e-6:raise RuntimeError(f'Reciprocidad discreta incompatible {reciprocity:.3e}')
        self.Uprev=self.U=U;self.T=T;self.sig=sig
        self.sync();return pred,dict(assembly_s=assemble,solve_s=solve,projection_s=time.perf_counter()-t,pcg_iterations=iterations,pcg_residual=max(residuals),reciprocity_relative=reciprocity)
    @torch.no_grad()
    def vjp(self,w):
        if self.U is None:raise RuntimeError('Primero ejecutar forward')
        w=torch.as_tensor(w,dtype=torch.float64,device=self.device).reshape(-1)
        if len(w)!=len(self.indices):raise ValueError('Vector dual incompatible')
        a,b,m,n=self.indices.T;k1=self.k+1
        # Suma dispersa de productos c_i b_i^T, sin almacenar matrices N x n_electrodos.
        K=torch.zeros(k1*k1,dtype=torch.float64,device=self.device)
        for row,col,sign in ((m,a,1),(n,a,-1),(m,b,-1),(n,b,1)):
            K.scatter_add_(0,row*k1+col,sign*w)
        K=K.reshape(k1,k1)[:self.k,:self.k];K=(K+K.T)*.5
        V=self.U@K;ga=torch.empty(len(self.rows),device=self.device,dtype=torch.float64)
        chunk=max(1,4_000_000//self.k)
        for j in range(0,len(ga),chunk):
            sl=slice(j,j+chunk);ga[sl]=-(V[self.rows[sl]]*self.U[self.cols[sl]]).sum(1)
        return (-self.sig*mv(self.Lt,ga))[self.active]
    @torch.no_grad()
    def jvp(self,v):
        if self.U is None:raise RuntimeError('JVP requiere forward')
        ds=torch.zeros_like(self.sig);ds[self.active]=-self.sig[self.active]*v.reshape(-1)
        vals=mv(self.L,ds);dA=torch.sparse_csr_tensor(self.crow,self.col,vals,size=(self.n,self.n),device=self.device)
        return self.project(-(self.U.T@torch.sparse.mm(dA,self.U)))

def from_legacy_indexed(mesh,active,coords,abmn,dc,maps,cfg,device,batch=24,tol=1e-8):
    """Construye A con el SimPEG instalado. Comprueba P, fuentes y receptores
    PP/DD contra el API real, y A(sigma) en dos estados independientes.
    Devuelve también un forward de referencia por factorización CPU de A de SimPEG.
    """
    from discretize.utils.matrix_utils import get_framework,set_framework
    old=get_framework();ta=cfg.torch_is_active
    try:
        cfg.torch_is_active=False;set_framework('scipy')
        P=sp.csr_matrix(mesh.get_interpolation_matrix(coords,location_type='N'));E=P.T.tocsr()
        a,b,m,n=map(int,abmn[0]);pp=(b<0 and n<0)
        if pp:
            rx=dc.receivers.Pole(locations=coords[[m]],data_type='volt');src=dc.sources.Pole(receiver_list=[rx],location=coords[a]);typ='pole-pole'
            qr=P[a];rr=P[m]
        else:
            rx=dc.receivers.Dipole(locations_m=coords[[m]],locations_n=coords[[n]],data_type='volt');src=dc.sources.Dipole(receiver_list=[rx],location_a=coords[a],location_b=coords[b]);typ='dipole-dipole'
            qr=P[a]-P[b];rr=P[m]-P[n]
        sv=dc.survey.Survey([src],survey_type=typ)
        ext=dc.simulation.Simulation3DNodal(mesh,survey=sv,sigmaMap=maps.IdentityMap(nP=mesh.nC),bc_type='Robin')
        q=np.asarray(src.eval(ext)).reshape(-1);pr=sp.csr_matrix(rx.getP(mesh,'N'))
        diff=pr-rr
        if not np.allclose(q,qr.toarray().ravel(),rtol=1e-12,atol=1e-12) or (diff.nnz and np.max(abs(diff.data))>1e-12):raise RuntimeError('Convención fuente/receptor incompatible')
        sig=np.full(mesh.nC,.01);sig[~active]=1e-8;ext.model=sig;A0=sp.csr_matrix(ext.getA());A0.sort_indices()
        G=sp.csr_matrix(mesh.nodal_gradient);M=sp.csr_matrix(mesh.get_edge_inner_product(sig));off=M-sp.diags(M.diagonal());off.eliminate_zeros()
        if off.nnz:raise RuntimeError('Producto de aristas no diagonal: esta extensión requiere malla tensorial ortogonal')
        Qe=sp.csr_matrix(mesh.get_edge_inner_product_deriv(np.ones(mesh.nC))(np.ones(G.shape[0])))
        L,A0,dp=assembly_map(G,Qe,sp.csr_matrix(ext._AvgBC),A0)
        errors=[];rng=np.random.default_rng(827)
        for s in (sig,np.where(active,.01*np.exp(.5*rng.normal(size=mesh.nC)),1e-8)):
            ext.model=s;ref=sp.csr_matrix(ext.getA());ref.sort_indices()
            if not np.array_equal(A0.indptr,ref.indptr) or not np.array_equal(A0.indices,ref.indices):raise RuntimeError('Patrón A variable')
            er=float(np.linalg.norm(L@s-ref.data)/np.linalg.norm(ref.data));errors.append(er)
            if er>1e-10:raise RuntimeError(f'Ensamblaje no equivalente: {er}')
            asym=ref-ref.T
            if asym.nnz and np.linalg.norm(asym.data)/np.linalg.norm(ref.data)>1e-12:raise RuntimeError('A no simétrica')
        def reference(m):
            # Matriz DIRECTA de SimPEG; no usa L ni PCG de la inversión.
            old2=get_framework();ta2=cfg.torch_is_active
            try:
                cfg.torch_is_active=False;set_framework('scipy');ss=np.full(mesh.nC,1e-8);ss[active]=np.exp(-np.asarray(m).reshape(-1));ext.model=ss
                A=sp.csc_matrix(ext.getA());lu=splu(A);T=P@lu.solve(E.toarray());T=np.pad(T,((0,1),(0,1)))
                aa,bb,mm,nn=np.asarray(abmn).T
                return T[mm,aa]-T[nn,aa]-T[mm,bb]+T[nn,bb]
            finally:cfg.torch_is_active=ta2;set_framework(old2)
        return IndexedReciprocalDC(L,A0,dp,E,abmn,active,device,batch,tol), reference,dict(assembly_relative=errors,electrodes=len(coords),basis_rhs=len(coords),source_receiver_parity=True,survey=typ,reference='SimPEG getA + scipy splu, proyección PP/DD')
    finally:cfg.torch_is_active=ta;set_framework(old)
