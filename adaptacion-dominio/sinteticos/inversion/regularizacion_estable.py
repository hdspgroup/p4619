"""Regularización cuadrática libre de referencia y productos de curvatura recíprocos.
No modifica el solver ni carga un modelo geológico. Todas las variables son ln(rho).
"""
import torch

class ModelRegularizer:
    def __init__(self, vol, dx,dy,dz, core_mask, lx, lz, sensitivity, alpha_s=1., low_strength=3.):
        self.vol=vol; self.shape=vol.shape; self.V=vol.sum(); self.core_mask=core_mask
        self.a=vol*core_mask; self.a=self.a/self.a.sum()
        # La referencia es una media del modelo actual: no se fija en la inicialización.
        positive=sensitivity[core_mask & (sensitivity>0)]
        if positive.numel()==0: raise ValueError('Sensibilidad nula en núcleo')
        self.med=positive.median(); self.weight=1+low_strength*self.med/(sensitivity+self.med)
        self.b=alpha_s*vol*self.weight/self.V
        self.edge=(.5*(vol[:,:,1:]+vol[:,:,:-1])*(lx/dx)**2/self.V,
                   .5*(vol[:,1:,:]+vol[:,:-1,:])*(lx/dy)**2/self.V,
                   .5*(vol[1:,:,:]+vol[:-1,:,:])*(lz/dz)**2/self.V)
        assert bool(torch.isfinite(self.weight).all())
    def components(self,m):
        v=m.reshape(self.shape); avg=(self.a*v).sum()
        s=.5*(self.b*(v-avg).square()).sum()
        xy=.5*((self.edge[0]*torch.diff(v,dim=2).square()).sum()+(self.edge[1]*torch.diff(v,dim=1).square()).sum())
        z=.5*(self.edge[2]*torch.diff(v,dim=0).square()).sum()
        return s,xy,z
    def __call__(self,m): return sum(self.components(m))
    @torch.no_grad()
    def hvp(self,m):
        # R(m) = .5 m^T H m; exact gradient/Hessian-vector of the quadratic.
        v=m.reshape(self.shape); r=v-(self.a*v).sum(); br=self.b*r
        g=br-self.a*br.sum()
        for dim,w in zip((2,1,0),self.edge):
            d=torch.diff(v,dim=dim)*w
            l=[slice(None)]*3;h=l.copy();l[dim]=slice(None,-1);h[dim]=slice(1,None)
            g[tuple(l)]-=d;g[tuple(h)]+=d
        return g.reshape(m.shape)
    @torch.no_grad()
    def diagonal(self):
        d=self.b*(1-2*self.a)+self.a.square()*self.b.sum()
        for dim,w in zip((2,1,0),self.edge):
            l=[slice(None)]*3;h=l.copy();l[dim]=slice(None,-1);h[dim]=slice(1,None)
            d[tuple(l)]+=w;d[tuple(h)]+=w
        return d

@torch.no_grad()
def reciprocal_jvp(engine,v):
    """Jv usando los mismos U=A^-1 E del forward; sin nuevas resoluciones PDE.
    dT=-U^T dA U, d sigma=-sigma*d ln(rho). No se ensambla J denso.
    """
    if engine.U is None: raise RuntimeError('JVP requiere un forward del modelo actual')
    ds=torch.zeros_like(engine.sig);ds[engine.active]=-engine.sig[engine.active]*v.reshape(-1)
    vals=torch.sparse.mm(engine.L,ds[:,None]).reshape(-1)
    dA=torch.sparse_csr_tensor(engine.crow,engine.col,vals,size=(engine.n,engine.n),device=engine.device)
    dT=-(engine.U.T@torch.sparse.mm(dA,engine.U))
    return ((engine.c@dT)*engine.b).sum(1)

@torch.no_grad()
def power_max(matvec,like,steps=8,seed=912):
    gen=torch.Generator(device='cpu').manual_seed(seed)
    x=torch.randn(like.shape,generator=gen,dtype=like.dtype).to(like.device)
    x=x/x.norm().clamp_min(1e-30)
    for _ in range(steps):
        y=matvec(x); n=y.norm()
        if not bool(torch.isfinite(n)) or float(n)<=0: raise RuntimeError('Curvatura espectral no válida')
        x=y/n
    val=float((x*matvec(x)).sum())
    if not val>0:raise RuntimeError('Curvatura no positiva')
    return val
