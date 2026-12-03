"""Herramientas para evaluar covarianza de diferencias de potencial.
No se activan en la inversión V3: requieren varianzas de canales y corriente medidas.
"""
import numpy as np

def incidence(m,n,n_e):
    m=np.asarray(m,int)-1;n=np.asarray(n,int)-1
    if m.shape!=n.shape or m.ndim!=1 or np.any(m==n) or np.any(m<0) or np.any(n<0) or np.any(m>=n_e) or np.any(n>=n_e):raise ValueError('MN inválidos')
    B=np.zeros((len(m),n_e));i=np.arange(len(m));B[i,m]=1;B[i,n]=-1;return B

def block_covariance(m,n,channel_cov,current,resistance=None,sigma_current=None):
    C=np.asarray(channel_cov,float)
    if C.ndim==1:C=np.diag(C)
    if C.ndim!=2 or C.shape[0]!=C.shape[1] or not np.all(np.isfinite(C)) or not np.allclose(C,C.T) or np.linalg.eigvalsh(C).min()<-1e-12:raise ValueError('Covarianza de canales inválida')
    if not np.isfinite(current) or current==0:raise ValueError('Corriente inválida')
    B=incidence(m,n,len(C));out=B@C@B.T/current**2
    if sigma_current is not None:
        r=np.asarray(resistance,float)
        if r.shape!=(len(B),) or not np.all(np.isfinite(r)) or not np.isfinite(sigma_current) or sigma_current<0:raise ValueError('Incertidumbre de corriente inválida')
        out+=np.outer(r,r)*(sigma_current/current)**2
    return out
