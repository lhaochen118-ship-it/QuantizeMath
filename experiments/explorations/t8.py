import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(8)
def stein_rows(H, n, c_mult=1.0):
    C=feedback_matrix(H); d=H.shape[0]
    Dh=pivots(H); R2=1-Dh/np.diag(H)
    p=d-1-np.arange(d)
    s=np.ones(d)
    for t in range(d):
        if p[t]>=3:
            c=c_mult*(p[t]-2)/(n-p[t]+3)
            s[t]=max(0.0,1-c*(1-R2[t])/max(R2[t],1e-300))
    C2=C.copy()
    for t in range(d): C2[t,t+1:]*=s[t]
    return C2
def risk(C,S): return np.einsum('ti,ij,tj->',C,S,C)
cases={}
d=30
cases['isotropic']=np.eye(d)
M=rng.standard_normal((d,d)); cases['wishart-like']=M@M.T/d+0.05*np.eye(d)
M=rng.standard_normal((d,3)); cases['low-rank+noise']=M@M.T+0.1*np.eye(d)
a=0.9; cases['AR(0.9)']=a**np.abs(np.subtract.outer(np.arange(d),np.arange(d)))
cases['weak corr']=0.9*np.eye(d)+0.1*np.ones((d,d))/d*3
for n in [36,45,90,300]:
    for name,S in cases.items():
        L=np.linalg.cholesky(S); r0=[];r1=[];r2=[]
        for r in range(1500):
            X=rng.standard_normal((n,d))@L.T; H=X.T@X/n
            r0.append(risk(feedback_matrix(H),S)); r1.append(risk(stein_rows(H,n),S)); r2.append(risk(stein_rows(H,n,2.0),S))
        r0,r1,r2=map(np.array,(r0,r1,r2))
        print(f"n={n:3d} {name:15s} GPTQ {r0.mean():8.3f}  Stein(c) {r1.mean():8.3f} ({(r1-r0).mean()/ (r1-r0).std()*np.sqrt(len(r0)):+.1f}se)  Stein(2c) {r2.mean():8.3f}   oracle {pivots(S).sum():.3f} RTN {np.trace(S):.3f}")
