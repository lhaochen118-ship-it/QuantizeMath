import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(4)
d=200
sc=np.exp(rng.standard_normal(d)*0.8); sc[:5]*=8
M=rng.standard_normal((d,60)); Cc=M@M.T/60+0.2*np.eye(d); Cc/=np.sqrt(np.outer(np.diag(Cc),np.diag(Cc)))
Sig=Cc*np.outer(sc,sc)
num=den=0
for t in range(d-1):
    F=slice(t+1,d); SF=Sig[F,F]; b=np.linalg.solve(SF,Sig[F,t]); D=Sig[t,t]-Sig[F,t]@b
    Si=np.linalg.inv(SF); num+=D*np.trace(Si); den+=b@Si@b
theta=num/den; md=np.mean(np.diag(Sig))
print("theta*", theta, " relative theta*/meandiag", theta/md)
for n in [1000,4000,16000,64000]:
    f=lambda ld: damped_error_anisotropic(Sig,n,np.exp(ld)).sum()
    r=minimize_scalar(f,bounds=(np.log(1e-6*md),np.log(10*md)),method='bounded',options={'xatol':1e-3})
    f0=damped_error_anisotropic(Sig,n,1e-9*md).sum()
    print(f"n={n}: DE-optimal delta*/meandiag={np.exp(r.x)/md:.2e}  theta*/n/meandiag={theta/n/md:.2e}  gain(undamped->opt)={f0-r.fun:.4f}  excess(undamped-oracle)={f0-pivots(Sig).sum():.3f}")
