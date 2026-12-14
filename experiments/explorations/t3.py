import numpy as np, sys, time
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(2)
d=800
lam=np.arange(1,d+1)**-1.0; lam=lam/lam.mean()   # power-law spectrum, mean 1
O=haar_orthogonal(d,rng); Sig=(O*lam)@O.T
D=pivots(Sig)
alphas=(d-np.arange(d))/d
prof=oracle_profile(alphas[::50],lam)
print("Thm3 oracle profile: sim vs theory")
for a,x,y in zip(alphas[::50],[D[i:i+10].mean() for i in range(0,d,50)],prof): print(f"  alpha={a:.3f} sim={x:.4f} th={y:.4f}")
A_grid=np.linspace(0,1,2001)[1:]
th_int=np.mean(oracle_profile(A_grid,lam))
print("normalized oracle GPTQ error sim", D.mean(), "theory", th_int, " RTN", lam.mean(), " geo-mean", np.exp(np.mean(np.log(lam))))
# in-sample / test with sampling
c=0.5; n=int(d/c)
X=rng.standard_normal((n,d))*np.sqrt(lam) @ O.T
H=X.T@X/n
tr=pivots(H); te=predicted_error(H,Sig)
for i in range(0,d,100):
    a=alphas[i]; th=oracle_profile([a],lam)[0]
    print(f"  alpha={a:.3f} train sim={tr[i:i+20].mean():.4f} th={th*(1-c*a):.4f} | test sim={te[i:i+20].mean():.4f} th={th/(1-c*a):.4f}")
print("totals: train", tr.mean(), np.mean(oracle_profile(A_grid,lam)*(1-c*A_grid)), " test", te.mean(), np.mean(oracle_profile(A_grid,lam)/(1-c*A_grid)))
