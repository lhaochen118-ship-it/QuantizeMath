import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(4)
d=200
# structured (non-rotation-invariant) covariance: outlier channel scales x correlated core
sc=np.exp(rng.standard_normal(d)*0.8); sc[:5]*=8
M=rng.standard_normal((d,60)); Cc=M@M.T/60+0.2*np.eye(d); Cc/=np.sqrt(np.outer(np.diag(Cc),np.diag(Cc)))
Sig=Cc*np.outer(sc,sc)
Lc=np.linalg.cholesky(Sig)
for n in [150,400,2000]:
    for rel in [1e-3,1e-2,1e-1,1.0]:
        delta=rel*np.mean(np.diag(Sig))
        th=damped_error_anisotropic(Sig,n,delta).sum()
        sims=[]
        for r in range(20):
            X=rng.standard_normal((n,d))@Lc.T; H=X.T@X/n
            sims.append(predicted_error(H+delta*np.eye(d),Sig).sum())
        print(f"n={n} reldamp={rel}: sim {np.mean(sims):.2f}±{np.std(sims)/np.sqrt(20):.2f} th {th:.2f}  (RTN {np.trace(Sig):.2f}, oracle {pivots(Sig).sum():.2f})")
