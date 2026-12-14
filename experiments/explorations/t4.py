import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(3)
d=600
lam=np.arange(1,d+1)**-1.0; lam=lam/lam.mean()
O=haar_orthogonal(d,rng); Sig=(O*lam)@O.T
alphas=(d-np.arange(d))/d
for c in [0.5,2.0]:
    n=int(d/c)
    X=rng.standard_normal((n,d))*np.sqrt(lam) @ O.T; H=X.T@X/n
    for delta in [0.003,0.03,0.3]:
        A=H+delta*np.eye(d)
        te=predicted_error(A,Sig); C=feedback_matrix(A); trn=np.einsum('ti,ij,tj->t',C,H,C)
        grid=np.linspace(0,1,201)[1:]
        th=np.array([damped_profile_haar(a,c,delta,lam) for a in grid])
        print(f"c={c} delta={delta}: test sim {te.mean():.4f} th {th[:,0].mean():.4f} | train sim {trn.mean():.4f} th {th[:,1].mean():.4f}")
