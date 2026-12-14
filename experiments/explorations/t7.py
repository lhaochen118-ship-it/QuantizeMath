import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(7)
# Minimax check: build Sigma from modified-Cholesky params (D_t, beta_t); scale one beta.
d,n=12,40
Dp=rng.uniform(0.5,2,d)
def build(betas):
    # x_t = beta_t^T x_{>t} + eps_t  (t from d-1 down to 0): Sigma via sequential construction
    S=np.zeros((d,d)); S[d-1,d-1]=Dp[d-1]
    for t in range(d-2,-1,-1):
        F=slice(t+1,d); b=betas[t]
        S[t,F]=S[F,F]@b; S[F,t]=S[t,F]; S[t,t]=Dp[t]+b@S[F,F]@b
    return S
betas=[rng.standard_normal(d-1-t)*0.3 for t in range(d)]
p=d-1-np.arange(d); minimax=np.sum(Dp*(n-1)/(n-1-p))
for scale in [1,10,100]:
    b2=[b.copy() for b in betas]; b2[2]=b2[2]*scale
    S=build(b2); L=np.linalg.cholesky(S)
    print("pivots ok:",np.allclose(pivots(S),Dp))
    res={}
    for dl in [0.0,0.01,0.1]:
        v=[]
        for r in range(3000):
            X=rng.standard_normal((n,d))@L.T; H=X.T@X/n
            A=H+dl*np.mean(np.diag(H))*np.eye(d)
            v.append(predicted_error(A,S).sum())
        res[dl]=np.mean(v)
    print(f"beta scale {scale}: minimax {minimax:.3f} | undamped {res[0.0]:.3f}  rel-damp .01 {res[0.01]:.3f}  .1 {res[0.1]:.3f}")
