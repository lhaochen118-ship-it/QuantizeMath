import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(1)
# ---- Thm 2 exact finite-sample
d,n,R=20,40,20000
M=rng.standard_normal((d,d))*np.linspace(0.2,2,d); Sig=M@M.T/d+0.1*np.eye(d)
Lc=np.linalg.cholesky(Sig)
D=pivots(Sig); p=d-1-np.arange(d)
pred_test=np.sum(D*(n-1)/(n-1-p)); pred_train=np.sum(D*(n-p)/n)
te=tr=0
for r in range(R):
    X=rng.standard_normal((n,d))@Lc.T; H=X.T@X/n
    te+=predicted_error(H,Sig).sum(); tr+=pivots(H).sum()
print("Thm2 test  MC/pred", te/R/pred_test, " train MC/pred", tr/R/pred_train, " RTN", np.trace(Sig), "oracle", D.sum(), "pred test", pred_test)
# isotropic
Sig=np.eye(d); te=0
for r in range(R//4):
    X=rng.standard_normal((n,d)); te+=predicted_error(X.T@X/n,Sig).sum()
print("isotropic GPTQ test/RTN MC", te/(R//4)/d, " pred", np.sum((n-1)/(n-1-p))/d)
