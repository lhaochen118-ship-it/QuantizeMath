import numpy as np, sys
sys.path.insert(0,'.')
from qcalib import *
rng=np.random.default_rng(0)
d,m=12,20000
M=rng.standard_normal((d,30)); A=M@M.T/30+0.05*np.eye(d)
M2=rng.standard_normal((d,40)); B=M2@M2.T/40
# feedback rows vs direct regression
C=feedback_matrix(A)
t=3; F=list(range(t+1,d)); beta=np.linalg.solve(A[np.ix_(F,F)],A[F,t])
print("row check", np.abs(C[t,t+1:]+beta).max(), C[t,t], np.abs(C[t,:t]).max())
print("pivot check", pivots(A)[t], A[t,t]-A[t,F]@beta)
W=rng.standard_normal((m,d))*3
step=0.7
Q=gptq(W,A,dither_quantizer(step,rng))
E=Q-W
emp_B=np.mean(np.einsum('ri,ij,rj->r',E,B,E)); emp_A=np.mean(np.einsum('ri,ij,rj->r',E,A,E))
print("B-error emp/pred", emp_B/(step**2/12*predicted_error(A,B).sum()))
print("A-error emp/pred", emp_A/(step**2/12*pivots(A).sum()))
Qr=round_quantizer(step)
Q2=gptq(W,A,Qr); E2=Q2-W
print("deterministic B-error emp/pred", np.mean(np.einsum('ri,ij,rj->r',E2,B,E2))/(step**2/12*predicted_error(A,B).sum()))
