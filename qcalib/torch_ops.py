"""Torch (float64, CPU) versions of the routines needed for real-layer validation."""
import torch

DT = torch.float64


def damped(H, rel):
    """GPTQ convention: A = H + rel * mean(diag H) * I."""
    return H + rel * H.diagonal().mean() * torch.eye(H.shape[0], dtype=H.dtype)


def upper_chol_inv(A):
    """Upper U with A^{-1} = U^T U. Falls back to extra jitter if needed."""
    jit = 0.0
    for _ in range(8):
        try:
            Ainv = torch.cholesky_inverse(torch.linalg.cholesky(A + jit * torch.eye(A.shape[0], dtype=A.dtype)))
            return torch.linalg.cholesky(Ainv, upper=True)
        except RuntimeError:
            jit = 1e-10 * A.diagonal().mean() if jit == 0 else jit * 10
    raise RuntimeError("cholesky failed")


def step_risks(A, B):
    """r_t = c_t^T B c_t with c_t the GPTQ feedback rows (Theorem 1)."""
    U = upper_chol_inv(A)
    C = U / U.diagonal()[:, None]
    return ((C @ B) * C).sum(1)


def sym_scales(W, bits):
    L = 2 ** (bits - 1) - 1
    return W.abs().amax(1).clamp_min(1e-12) / L, L


def gptq(W, A, bits, block=128):
    """Deterministic GPTQ (Frantar et al. 2023) with lazy block updates, symmetric per-row
    absmax grid fixed from the original weights, clipping at +-L."""
    W = W.clone().to(DT)
    m, d = W.shape
    s, L = sym_scales(W, bits)
    U = upper_chol_inv(A)
    Q = torch.zeros_like(W)
    for i1 in range(0, d, block):
        i2 = min(i1 + block, d)
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for j in range(i2 - i1):
            w = W1[:, j]
            q = torch.clamp(torch.round(w / s), -L, L) * s
            Q[:, i1 + j] = q
            e = (w - q) / U1[j, j]
            W1[:, j:] -= e[:, None] * U1[j, j:][None, :]
            Err[:, j] = e
        W[:, i2:] -= Err @ U[i1:i2, i2:]
    return Q


def rtn(W, bits):
    s, L = sym_scales(W.to(DT), bits)
    return torch.clamp(torch.round(W.to(DT) / s[:, None]), -L, L) * s[:, None]


def rel_err(W, Q, H):
    E = (Q - W.to(DT))
    return (torch.einsum("ri,ij,rj->", E, H, E) / torch.einsum("ri,ij,rj->", W.to(DT), H, W.to(DT))).item()


def predicted_rel_err(W, A, B, bits):
    """Theorem 1 prediction with dither step = per-row scale (no clipping)."""
    s, _ = sym_scales(W.to(DT), bits)
    num = (s ** 2).sum() / 12 * step_risks(A, B).sum()
    return (num / torch.einsum("ri,ij,rj->", W.to(DT), B, W.to(DT))).item()


def cv_choose(X, rels, folds=4, seed=0, rescale=True, groups=None):
    """Calibration-only damping choice: K-fold estimate of held-out sum_t c_t^T H_val c_t
    (Theorem 1). Weight-independent. The fold fits use n(K-1)/K rows; with rescale=True the
    selected damping is multiplied by (K-1)/K, following the large-n law delta* ~ theta/n
    (Proposition 4.3). Returns (best_rel, curve)."""
    n = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    if groups is None:  # rows are exchangeable: split rows at random
        perm = torch.randperm(n, generator=g)
        parts = torch.tensor_split(perm, folds)
    else:  # whole groups (e.g. calibration sequences) go to one fold, so correlated rows never straddle
        ug, inv = torch.unique(torch.as_tensor(groups), return_inverse=True)
        gp = torch.tensor_split(torch.randperm(len(ug), generator=g), folds)
        fold_of = torch.empty(len(ug), dtype=torch.long)
        for k, idx in enumerate(gp):
            fold_of[idx] = k
        rf = fold_of[inv]
        parts = [torch.nonzero(rf == k).flatten() for k in range(folds)]
        if min(len(p) for p in parts) == 0:
            return 1.0, torch.full((len(rels),), float("nan"), dtype=DT)
    curve = torch.zeros(len(rels), dtype=DT)
    for k in range(folds):
        fit = torch.cat([parts[j] for j in range(folds) if j != k])
        Xf, Xv = X[fit].to(DT), X[parts[k]].to(DT)
        Hf, Hv = Xf.T @ Xf / len(fit), Xv.T @ Xv / len(parts[k])
        for i, r in enumerate(rels):
            curve[i] += step_risks(damped(Hf, r), Hv).sum() / folds
    best = rels[int(torch.argmin(curve))]
    return (best * (folds - 1) / folds if rescale else best), curve


def stein_factors(A, H, n, mult=1.0):
    """Baranchik-type per-step shrinkage s_t = (1 - c_t (1-R_t^2)/R_t^2)_+ with
    c_t = mult*(p_t-2)/(n-p_t+3) for p_t >= 3 free coordinates (else s_t = 1), where
    R_t^2 = 1 - Dhat_t/Hhat_tt is the (uncentered) in-sample R^2 of step t's regression.
    Dhat_t is the residual mean square of the fitted (A-)regression on the calibration rows."""
    U = upper_chol_inv(A)
    C = U / U.diagonal()[:, None]
    Dh = ((C @ H) * C).sum(1)                         # in-sample residual c_t^T H c_t
    R2 = (1 - Dh / H.diagonal()).clamp_min(1e-300)
    d = H.shape[0]
    p = torch.arange(d - 1, -1, -1, dtype=DT)
    c = mult * (p - 2) / (n - p + 3)
    s = (1 - c * (1 - R2) / R2).clamp_min(0.0)
    s = torch.where(p >= 3, s, torch.ones_like(s))
    return s


def step_risks_scaled(A, B, s):
    """Theorem-1 risks with feedback rows c_t = e_t - s_t beta_t (scaled compensation)."""
    U = upper_chol_inv(A)
    C = U / U.diagonal()[:, None]
    C = C * s[:, None] + torch.diag(1 - s)            # keep the unit diagonal
    return ((C @ B) * C).sum(1)


def gptq_scaled(W, A, bits, s, block=128):
    """GPTQ whose step-t compensation is multiplied by s_t (Stein-GPTQ when s = stein_factors)."""
    W = W.clone().to(DT)
    m, d = W.shape
    sc, L = sym_scales(W, bits)
    U = upper_chol_inv(A)
    Us = U * s[:, None]
    Us.diagonal().copy_(U.diagonal())
    Q = torch.zeros_like(W)
    for i1 in range(0, d, block):
        i2 = min(i1 + block, d)
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        U1 = Us[i1:i2, i1:i2]
        for j in range(i2 - i1):
            w = W1[:, j]
            q = torch.clamp(torch.round(w / sc), -L, L) * sc
            Q[:, i1 + j] = q
            e = (w - q) / U1[j, j]
            W1[:, j:] -= e[:, None] * U1[j, j:][None, :]
            Err[:, j] = e
        W[:, i2:] -= Err @ Us[i1:i2, i2:]
    return Q
