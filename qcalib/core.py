"""Core routines for the statistical theory of calibration in second-order quantization.

Conventions (match the research document docs/RESEARCH.md):
  * A weight matrix W has shape (m, d); a layer computes y = W x with x in R^d.
  * GPTQ processes input coordinates in the order 0, 1, ..., d-1. When coordinate t is
    quantized, the coordinates t+1, ..., d-1 are still free and absorb the error.
  * The "working matrix" A is the (possibly damped) calibration second-moment matrix
    used by GPTQ, A = H_hat + delta * I with H_hat = X^T X / n.
  * The evaluation metric B is any PSD matrix (B = A: in-sample, B = Sigma: population,
    B = H_val: held-out data).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "gptq", "dither_quantizer", "round_quantizer", "inv_upper_cholesky",
    "feedback_matrix", "pivots", "predicted_error", "rtn_error",
    "g_transform", "oracle_profile", "free_compression_g",
    "damped_profile_haar", "ridge_risk_anisotropic", "damped_error_anisotropic",
    "haar_orthogonal", "cv_damping_curve",
]


# ----------------------------------------------------------------------------------------
# GPTQ (column-by-column OBS form, as in Frantar et al. 2023, without lazy batching)
# ----------------------------------------------------------------------------------------
def inv_upper_cholesky(A: np.ndarray) -> np.ndarray:
    """Upper-triangular U with A^{-1} = U^T U (the matrix GPTQ works with)."""
    Ainv = np.linalg.inv(A)
    Ainv = 0.5 * (Ainv + Ainv.T)
    return np.linalg.cholesky(Ainv).T  # Ainv = L L^T, U = L^T upper


def gptq(W: np.ndarray, A: np.ndarray, quant) -> np.ndarray:
    """Plain GPTQ / OBS sequential rounding with error feedback.

    quant(v, t) maps the current column values v (shape (m,)) of input coordinate t to
    grid points. Returns the quantized matrix W_hat.
    """
    W = np.array(W, dtype=np.float64, copy=True)
    d = W.shape[1]
    U = inv_upper_cholesky(A)
    Q = np.zeros_like(W)
    for t in range(d):
        v = W[:, t]
        q = quant(v, t)
        Q[:, t] = q
        err = (v - q) / U[t, t]
        if t + 1 < d:
            W[:, t + 1:] -= np.outer(err, U[t, t + 1:])
    return Q


def dither_quantizer(step, rng):
    """Uniform grid step*Z with subtractive dither (Schuchman). step: scalar or (m,) array."""
    def q(v, t):
        u = rng.uniform(-0.5, 0.5, size=v.shape)
        return step * (np.round(v / step + u) - u)
    return q


def round_quantizer(step, levels=None):
    """Deterministic round-to-nearest on step*Z, optionally clipped to +-levels*step."""
    def q(v, t):
        z = np.round(v / step)
        if levels is not None:
            z = np.clip(z, -levels, levels)
        return step * z
    return q


# ----------------------------------------------------------------------------------------
# Theorem 1: cascade-of-regressions representation
# ----------------------------------------------------------------------------------------
def feedback_matrix(A: np.ndarray) -> np.ndarray:
    """Rows c_t (t=0..d-1): c_t[t]=1, c_t[s]=0 for s<t, and c_t[t+1:] = -beta_t, where
    beta_t are the A-regression coefficients of coordinate t on the free set {t+1..d-1}.
    The GPTQ error vector is e = sum_t nu_t c_t with nu_t the per-step rounding errors."""
    U = inv_upper_cholesky(A)
    return U / np.diag(U)[:, None]


def pivots(A: np.ndarray) -> np.ndarray:
    """D_t = 1/[(A_{F'})^{-1}]_{tt}, F' = {t..d-1}: the A-conditional variance of x_t
    given the free coordinates (the in-sample GPTQ error weights)."""
    U = inv_upper_cholesky(A)
    return 1.0 / np.diag(U) ** 2


def predicted_error(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Per-step risks r_t = c_t^T B c_t. With dither of step Delta, the expected
    B-weighted error of one weight row is (Delta^2/12) * sum_t r_t (Theorem 1)."""
    C = feedback_matrix(A)
    return np.einsum("ti,ij,tj->t", C, B, C)


def rtn_error(B: np.ndarray) -> np.ndarray:
    return np.diag(B).copy()


# ----------------------------------------------------------------------------------------
# Theorem 3: free-probability profile of the pivots (rotation-invariant Sigma)
# ----------------------------------------------------------------------------------------
def g_transform(s, lam):
    """g(s) = int dmu(x)/(x+s) for the empirical spectral law of eigenvalues lam."""
    return np.mean(1.0 / (lam[None, :] + np.atleast_1d(s)[:, None]), axis=1)


def _solve_s(alpha, lam):
    """s>0 with s*g(s) = 1-alpha (equivalently df(s)/d = alpha)."""
    f = lambda s: s * g_transform(s, lam)[0] - (1.0 - alpha)
    lo, hi = 1e-14, 1.0
    while f(hi) < 0:
        hi *= 2.0
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=500)


def oracle_profile(alpha, lam):
    """Limit pivot profile D(alpha) = alpha / g(s_alpha), s_alpha*g(s_alpha) = 1-alpha.
    alpha = |{t} u F_t| / d = fraction of coordinates still unquantized (incl. t)."""
    alpha = np.atleast_1d(alpha)
    out = np.empty_like(alpha, dtype=float)
    for i, a in enumerate(alpha):
        if a >= 1.0:
            out[i] = 1.0 / np.mean(1.0 / lam)
        else:
            s = _solve_s(a, lam)
            out[i] = a / g_transform(s, lam)[0]
    return out


def free_compression_g(kappa, alpha, lam):
    """g_alpha(kappa) = tau((Sigma_k + kappa)^{-1}) for the compression of a Haar-rotated
    Sigma to a fraction alpha of the coordinates. Parametrized by sigma >= s_alpha:
    kappa = sigma - (1-alpha)/g(sigma),  g_alpha(kappa) = g(sigma)/alpha."""
    s0 = _solve_s(alpha, lam) if alpha < 1 else 0.0
    f = lambda sg: sg - (1 - alpha) / g_transform(sg, lam)[0] - kappa
    hi = max(1.0, 2 * kappa + s0 + 1)
    while f(hi) < 0:
        hi *= 2
    lo = max(s0, 1e-14)
    sig = lo if f(lo) >= 0 else brentq(f, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=500)
    return g_transform(sig, lam)[0] / alpha


def _kappa_of_delta(delta, gamma, galpha):
    """Solve delta = kappa*(1 - gamma*(1 - kappa*galpha(kappa))) for kappa >= 0."""
    f = lambda k: k * (1 - gamma * (1 - k * galpha(k))) - delta
    lo = 0.0
    if gamma >= 1.0:  # find the root of 1-gamma*(1-k g) = 0 as lower end
        h = lambda k: 1 - gamma * (1 - k * galpha(k))
        hi = 1.0
        while h(hi) < 0:
            hi *= 2
        lo = brentq(h, 1e-14, hi, xtol=1e-15, maxiter=500) if h(1e-14) < 0 else 0.0
    hi = max(1.0, 2 * delta + lo + 1)
    while f(hi) < 0:
        hi *= 2
    return brentq(f, max(lo, 1e-15), hi, xtol=1e-15, rtol=1e-13, maxiter=500)


def damped_profile_haar(alpha, c, delta, lam, eps=1e-4):
    """Deterministic equivalents for step at relative position alpha, aspect c = d/n,
    damping delta > 0, Haar-rotated population with eigenvalues lam.
    Returns (test, train, pivotA): population risk c_t^T Sigma c_t, in-sample residual
    c_t^T H_hat c_t, and the working pivot c_t^T A c_t."""
    gamma = alpha * c
    galpha = lambda k: free_compression_g(k, alpha, lam)

    def taus(dl):
        k = _kappa_of_delta(dl, gamma, galpha)
        ga = galpha(k)
        tR = (k / dl) * ga
        tRS = (k / dl) * (1 - k * ga)
        return tR, tRS

    tR, tRS = taus(delta)
    tRp, tRSp = taus(delta * (1 + eps))
    tRm, tRSm = taus(delta * (1 - eps))
    dtR = (tRp - tRm) / (2 * eps * delta)
    dtRS = (tRSp - tRSm) / (2 * eps * delta)
    tRR = -dtR            # tau(R^2)
    tRSR = -dtRS          # tau(R Sigma R)
    test = tRSR / tR ** 2
    pivotA = 1.0 / tR
    train = pivotA - delta * tRR / tR ** 2
    return test, train, pivotA


# ----------------------------------------------------------------------------------------
# Theorem 4 (general Sigma): ridge deterministic equivalent per GPTQ step
# ----------------------------------------------------------------------------------------
def ridge_risk_anisotropic(SigFF, sigFt, sig_tt, n, delta):
    """Deterministic equivalent of the population risk of ridge regression of x_t on x_F
    with n Gaussian samples and penalty delta (Hastie-Montanari-Rosset-Tibshirani 2022,
    Bach 2024). Returns (risk, noise variance D_t)."""
    p = SigFF.shape[0]
    if p == 0:
        return sig_tt, sig_tt
    ev, V = np.linalg.eigh(SigFF)
    ev = np.maximum(ev, 1e-300)
    beta = V @ ((V.T @ sigFt) / ev)
    D = sig_tt - sigFt @ beta
    b2 = (V.T @ beta) ** 2
    f = lambda k: k * (1 - np.sum(ev / (ev + k)) / n) - delta
    hi = 1.0
    while f(hi) < 0:
        hi *= 2
    lo = 0.0
    if p >= n:
        h = lambda k: 1 - np.sum(ev / (ev + k)) / n
        hh = 1.0
        while h(hh) < 0:
            hh *= 2
        lo = brentq(h, 1e-300, hh, xtol=1e-300, maxiter=1000)
    kap = brentq(f, max(lo, 1e-300), hi, xtol=1e-300, rtol=1e-13, maxiter=1000) if delta > 0 else lo
    df2 = np.sum(ev ** 2 / (ev + kap) ** 2)
    bias = kap ** 2 * np.sum(b2 * ev / (ev + kap) ** 2)
    var = D * df2 / n
    return D + (bias + var) / (1 - df2 / n), D


def damped_error_anisotropic(Sigma, n, delta):
    """Per-step deterministic-equivalent population risks of damped GPTQ (order 0..d-1)."""
    d = Sigma.shape[0]
    out = np.empty(d)
    for t in range(d):
        F = slice(t + 1, d)
        out[t], _ = ridge_risk_anisotropic(Sigma[F, F], Sigma[F, t], Sigma[t, t], n, delta)
    return out


# ----------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------
def haar_orthogonal(d, rng):
    Z = rng.standard_normal((d, d))
    Qm, R = np.linalg.qr(Z)
    return Qm * np.sign(np.diag(R))[None, :]


def cv_damping_curve(X, deltas, folds=2, rng=None, rel=True):
    """Quantization-free K-fold estimate of the held-out GPTQ error (Theorem 1 with
    B = held-out second moment) for each damping value. If rel, delta is relative to
    the mean diagonal of the fold's H_hat (GPTQ's 'percdamp' convention).
    Returns array (len(deltas),) of sum_t c_t^T H_val c_t averaged over folds."""
    n = X.shape[0]
    idx = np.arange(n) if rng is None else rng.permutation(n)
    parts = np.array_split(idx, folds)
    res = np.zeros(len(deltas))
    for k in range(folds):
        val = parts[k]
        fit = np.concatenate([parts[j] for j in range(folds) if j != k])
        Hf = X[fit].T @ X[fit] / len(fit)
        Hv = X[val].T @ X[val] / len(val)
        md = np.mean(np.diag(Hf))
        for i, dl in enumerate(deltas):
            lam = dl * md if rel else dl
            A = Hf + lam * np.eye(Hf.shape[0])
            res[i] += predicted_error(A, Hv).sum() / folds
    return res
