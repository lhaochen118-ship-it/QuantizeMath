"""Bounded-condition extension of rotation_risk. All actions use B.T @ B."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln

from qcalib.rotation_risk import blocks_of, coefficients


def _check(parts, K):
    if not parts or not np.isfinite(K) or K < 1:
        raise ValueError("need a partition and finite K >= 1")
    return list(blocks_of(parts))


def _max_average(values, parts, K):
    # Optimal g_j is K above the optimal average and 1 below.
    w = np.asarray(parts, float)
    v = np.asarray(values, float)
    idx = np.argsort(v)
    s = np.r_[0, np.cumsum(w[idx])]
    t = np.r_[0, np.cumsum((w * v)[idx])]
    return float(np.max((t / K + (t[-1] - t)) / (s / K + (s[-1] - s))))


def sharp_constant(parts, K):
    """Limit of n(V-1), fixed d and K, normalized dither loss."""
    blocks = _check(parts, K)
    c = [a + (b + 1) / 2 - 1 / b for a, b, _ in blocks]
    return 0.0 if K == 1 else _max_average(c, parts, K)


def excess_bounds(n, parts, K):
    """Nonasymptotic minimax excess bounds, including singular designs."""
    blocks = _check(parts, K)
    d = sum(parts)
    if not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("sample size")
    if K == 1 or d == 1:
        return 0.0, 0.0
    delta = (np.sqrt(K) - 1) / (np.sqrt(K) + 1)
    lower = min(delta**2, d / max(n, 1)) / 4096
    upper = rtn_excess(d, K)
    if n > d:
        k = [coefficients(n, a, b)[1] for a, b, _ in blocks]
        upper = min(upper, _max_average(k, parts, K) - 1)
    return float(lower), float(upper)


def iw_factors(df, parts):
    """E[g_J(Sigma)]/g_J(E Sigma), ordinary inverse Wishart."""
    blocks = _check(parts, 1)
    r = df - sum(parts) - 1
    if not np.isfinite(r) or r <= 0:
        raise ValueError("finite prior mean required")
    out = []
    for a, b, _ in blocks:
        z = (r + a + 1 + np.arange(1, b + 1)) / 2
        out.append(np.exp(np.log(r / 2) + np.sum(gammaln(z - 1 / b) - gammaln(z))))
    return np.array(out)


def oracle_terms(Sigma, parts):
    """Last two dimensions are SPD matrices. Returns b*g_J for each block."""
    blocks = _check(parts, 1)
    if Sigma.shape[-2:] != (sum(parts),) * 2:
        raise ValueError("wrong dimension")
    x = np.log(np.linalg.cholesky(Sigma).diagonal(axis1=-2, axis2=-1))
    return np.stack([b * np.exp(2 * x[..., s].mean(-1)) for _, b, s in blocks], axis=-1)


def bayes_ratio(n, df, mean, parts):
    """Untruncated oracle-tilted IW prior. Not a finite-K lower bound."""
    if not isinstance(n, (int, np.integer)) or n < 0 or mean.ndim != 2:
        raise ValueError("sample size or prior mean")
    weights = oracle_terms(mean, parts) * iw_factors(df, parts)
    return float(np.average(1 / iw_factors(df + n, parts), weights=weights))


def ridge_constant(Sigma, h):
    """Full-block limit of n times excess for rel=h/sqrt(n)."""
    lam = np.linalg.eigvalsh(Sigma)
    if lam.min() <= 0 or not np.isfinite(h) or h < 0:
        raise ValueError("positive spectrum and nonnegative h required")
    d = len(lam)
    return float((d + 1) / 2 - 1 / d + h**2 * np.var(lam.mean() / lam) / 2)


def _clip_logs(x, width):
    # Project to a bounded range while preserving the sum.
    if np.ptp(x) <= width:
        return x
    lo, hi = x.min(), x.max() - width
    for _ in range(60):
        t = (lo + hi) / 2
        if np.clip(x, t, t + width).sum() < x.sum():
            lo = t
        else:
            hi = t
    y = np.clip(x, lo, lo + width)
    return y + (x - y).mean()


def cap_action(B, parts, K):
    """Weakly improve every dither loss for cond(Sigma)<=K. No test data."""
    blocks = _check(parts, K)
    if B.shape != (sum(parts),) * 2 or not np.isfinite(B).all():
        raise ValueError("invalid action")
    C = np.array(B, dtype=float, copy=True)
    radius = (K - 1) / (2 * np.sqrt(K))
    for a, b, s in blocks:
        if np.any(C[s, a + b :]) or abs(np.linalg.slogdet(C[s, s])[1]) > 1e-8:
            raise ValueError(
                "expected block lower action with unit absolute determinants"
            )
        H = C[s, : a + b]
        if a:
            lengths = np.linalg.norm(H[:, :a], axis=1)
            bound = radius * np.linalg.norm(H[:, a:], axis=1)
            mask = lengths > bound
            H[mask, :a] *= (bound[mask] / lengths[mask])[:, None]
        if b > 1:
            U, sigma, Vt = np.linalg.svd(H, full_matrices=False)
            x = np.log(sigma)
            if np.ptp(x) > np.log(K) / 2:
                H[:] = (U * np.exp(_clip_logs(x, np.log(K) / 2))) @ Vt
    return C


def worst_gap(delta, K):
    """max tr(delta H) for I <= H <= K I, for metric or actual error Gram."""
    if K < 1 or not np.isfinite(K) or not np.allclose(delta, delta.T):
        raise ValueError("expected symmetric gap and finite K >= 1")
    eig = np.linalg.eigvalsh(delta)
    return float(eig.sum() + (K - 1) * np.maximum(eig, 0).sum())


def row_gap(old, new, center, K):
    """Exact worst increase per row over center <= H <= K center."""
    if K < 1 or not np.isfinite(K) or old.shape != new.shape or old.ndim != 2:
        raise ValueError("invalid row comparison")
    T = np.linalg.cholesky(center)
    p = (new - old) @ T
    q = (new + old) @ T
    trace = np.sum(p * q, axis=1)
    spread = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)
    return trace + (K - 1) * np.maximum(0, trace + spread) / 2


def rtn_excess(d, K):
    """Exact no-data minimax excess, all ordered block partitions."""
    if not isinstance(d, (int, np.integer)) or d < 1 or not np.isfinite(K) or K < 1:
        raise ValueError("dimension or condition bound")
    u = np.arange(d + 1, dtype=float) / d
    if K - 1 < 1e-4:
        # Avoid cancellation of the linear terms when K is almost one.
        return float(
            np.expm1(max(sum((u - u**j) * (1 - K) ** j / j for j in range(2, 7))))
        )
    return float(np.expm1(np.max(np.log1p((K - 1) * u) - u * np.log(K))))


def project_gram(S, K):
    """Frobenius projection onto PSD with condition bound K. Zero maps to zero."""
    if K < 1 or not np.isfinite(K) or not np.allclose(S, S.T):
        raise ValueError("symmetric Gram and finite K >= 1 required")
    x, U = np.linalg.eigh(S)
    if x[0] < -1e-10 * max(1.0, x[-1]):
        raise ValueError("indefinite Gram")
    if x[-1] <= 0:
        return np.zeros_like(S)
    if x[0] * K >= x[-1]:
        return S.copy()
    lo, hi = 0.0, x[-1] / K
    for _ in range(64):
        t = (lo + hi) / 2
        deriv = np.maximum(t - x, 0).sum() - K * np.maximum(x - K * t, 0).sum()
        if deriv < 0:
            lo = t
        else:
            hi = t
    t = (lo + hi) / 2
    return (U * np.clip(x, t, K * t)) @ U.T


def projected_action(S, parts, K):
    """K known. No need for invertible empirical Gram. See B2."""
    _check(parts, K)
    d = sum(parts)
    if S.shape != (d, d):
        raise ValueError("dimension")
    Q = project_gram(S, K)
    if not Q.any():
        return np.eye(d)
    L = np.linalg.cholesky(Q)
    v = np.sqrt(np.repeat(oracle_terms(Q, parts) / np.asarray(parts), parts))
    return solve_triangular(L.T, np.diag(v), lower=False).T
