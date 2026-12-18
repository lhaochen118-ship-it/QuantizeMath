"""Small-dimensional references for unregularized angular shape experiments.

Batch axes precede n,d. The theoretical pilot solves the exact angular moment
equation. This reference checks its residual numerically by Jacobi quadrature.
"""

import numpy as np
from scipy.special import roots_jacobi

from qcalib.bounded_rotation import oracle_terms
from qcalib.rotation_risk import blocks_of


def coefficient(Sigma, parts):
    d = sum(parts)
    a = np.array([p + (b + 1) / 2 - 1 / b for p, b, _ in blocks_of(parts)])
    return float((1 + 2 / d) * np.average(a, weights=oracle_terms(Sigma, parts)))


def transpose(A):
    return A.swapaxes(-1, -2)


def angular_eigenvalues(lam, order=48):
    """Eigenvalues of d E[uu'] at positive shape eigenvalues lam."""
    d = lam.shape[-1]
    v, w = roots_jacobi(order, 0, d / 2 - 1)
    v = (v[:, None] + 1) / 2
    w = w / w.sum()
    den = v + (1 - v) * lam[..., None, :]
    return lam * np.sum(
        (w[:, None] / np.sqrt(np.prod(den, axis=-1, keepdims=True))) / den, axis=-2
    )


def one_step(U, K):
    """Traceless log pilot followed by a single Fisher correction. Unit rows."""
    if K < 1 or not np.isfinite(K):
        raise ValueError("K must be finite, >=1")
    n, d = U.shape[-2:]
    if (
        d < 2
        or n <= d
        or not np.allclose(np.linalg.norm(U, axis=-1), 1, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("need n>d>=2 and unit rows")
    target, V = np.linalg.eigh(transpose(U) @ U * (d / n))
    if (target <= 0).any():
        raise ValueError("singular angular moment")
    lam = target.copy()
    for _ in range(48):
        pred = angular_eigenvalues(lam)
        if np.max(abs(pred - target)) < 2e-12:
            break
        lam *= target / pred
        lam /= np.exp(np.log(lam).mean(-1, keepdims=True))
    residual = np.max(abs(angular_eigenvalues(lam, 80) - target), axis=-1)
    q = (V * lam[..., None, :]) @ transpose(V)
    denom = np.sum((U @ V) ** 2 / lam[..., None, :], axis=-1)
    T = transpose(U) @ (U / denom[..., None]) * (d / n)
    P = (1 + 2 / d) * T - 2 / d * q
    vals = np.linalg.eigvalsh(P)
    ok = (
        (residual < 1e-9)
        & (lam[..., -1] <= 2 * K * lam[..., 0])
        & (vals[..., 0] > 0)
        & (vals[..., -1] <= 2 * K * vals[..., 0])
    )
    return np.where(ok[..., None, None], P, np.eye(d)), ok, residual


def chart(X):
    """Full-block scatter for d>=3. Last axes n,d."""
    n, d = X.shape[-2:]
    if d < 3 or n <= d or np.any(X[..., 0] == 0):
        raise ValueError("chart needs n>d>=3 and nonzero first coordinates")
    Z = X / X[..., :1]
    return transpose(Z) @ Z


def cauchy(X, full):
    """Returns estimates of slope and scale. Scale unused for singleton."""
    count = 3 if full else 4
    if X.shape[-1] != 2 or X.shape[-2] < count or np.any(X[..., :count, 0] == 0):
        raise ValueError("invalid sample")
    y = np.sort(X[..., :count, 1] / X[..., :count, 0], axis=-1)
    gaps = np.diff(y, axis=-1)
    if full:
        return y[..., 1], np.sqrt(gaps[..., 0] * gaps[..., 1])
    j = np.argmin(gaps, axis=-1)
    return np.take_along_axis((y[..., 1:] + y[..., :-1]) / 2, j[..., None], axis=-1)[
        ..., 0
    ], None
