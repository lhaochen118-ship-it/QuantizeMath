"""Minimax rotation metadata in independent two-coordinate blocks.

Budget counts only the rotation index. Continuous feedback is used offline.
"""

import numpy as np

from qcalib.angular_shape import cauchy, transpose


def split_bits(p, budget):
    if not isinstance(p, int) or p < 1 or not isinstance(budget, int) or budget < 0:
        raise ValueError("positive pair count and nonnegative integer budget")
    return [budget // p + (i < budget % p) for i in range(p)]


def excess(q):
    return (q - 1) ** 2 / (2 * q)


def pair_estimate(X, K):
    """Determinant-one proxy. X has shape (...,n,2)."""
    n = X.shape[-2]
    if X.shape[-1] != 2 or n < 3 or K < 1 or not np.isfinite(K):
        raise ValueError("need n>=3, finite K>=1 and pairs")
    if ((np.sqrt(K) - 1) / (np.sqrt(K) + 1)) ** 2 <= 1 / n and K <= 4:
        return np.broadcast_to(np.eye(2), X.shape[:-2] + (2, 2))
    if n < 27:
        loc, s = cauchy(X, True)
    else:
        m = n // 3
        m -= 1 - m % 2
        y = X[..., : 3 * m, 1] / X[..., : 3 * m, 0]
        loc = np.median(y[..., :m], axis=-1)
        s = np.median(abs(y[..., m : 2 * m] - y[..., 2 * m :]) / 2, axis=-1)
    Q = np.empty(loc.shape + (2, 2))
    Q[..., 0, 0] = 1 / s
    Q[..., 1, 0] = Q[..., 0, 1] = loc / s
    Q[..., 1, 1] = s + loc**2 / s
    val, V = np.linalg.eigh(Q)
    top = np.minimum(np.sqrt(K), np.maximum(1, val[..., 1]))
    return (V * np.stack((1 / top, top), axis=-1)[..., None, :]) @ transpose(V)


def rotation(theta):
    """First row is at angle theta in the original coordinates."""
    x, y = np.cos(theta), np.sin(theta)
    return np.stack((np.stack((x, y), -1), np.stack((-y, x), -1)), -2)


def choose(Q, bits):
    """Exact best index on the uniform projective grid, via adjacent brackets."""
    if Q.shape[-2:] != (2, 2) or not isinstance(bits, int) or not 0 <= bits <= 40:
        raise ValueError("expected 2x2 blocks and 0..40 bits")
    val, V = np.linalg.eigh(Q)
    if (val[..., 0] <= 0).any() or not np.allclose(
        val[..., 0] * val[..., 1], 1, atol=1e-8
    ):
        raise ValueError("expected positive determinant-one shape")
    N = 1 << bits
    angle = np.arctan2(V[..., 1, 0], V[..., 0, 0])
    opt = np.arctan(1 / np.sqrt(val[..., 1]))
    roots = (angle[..., None] + opt[..., None] * np.array([-1.0, 1.0])) * (N / np.pi)
    left = np.floor(roots).astype(np.int64)
    ids = np.concatenate((left, left + 1), axis=-1) % N
    R = rotation(ids * (np.pi / N))
    H = R @ Q[..., None, :, :] @ transpose(R)
    i = np.argmin(excess(H[..., 0, 0]), axis=-1)
    idx = np.take_along_axis(ids, i[..., None], axis=-1)[..., 0]
    R = rotation(idx * (np.pi / N))
    H = R @ Q @ transpose(R)
    C = np.broadcast_to(np.eye(2), Q.shape).copy()
    C[..., 1, 0] = -H[..., 1, 0] / H[..., 0, 0]
    return idx, C @ R


def trace_loss(B, Q):
    return np.sum((B @ Q) * B, axis=(-2, -1)) / 2
