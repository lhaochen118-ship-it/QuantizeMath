"""Finite weights. One symmetric grid per output. Reverse the native GPTQ order."""

import numpy as np
from scipy.linalg import block_diag

from qcalib.core import feedback_matrix
from qcalib.rotation_risk import factor, quantize, realize


def loss(E, A):
    return float(np.sum((E @ A) * E))


def polar_block(H, width):
    if len(H) % width:
        raise ValueError("block width")
    blocks = []
    for j in range(0, len(H), width):
        u, s, v = np.linalg.svd(H[j : j + width, j : j + width], full_matrices=False)
        blocks.append(u @ v)
    return block_diag(*blocks)


def fit_codes(W, Q, s, A, k, with_grid=False):
    """Matched control. No change in number of scales. A SPD."""
    Z = np.rint(Q / s[:, None])
    path = [loss(Q - W, A)]

    def refit(Z, s):
        ZA = Z @ A
        den = np.sum(Z * ZA, axis=1)
        scale = np.maximum(0.0, np.sum(W * ZA, axis=1) / np.where(den > 0, den, 1.0))
        return np.where(den > 0, scale, s)

    s = refit(Z, s)
    path.append(loss(Z * s[:, None] - W, A))
    for sweep in range(4):
        D = Z * s[:, None] - W
        for j in range(W.shape[1] - 1, -1, -1):
            opt = Z[:, j] - (D @ A[:, j]) / A[j, j] / np.where(s > 0, s, 1.0)
            Z[:, j] = np.where(s > 0, np.rint(opt).clip(-k, k), Z[:, j])
            D[:, j] = Z[:, j] * s - W[:, j]
        s = refit(Z, s)
        path.append(loss(Z * s[:, None] - W, A))
    assert (np.diff(path) <= 1e-9).all() and abs(Z).max() <= k
    if with_grid:
        return Z, s, path
    return Z * s[:, None], path


def refine_rotation(W, Q, A, width, steps=6, initial=None):
    """Projected gradient, doubling curvature until the quadratic bound holds."""
    R = np.eye(W.shape[1]) if initial is None else initial.copy()
    if initial is not None:
        np.testing.assert_allclose(R.T @ R, np.eye(len(R)), atol=1e-10)
        if np.any(
            R[
                np.arange(len(R))[:, None] // width
                != np.arange(len(R))[None, :] // width
            ]
        ):
            raise ValueError("rotation outside partition")
    K = Q.T @ Q
    base = np.diag(K).mean() * np.diag(A).mean()
    if base <= 0:
        return R, [loss(Q @ R - W, A)]
    path = [loss(Q @ R - W, A)]
    for _ in range(steps):
        G = Q.T @ ((Q @ R - W) @ A)
        for j in range(60):
            L = base * 2**j
            P = polar_block(R - G / L, width)
            delta = P - R
            curv = loss(Q @ delta, A)
            if curv <= 0.9 * L * np.sum(delta**2) + 1e-14 * max(1, path[0]):
                break
        else:
            raise ArithmeticError("backtracking")
        R = P
        path.append(loss(Q @ R - W, A))
    assert np.max(np.diff(path)) < 1e-9
    np.testing.assert_allclose(R.T @ R, np.eye(len(R)), atol=1e-10)
    return R, path


def radius(E0, E, A):
    """Exact signed margin and nuclear norm under relative Loewner perturbations."""
    L = np.linalg.cholesky(A)
    H = L.T @ (E0.T @ E0 - E.T @ E) @ L
    eig = np.linalg.eigvalsh((H + H.T) * 0.5)
    norm = np.abs(eig).sum()
    return float(eig.sum()), float(norm), float(eig.sum() / norm) if norm else None


def candidates(W, X, bits):
    n, d = X.shape
    I = np.eye(d)
    S = X.T @ X / n
    ridge = np.trace(S) / d * I
    A = S + ridge

    def fixed(H):
        return quantize(W, feedback_matrix(H[::-1, ::-1])[::-1, ::-1], I, bits=bits)

    Q, _, s, _ = fixed(A)
    M, log = fit_codes(W, Q, s, A, 2 ** (bits - 1) - 1)
    B, log16 = refine_rotation(W, M, A, 16)
    R, log128 = refine_rotation(W, M, A, d)
    U = polar_block(M.T @ W, d)
    out = dict(
        rtn=quantize(W, I, I, bits=bits)[0],
        fixed01=fixed(S + 0.01 * ridge)[0],
        fixed1=Q,
        matched=M,
        block16=M @ B,
        full=M @ R,
        proc=M @ U,
    )
    for name, flag in [("plug", False), ("corrected", True)]:
        c, r = realize(factor(A, n, [d], flag), [d])
        out[name] = quantize(W, c, r, bits=bits)[0]
    return out, A, dict(matched=log, block16=log16, full=log128)
