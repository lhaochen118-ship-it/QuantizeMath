"""Full GPTQ feedback with a sample-space solve, plus a static asymmetric grid."""

import numpy as np
from scipy.linalg import solve

from qcalib.angular import HEADER, feedback, metric, unit_rows


def effective_rows(X, mode):
    """Represent metric(X,mode) as Z.T@Z + rel*I."""
    X = X[np.any(X != 0, axis=1)]
    if not len(X):
        raise ValueError("empty design")
    d = X.shape[1]

    def normalize(Y):
        return Y * np.sqrt(d / np.sum(Y * Y))

    Z = normalize(X)
    rel = 1.0 if mode == "raw100" else 0.1
    if mode == "Tyler2":
        U = unit_rows(X)
        Z = normalize(U)
        for _ in range(2):
            # Z = diag(f) U. Get the diagonal of Z (Z' Z+rel I)^-1 Z'.
            f2 = np.sum(Z * Z, axis=1)
            A = Z @ Z.T
            h = np.diag(solve(A + rel * np.eye(len(A)), A, assume_a="pos"))
            Z = normalize(U * np.sqrt(f2 / h)[:, None])
    elif mode == "sqrtCov":
        Z = normalize(X / np.sqrt(np.linalg.norm(X, axis=1, keepdims=True)))
    elif mode not in ("raw10", "raw100"):
        raise ValueError(mode)
    return Z, rel


def sample_feedback(X, mode, tile=256):
    n, d = X.shape
    if d <= n:
        return feedback(metric(X, mode))
    Z, reg = effective_rows(X, mode)
    C = np.zeros((d, d))
    M = np.eye(len(Z)) / reg
    for end in range(d, 0, -tile):
        j = max(end - tile, 0)
        A = Z[:, j:end]
        P = A.T @ M
        H = np.eye(end - j) + P @ A
        B = feedback(H)
        C[j:end, j:end] = B
        C[j:end, end:] = -(B @ P) @ Z[:, end:]
        if j:
            M -= P.T @ solve(H, P, assume_a="pos")
            M = (M + M.T) / 2
    return C


def grid(W, bits):
    m, d = W.shape
    if d % 32 or bits not in (3, 4):
        raise ValueError("need group-32 compatible shape and 3 or 4 bits")
    k = 2**bits - 1
    V = W.reshape(m, -1, 32)
    lo = np.minimum(V.min(-1), 0)
    hi = np.maximum(V.max(-1), 0)
    best = np.full_like(lo, np.inf)
    scale = np.zeros_like(lo)
    zero = np.zeros_like(lo)
    for a in (0.80, 0.90, 0.95, 1.0, 1.05):
        s = np.maximum((hi - lo) * (a / k), 2**-24).astype("<f2").astype(float)
        z = np.rint(-lo * a / s).clip(0, k)
        code = (np.rint(V / s[:, :, None]) + z[:, :, None]).clip(0, k)
        error = np.sum(((code - z[:, :, None]) * s[:, :, None] - V) ** 2, axis=-1)
        mask = error < best
        best[mask] = error[mask]
        scale[mask] = s[mask]
        zero[mask] = z[mask]
    if not np.isfinite(best).all():
        raise ValueError("scale overflow")
    return scale, zero


def pack(W, C, bits, params):
    m, d = W.shape
    scale, zero = params
    U = np.array(W, dtype=float, order="F", copy=True)
    Q = np.empty((m, d), dtype="u1")
    for j in range(0, d, 32):
        s, z = scale[:, j // 32], zero[:, j // 32]
        E = np.empty((m, 32), order="F")
        for i in range(j, j + 32):
            q = (np.rint(U[:, i] / s) + z).clip(0, 2**bits - 1)
            Q[:, i] = q
            e = (q - z) * s - U[:, i]
            E[:, i - j] = e
            U[:, i + 1 : j + 32] += e[:, None] * C[i, i + 1 : j + 32]
        if j + 32 < d:
            U[:, j + 32 :] += E @ C[j : j + 32, j + 32 :]
    codes = np.packbits(
        (Q[:, :, None] >> np.arange(bits, dtype="u1")) & 1, bitorder="little"
    )
    return (
        HEADER.pack(b"QM32", m, d, bits, 32)
        + scale.astype("<f2").tobytes()
        + zero.astype("u1").tobytes()
        + codes.tobytes()
    )


def unpack(buf):
    tag, m, d, b, g = HEADER.unpack_from(buf)
    if tag != b"QM32" or d % 32 or g != 32 or b not in (3, 4):
        raise ValueError("wrong format")
    count = m * d // g
    p = HEADER.size
    if len(buf) != p + 3 * count + m * d * b // 8:
        raise ValueError("wrong length")
    s = np.frombuffer(buf, dtype="<f2", count=count, offset=p).astype(float)
    z = np.frombuffer(buf, dtype="u1", count=count, offset=p + count * 2)
    if (z >= 2**b).any() or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("bad scale/zero")
    bits = np.unpackbits(
        np.frombuffer(buf, dtype="u1", offset=p + count * 3), bitorder="little"
    )
    q = bits.reshape(count, 32, b) @ (1 << np.arange(b, dtype="u1"))
    return ((q.astype(float) - z[:, None]) * s[:, None]).reshape(m, d)
