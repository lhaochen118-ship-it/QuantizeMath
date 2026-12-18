"""Scale-shape calibration and a symmetric packed GPTQ reference."""

import struct

import numpy as np
from scipy.linalg import solve_triangular

MODES = ("raw01", "raw10", "raw100", "signCov", "sqrtCov", "Tyler2", "spike")
HEADER = struct.Struct("<4sIIBH")


def unit_rows(X):
    """Scale before norm to avoid under/overflow. Zeros carry no angular data."""
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("expected finite rows")
    s = np.max(np.abs(X), axis=1)
    if (s == 0).any():
        raise ValueError("zero direction")
    U = X / s[:, None]
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def trace_one(Q):
    return Q * (len(Q) / np.trace(Q))


def update(U, Q):
    """Tyler map, normalized to average eigenvalue one."""
    V = solve_triangular(np.linalg.cholesky(Q), U.T, lower=True)
    weights = 1 / np.sum(V * V, axis=0)
    return trace_one((U.T * weights) @ U)


def metric(X, mode):
    if mode not in MODES or X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
        raise ValueError("invalid calibration")
    X = X[np.any(X != 0, axis=1)]
    I = np.eye(X.shape[1])
    if not len(X):
        return I
    reg = {"raw01": 0.01, "raw100": 1.0}.get(mode, 0.1)
    if mode in ("signCov", "Tyler2"):
        U = unit_rows(X)
        A = trace_one(U.T @ U)
        if mode == "Tyler2":
            for _ in range(2):
                A = update(U, A + reg * I)
    else:
        if mode == "sqrtCov":
            X = X / np.sqrt(np.linalg.norm(X, axis=1, keepdims=True))
        A = trace_one(X.T @ X)
    return A + reg * I


def feedback(A):
    """Unit upper. The reversed inverse Cholesky avoids forming A^{-1}."""
    L = np.linalg.cholesky(A[::-1, ::-1])
    U = solve_triangular(L, np.eye(len(L)), lower=True)[::-1, ::-1]
    return U / np.diag(U)[:, None]


def encode(W, C, bits, group=128):
    """Fixed absmax per group. Delay only updates outside the active tile."""
    m, d = W.shape
    if bits not in (3, 4) or C.shape != (d, d) or group < 1 or not np.isfinite(W).all():
        raise ValueError("shape or format")
    k = 2 ** (bits - 1) - 1
    s = np.stack(
        [np.max(abs(W[:, j : j + group]), axis=1) / k for j in range(0, d, group)],
        axis=1,
    )
    s = np.maximum(s, 2.0**-24).astype("<f2")
    if not np.isfinite(s).all():
        raise ValueError("nonfinite FP16 scale")
    steps = s.astype(float)
    X = np.array(W, dtype=float, order="F", copy=True)
    Z = np.empty((m, d), dtype="u1")
    for a in range(0, d, 32):
        end = min(d, a + 32)
        err = np.empty((m, end - a), order="F")
        for j in range(a, end):
            scale = steps[:, j // group]
            z = np.rint(X[:, j] / scale).clip(-k, k)
            Z[:, j] = z + k
            e = z * scale - X[:, j]
            err[:, j - a] = e
            X[:, j + 1 : end] += e[:, None] * C[j, j + 1 : end]
        if end < d:
            X[:, end:] += err @ C[a:end, end:]
    codes = np.packbits(
        (Z[:, :, None] >> np.arange(bits, dtype="u1")) & 1, bitorder="little"
    )
    return HEADER.pack(b"QM06", m, d, bits, group) + s.tobytes() + codes.tobytes()


def decode(buf):
    magic, m, d, b, g = HEADER.unpack_from(buf)
    if magic != b"QM06" or b not in (3, 4) or not g or not m or not d:
        raise ValueError("bad header")
    count = m * ((d + g - 1) // g)
    p = HEADER.size + count * 2
    if len(buf) != p + (m * d * b + 7) // 8:
        raise ValueError("wrong size")
    s = np.frombuffer(buf, dtype="<f2", count=count, offset=HEADER.size).reshape(m, -1)
    if (s <= 0).any() or not np.isfinite(s).all():
        raise ValueError("bad scale")
    raw = np.unpackbits(
        np.frombuffer(buf, dtype="u1", offset=p), bitorder="little", count=m * d * b
    )
    z = raw.reshape(m, d, b) @ (1 << np.arange(b, dtype="u1"))
    if (z == 2**b - 1).any():
        raise ValueError("reserved code")
    return (z.astype(float) - (2 ** (b - 1) - 1)) * np.repeat(s, g, axis=1)[:, :d]
