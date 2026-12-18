"""Finite block search with cross-block feedback and row-wise robust selection."""

import ctypes
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard

from qcalib.angular import HEADER, feedback


def bank():
    # Public Walsh signs, bit patterns 7, 13 and 25, permuted by a fixed multiplier.
    j = (np.arange(32) * 11 + 3) % 32
    masks = [np.diag([(-1) ** int(x & a).bit_count() for x in j]) for a in (7, 13, 25)]
    F = hadamard(32) / np.sqrt(32)
    return np.ascontiguousarray([np.eye(32), *masks, *(F @ D for D in masks)])


R = bank()
PLANS = {
    "C": ([0] * 8, [i / 100 for i in range(75, 111, 5)]),
    "S": ([0, 0, 1, 1, 2, 2, 3, 3], [0.9, 1.0] * 4),
    "R": ([0, 0, 4, 4, 5, 5, 6, 6], [0.9, 1.0] * 4),
}


def kernel(lib):
    fn = ctypes.CDLL(str(Path(lib).resolve())).select32
    fn.restype = None

    def arr(t):
        return np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS")

    f, i, u = arr(np.float64), arr(np.int32), arr(np.uint8)
    fn.argtypes = [ctypes.c_int] * 3 + [f, f, f, f, i, f, f, f, f, u, u]
    return fn


def blocks(H):
    d = len(H)
    assert d % 32 == 0 and H.shape == (d, d)
    # H = L L^T with L upper; C is the unit upper scalar feedback.
    L = np.linalg.cholesky(H[::-1, ::-1])[::-1, ::-1]
    from scipy.linalg import solve_triangular

    C = np.diag(L)[:, None] * solve_triangular(L, np.eye(d), lower=False)
    for j in range(0, d, 32):
        u = slice(j, j + 32)
        S = L[u, u] @ L[u, u].T
        B = (
            solve_triangular(C[u, u], C[u, j + 32 :], lower=False)
            if j + 32 < d
            else np.zeros((32, 0))
        )
        A = R @ S @ R.transpose(0, 2, 1)
        F = np.ascontiguousarray([feedback(a) for a in A])
        p = np.ascontiguousarray(
            np.diagonal(F @ A @ F.transpose(0, 2, 1), axis1=1, axis2=2)
        )
        yield j, S, B, F, p


def serialize(parts, b):
    scale, meta, q = parts
    m, g = scale.shape
    if b not in (3, 4) or q.shape != (m, g * 32) or meta.shape != (m, g):
        raise ValueError("bad dimensions")
    codes = np.packbits(
        (q[:, :, None] >> np.arange(b, dtype="u1")) & 1, bitorder="little"
    )
    return (
        HEADER.pack(b"SB09", m, g * 32, b, 32)
        + scale.astype("<f2").tobytes()
        + meta.tobytes()
        + codes.tobytes()
    )


def parse(buf):
    tag, m, d, b, n = HEADER.unpack_from(buf)
    if tag != b"SB09" or n != 32 or b not in (3, 4) or d % 32 or min(m, d) < 1:
        raise ValueError("invalid format")
    size = m * d // 32
    off = HEADER.size
    if len(buf) != off + 3 * size + m * d * b // 8:
        raise ValueError("invalid length")
    s = np.frombuffer(buf, "<f2", size, off).reshape(m, -1).astype(float)
    z = np.frombuffer(buf, "u1", size, off + 2 * size).reshape(m, -1)
    raw = np.unpackbits(
        np.frombuffer(buf, "u1", offset=off + 3 * size), bitorder="little"
    )
    q = raw.reshape(m, d, b) @ (1 << np.arange(b, dtype="u1"))
    if (z >> b).max() >= len(R) or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("invalid basis or scale")
    return (s, z, q), b


def unpack(buf):
    (s, z, q), b = parse(buf)
    y = (q.reshape(*s.shape, 32).astype(float) - (z[:, :, None] % (1 << b))) * s[
        :, :, None
    ]
    y = y.reshape(-1, 32)
    idx = (z >> b).ravel()
    for i in range(1, len(R)):
        mask = idx == i
        if mask.any():
            y[mask] = y[mask] @ R[i]
    return y.reshape(len(s), -1)


def encode(W, H, b, fn, plans=PLANS):
    m, d = W.shape
    assert b in (3, 4) and H.shape == (d, d) and np.isfinite(W).all()
    U = {k: W.copy() for k in plans}
    parts = {
        k: (
            np.empty((m, d // 32)),
            np.empty((m, d // 32), "u1"),
            np.empty((m, d), "u1"),
        )
        for k in plans
    }
    totals = {k: np.zeros(m) for k in plans}
    e = np.empty((m, 32))
    loss, s, z, q = np.empty(m), np.empty(m), np.empty(m, "u1"), np.empty((m, 32), "u1")
    for j, S, B, F, p in blocks(H):
        for k, (ids, clip) in plans.items():
            assert len(ids) == len(clip) > 0 and min(ids) >= 0 and max(ids) < len(R)
            v = U[k]
            fn(
                m,
                b,
                len(ids),
                np.ascontiguousarray(v[:, j : j + 32]),
                R,
                F,
                p,
                np.asarray(ids, np.int32),
                np.asarray(clip, float),
                e,
                loss,
                s,
                z,
                q,
            )
            if not np.isfinite(loss).all():
                raise ValueError("bad loss")
            np.testing.assert_allclose(
                np.sum((e @ S) * e, axis=1), loss, rtol=1e-9, atol=1e-13
            )
            totals[k] += loss
            a, h, w = parts[k]
            a[:, j // 32], h[:, j // 32], w[:, j : j + 32] = s, z, q
            if B.shape[1]:
                v[:, j + 32 :] += e @ B
    return parts, totals


def robust(G, rho):
    """G[r,i,j] = <error_i H, error_j> for a single output row."""
    if not 0 <= rho < 1:
        raise ValueError("relative radius")
    a = np.diagonal(G, axis1=1, axis2=2)
    delta = a[:, :, None] - a[:, None, :]
    # Stable form of (a+b)^2-4c^2, exact diagonal zero.
    det = np.maximum(a[:, :, None] * a[:, None, :] - G**2, 0.0)
    regret = delta + rho * np.sqrt(delta**2 + 4 * det)
    idx = np.arange(G.shape[1])
    regret[:, idx, idx] = 0.0
    return regret.max(axis=2)


def compose(W, H, parts, totals, b, rho=0.25):
    tags = list(parts)
    assert tags == ["C", "S", "R"]
    bufs = {k: serialize(parts[k], b) for k in tags}
    errors = [unpack(bufs[k]) - W for k in tags]
    G = np.empty((len(W), 3, 3))
    for i, e in enumerate(errors):
        V = e @ H
        for j in range(i + 1):
            G[:, i, j] = G[:, j, i] = np.sum(V * errors[j], axis=1)
        np.testing.assert_allclose(G[:, i, i], totals[tags[i]], rtol=1e-9, atol=1e-12)
    a = np.diagonal(G, axis1=1, axis2=2)
    risk = robust(G, rho)
    picks = {"U": a[:, :2].argmin(1), "M": risk.argmin(1)}
    stats = {
        "diff": int(np.sum(picks["M"] != a.argmin(1))),
        "rows": len(W),
        "loss": {k: float(totals[k].sum()) for k in tags},
    }
    for key, idx in picks.items():
        stats[key] = np.bincount(idx, minlength=3).tolist()
        selected = [a.copy() for a in parts[tags[0]]]
        for j, k in enumerate(tags[1:], 1):
            for tgt, src in zip(selected, parts[k]):
                tgt[idx == j] = src[idx == j]
        bufs[key] = serialize(selected, b)
        actual = unpack(bufs[key]) - W
        for j, e in enumerate(errors):
            np.testing.assert_allclose(
                actual[idx == j], e[idx == j], atol=1e-13, rtol=1e-11
            )
        stats["loss"][key] = float(a[np.arange(len(W)), idx].sum())
    assert len(set(map(len, bufs.values()))) == 1
    return bufs, stats
