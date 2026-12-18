"""Physical 117-bit groups. Two public banks, one common layout."""

import ctypes

import numpy as np

from qcalib.angular import HEADER, feedback
from qcalib.schur_bank import R, parse

SHIFT = np.array(
    [[0.5 * ((i & j).bit_count() % 2) for j in range(32)] for i in range(4)]
)
BASIS = R[[0, 4, 5, 6]]


def kernel(lib):
    fn = ctypes.CDLL(str(lib.resolve())).coset32
    f = np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")
    u = np.ctypeslib.ndpointer(dtype="u1", flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int] + [f] * 7 + [u, u]
    fn.restype = None
    return fn


def bits(x, k):
    return np.packbits(
        (x.ravel()[:, None] >> np.arange(k, dtype="u1")) & 1, bitorder="little"
    ).tobytes()


def pack(tag, s, idx, q):
    m, d = q.shape
    assert d % 32 == 0 and s.shape == idx.shape == (m, d // 32)
    assert idx.max() < 32 and q.max() < 8
    return (
        HEADER.pack(tag, m, d, 3, 32)
        + s.astype("<f2").tobytes()
        + bits(idx, 5)
        + bits(q, 3)
    )


def convert(buf):
    (s, z, q), b = parse(buf)
    assert b == 3
    ids = z >> 3
    assert np.all((ids == 0) | (ids >= 4))
    return pack(
        b"RC93", s, (z & 7) + 8 * np.where(ids == 0, 0, ids - 3).astype("u1"), q
    )


def unpack(buf):
    tag, m, d, b, k = HEADER.unpack_from(buf)
    n = m * d // 32
    stop = HEADER.size + 2 * n
    p = stop + (5 * n + 7) // 8
    if (
        tag not in (b"DC93", b"RC93")
        or not m
        or not d
        or d % 32
        or b != 3
        or k != 32
        or len(buf) != p + n * 12
    ):
        raise ValueError("bad packed stream")
    s = np.frombuffer(buf, "<f2", n, HEADER.size).astype(float)
    if (s <= 0).any() or not np.isfinite(s).all():
        raise ValueError("scale")

    def fields(off, end, count, width):
        raw = np.unpackbits(np.frombuffer(buf, "u1", end - off, off), bitorder="little")
        if raw[count * width :].any():
            raise ValueError("noncanonical padding")
        return raw[: count * width].reshape(count, width) @ (
            1 << np.arange(width, dtype="u1")
        )

    meta = fields(stop, p, n, 5)
    ids = meta >> 3
    z = (meta & 7).astype(float)
    v = fields(p, len(buf), m * d, 3).reshape(n, 32) - z[:, None]
    if tag == b"DC93":
        v += SHIFT[ids]
    v *= s[:, None]
    if tag == b"RC93":
        for i in range(1, 4):
            sel = ids == i
            if sel.any():
                v[sel] = v[sel] @ BASIS[i]
    return v.reshape(m, d)


def encode(W, Z, rel, fn, conditional):
    m, d = W.shape
    s = np.empty((d // 32, m))
    meta = np.empty((d // 32, m), dtype="u1")
    q = np.empty((d // 32, m, 32), dtype="u1")
    U = W.copy()
    E = np.empty((m, 32))
    loss = np.empty(m)
    total = np.zeros(m)
    for j, S, B in conditional(Z, rel):
        a = j // 32
        C = np.ascontiguousarray(feedback(S))
        p = np.ascontiguousarray(np.diag(C @ S @ C.T))
        fn(
            m,
            np.ascontiguousarray(U[:, j : j + 32]),
            C,
            p,
            SHIFT,
            E,
            loss,
            s[a],
            meta[a],
            q[a],
        )
        assert np.isfinite(loss).all()
        total += loss
        if B.shape[1]:
            U[:, j + 32 :] += E @ B
    buf = pack(b"DC93", s.T, meta.T, q.transpose(1, 0, 2).reshape(m, d))
    e = unpack(buf) - W
    actual = rel * np.sum(e**2, axis=1) + np.sum((e @ Z.T) ** 2, axis=1)
    np.testing.assert_allclose(actual, total, atol=1e-11, rtol=1e-9)
    return buf, float(total.sum())
