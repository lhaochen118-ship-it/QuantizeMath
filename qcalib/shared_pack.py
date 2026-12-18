"""V14. Lossless shared IDs or 14-bit positive scales, Qwen 1.5B only."""

import numpy as np

from qcalib.angular import HEADER


def bits(x, k):
    return np.packbits(
        (x.reshape(-1, 1) >> np.arange(k, dtype="u2")) & 1, bitorder="little"
    ).tobytes()


def rows(m):
    return {2048: [1536, 256, 256], 17920: [8960, 8960], 1536: [1536]}[m]


def encode(buf, shared):
    tag, m, d, b, g = HEADER.unpack_from(buf)
    assert tag == b"SB09" and b == 3 and g == 32 and d % 256 == 0
    n = m * d // 32
    assert len(buf) == 15 + 15 * n
    h = np.frombuffer(buf, "<u2", n, 15)
    assert np.all((h > 0) & (h < 0x7C00))
    z = np.frombuffer(buf, "u1", n, 15 + 2 * n).reshape(m, -1)
    a = z >> 3
    assert np.all((a == 0) | ((a >= 4) & (a <= 6)))
    ids = np.where(a == 0, 0, a - 3)
    if shared:
        idx = ids[np.cumsum([0] + rows(m)[:-1])]
        assert np.array_equal(np.repeat(idx, rows(m), axis=0), ids)
        body = h.tobytes() + bits(idx, 2) + bits(z & 7, 3)
    else:
        t = np.clip((h + 1 + ((h >> 2) & 1)) >> 2, 1, 0x1EFF)
        body = bits(t, 14) + bits((ids << 3) | (z & 7), 5)
    return (
        HEADER.pack(b"JS14" if shared else b"RS14", m, d, b, g)
        + body
        + buf[15 + 3 * n :]
    )


def restore(buf):
    tag, m, d, b, g = HEADER.unpack_from(buf)
    assert tag in (b"JS14", b"RS14") and b == 3 and g == 32 and d % 256 == 0
    n = m * d // 32
    pos = 15

    def take(count, k):
        nonlocal pos
        length = count * k // 8
        raw = np.unpackbits(np.frombuffer(buf, "u1", length, pos), bitorder="little")
        pos += length
        return raw.reshape(-1, k) @ (1 << np.arange(k, dtype="u2"))

    if tag == b"JS14":
        scales = buf[pos : pos + 2 * n]
        pos += 2 * n
        idx = take(len(rows(m)) * d // 32, 2).reshape(-1, d // 32)
        ids = np.repeat(idx, rows(m), axis=0).ravel()
        zero = take(n, 3)
    else:
        scales = (take(n, 14) << 2).astype("<u2").tobytes()
        a = take(n, 5)
        ids, zero = a >> 3, a & 7
    assert len(buf) - pos == 12 * n
    z = (zero + 8 * np.where(ids == 0, 0, ids + 3)).astype("u1")
    return HEADER.pack(b"SB09", m, d, b, g) + scales + z.tobytes() + buf[pos:]
