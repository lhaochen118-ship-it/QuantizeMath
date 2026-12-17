import numpy as np
from scipy.linalg import block_diag

from qcalib.byte_budget import cayley, decode


def pack(raw, R):
    assert raw[2:4] == bytes([5, 0])
    parts = []
    for j in range(0, 256, 16):
        h = cayley(R[j : j + 16, j : j + 16])[np.triu_indices(16, 1)].reshape(4, 30)
        order = np.argsort(-abs(h), axis=1, kind="stable")
        prefix = np.take_along_axis(abs(h), order, 1).cumsum(1)
        k = np.argmax(prefix**2 / np.arange(1, 31), axis=1)
        scale = (prefix[np.arange(4), k] / (k + 1)).astype("<f2")
        code = (np.sign(h) * (np.argsort(order, axis=1) <= k[:, None]) + 1).astype("u1")
        parts.append(
            scale.tobytes()
            + np.packbits(
                (code[..., None] >> np.arange(2)) & 1, bitorder="little"
            ).tobytes()
        )
    meta = np.unpackbits(np.frombuffer(b"".join(parts), dtype="u1"), bitorder="little")
    v = np.frombuffer(raw[-10240:], dtype="<u2").copy()
    assert (v < 32768).all() and len(meta) == 4864
    v[: len(meta)] |= meta.astype("<u2") << 15
    return raw[:3] + bytes([3]) + raw[4:-10240] + v.tobytes()


def unpack(buf, *, return_rotation=False):
    assert buf[2:4] == bytes([5, 3])
    v = np.frombuffer(buf[-10240:], dtype="<u2")
    meta = np.packbits((v >> 15).astype("u1"), bitorder="little").tobytes()
    orig = buf[:3] + bytes([0]) + buf[4:-10240] + (v & 32767).tobytes()
    M, _ = decode(orig)
    blocks = []
    for j in range(16):
        sc = np.frombuffer(meta, dtype="<f2", count=4, offset=j * 38).astype(float)
        bits = np.unpackbits(
            np.frombuffer(meta, dtype="u1", count=30, offset=j * 38 + 8),
            bitorder="little",
        )
        z = (bits.reshape(4, 30, 2) @ [1, 2]) - 1
        assert abs(z).max() <= 1
        h = np.zeros((16, 16))
        h[np.triu_indices(16, 1)] = (sc[:, None] * z).ravel()
        blocks.append(cayley(h - h.T))
    R = block_diag(*blocks)
    np.testing.assert_allclose(R.T @ R, np.eye(256), atol=1e-10)
    if return_rotation:
        return M @ R, orig, R
    return M @ R, orig
