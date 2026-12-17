import numpy as np
from scipy.linalg import block_diag

from qcalib.finite_rotation import loss, refine_rotation

M, D = 1024, 256


def groups(g):
    return np.array_split(np.arange(D), g)


def expand(s):
    return np.repeat(s, [len(i) for i in groups(s.shape[1])], axis=1)


def fit(W, A, C, b, g):
    K = 2 ** (b - 1) - 1
    ids = groups(g)
    s = np.stack([np.max(abs(W[:, i]), 1) / K for i in ids], 1)
    s = np.where(s > 0, s, 1.0)
    scales = expand(s)
    X = W.copy()
    Z = np.zeros_like(W)
    for j in reversed(range(D)):
        Z[:, j] = np.rint(X[:, j] / scales[:, j]).clip(-K, K)
        X[:, :j] += (Z[:, j] * scales[:, j] - X[:, j])[:, None] * C[j, :j]
    E = Z * scales - W
    last = loss(E, A)
    for sweep in range(5):
        if sweep:
            for j in reversed(range(D)):
                step = scales[:, j]
                opt = Z[:, j] - (E @ A[j]) / A[j, j] / np.where(step > 0, step, 1.0)
                Z[:, j] = np.where(step > 0, np.rint(opt).clip(-K, K), Z[:, j])
                E[:, j] = Z[:, j] * step - W[:, j]
        for h, i in enumerate(ids):
            z = Z[:, i]
            den = np.sum((z @ A[np.ix_(i, i)]) * z, 1)
            update = np.sum((E @ A[:, i]) * z, 1) / np.where(den > 0, den, 1.0)
            s[:, h] = np.maximum(0, s[:, h] - update)
            E[:, i] = z * s[:, h, None] - W[:, i]
        scales = expand(s)
        val = loss(E, A)
        assert val <= last + 1e-8
        last = val
    return Z, s


def cayley(K):
    I = np.eye(16)
    return np.linalg.solve(I + K, I - K)


def encode(Z, s, b, mode, R):
    g = s.shape[1]
    k = 2 ** (b - 1) - 1
    assert np.max(abs(Z)) <= k
    buf = bytes([1, b, g, mode])
    buf += np.packbits(
        ((Z.astype("i2") + k)[..., None] >> np.arange(b)) & 1, bitorder="little"
    ).tobytes()
    buf += s.astype("<f2").tobytes()
    for j in range(0, D, 16):
        if not mode:
            break
        U = R[j : j + 16, j : j + 16]
        if mode == 1:
            buf += U.astype("<f2").tobytes()
        else:
            H = cayley(U)
            np.testing.assert_allclose(H, -H.T, atol=1e-9)
            v = H[np.triu_indices(16, 1)].reshape(4, 30)
            scale = np.maximum(np.max(abs(v), 1) / 127, 2**-24).astype("<f2")
            buf += (
                scale.tobytes()
                + np.rint(v / scale[:, None]).clip(-127, 127).astype("i1").tobytes()
            )
    return buf


def decode(buf):
    ver, b, g, mode = buf[:4]
    assert ver == 1
    p = 4 + M * D * b // 8
    z = (
        np.unpackbits(np.frombuffer(buf[4:p], dtype="u1"), bitorder="little").reshape(
            M, D, b
        )
        @ (1 << np.arange(b))
    ) - (2 ** (b - 1) - 1)
    s = (
        np.frombuffer(buf, dtype="<f2", offset=p, count=M * g)
        .reshape(M, g)
        .astype(float)
    )
    p += M * g * 2
    blocks = []
    for j in range(16):
        if mode == 0:
            break
        if mode == 1:
            U = (
                np.frombuffer(buf, dtype="<f2", offset=p, count=256)
                .reshape(16, 16)
                .astype(float)
            )
            p += 512
        else:
            t = np.frombuffer(buf, dtype="<f2", offset=p, count=4).astype(float)
            v = (
                np.frombuffer(buf, dtype="i1", offset=p + 8, count=120).reshape(4, 30)
                * t[:, None]
            )
            p += 128
            H = np.zeros((16, 16))
            H[np.triu_indices(16, 1)] = v.ravel()
            U = cayley(H - H.T)
            np.testing.assert_allclose(U.T @ U, np.eye(16), atol=1e-10)
        blocks.append(U)
    assert p == len(buf)
    W = z * expand(s)
    return (W @ block_diag(*blocks) if blocks else W), z


def candidates(W, A, C, b):
    for g in [1, 2, 4, 5]:
        Z, s = fit(W, A, C, b, g)
        R = None
        if g in (1, 4):
            R, _ = refine_rotation(W, Z * expand(s), A, 16)
        for mode in {1: [0, 1, 2], 2: [0], 4: [2], 5: [0]}[g]:
            buf = encode(Z, s, b, mode, R)
            Q, z = decode(buf)
            assert np.array_equal(z, Z) and np.isfinite(Q).all()
            yield ["g", "dense", "compact"][mode] + str(g), buf, Q
