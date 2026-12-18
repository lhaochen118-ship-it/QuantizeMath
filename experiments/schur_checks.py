"""Direct full quadratic and scalar references, no checkpoint access."""

import sys

import numpy as np
from scipy.linalg import block_diag

from qcalib.angular import feedback
from qcalib.schur_bank import (
    R,
    blocks,
    compose,
    encode,
    kernel,
    parse,
    robust,
    serialize,
    unpack,
)


def checks(lib):
    rng = np.random.default_rng(91023)
    fn = kernel(lib)
    np.testing.assert_allclose(
        R @ R.transpose(0, 2, 1), np.broadcast_to(np.eye(32), R.shape), atol=1e-14
    )
    for rep in range(12):
        d = 32 * (1 + rep % 4)
        W = rng.normal(size=(9, d))
        W[0] = 0
        X = rng.normal(size=(20, d))
        H = X.T @ X + np.eye(d) * (0.1 if rep % 2 else 10)
        for j, S, B, F, p in blocks(H):
            t = j + 32
            expected = -np.linalg.solve(H[t:, t:], H[t:, j:t]).T
            np.testing.assert_allclose(B, expected, atol=1e-11)
            np.testing.assert_allclose(
                S, H[j:t, j:t] + expected @ H[t:, j:t], atol=1e-11
            )
        for b in (3, 4):
            bufs, _ = compose(W, H, *encode(W, H, b, fn), b)
            for buf in bufs.values():
                assert serialize(*parse(buf)) == buf
                for broken in (buf[:-1], b"BAD!" + buf[4:]):
                    try:
                        unpack(broken)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("invalid buffer accepted")
            # Fix one basis with identical dynamic scales. Compare to independent
            # scalar GPTQ on the complete transformed Hessian across all groups.
            i = rep % 7
            parts, cost = encode(W, H, b, fn, {"fixed": ([i], [0.9])})
            T = block_diag(*([R[i]] * (d // 32)))
            A = T @ H @ T.T
            C = feedback(A)
            v = W @ T.T
            result = np.empty_like(W)
            k = 2**b - 1
            for j in range(d):
                if j % 32 == 0:
                    block = v[:, j : j + 32]
                    lo = np.minimum(block.min(1), 0)
                    hi = np.maximum(block.max(1), 0)
                    s = (
                        np.maximum((hi - lo) * (0.9 / k), 2.0**-24)
                        .astype("<f2")
                        .astype(float)
                    )
                    z = np.rint(-lo * 0.9 / s).clip(0, k)
                y = (np.clip(np.rint(v[:, j] / s) + z, 0, k) - z) * s
                result[:, j] = y
                v[:, j + 1 :] += (y - v[:, j])[:, None] * C[j, j + 1 :]
            np.testing.assert_allclose(
                unpack(serialize(parts["fixed"], b)), result @ T, atol=1e-12
            )
    for step in range(256):
        V = rng.normal(size=(3, 7))
        if step % 4 == 0:
            V[0] = 0
        if step % 4 == 1:
            V[1] = -V[0]
        if step % 4 == 2:
            V[1] = V[0]
        G = V @ V.T
        rho = [0.0, 0.25, 0.75, 0.999][(step // 4) % 4]
        risk = robust(G[None], rho)[0]
        for i, x in enumerate(V):
            direct = []
            for y in V:
                D = np.outer(x, x) - np.outer(y, y)
                lam, U = np.linalg.eigh(D)
                T = np.eye(len(x)) + rho * (U * np.sign(lam)) @ U.T
                direct.append(x @ T @ x - y @ T @ y)
                np.testing.assert_allclose(
                    direct[-1], lam.sum() + rho * np.abs(lam).sum(), atol=1e-11
                )
            np.testing.assert_allclose(risk[i], max(direct), atol=1e-11)
    print("24 scalar GPTQ comparisons and 2304 attained adversarial pairs verified")


if __name__ == "__main__":
    checks(sys.argv[1])
