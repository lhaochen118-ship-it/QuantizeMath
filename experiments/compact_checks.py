"""Independent NumPy oracle for all eight options in both ablations."""

import sys
from pathlib import Path

import numpy as np
from schur_shared import conditional, shared

from qcalib import compact as d
from qcalib import schur_bank as r
from qcalib.angular import feedback


def direct(W, H, kind, cuts):
    outputs = []
    for k in range(4):
        R = d.BASIS[k] if kind == "J" else np.eye(32)
        shift = np.zeros(32) if kind == "J" else d.SHIFT[k]
        V = W @ R.T
        C = feedback(R @ H @ R.T)
        lo = np.minimum(0, V.min(1))
        hi = np.maximum(0, V.max(1))
        for a in (0.9, 1.0):
            s = np.maximum((hi - lo) * (a / 7), 2.0**-24).astype("<f2").astype(float)
            z = np.rint(-lo * a / s).clip(0, 7)
            Y = V.copy()
            for j in range(32):
                val = (
                    np.clip(np.rint(Y[:, j] / s - shift[j]) + z, 0, 7) - z + shift[j]
                ) * s
                Y[:, j + 1 :] += (val - Y[:, j])[:, None] * C[j, j + 1 :]
                Y[:, j] = val
            outputs.append(Y @ R)
    e = np.stack(outputs) - W
    errs = np.sum((e @ H) * e, axis=2)
    ids = errs.argmin(0)
    if kind == "J":
        cost = errs.reshape(4, 2, -1).min(1)
        for a, b in zip(cuts, cuts[1:]):
            k = cost[:, a:b].sum(1).argmin()
            ids[a:b] = 2 * k + errs[2 * k : 2 * k + 2, a:b].argmin(0)
    return np.stack(outputs)[ids, np.arange(len(W))]


def checks(lib, dc):
    rng = np.random.default_rng(93017)
    fn = r.kernel(lib)
    fc = d.kernel(dc)
    cuts = [0, 3, 11, 19]
    for _ in range(24):
        Z = rng.normal(size=(36, 32))
        W = rng.normal(size=(19, 32))
        H = Z.T @ Z + 0.1 * np.eye(32)
        dbuf, _ = d.encode(W, Z, 0.1, fc, conditional)
        jbuf, _ = shared(W, Z, 0.1, cuts, fn)
        for kind, y in (("D", d.unpack(dbuf)), ("J", r.unpack(jbuf))):
            np.testing.assert_allclose(
                y, direct(W, H, kind, cuts), atol=1e-12, rtol=1e-11
            )
        rc = d.convert(jbuf)
        assert len(rc) == len(dbuf) == 15 + 12 * 19 + 2 * 19 + (5 * 19 + 7) // 8
        np.testing.assert_array_equal(d.unpack(rc), r.unpack(jbuf))
        for case in (rc[:-1], b"abc!" + rc[4:], rc[:64] + bytes([255]) + rc[65:]):
            try:
                d.unpack(case)
            except ValueError:
                pass
            else:
                raise AssertionError("malformed input accepted")
    for width in (64, 96, 128):
        Z = rng.normal(size=(48, width))
        for (u, S, B), (v, T, D, _, _) in zip(
            conditional(Z, 0.1), r.blocks(Z.T @ Z + 0.1 * np.eye(width)), strict=True
        ):
            assert u == v
            np.testing.assert_allclose(S, T, atol=1e-10)
            np.testing.assert_allclose(B, D, atol=1e-10)
    print(
        "48 comparisons against exhaustive scores, 24 compact conversions, 9 block identities OK"
    )


if __name__ == "__main__":
    checks(Path(sys.argv[1]), Path(sys.argv[2]))
