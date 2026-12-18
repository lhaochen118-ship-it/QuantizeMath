"""Equal rotation-index budgets. No weight-coding or runtime comparison."""

import json
from pathlib import Path

import numpy as np

from qcalib.bounded_rotation import project_gram
from qcalib.pivot_code import action, decode, encode, widths
from qcalib.rotation_bits import split_bits
from qcalib.rotation_risk import realize

SEED = 7022026
PAIRS = [(a, b) for a in range(3) for b in range(a + 1, 4)]
OUT = Path("experiments/results/angular/control.json")


def givens(i, j, theta):
    G = np.eye(4)
    c, s = np.cos(theta), np.sin(theta)
    G[i, i] = G[j, j] = c
    G[i, j] = -s
    G[j, i] = s
    return G


def gmd(Q):
    L = np.linalg.cholesky(Q)
    B = np.exp(np.log(np.diag(L)).mean()) * np.linalg.inv(L)
    _, R = realize(B, (4,))
    theta = []
    for i, j in PAIRS:
        x = np.arctan2(R[i, j], R[i, i]) % np.pi
        R = R @ givens(i, j, x)
        theta.append(x)
    np.testing.assert_allclose(abs(R), np.eye(4), atol=1e-8)
    return np.array(theta)


def reconstruct(ids, sizes):
    R = np.eye(4)
    for (i, j), v, b in zip(PAIRS, ids, sizes):
        R = givens(i, j, -np.pi * (v + 0.5) / (1 << b)) @ R
    return R


def stream(ids, sizes):
    word = 0
    for i, b in zip(ids, sizes):
        assert 0 <= i < 1 << b
        word = (word << b) + int(i)
    return word.to_bytes(sum(sizes) // 8 + (sum(sizes) % 8 > 0), "big")


def decode_givens(buf, sizes):
    word = int.from_bytes(buf, "big")
    ids = []
    for b in reversed(sizes):
        ids.append(word % (1 << b))
        word >>= b
    assert word == 0
    return reconstruct(ids[::-1], sizes)


def loss(F, S):
    L = np.linalg.cholesky(S)
    V = F @ L
    return float(np.sum(V * V) / (4 * np.sqrt(np.prod(np.diag(L)))) - 1)


def compare(S, Q):
    theta = gmd(Q)
    result = []
    for B in (32, 44, 56, 68):
        h = (B - 23) // 3
        assert sum(widths((4,), h, 4)) == B
        word = encode(Q, (4,), h, 4)
        buf = word.to_bytes((B + 7) // 8, "big")
        R = decode(int.from_bytes(buf, "big"), (4,), h, 4)
        sizes = split_bits(6, B)
        assert sum(sizes) == B
        ids = np.floor(theta * (1 << np.array(sizes)) / np.pi).astype(int)
        raw = stream(ids, sizes)

        def score(y):
            return loss(action(Q, reconstruct(y, sizes)), Q)

        best = score(ids)
        for _ in range(2):
            for k, b in enumerate(sizes):
                base = ids.copy()
                for step in (-1, 1):
                    y = base.copy()
                    y[k] = (y[k] + step) % (1 << b)
                    l = score(y)
                    if l < best:
                        ids, best = y, l
        refined = stream(ids, sizes)
        assert len(raw) == len(refined) == len(buf)
        vals = []
        for V in (R, decode_givens(raw, sizes), decode_givens(refined, sizes)):
            np.testing.assert_allclose(V @ V.T, np.eye(4), atol=1e-9)
            vals.append(loss(action(Q, V), S))
        result.append(vals)
    return result


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    data = {"oracle": [], "sample": []}
    for _ in range(128):
        U = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        S = (U * np.geomspace(1, 4, 4)) @ U.T
        X = rng.normal(size=(256, 4)) @ np.linalg.cholesky(S).T
        for tag, Q in [("oracle", S), ("sample", project_gram(X.T @ X / 256, 4))]:
            data[tag].append(compare(S, Q))
    OUT.write_text(
        json.dumps(
            dict(
                seed=SEED,
                n=256,
                bits=[32, 44, 56, 68],
                methods=["pivot", "givens", "refined"],
                **data,
            ),
            allow_nan=False,
        )
        + "\n"
    )
