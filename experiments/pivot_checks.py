"""Checks of the explicit finite index construction, no LLM evaluation."""

import json
from pathlib import Path

import numpy as np

from qcalib.bounded_rotation import oracle_terms
from qcalib.pivot_code import action, decode, encode, widths
from qcalib.rotation_risk import blocks_of

SEED = 7012026
K0 = 4
OUT = Path("experiments/results/angular/pivot.json")


def run(rng, parts, K):
    d = sum(parts)
    O = np.linalg.qr(rng.normal(size=(64, d, d)))[0]
    sample = (O * np.geomspace(1, K, d)) @ O.transpose(0, 2, 1)
    costs = []
    err = 0.0
    for h in [1, 3, 5, 7, 9]:
        D = 0
        vals = []
        bits = sum(widths(parts, h, K0))
        for Q in sample:
            word = encode(Q, parts, h, K0)
            assert word.bit_length() <= bits
            buf = word.to_bytes((bits + 7) // 8, byteorder="big")
            R = decode(int.from_bytes(buf, "big"), parts, h, K0)
            F = action(Q, R)
            M = F @ Q @ F.T
            G = oracle_terms(Q, parts)
            D = np.repeat(G / parts, parts)
            fixed = F * np.sqrt(D / np.diag(M))[:, None]
            checks = [
                abs(R.T @ R - np.eye(d)).max(),
                abs(fixed @ Q @ fixed.T - np.diag(D)).max(),
                abs(np.triu(F @ R.T, 1)).max(),
                abs((F @ R.T).diagonal() - 1).max(),
            ]
            for _, b, s in blocks_of(parts):
                checks.append(abs(abs(np.linalg.det(fixed[s, s])) - 1))
                if b > 1:
                    u = R[s, s][:, 0]
                    P = (np.eye(b) + (K - 1) * np.outer(u, u)) * K ** (-1 / b)
                    for j in range(1, b):
                        checks.append(
                            abs(
                                np.linalg.det(P[:j, :j])
                                - K ** (-j / b) * (1 + (K - 1) * np.sum(u[:j] ** 2))
                            )
                        )
            err = max(err, max(checks))
            vals.append(float(np.trace(M) / G.sum() - 1))
        costs.append(
            dict(h=h, bits=bits, median=float(np.median(vals)), maximum=max(vals))
        )
    assert err < 1e-8
    slope = None
    if d != len(parts):
        slope = float(
            np.polyfit(
                [x["h"] for x in costs[1:]],
                np.log2([x["median"] for x in costs[1:]]),
                1,
            )[0]
        )
    else:
        assert max(x["maximum"] for x in costs) < 1e-10
    return dict(
        parts=parts, K=K, rank=d - len(parts), err=err, curve=costs, slope=slope
    )


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    data = [
        run(rng, p, k)
        for p in [(3,), (4,), (2, 1, 3), (1, 1, 1)]
        for k in (1.01, 2.0, 4.0)
    ]
    OUT.write_text(
        json.dumps(dict(seed=SEED, K0=K0, rows=data), indent=1, allow_nan=False) + "\n"
    )
