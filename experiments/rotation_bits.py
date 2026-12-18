"""V7 synthetic checks only. No weight PPL or finite-grid claim."""

import json
from pathlib import Path

import numpy as np

from qcalib.angular_shape import transpose
from qcalib.rotation_bits import (
    choose,
    excess,
    pair_estimate,
    rotation,
    split_bits,
    trace_loss,
)

OUT = Path("experiments/results/angular/bits.json")
SEED = 7122026


def shapes(K, angles):
    U = rotation(angles)
    r = np.sqrt(K)
    return transpose(U) @ (np.array([1 / r, r])[:, None] * U)


def geometry():
    rows = []
    maxerr = 0
    minimum = 1.0
    for K in (1.01, 4.0, 16.0, 256.0, 1e4, 1e8):
        r = np.sqrt(K)
        rho = (r - 1) ** 2 / r
        opt = np.arctan(1 / np.sqrt(r))
        t = np.linspace(0, np.pi / 2, 65537)
        q = np.cos(t) ** 2 / r + r * np.sin(t) ** 2
        keep = abs(t - opt) > 1e-6
        ratio = excess(q[keep]) / rho / (t[keep] - opt) ** 2
        minimum = min(minimum, float(np.min(ratio)))
        S = shapes(K, t[::17])
        val = S[:, 0, 0]
        B = np.broadcast_to(np.eye(2), S.shape).copy()
        B[:, 1, 0] = -S[:, 1, 0] / val
        maxerr = max(
            maxerr,
            float(np.max(abs(trace_loss(B, S) - 1 - excess(val)) / (1 + excess(val)))),
        )
        # One grid cell suffices by periodicity. Evaluate neighbors of both roots.
        vals = []
        for b in range(11):
            step = np.pi / (1 << b)
            x = np.linspace(0, step, 16385)
            roots = (x[:, None] + np.array([-opt, opt])) / step
            ids = np.floor(roots)
            t = x[:, None] - np.concatenate((ids, ids + 1), axis=1) * step
            costs = excess(np.cos(t) ** 2 / r + r * np.sin(t) ** 2)
            if b <= 4:
                t_all = x[:, None] - np.arange(1 << b) * step
                ref = excess(np.cos(t_all) ** 2 / r + r * np.sin(t_all) ** 2)
                np.testing.assert_allclose(
                    costs.min(1), ref.min(1), rtol=1e-7, atol=1e-9
                )
            vals.append(float(costs.min(1).max()))
        rows.append(
            dict(
                K=K,
                max_grid_excess=vals,
                slope=float(np.polyfit(np.arange(6, 11), np.log2(vals[-5:]), 1)[0]),
            )
        )
    return dict(maxerr=maxerr, min_lower_ratio=minimum, rows=rows)


def experiment(rng):
    rows = []
    p, K = 3, 16.0
    m = 1024
    S = shapes(K, np.array([0.21, 0.67, 1.19]))
    L = np.linalg.cholesky(S)
    for n in (3, 27, 243, 2187):
        # Chunks limit memory for the largest design.
        Q = []
        for _ in range(m // 32):
            X = rng.normal(size=(32, p, n, 2)) @ transpose(L)
            Q.append(pair_estimate(X, K))
        Q = np.concatenate(Q)
        np.testing.assert_allclose(np.linalg.det(Q), 1, atol=1e-12)
        assert np.max(np.linalg.cond(Q)) <= K + 1e-10
        e0 = np.trace(np.linalg.solve(Q, S), axis1=-2, axis2=-1) / 2 - 1
        for budget in (0, 4, 11, 18):
            bits = split_bits(p, budget)
            assert sum(bits) == budget
            total = []
            oracle = []
            for j, b in enumerate(bits):
                idx, B = choose(Q[:, j], b)
                assert np.all((0 <= idx) & (idx < 2**b))
                np.testing.assert_allclose(np.linalg.det(B), 1, atol=1e-10)
                obs = trace_loss(B, S[j]) - 1
                est = trace_loss(B, Q[:, j]) - 1
                bound = 2 * (e0[:, j] + est + e0[:, j] * est)
                assert np.all(obs <= bound + 1e-10)
                total.append(obs)
                oracle.append(trace_loss(choose(S[j], b)[1], S[j]) - 1)
            loss = np.mean(total, axis=0)
            rows.append(
                dict(
                    n=n,
                    budget=budget,
                    mean=float(np.mean(loss)),
                    median=float(np.median(loss)),
                    q95=float(np.quantile(loss, 0.95)),
                    oracle=float(np.mean(oracle)),
                )
            )
    return dict(p=p, K=K, m=m, rows=rows)


if __name__ == "__main__":
    result = dict(
        seed=SEED,
        geometry=geometry(),
        experiment=experiment(np.random.default_rng(SEED)),
    )
    OUT.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
