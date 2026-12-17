"""New V5 mathematical checks only. CPU FP64, independent seed per family."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import invwishart, wishart

from qcalib.bounded_rotation import (
    bayes_ratio,
    cap_action,
    excess_bounds,
    iw_factors,
    oracle_terms,
    ridge_constant,
    row_gap,
    sharp_constant,
    worst_gap,
)
from qcalib.rotation_risk import blocks_of, realize, risk

OUT = Path("experiments/results/bounded/checks.json")
SEED = 20261217


def partitions(d):
    if d == 0:
        yield ()
    for j in range(1, d + 1):
        for rest in partitions(d - j):
            yield (j,) + rest


def deterministic(rng):
    count = 0
    max_error = 0.0
    worst = -np.inf
    max_rank = 0.0
    for d in range(1, 8):
        for parts in partitions(d):
            blocks = list(blocks_of(parts))
            for K in (1.0, 1.2, 4.0, 32.0):
                c = np.array([a + (b + 1) / 2 - 1 / b for a, b, _ in blocks])
                vertices = np.array(
                    list(itertools.product([1.0, K], repeat=len(parts)))
                )
                w = vertices * parts
                expected = max((w @ c) / w.sum(1)) if K > 1 else 0.0
                np.testing.assert_allclose(
                    sharp_constant(parts, K), expected, atol=1e-12
                )
                if K > 1:
                    n = 32768
                    g = vertices[np.argmax((w @ c) / w.sum(1))]
                    T = np.diag(np.repeat(np.sqrt(g), parts))
                    for corrected in (True, False):
                        obs = n * (risk(n, parts, T, corrected) - 1)
                        max_error = max(
                            max_error, abs(obs - expected) / max(1, expected)
                        )
                for n in (0, d - 1, d, d + 1, 2 * d, 512):
                    lo, hi = excess_bounds(n, parts, K)
                    assert 0 <= lo <= hi
                B = np.zeros((d, d))
                for a, b, s in blocks:
                    B[s, :a] = rng.normal(size=(b, a)) * 3
                    U = np.linalg.qr(rng.normal(size=(b, b)))[0]
                    x = rng.uniform(-1.5, 1.5, b)
                    B[s, s] = U * np.exp(x - x.mean())
                C = cap_action(B, parts, K)
                for _, _, s in blocks:
                    assert abs(np.linalg.slogdet(C[s, s])[1]) < 1e-9
                D, R = realize(C, parts)
                np.testing.assert_allclose(
                    (D @ R).T @ (D @ R), C.T @ C, atol=1e-8, rtol=1e-9
                )
                delta = C.T @ C - B.T @ B
                gap = worst_gap(delta, K)
                _, V = np.linalg.eigh(delta)
                G = V @ np.diag(np.where(np.linalg.eigvalsh(delta) > 0, K, 1.0)) @ V.T
                np.testing.assert_allclose(np.sum(G * delta), gap, atol=1e-9)
                worst = max(worst, gap / np.trace(B.T @ B))
                old, new = rng.normal(size=(2, 3, d))
                H = B.T @ B + np.eye(d)
                L = np.linalg.cholesky(H)
                direct = [
                    worst_gap(L.T @ (np.outer(y, y) - np.outer(x, x)) @ L, K)
                    for x, y in zip(old, new)
                ]
                err = np.max(
                    abs(row_gap(old, new, H, K) - direct)
                    / np.maximum(1, np.abs(direct))
                )
                max_rank = max(max_rank, err)
                count += 1
    # An exact out-of-class counterexample: clipping the oracle for diag(1,16).
    B = np.diag([2.0, 0.5])
    A = cap_action(B, (2,), 4)
    bad = float(np.trace((A.T @ A - B.T @ B) @ np.diag([1.0, 16.0])))
    assert bad > 0 and worst < 1e-8 and max_rank < 1e-8 and max_error < 0.002
    return dict(
        cases=count, max_gap=worst, outside=bad, rank2_error=max_rank, t1_rel=max_error
    )


def paired(values):
    return dict(
        mean=float(values.mean()), se=float(values.std(ddof=1) / np.sqrt(len(values)))
    )


def bayes(rng):
    d, df, m = 5, 21, 16000
    U = np.linalg.qr(rng.normal(size=(d, d)))[0]
    mu = (U * np.arange(1, d + 1)) @ U.T
    psi = (df - d - 1) * mu
    sigma = invwishart.rvs(df=df, scale=psi, size=m, random_state=rng)
    L = np.linalg.cholesky(sigma)
    rows = []
    for n in (2, 13):
        X = rng.normal(size=(m, n, d)) @ L.transpose(0, 2, 1)
        post = (psi + X.transpose(0, 2, 1) @ X) / (df + n - d - 1)
        for parts in ((5,), (2, 1, 2), (1,) * 5):
            target = bayes_ratio(n, df, mu, parts)
            prior = oracle_terms(sigma, parts)
            est = oracle_terms(post, parts)
            expectation = oracle_terms(mu, parts) * iw_factors(df, parts)
            # Independent draw of the actual trace loss of the posterior action.
            P = np.linalg.cholesky(post)
            V = np.linalg.solve(P, L)
            powers = np.sum(V**2, axis=-1)
            actual = sum(
                est[:, j] * powers[:, s].mean(1)
                for j, (_, _, s) in enumerate(blocks_of(parts))
            )
            row = dict(
                n=n,
                parts=parts,
                target=target,
                excess=paired((actual - target * prior.sum(1)) / expectation.sum()),
                tower=paired((est.sum(1) - target * prior.sum(1)) / expectation.sum()),
                moments=[paired(z) for z in (prior / expectation - 1).T],
            )
            rows.append(row)
    return dict(draws=m, df=df, rows=rows)


def ridge(rng):
    d, n, m = 6, 65536, 20000
    W = wishart.rvs(df=n, scale=np.eye(d) / n, size=m, random_state=rng)
    rows = []
    for lam in (np.ones(d), np.geomspace(1, 8, d)):
        trace = W.diagonal(axis1=1, axis2=2) @ lam / d
        for h in (0.0, 1.0, 4.0):
            H = W + (h / np.sqrt(n)) * trace[:, None, None] * np.diag(1 / lam)
            e = np.linalg.eigvalsh(H)
            value = np.exp(np.log(e).mean(1)) * (1 / e).mean(1)
            rows.append(
                dict(
                    spectrum=lam.tolist(),
                    h=h,
                    target=ridge_constant(np.diag(lam), h),
                    **paired(n * (value - 1)),
                )
            )
    return dict(n=n, draws=m, rows=rows)


if __name__ == "__main__":
    seeds = np.random.SeedSequence(SEED).spawn(3)
    result = {
        f.__name__: f(np.random.default_rng(s))
        for f, s in zip([deterministic, bayes, ridge], seeds)
    }
    OUT.write_text(
        json.dumps(dict(seed=SEED, **result), indent=1, allow_nan=False) + "\n"
    )
