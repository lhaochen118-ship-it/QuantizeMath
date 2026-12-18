"""Prespecified V6 checks. This does not run the model evaluation."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from smol_cpu import OUT, attention, inputs, teacher

from qcalib.angular import decode, encode, feedback, metric, unit_rows
from qcalib.angular_shape import (
    angular_eigenvalues,
    cauchy,
    chart,
    coefficient,
    one_step,
)
from qcalib.bounded_rotation import oracle_terms
from qcalib.core import gptq
from qcalib.rotation_risk import blocks_of

SEED = 620261217


def average(x):
    return dict(mean=float(np.mean(x)), se=float(np.std(x, ddof=1) / np.sqrt(len(x))))


def regret(P, Sigma, parts):
    d = len(Sigma)
    V = np.linalg.solve(np.linalg.cholesky(P), np.linalg.cholesky(Sigma))
    sq = np.sum(V**2, axis=-1)
    weights = oracle_terms(P, parts)
    cost = sum(
        weights[..., j] * sq[..., s].mean(-1)
        for j, (_, _, s) in enumerate(blocks_of(parts))
    )
    assert sum(parts) == d
    return cost / oracle_terms(Sigma, parts).sum() - 1


def simulation(rng):
    d, n, m = 4, 2048, 4096
    eig = np.array([1.0, 2.0, 3.0, 5.0])
    O = np.linalg.qr(rng.normal(size=(d, d)))[0]
    S = (O * eig) @ O.T
    L = np.linalg.cholesky(S)
    parts = [(4,), (1, 2, 1), (1, 1, 1, 1)]
    stats = {p: [] for p in parts}
    maxres = 0.0
    fallback = 0
    scores = []
    for _ in range(m // 64):
        Y = rng.normal(size=(64, n, d))
        X = Y @ L.T
        U = X / np.linalg.norm(X, axis=-1, keepdims=True)
        Q, ok, res = one_step(U, 8)
        maxres = max(maxres, res.max())
        fallback += int((~ok).sum())
        for p in parts:
            stats[p].extend(n * regret(Q, S, p))
        # A unit Frobenius, traceless tangent with only off-diagonal entries.
        V = Y / np.linalg.norm(Y, axis=-1, keepdims=True)
        scr = (d / np.sqrt(2)) * V[:, :, 0] * V[:, :, 1]
        scores.extend(np.mean(scr**2, axis=1))
    rows = [dict(parts=p, target=coefficient(S, p), **average(stats[p])) for p in parts]
    return dict(
        n=n,
        m=m,
        rows=rows,
        score=dict(target=d / (2 * (d + 2)), **average(scores)),
        pilot_max_residual=maxres,
        fallback=fallback,
    )


def algebra(rng):
    errors = []
    for d in range(2, 9):
        H = np.tril(rng.normal(size=(d, d)), k=-1) / 5 + np.diag(
            np.linspace(0.7, 1.3, d)
        )
        S = H @ H.T
        n = 4 if d == 2 else d + 1
        X = rng.normal(size=(256, n, d))
        scales = np.exp(rng.uniform(-10, 10, size=(256, n, 1)))
        Y = (X @ H.T) * scales
        if d == 2:
            for full in (True, False):
                a, b = cauchy(X, full)
                c, f = cauchy(Y, full)
                err = np.max(abs(c * H[0, 0] - H[1, 0] - H[1, 1] * a) / (1 + abs(a)))
                if full:
                    err = max(
                        err, np.max(abs(f * H[0, 0] - H[1, 1] * b) / (1 + abs(b)))
                    )
                errors.append(float(err))
        else:
            a = regret(chart(X), np.eye(d), (d,))
            b = regret(chart(Y), S, (d,))
            errors.append(float(np.max(abs(a - b) / (1 + abs(a)))))
    # Lower integral over disjoint Cauchy triples. Each shell has fixed volume factor.
    shells = []
    for j in range(2, 20):
        t = 2.0**j
        # y1 in [-L/2,L/2], y2-y1 in [t,1.25t], y3-y1 in [2t,2.25t].
        # Around either y1 or y2, integrate theta over +[-1,1].
        # For t>=4, one entire interval has error >= t/4.
        shells.append(
            float(
                0.5
                * (t / 4) ** 2
                * 2
                * (t / 4) ** 2
                / (2 * np.pi * (np.pi * (1 + 9 * t * t)) ** 2)
            )
        )
    d = 5
    D = rng.normal(size=(d, d))
    A = D @ D.T
    L = np.linalg.cholesky(A + np.eye(d))
    F = rng.normal(size=(d, d))
    F = (F + F.T) / 2
    F /= np.linalg.norm(F)
    p = (2, 1, 2)
    g = oracle_terms(L @ L.T, p)
    shape = 0
    for j, (a, b, s) in enumerate(blocks_of(p)):
        dev = F[s, s] - np.trace(F[s, s]) * np.eye(b) / b
        shape += g[j] / b * (np.sum(F[s, :a] ** 2) + np.sum(dev**2) / 2)
    shape /= sum(g)
    eps = 1e-3
    obs = (
        np.mean(
            [regret(L @ (np.eye(d) + h * F) @ L.T, L @ L.T, p) for h in [eps, -eps]]
        )
        / eps**2
    )
    np.testing.assert_allclose(shape, obs, rtol=2e-6)
    np.testing.assert_allclose(
        angular_eigenvalues(np.array([1.0, 4.0])), [2 / 3, 4 / 3], atol=1e-12
    )
    return dict(
        relative_errors=errors,
        taylor_error=float(abs(obs - shape)),
        shell_min=min(shells),
    )


def pipeline(rng, root):
    q, k, v = [rng.normal(size=(2, 13, h)) for h in (576, 192, 192)]
    out = attention(q, k, v)

    def rotated(x, t):
        return (x[:32] + 1j * x[32:]) * np.exp(
            1j * t * 100000.0 ** (-np.arange(32) / 32)
        )

    for i in range(13):
        for h in range(9):
            a = h * 64
            b = (h // 3) * 64
            z = rotated(q[0, i, a : a + 64], i)
            score = [
                np.vdot(z, rotated(k[0, j, b : b + 64], j)).real / 8
                for j in range(i + 1)
            ]
            np.testing.assert_allclose(
                out[0, i, a : a + 64],
                softmax(score) @ v[0, : i + 1, b : b + 64],
                atol=1e-12,
            )
    params, tok = inputs(root)
    err = 0.0
    for (_, short), (_, long) in zip(
        teacher(tok["cal"][:1, :17], params), teacher(tok["cal"][:1, :35], params)
    ):
        for key in short:
            err = max(err, np.max(abs(short[key] - long[key][:17])))
    assert err < 1e-9
    count = 0
    for d in (9, 129, 160):
        X = rng.normal(size=(19, d))
        W = rng.normal(size=(13, d))
        for mode in ("raw10", "Tyler2", "signCov", "sqrtCov"):
            A = metric(X, mode)
            for b in (3, 4):
                k = 2 ** (b - 1) - 1
                s = (
                    np.stack(
                        [abs(W[:, a : a + 128]).max(1) / k for a in range(0, d, 128)],
                        axis=1,
                    )
                    .astype("f2")
                    .astype(float)
                )

                def quant(x, t):
                    scale = s[:, t // 128]
                    return scale * np.rint(x / scale).clip(-k, k)

                ref = gptq(W, A, quant)
                np.testing.assert_array_equal(decode(encode(W, feedback(A), b)), ref)
                count += 1
        np.testing.assert_allclose(
            unit_rows(X),
            unit_rows(X * np.exp(rng.uniform(-80, 80, (len(X), 1)))),
            atol=1e-13,
        )
    return dict(prefix_max=err, gptq=count, gqa_heads_positions=9 * 13)


if __name__ == "__main__":
    seeds = np.random.SeedSequence(SEED).spawn(3)
    result = dict(
        seed=SEED,
        algebra=algebra(np.random.default_rng(seeds[0])),
        pipeline=pipeline(np.random.default_rng(seeds[1]), Path(sys.argv[1])),
        simulation=simulation(np.random.default_rng(seeds[2])),
    )
    (OUT / "checks.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
