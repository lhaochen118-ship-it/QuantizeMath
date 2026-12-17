"""Follow-up only, leaving the original ridge diagnostics intact."""

import json

import numpy as np
from bounded_checks import OUT, partitions
from scipy.stats import wishart

from qcalib.bounded_rotation import (
    oracle_terms,
    project_gram,
    ridge_constant,
    rtn_excess,
)
from qcalib.rotation_risk import factor, realize

SEED = 20261218


def larger(rng):
    d, n, m, h = 6, 1048576, 20000, 4.0
    lam = np.geomspace(1, 8, d)
    W = wishart.rvs(df=n, scale=np.eye(d) / n, size=m, random_state=rng)
    trace = W.diagonal(axis1=1, axis2=2) @ lam / d
    H = W + (h / np.sqrt(n)) * trace[:, None, None] * np.diag(1 / lam)
    # Direct determinant and linear solve to cross-check the spectral version.
    v = n * (
        np.linalg.det(H) ** (1 / d) * np.trace(np.linalg.inv(H), axis1=1, axis2=2) / d
        - 1
    )
    return dict(
        n=n,
        draws=m,
        h=h,
        target=ridge_constant(np.diag(lam), h),
        mean=float(v.mean()),
        se=float(v.std(ddof=1) / np.sqrt(m)),
    )


def stress(rng):
    count = 0
    max_rtn = max_vi = max_kl = max_cond = 0.0
    for d in range(2, 9):
        for K in (1.0, 1.2, 4.0, 32.0):
            eig = np.ones(d)
            u = np.arange(d + 1) / d
            k = np.argmax((1 + (K - 1) * u) / K**u)
            eig[:k] = K
            D = np.diag(np.sqrt(eig / K ** (k / d)))
            C, _ = realize(D, (d,))
            Sigma = (C @ C.T) * K ** (k / d)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(Sigma), np.sort(eig), atol=1e-9
            )
            for parts in partitions(d):
                opt = oracle_terms(Sigma, parts).sum()
                max_rtn = max(
                    max_rtn, abs(np.trace(Sigma) / opt - 1 - rtn_excess(d, K))
                )
                X = rng.normal(size=(d - 1, d))
                S = X.T @ X / (d - 1)
                Q = project_gram(S, K)
                max_cond = max(max_cond, np.linalg.cond(Q) / K - 1)
                max_vi = max(
                    max_vi, np.sum((S - Q) * (Sigma - Q)) / np.linalg.norm(S) ** 2
                )
                B = factor(Q, d + 1, parts, correct=False)
                regret = np.trace(B @ Sigma @ B.T) - opt
                Y = np.linalg.solve(Q, Sigma)
                bound = np.linalg.eigvalsh(Q)[-1] * (
                    np.trace(Y) - d - np.linalg.slogdet(Y)[1]
                )
                max_kl = max(max_kl, (regret - bound) / opt, -regret / opt)
                count += 1
    return dict(cases=count, rtn=max_rtn, vi=max_vi, kl=max_kl, cond=max_cond)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    data = dict(seed=SEED, ridge=larger(rng), stress=stress(rng))
    OUT.with_name("tail.json").write_text(
        json.dumps(data, indent=1, allow_nan=False) + "\n"
    )
