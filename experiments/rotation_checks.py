"""Independent direct Gaussian samples. Writes all per-draw losses and check records."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from qcalib.core import feedback_matrix
from qcalib.rotation_risk import (
    blocks_of,
    coefficients,
    factor,
    quantize,
    realize,
    risk,
)

out = Path("experiments/results/rotation")


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


assert (
    sha("docs/ROTATION_PREDICTIONS.md")
    == "d8f8c8286ef68e8d88b6f0fd5729bac2c147cd56110afe31159c3e079066ff75"
)
assert (
    sha("docs/ROTATION_FOLLOWUP.md")
    == "6e69b7826cdbb389e1d567488d59a5072456aea7bb709e6ff01ff507199d1aa1"
)
rng = np.random.default_rng(813)
raw = {}
report = []
for n in (14, 24):
    for rho in (0.0, 0.8):
        Sigma = rho ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
        T = np.linalg.cholesky(Sigma)
        X = rng.normal(size=(16000, n, 8)) @ T.T
        S = X.transpose(0, 2, 1) @ X
        L = np.linalg.cholesky(S)
        energy = np.sum((np.linalg.inv(L) @ T) ** 2, axis=2)
        for ii, p in enumerate([[8], [3, 5], [1, 3, 4], [1] * 8]):
            key = f"n{n}r{rho}p{ii}"
            den = 0.0
            v = np.zeros((16000, 2))
            for a, b, s in blocks_of(p):
                den += b * np.exp(2 * np.log(T.diagonal()[s]).mean())
                w = np.exp(2 * np.log(L.diagonal(axis1=1, axis2=2)[:, s]).mean(1))
                z = energy[:, s] * w[:, None]
                v[:, 0] += z @ coefficients(n, a, b)[0]
                v[:, 1] += z.sum(1)
            v /= den
            raw[key] = v
            expected = np.array([risk(n, p, T, c) for c in [True, False]])
            se = v.std(0, ddof=1) / np.sqrt(len(v))
            for j in (0, 1):
                B = factor(S[0], n, p, j == 0)
                np.testing.assert_allclose(
                    v[0, j], np.sum((B @ T) ** 2) / den, rtol=1e-11
                )
            delta = v[:, 1] - v[:, 0]
            report.append(
                dict(
                    key=key,
                    parts=p,
                    n=n,
                    rho=rho,
                    exact=expected.tolist(),
                    mean=v.mean(0).tolist(),
                    se=se.tolist(),
                    pass6=(abs(v.mean(0) - expected) <= 6 * se + 1e-10).tolist(),
                    paired_gain=delta.mean(),
                    paired_se=delta.std(ddof=1) / np.sqrt(len(v)),
                )
            )
np.savez_compressed(out / "draws.npz", **raw)
rng = np.random.default_rng(97)
checks = []


def close(a, b, tol=1e-9):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


for p in [[1], [2], [3, 2, 1], [1] * 8, [4, 4], [11], [3, 5, 7]]:
    d = sum(p)
    n = d + 9
    X = rng.standard_normal((n, d))
    S = X.T @ X
    W = rng.normal(size=(43, d))
    B = factor(S, n, p)
    C, R = realize(B, p)
    close(C @ R @ R.T, C)
    close(np.triu(C, 1), 0)
    close(C.diagonal(), 1.0)
    close((C @ R).T @ C @ R, B.T @ B)
    close(factor(17 * S, n, p), B)
    for a, b, s in blocks_of(p):
        close(np.linalg.det(B[s, s]), 1.0)
        close(np.linalg.det((B.T @ B)[a:, a:]), 1.0)
        close(np.linalg.norm(R[s, s]) ** 2, b)
    Q, E, _, _ = quantize(W, C, R, bits=3)
    close(Q - W, E @ C @ R)
    F = factor(S, n, p, False)
    close(
        np.sum((F @ S) * F),
        sum(
            b * np.exp(2 * np.log(np.linalg.cholesky(S).diagonal()[s]).mean())
            for a, b, s in blocks_of(p)
        ),
    )
    if max(p) == 1:
        close(B, feedback_matrix(S[::-1, ::-1])[::-1, ::-1])
    checks.append(p)
W = rng.normal(size=(50000, d))
Q, E, _, _ = quantize(W, C, R, step=0.2, rng=rng)
close(E.T @ E / len(E) * 300, np.eye(d), 0.025)
close(Q - W, E @ C @ R)
assert risk(0, [1]) == 1 and np.isinf(risk(8, [8])) and np.isinf(risk(7, [3, 5]))
for n in [9, 17, 56]:
    close(risk(n, [1] * 8), (n - 1) / (n - 8))
for mat, n, p in [
    (np.eye(3), 3, [3]),
    (np.zeros((3, 3)), 12, [3]),
    (np.eye(3), 7, [2]),
    (np.eye(3) * np.nan, 7, [3]),
]:
    try:
        factor(mat, n, p)
    except (ValueError, np.linalg.LinAlgError):
        continue
    raise AssertionError("invalid input accepted")
hard = {
    d: [risk(d + 1, [d], correct=c) for c in [True, False]]
    for d in [2, 8, 32, 128, 512, 4096]
}
(out / "checks.json").write_text(
    json.dumps(
        dict(
            versions=[platform.python_version(), np.__version__, scipy.__version__],
            seed=813,
            unit_seed=97,
            unit_parts=checks,
            mc=report,
            hard=hard,
        ),
        indent=1,
        allow_nan=False,
    )
)
