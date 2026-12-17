"""Fixed before drawing, see specification section 7."""

import json
from pathlib import Path

import numpy as np

from qcalib.rotation_risk import blocks_of, coefficients, risk

root = Path("experiments/results/rotation")
config = dict(
    d=16,
    n=[28, 48],
    rho=[0.0, 0.7],
    parts=[[16], [4] * 4],
    draws=8192,
    seed=20261217,
    batch=128,
)
(root / "shift_config.json").write_text(json.dumps(config, indent=1))
rng = np.random.default_rng(config["seed"])


def ar(r, d):
    return np.linalg.cholesky(
        r ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    )


T = ar(0.8, 16)


def loss(S, p, n):
    L = np.linalg.cholesky(S)
    R = np.sum((np.linalg.inv(L) @ T) ** 2, axis=2)
    num = np.zeros(len(S))
    den = 0
    for a, b, s in blocks_of(p):
        g = np.exp(2 * np.log(L.diagonal(axis1=1, axis2=2)[:, s]).mean(1))
        num += g * (R[:, s] @ coefficients(n, a, b)[0])
        den += b * np.exp(2 * np.log(T.diagonal()[s]).mean())
    return num / den


def gram(Y):
    return Y.swapaxes(1, 2) @ Y


curves = {}
report = []
for n in config["n"]:
    for rho in config["rho"]:
        F = ar(rho, n)
        tmp = []
        err = 0
        for t in range(config["draws"] // 128):
            V = rng.normal(size=(128, n, 16)) @ T.T
            X = F @ V
            W = np.linalg.solve(F, X)
            G = gram(V)
            A = gram(X)
            B = gram(W)
            err = max(
                err,
                float(
                    np.max(
                        np.linalg.norm(B - G, axis=(1, 2))
                        / np.linalg.norm(G, axis=(1, 2))
                    )
                ),
            )
            tmp.append(
                np.stack([[loss(S, p, n) for S in [A, B]] for p in config["parts"]])
            )
        arr = np.concatenate(tmp, axis=2)
        key = f"n{n}_r{rho}"
        curves[key] = arr
        for x, p in zip(arr, config["parts"]):
            mu = risk(n, p, T)
            se = x.std(axis=1, ddof=1) / np.sqrt(config["draws"])
            report.append(
                dict(
                    key=key,
                    parts=p,
                    gram_err=err,
                    mean=x.mean(axis=1).tolist(),
                    se=se.tolist(),
                    expected=mu,
                    ok=bool(err < 1e-10 and abs(x[1].mean() - mu) <= 6 * se[1] + 1e-10),
                )
            )
np.savez_compressed(root / "shift.npz", **curves)
(root / "shift.json").write_text(json.dumps(report, indent=1))
assert all(r["ok"] for r in report)
