"""Exact Euclidean chart distance for a fixed denominator via rounding."""

import json

import numpy as np


def run(n, rng):
    x = rng.random((65536, n))
    squared = np.full(len(x), np.inf)
    rows = []
    for b in range(1, 513):
        delta = x - np.rint(b * x) / b
        candidate = np.einsum("ij,ij->i", delta, delta)
        squared = np.minimum(squared, candidate)
        if b in (8, 16, 32, 64, 128, 256, 512):
            assert np.all(squared <= n / (4 * b * b) + 1e-14)
            rows.append(
                dict(
                    d=n + 1,
                    q=b,
                    blocks=squared.reshape(64, -1).mean(axis=1).tolist(),
                    quantiles=np.quantile(squared, [0.5, 0.9, 0.99, 0.999]).tolist(),
                )
            )
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(1515)
    with open("moment15.json", "w") as f:
        json.dump(
            dict(
                seed=1515,
                numpy=np.__version__,
                rows=sum([run(n, rng) for n in (1, 2, 3, 4)], []),
            ),
            f,
        )
