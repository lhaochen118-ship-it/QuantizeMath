import json

import numpy as np
import scipy
from scipy.spatial import cKDTree


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def trial(d, q, rng):
    z = np.indices((2 * q + 1,) * d, dtype=np.int16).reshape(d, -1).T - q
    z = z[np.gcd.reduce(np.abs(z), axis=1) == 1]
    tree = cKDTree(unit(z.astype(float)))
    rows = []
    for _ in range(5):
        x = unit(rng.normal(size=(2048, d)))
        best = np.full(len(x), np.inf)
        data = []
        for i in range(1, 33):
            U, R = np.linalg.qr(rng.normal(size=(d, d)))
            U *= np.sign(R.diagonal())
            U[:, 0] *= np.sign(np.linalg.det(U))
            distance = tree.query(x @ U, k=1, eps=0)[0]
            best = np.minimum(best, distance**2)
            if i in (1, 2, 3, 4, 8, 16, 32):
                data.append([i, float(best.mean()), float(best.max())])
        rows.append(data)
    return dict(d=d, q=q, count=len(z), rows=rows)


if __name__ == "__main__":
    rng = np.random.default_rng(1517)
    out = [trial(d, q, rng) for d in (2, 3, 4) for q in (4, 8, 16)]
    with open("fixed15.json", "w") as f:
        json.dump(
            dict(seed=1517, numpy=np.__version__, scipy=scipy.__version__, rows=out), f
        )
