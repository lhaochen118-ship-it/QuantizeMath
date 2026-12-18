"""Independent common-phase minimization by overlay of two circular Voronoi diagrams."""

import json
from math import pi

import numpy as np
from scipy.spatial import cKDTree


def case(q):
    Z = np.array(
        [
            (x, y)
            for x in range(-q, q + 1)
            for y in range(-q, q + 1)
            if max(abs(x), abs(y)) == q
        ],
        float,
    )
    Z /= np.linalg.norm(Z, axis=1)[:, None]
    tree = cKDTree(Z)
    theta = np.sort(np.arctan2(Z[:, 1], Z[:, 0]))
    edges = (theta + np.r_[theta[1:], theta[0] + 2 * pi]) / 2

    def xy(t):
        return np.stack([np.cos(t), np.sin(t)], axis=-1)

    def solve(beta, p):
        knots = np.unique(
            np.r_[0.0, edges % (2 * pi), (edges - beta) % (2 * pi), 2 * pi]
        )
        a, b = knots[:-1], knots[1:]
        h = (a + b) / 2
        u = Z[tree.query(xy(h))[1]]
        v = Z[tree.query(xy(h + beta))[1]]
        c, s = np.cos(beta), np.sin(beta)
        w = p * u + (1 - p) * v @ np.array([[c, -s], [s, c]])
        opt = np.arctan2(w[:, 1], w[:, 0]) % (2 * pi)
        return float(
            2
            - 2
            * max(np.sum(xy(t) * w, axis=1).max() for t in (a, b, np.clip(opt, a, b)))
        )

    gap = np.arctan(1 / (2 * q - 1))
    rows = []
    for p in (0.5, 0.25, 0.0625):
        theo = 2 - 2 * np.sqrt(1 - 4 * p * (1 - p) * np.sin(gap / 4) ** 2)
        measured = solve(gap / 2, p)
        vals = [solve(t, p) for t in np.linspace(0, pi / 4, 257)]
        assert abs(measured - theo) < 1e-11 and max(vals) < theo + 1e-11
        rows.append(dict(q=q, p=p, theory=float(theo), witness=measured, grid=vals))
    return rows


if __name__ == "__main__":
    with open("phase.json", "w") as f:
        json.dump(
            dict(
                numpy=np.__version__,
                rows=sum([case(q) for q in [1, 2, 3, 5, 8, 13, 21]], []),
            ),
            f,
        )
