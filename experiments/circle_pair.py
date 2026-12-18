"""Independent finite-alphabet minimax checks. No checkpoint dependencies."""

import json
import platform
from pathlib import Path

import numpy as np


def check(q, rng):
    z = np.arange(-q, q + 1)
    pts = np.array([(x, y) for x in z for y in z if max(abs(x), abs(y)) == q])
    a = np.arctan2(pts[:, 1], pts[:, 0])
    D = np.subtract.outer(a, a)
    t = np.sort((D % (2 * np.pi)).ravel())
    gaps = np.diff(t, append=t[0] + 2 * np.pi)
    i = gaps.argmax()
    g = float(gaps[i])
    assert g <= 2 * np.arctan(1 / q) + 1e-12
    worst = t[i] + g / 2
    err = 0.0
    for b in np.r_[worst, rng.uniform(0, 2 * np.pi, 16)]:
        # Optimize over common phase separately for each ordered pair.
        amp = np.hypot(
            np.cos(a)[:, None] + np.cos(a - b), np.sin(a)[:, None] + np.sin(a - b)
        )
        value = 2 - amp.max()
        theta = np.abs(np.angle(np.exp(1j * (t - b)))).min()
        err = max(err, abs(value - 4 * np.sin(theta / 4) ** 2))
        assert value <= 4 * np.sin(g / 8) ** 2 + 1e-11
        if b == worst:
            err = max(err, abs(value - 4 * np.sin(g / 8) ** 2))
    assert err < 1e-11
    return [q, g, float(4 * np.sin(g / 8) ** 2), float(err)]


if __name__ == "__main__":
    rng = np.random.default_rng(101211)
    out = dict(
        seed=101211,
        numpy=np.__version__,
        python=platform.python_version(),
        rows=[check(q, rng) for q in range(1, 65)],
    )
    Path("circle.json").write_text(json.dumps(out, indent=1) + "\n")
