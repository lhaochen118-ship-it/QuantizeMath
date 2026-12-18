import json
from math import gcd

import numpy as np


def trial(q):
    # C4 symmetry, one point per orbit, no duplicate ray
    z = [(x, y) for x in range(1, q + 1) for y in range(q + 1) if gcd(x, y) == 1]
    angles = np.array(
        [np.arctan2(y, x) for x, y in z]
        + [np.pi / 2 - np.arctan2(y, x) for x, y in z if y != 0]
    )
    t = np.unique(angles)
    d = np.sort((np.subtract.outer(t, t) % (np.pi / 2)).ravel())
    g = float(np.diff(d, append=d[0] + np.pi / 2).max())
    risk = float(4 * np.sin(g / 8) ** 2)
    assert 1 / (64 * q**4) - 1e-14 <= risk <= (64 / q**2) ** 2 + 1e-14
    return [q, g, risk]


if __name__ == "__main__":
    with open("box.json", "w") as f:
        json.dump(dict(numpy=np.__version__, rows=[trial(q) for q in range(2, 49)]), f)
