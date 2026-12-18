"""V10. Exact circle covering, pair obstruction and public decoder checks."""

import itertools
import json
import platform
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from qcalib.face_rotation import (
    anchor,
    cayley,
    cost_bits,
    decode,
    encode,
    rotation,
    separation,
    unit,
)

PLAN = Path("ideas/01-minimax-rotation/sharing-limit/FREEZE.md")
OUT = Path("experiments/results/angular/schur/face.json")
SEED = 101203
H = (0, 2, 4, 6, 8)


def alphabet(d, q):
    pts = np.asarray(
        [
            z
            for z in itertools.product(range(-q, q + 1), repeat=d)
            if max(map(abs, z)) == q
        ]
    )
    assert len(pts) == (2 * q + 1) ** d - (2 * q - 1) ** d
    return unit(pts)


def circle(q):
    base = alphabet(2, q)
    out = []
    for h in H:
        code = np.vstack(
            [base @ rotation(word, 2, q, h).T for word in range(1 << cost_bits(2, h))]
        )
        angles = np.sort(np.arctan2(code[:, 1], code[:, 0]))
        gap = float(np.diff(angles, append=angles[0] + 2 * np.pi).max())
        worst = float(4 * np.sin(gap / 4) ** 2)
        assert worst <= 4 / (q * 2**h) ** 2 + 1e-12
        assert worst >= 4 * np.sin(np.pi / (2 * len(code))) ** 2 - 1e-12
        out.append(worst)
    return dict(
        q=q,
        errors=out,
        slope=float(np.log2(out[-1] / out[-3]) / 4),
        floor=separation(2, q) ** 2 / 16,
    )


def trial(d, q, rng):
    delta = separation(d, q)
    x = np.eye(d)[0]
    y = x * (1 - delta**2 / 8) + np.eye(d)[1] * (delta / 2) * np.sqrt(1 - delta**2 / 16)
    assert abs(np.linalg.norm(x - y) - delta / 2) < 1e-12
    data = np.vstack([unit(rng.normal(size=(128, d))), np.eye(d), -np.eye(d), x, y])
    minimum = None
    if d in (2, 3) and (2 * q + 1) ** d - (2 * q - 1) ** d <= 5000:
        minimum = float(pdist(alphabet(d, q)).min())
        assert minimum >= delta - 1e-12
    residual = 0.0
    worst = np.zeros(len(H))
    for v in data:
        j, w, z = anchor(v, q)
        V = cayley(j, w)
        residual = max(
            residual, np.max(abs(V.T @ V - np.eye(d))), np.max(abs(V @ unit(z) - v))
        )
        for k, h in enumerate(H):
            word, point = encode(v, q, h)
            assert word.bit_length() <= cost_bits(d, h)
            pred = decode(word, point, q, h)
            err = float(np.sum((v - pred) ** 2))
            assert err <= (2 * (d - 1) / (q * 2**h)) ** 2 + 1e-12
            worst[k] = max(worst[k], err)
    assert residual < 1e-11
    return dict(
        d=d,
        q=q,
        n=len(data),
        minimum=minimum,
        residual=float(residual),
        worst=worst.tolist(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("need assertions")
    rng = np.random.default_rng(SEED)
    rows = [trial(d, q, rng) for d in (2, 3, 4, 8, 32) for q in (1, 3, 7, 15, 31)]
    results = [circle(q) for q in (1, 3, 7, 15)]
    sources = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path("qcalib/face_rotation.py"), PLAN)
    }
    out = dict(
        seed=SEED,
        argv=sys.argv,
        python=platform.python_version(),
        numpy=np.__version__,
        sources=sources,
        h=H,
        rows=rows,
        circle=results,
    )
    OUT.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(sum(r["n"] for r in rows) * len(H), max(r["residual"] for r in rows))
    for r in results:
        print(r)
