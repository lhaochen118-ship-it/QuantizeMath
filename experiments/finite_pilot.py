"""Freeze v3. From repository root with PYTHONPATH=."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pyarrow
import scipy
import tokenizers
from pythia_cpu import forward, inputs

from qcalib.finite_rotation import candidates, loss, radius

base = Path("experiments/results/rotation3")
assert (
    hashlib.sha256(Path("docs/ROTATION_V3_FREEZE.md").read_bytes()).hexdigest()
    == "6b285818590df5e580a9b1679864596466988dedc653e7556340e91d8e7cd79a"
)
w, data, test, sha = inputs(sys.argv[1])
res = dict(
    hashes=sha,
    versions=[
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        tokenizers.__version__,
        pyarrow.__version__,
    ],
    nll={},
    rows=[],
    logs=[],
)
Gs = {}


def save():
    (base / "v3.json").write_text(json.dumps(res, allow_nan=False, indent=1))


for name, tok in test.items():
    F, z = forward(tok, w)
    Gs[name] = [y.T @ y / len(y) for y in F]
    res["nll"][name] = {"fp": z}
    # Causality test, including attention of deeper layers
    F0, _ = forward(tok[:1, :23], w, score=False)
    for x, y in zip(F0, F):
        np.testing.assert_allclose(x, y[:23], atol=1e-10, rtol=1e-10)
save()
for start in [32768, 49152, 65536]:
    Xs, _ = forward(data[start : start + 512].reshape(-1, 128), w, score=False)
    for n in [256, 512]:
        for bits in [3, 4]:
            repl = {k: [] for k in ["fixed1", "matched", "block16", "full"]}
            for i, x in enumerate(Xs):
                W = w[f"layers.{i}.mlp.dense_h_to_4h.weight"]
                out, A, logs = candidates(W, x[:n], bits)
                res["logs"].append(
                    dict(start=start, n=n, bits=bits, layer=i, loss=logs)
                )
                for method, Q in out.items():
                    if method in repl:
                        repl[method].append(Q)
                    E = Q - W
                    rec = dict(
                        start=start,
                        n=n,
                        bits=bits,
                        layer=i,
                        method=method,
                        ridge=loss(E, A),
                    )
                    for corpus, G in Gs.items():
                        rec[corpus] = loss(E, G[i]) / loss(W, G[i])
                    if method in ["block16", "full", "matched", "proc"]:
                        for ref in (
                            ["fixed1"] if method == "matched" else ["fixed1", "matched"]
                        ):
                            rec["cert_" + ref] = radius(out[ref] - W, E, A)
                    res["rows"].append(rec)
            save()
            if n == 512 and start == 32768:
                for corpus, tok in test.items():
                    for method, matrices in repl.items():
                        _, z = forward(tok, w, replace=matrices)
                        res["nll"][corpus][method + str(bits)] = z
                    save()
            print(start, n, bits, "OK", flush=True)
