"""Post-hoc diagnostic only. Optimally rescale the test Gram (a positive scale does not affect ranking)."""

import json
import sys
from pathlib import Path

import numpy as np
from pythia_cpu import forward, inputs
from scipy.linalg import eigvalsh

base = Path("experiments/results/rotation3")
w, data, test, sha = inputs(sys.argv[1])
gs = {
    k: [y.T @ y / len(y) for y in forward(tok, w, score=False)[0]]
    for k, tok in test.items()
}
records = []
for start in [32768, 49152, 65536]:
    Xs, _ = forward(data[start : start + 512].reshape(-1, 128), w, score=False)
    for n in [256, 512]:
        for i, x in enumerate(Xs):
            S = x[:n].T @ x[:n] / n
            A = S + np.trace(S) / 128 * np.eye(128)
            for name, g in gs.items():
                vals = eigvalsh(g[i], A)
                assert vals[0] > -1e-10
                records.append(
                    dict(
                        start=start, n=n, layer=i, corpus=name, lo=vals[0], hi=vals[-1]
                    )
                )
(base / "coverage.json").write_text(json.dumps(records, allow_nan=False, indent=1))
