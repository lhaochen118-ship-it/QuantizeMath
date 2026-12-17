"""Repair only the initial value of V3.2 traces. No evaluation on test data."""

import json
import sys
from pathlib import Path

import numpy as np
from pythia_cpu import forward, inputs

from qcalib.core import feedback_matrix
from qcalib.finite_rotation import fit_codes, polar_block, refine_rotation
from qcalib.rotation_risk import quantize

p = Path("experiments/results/rotation3")
r = json.loads((p / "v32.json").read_text())
w, ids, _, _ = inputs(sys.argv[1])
orig = {}
for start in [32768, 49152, 65536]:
    Xs, _ = forward(ids[start : start + 512].reshape(-1, 128), w, score=False)
    for a in r["rows"]:
        if a["start"] != start:
            continue
        i, n, bits = a["layer"], a["n"], a["bits"]
        x = Xs[i][:n]
        W = w[f"layers.{i}.mlp.dense_h_to_4h.weight"]
        S = x.T @ x / n
        A = S + np.trace(S) / 128 * np.eye(128)
        C = feedback_matrix(A[::-1, ::-1])[::-1, ::-1]
        Q, _, s, _ = quantize(W, C, np.eye(128), bits=bits)
        M, _ = fit_codes(W, Q, s, A, 2 ** (bits - 1) - 1)
        R, path = refine_rotation(W, M, A, 128, initial=polar_block(M.T @ W, 128))
        np.testing.assert_allclose(a["trace"][1:], path[1:], atol=1e-10, rtol=1e-12)
        key = "_".join(map(str, (start, n, bits, i)))
        orig[key] = a["trace"][0]
        a["trace"][0] = path[0]
assert len(orig) == 72
(p / "v32_initial_trace_original.json").write_text(json.dumps(orig, indent=1))
(p / "v32.json").write_text(json.dumps(r, indent=1, allow_nan=False))
