"""Additional controls frozen after v3. Use same CPU environment."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from pythia_cpu import forward, inputs

from qcalib.core import feedback_matrix
from qcalib.finite_rotation import fit_codes, loss, polar_block, refine_rotation
from qcalib.rotation_risk import quantize

base = Path("experiments/results/rotation3")
assert (
    hashlib.sha256(Path("docs/ROTATION_V31_FREEZE.md").read_bytes()).hexdigest()
    == "253c9100f38d3dc9d5c700493325ae23e350393ec50d1d35e9e09aa6c21beef2"
)
v = json.loads((base / "v3.json").read_text())


def key(r):
    return (r["start"], r["n"], r["bits"], r["layer"], r["method"])


lookup = {key(r): r for r in v["rows"]}
w, data, test, sha = inputs(sys.argv[1])
assert sha == v["hashes"]
gs = {
    k: [y.T @ y / len(y) for y in forward(tok, w, score=False)[0]]
    for k, tok in test.items()
}
out = {"rows": [], "nll": {k: {} for k in gs}}
for start in [32768, 49152, 65536]:
    Xs, _ = forward(data[start : start + 512].reshape(-1, 128), w, score=False)
    for n in [256, 512]:
        for bits in [3, 4]:
            re = {m: [] for m in ["proc16", "proc", "store16"]}
            for i, x in enumerate(Xs):
                W = w[f"layers.{i}.mlp.dense_h_to_4h.weight"]
                S = x[:n].T @ x[:n] / n
                A = S + np.trace(S) / 128 * np.eye(128)
                C = feedback_matrix(A[::-1, ::-1])[::-1, ::-1]
                Q, _, s, _ = quantize(W, C, np.eye(128), bits=bits)
                Z, s, _ = fit_codes(W, Q, s, A, 2 ** (bits - 1) - 1, with_grid=True)
                M = Z * s[:, None]
                B, _ = refine_rotation(W, M, A, 16)

                def half(x):
                    return x.astype(np.float16).astype(float)

                models = dict(
                    matched=M,
                    block16=M @ B,
                    proc=M @ polar_block(M.T @ W, 128),
                    proc16=M @ polar_block(M.T @ W, 16),
                    store16=(Z * half(s[:, None])) @ half(B),
                )
                for name, mat in models.items():
                    if name in re:
                        re[name].append(mat)
                    r = dict(start=start, n=n, bits=bits, layer=i, method=name)
                    for k, G in gs.items():
                        r[k] = loss(mat - W, G[i]) / loss(W, G[i])
                        if key(r) in lookup:
                            np.testing.assert_allclose(
                                r[k], lookup[key(r)][k], rtol=1e-10, atol=1e-12
                            )
                    if key(r) not in lookup:
                        out["rows"].append(r)
            if start == 32768 and n == 512:
                for k, t in test.items():
                    for method, mats in re.items():
                        out["nll"][k][method + str(bits)] = forward(t, w, mats)[1]
            print(start, n, bits, flush=True)
(base / "v31.json").write_text(json.dumps(out, allow_nan=False, indent=1))
