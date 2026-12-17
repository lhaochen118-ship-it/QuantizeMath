"""Linux CPU, one BLAS thread per worker. Only new V3.2 scores. Cache per work key."""

import hashlib
import json
import multiprocessing as mp
import sys
from itertools import product
from pathlib import Path

import numpy as np
from pythia_cpu import forward, inputs

from qcalib.core import feedback_matrix
from qcalib.finite_rotation import fit_codes, loss, polar_block, refine_rotation
from qcalib.rotation_risk import quantize

base = Path("experiments/results/rotation3")
freeze = Path("docs/ROTATION_V32_FREEZE.md")
assert (
    hashlib.sha256(freeze.read_bytes()).hexdigest()
    == "9732af600a9d8ee3803576761f868e1758ce6953223bf8d1b01e51388cc3163a"
)


def features(item):
    k, tok = item
    a, _ = forward(tok, w, score=False)
    return k, [y.T @ y / len(y) for y in a] if isinstance(k, str) else a


def evaluate(item):
    start, n, bits, i = item
    f = cache / ("_".join(map(str, item)) + ".npz")
    if f.exists():
        o = np.load(f)
        return json.loads(str(o["record"])), o["mat"]
    W = w[f"layers.{i}.mlp.dense_h_to_4h.weight"]
    x = act[start][i][:n]
    S = x.T @ x / n
    A = S + np.trace(S) / 128 * np.eye(128)
    C = feedback_matrix(A[::-1, ::-1])[::-1, ::-1]
    Q, _, s, _ = quantize(W, C, np.eye(128), bits=bits)
    M, _ = fit_codes(W, Q, s, A, 2 ** (bits - 1) - 1)
    R, trace = refine_rotation(W, M, A, 128, initial=polar_block(M.T @ W, 128))
    mat = M @ R
    r = dict(start=start, n=n, bits=bits, layer=i, method="warm", trace=trace)
    for k in test:
        G = act[k][i]
        r[k] = loss(mat - W, G) / loss(W, G)
    retained = mat if start == 32768 and n == 512 else np.empty(0)
    np.savez(f, record=json.dumps(r), mat=retained)
    return r, retained


def score(item):
    name, bits = item
    f = cache / (name + str(bits) + ".json")
    if not f.exists():
        f.write_text(
            json.dumps(forward(test[name], w, matrices[bits])[1], allow_nan=False)
        )
    return name, bits, json.loads(f.read_text())


if __name__ == "__main__":
    w, data, test, sha = inputs(sys.argv[1])
    assert sha == json.loads((base / "v3.json").read_text())["hashes"]
    fp = hashlib.sha256(json.dumps(sha, sort_keys=True).encode())
    for path in [
        freeze,
        Path(__file__),
        Path("qcalib/core.py"),
        Path("qcalib/finite_rotation.py"),
        Path("experiments/pythia_cpu.py"),
        Path("qcalib/rotation_risk.py"),
    ]:
        fp.update(path.read_bytes())
    cache = Path(sys.argv[2]) / fp.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    starts = [32768, 49152, 65536]
    ctx = mp.get_context("fork")
    with ctx.Pool(5) as pool:
        act = dict(
            pool.map(
                features,
                list(test.items())
                + [(i, data[i : i + 512].reshape(-1, 128)) for i in starts],
            )
        )
    matrices = {3: [], 4: []}
    res = dict(rows=[], nll={c: {} for c in test}, fingerprint=fp.hexdigest())
    with ctx.Pool(6) as pool:
        for r, m in pool.map(evaluate, product(starts, [256, 512], [3, 4], range(6))):
            res["rows"].append(r)
            if m.size:
                matrices[r["bits"]].append(m)
    with ctx.Pool(4) as pool:
        for k, b, v in pool.map(score, product(test, [3, 4])):
            res["nll"][k]["warm" + str(b)] = v
    (base / "v32.json").write_text(json.dumps(res, allow_nan=False, indent=1))
