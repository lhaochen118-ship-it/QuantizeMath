"""Only new V5 actions. Input files pinned to the existing V4 manifest."""

import csv
import hashlib
import json
import multiprocessing as mp
import platform
import sys
from pathlib import Path

import numpy as np
import pyarrow
import scipy
import tokenizers
from pythia_cpu import forward

from qcalib.bounded_rotation import cap_action, worst_gap
from qcalib.rotation_risk import factor, quantize, realize

OUT = Path("experiments/results/bounded")
MANIFEST = Path("experiments/results/budget/inputs.sha256")
PARTS = (16,) * 16


def inputs(root, *, with_model=False):
    for line in MANIFEST.read_text().splitlines():
        sha, name = line.split()
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    raw = (root / "model.safetensors").read_bytes()
    off = 8 + int.from_bytes(raw[:8], "little")
    weights = {}
    for key, h in json.loads(raw[8:off]).items():
        if key == "__metadata__":
            continue
        assert h["dtype"] == "F16"
        a, b = h["data_offsets"]
        weights[key.removeprefix("gpt_neox.")] = (
            np.frombuffer(raw, offset=off + a, count=(b - a) // 2, dtype="<f2")
            .reshape(h["shape"])
            .astype(float)
        )
    tok = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    grams, tests = {}, {}
    for corpus, number, n in [
        ("cal", 1342, 512),
        ("alice", 11, 1024),
        ("frank", 84, 1024),
    ]:
        ids = tok.encode((root / f"{number}.txt").read_text()).ids
        tests[corpus] = np.array(ids[8192 : 8192 + n]).reshape(-1, 128)
        f, _ = forward(
            np.array(ids[8192 : 8192 + n]).reshape(-1, 128), weights, score=False
        )
        grams[corpus] = [x.T @ x / n for x in f]
    if with_model:
        return weights, grams, tests
    return [
        (
            i,
            weights[f"layers.{i}.mlp.dense_h_to_4h.weight"],
            {k: v[i] for k, v in grams.items()},
        )
        for i in range(6)
    ]


def metrics(W, B):
    C, R = realize(B, PARTS)
    np.testing.assert_allclose((C @ R).T @ (C @ R), B.T @ B, atol=1e-9)
    out = {0: B.T @ B}
    for bits in (3, 4):
        err = quantize(W, C, R, bits=bits)[0] - W
        out[bits] = err.T @ err
    return out


def trial(args):
    layer, W, grams = args
    rows = []
    S = grams["cal"]
    for rel in (0.01, 1.0):
        B = factor(
            S + rel * np.eye(len(S)) * np.trace(S) / len(S), 512, PARTS, correct=False
        )
        base = metrics(W, B)
        for K in (4, 16):
            new = cap_action(B, PARTS, K)
            capped = metrics(W, new) if not np.array_equal(B, new) else base
            for bits, before in base.items():
                after = capped[bits]
                row = dict(
                    layer=layer,
                    rel=rel,
                    K=K,
                    bits=bits,
                    trace=np.trace(before),
                    gap=worst_gap(after - before, K),
                )
                for k, G in grams.items():
                    # Unnormalized risk on the same data, common denominator cancels.
                    row[k + "_before"] = np.sum(before * G)
                    row[k + "_after"] = np.sum(after * G)
                    row[k + "_cond"] = np.linalg.cond(G)
                rows.append(row)
    return rows


if __name__ == "__main__":
    items = inputs(Path(sys.argv[1]))
    with mp.get_context("fork").Pool(6) as p:
        rows = sum(p.map(trial, items), [])
    with (OUT / "real.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        tokenizers.__version__,
        pyarrow.__version__,
    )
