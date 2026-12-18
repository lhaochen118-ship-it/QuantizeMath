"""V9/9.1. Compare full, decoded projections against stored G32 baselines."""

import json
import multiprocessing as mp
import os
import platform
import sys
from pathlib import Path

import angular_g32 as g
import numpy as np
import scipy
import tokenizers
from angular_real import atomic, digest
from smol_cpu import GROUPS, OUT, weights

from qcalib.angular_grid import effective_rows
from qcalib.schur_bank import compose, encode, kernel, unpack

KEYS = "CSRUM"
BASE = Path("ideas/01-minimax-rotation")
SOURCES = [
    Path(f)
    for f in [
        "qcalib/schur_bank.py",
        "qcalib/schur_bank.cpp",
        "experiments/schur_real.py",
        "qcalib/angular_grid.py",
        "qcalib/angular.py",
        "experiments/angular_g32.py",
        "experiments/smol_cpu.py",
        "experiments/angular_real.py",
        "experiments/schur_checks.py",
    ]
] + [BASE / d / "FREEZE.md" for d in ("schur-bank", "row-regret")]


def work(i):
    mats = weights(g.params, i)
    with np.load(g.cache / f"{i}.npz") as f:
        results = {}
        for key, names in GROUPS.items():
            info = g.cache / f"{i}.{key}.json"
            if info.exists():
                item = json.loads(info.read_text())
                assert all(
                    digest(g.path(i, k, 3, key).read_bytes()) == item["hash"][k]
                    for k in KEYS
                )
            else:
                W = np.vstack([mats[n] for n in names])
                Z, rel = effective_rows(f[key], "Tyler2")
                H = Z.T @ Z
                H.flat[:: len(H) + 1] += rel
                buf, item = compose(W, H, *encode(W, H, 3, fn), 3)
                item["hash"] = {k: digest(b) for k, b in buf.items()}
                for k in KEYS:
                    atomic(g.path(i, k, 3, key), buf[k])
                atomic(info, json.dumps(item, allow_nan=False).encode())
                del W, Z, H, buf
            results[key] = item
    return i, results


def run(root, base, model, lib):
    global fn
    manifest = json.loads((OUT / f"{model}.json").read_text())
    sources = {str(p): digest(p.read_bytes()) for p in SOURCES}
    env = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        tokenizers=tokenizers.__version__,
        library=digest(lib.read_bytes()),
        seed=None,
        compiler="g++ 14.2.0 -std=c++17 -march=native -ffp-contract=off -O3 -fPIC -shared",
    )
    key = digest(
        json.dumps([sources, env, manifest["fingerprint"]], sort_keys=True).encode()
    )
    g.cache = base / key
    g.cache.mkdir(parents=True, exist_ok=True)
    g.params, tokens, g.cfg = g.data(root, model)
    g.depth = g.cfg["num_hidden_layers"]
    g.test = np.vstack((tokens["alice"], tokens["frank"]))
    assert {k: digest(t.tobytes()) for k, t in tokens.items()} == manifest["tokens"]
    g.unpack = unpack
    fn = kernel(lib)
    if not all((g.cache / f"{i}.npz").exists() for i in range(g.depth)):
        g.flow(tokens["cal"], "fp", 0, True)
    print(model, "teacher ready", flush=True)
    layers = {}
    with mp.get_context("fork").Pool(6 if model == "smol" else 2) as pool:
        for i, item in pool.imap_unordered(work, range(g.depth)):
            layers[i] = item
            print("layer", i, flush=True)
    # Persist groups of layer hashes and per-row decisions independently of PPL.
    folder = OUT / "schur"
    folder.mkdir(exist_ok=True)
    atomic(
        folder / f"{model}_layers.json",
        json.dumps(layers, sort_keys=True, allow_nan=False).encode() + b"\n",
    )
    with mp.get_context("fork").Pool(4 if model == "smol" else 2) as pool:
        results = pool.map(g.score, [(k, 3) for k in KEYS])
    row = dict(
        model=model,
        fingerprint=key,
        sources=sources,
        env=env,
        argv=sys.argv,
        tokens=manifest["tokens"],
        reference=digest((OUT / f"{model}.json").read_bytes()),
        rows=results,
    )
    atomic(
        folder / f"{model}.json",
        (json.dumps(row, indent=1, allow_nan=False) + "\n").encode(),
    )
    print(model, "done", flush=True)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise RuntimeError("assertions and one BLAS thread required")
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
