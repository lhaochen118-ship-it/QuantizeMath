"""Run the frozen V6 comparisons. A warm cache reuses every completed cell."""

import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pyarrow
import scipy
import tokenizers
from smol_cpu import GROUPS, OUT, inputs, layer, nll, teacher, weights

from qcalib.angular import MODES, decode, encode, feedback, metric

JOBS = [(mode, b) for mode in MODES for b in (3, 4) if mode != "spike" or b == 3]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(f, data):
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(f)


def path(i, mode, b, key):
    return cache / f"{i}.{mode}.{b}.{key}.bin"


def quantize_layer(i):
    w = weights(params, i)
    with np.load(cache / f"{i}.npz") as act:
        for key, names in GROUPS.items():
            X = act[key]
            spike = X.copy()
            spike[::32] *= 32
            W = np.vstack([w[name] for name in names])
            for mode in MODES:
                bits = [
                    b
                    for tag, b in JOBS
                    if tag == mode and not path(i, mode, b, key).exists()
                ]
                if not bits:
                    continue
                A = metric(spike if mode == "spike" else X, mode)
                if mode in ("signCov", "Tyler2"):
                    # Power-of-two rescaling leaves normalized FP64 inputs identical.
                    np.testing.assert_array_equal(metric(spike, mode), A)
                C = feedback(A)
                if i == 0:
                    np.testing.assert_allclose(np.triu(C @ A, 1), 0, atol=2e-10)
                for b in bits:
                    buf = encode(W, C, b)
                    atomic(path(i, mode, b, key), buf)
    return i


def evaluate(job):
    mode, b = job
    saved = cache / f"{mode}.{b}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    x = params["embed_tokens"][test]
    sha = hashlib.sha256()
    size = 0
    matrices = 0
    for i in range(30):
        w = weights(params, i)

        def linear(key, z):
            nonlocal size, matrices
            names = GROUPS[key]
            if mode == "fp":
                return [z @ w[name].T for name in names]
            buf = path(i, mode, b, key).read_bytes()
            sha.update(buf)
            size += len(buf)
            matrices += len(names)
            U = decode(buf)
            cuts = np.cumsum([w[name].shape[0] for name in names])[:-1]
            return [z @ a.T for a in np.split(U, cuts)]

        x = layer(x, w, linear)
    scores = nll(x, test, params)
    row = dict(
        mode=mode,
        bits=b,
        bytes=size,
        matrices=matrices,
        sha256=sha.hexdigest(),
        tiny=scores[:8],
        wiki=scores[8:],
    )
    atomic(saved, json.dumps(row, allow_nan=False).encode())
    return row


if __name__ == "__main__":
    if not __debug__ or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise RuntimeError("enable assertions and set OPENBLAS_NUM_THREADS=1")
    params, tok = inputs(Path(sys.argv[1]))
    test = np.vstack((tok["tiny"], tok["wiki"]))
    fingerprint = digest(
        b"".join(
            Path(p).read_bytes()
            for p in [
                "experiments/smol_cpu.py",
                "experiments/angular_real.py",
                "qcalib/angular.py",
                "docs/ANGULAR_FREEZE.md",
                OUT / "inputs.sha256",
            ]
        )
    )
    cache = Path(sys.argv[2]) / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    if not all((cache / f"{i}.npz").exists() for i in range(30)):
        for i, data in teacher(tok["cal"], params):
            if i in (0, 29):
                print("calibration", i, flush=True)
            with (cache / f"{i}.tmp").open("wb") as f:
                np.savez(f, **data)
            (cache / f"{i}.tmp").replace(cache / f"{i}.npz")
    pool = mp.get_context("fork").Pool
    with pool(6) as p:
        for j, i in enumerate(p.imap_unordered(quantize_layer, range(30))):
            if j % 6 == 5:
                print("packed", j + 1, flush=True)
    with pool(4) as p:
        rows = p.map(evaluate, [("fp", 0)] + JOBS)
    result = dict(
        fingerprint=fingerprint,
        tokens={k: digest(v.tobytes()) for k, v in tok.items()},
        versions=[
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            tokenizers.__version__,
            pyarrow.__version__,
        ],
        rows=rows,
    )
    atomic(
        OUT / "real.json",
        (json.dumps(result, indent=1, allow_nan=False) + "\n").encode(),
    )
