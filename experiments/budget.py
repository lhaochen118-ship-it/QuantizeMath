"""Single-host CPU experiment, frozen protocol in docs/BUDGET_FREEZE.md."""

import hashlib
import json
import multiprocessing as mp
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import tokenizers
from pythia_cpu import forward

from qcalib.byte_budget import candidates, decode
from qcalib.core import feedback_matrix
from qcalib.finite_rotation import loss

base = Path("experiments/results/budget")


def feat(item):
    k, t = item
    f, _ = forward(t, w, score=False)
    if k == "Alice":
        h, _ = forward(t[:1, :19], w, score=False)
        for a, b in zip(h, f):
            np.testing.assert_allclose(a, b[:19], atol=1e-10)
    return k, ([x.T @ x / len(x) for x in f] if isinstance(k, str) else f)


def trial(pair):
    a, i = pair
    X = F[a][i]
    W = w[f"layers.{i}.mlp.dense_h_to_4h.weight"]
    S = X.T @ X / len(X)
    A = S + np.eye(256) * np.trace(S) / 256
    C = feedback_matrix(A[::-1, ::-1])[::-1, ::-1]
    for b in [3, 4]:
        f = cache / f"{a}.{i}.{b}.json"
        if f.exists():
            continue
        rows = []
        for method, buf, Q in candidates(W, A, C, b):
            name = f"{a}.{i}.{b}.{method}.bin"
            (cache / name).write_bytes(buf)
            rows.append(
                dict(
                    offset=a,
                    layer=i,
                    bits=b,
                    method=method,
                    file=name,
                    size=len(buf),
                    sha=hashlib.sha256(buf).hexdigest(),
                    **{k: loss(Q - W, F[k][i]) / loss(W, F[k][i]) for k in tests},
                )
            )
        f.write_text(json.dumps(rows, allow_nan=False))
    return pair


def score(pair):
    c, tag = pair
    p = cache / f"{c}.{tag}.json"
    if not p.exists():
        q = (
            None
            if tag == "fp"
            else [
                decode((cache / f"8192.{i}.{tag}.bin").read_bytes())[0]
                for i in range(6)
            ]
        )
        _, z = forward(tests[c], w, q)
        p.write_text(json.dumps(z, allow_nan=False))
    return c, tag, json.loads(p.read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    sha = hashlib.sha256()
    for line in (base / "inputs.sha256").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
        sha.update(line.encode())
    for path in [
        "docs/BUDGET_FREEZE.md",
        "experiments/budget.py",
        "experiments/pythia_cpu.py",
        "qcalib/finite_rotation.py",
        "qcalib/core.py",
        "qcalib/byte_budget.py",
    ]:
        sha.update(Path(path).read_bytes())
    cache = Path(sys.argv[2]) / sha.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    raw = (root / "model.safetensors").read_bytes()
    off = 8 + int.from_bytes(raw[:8], "little")
    w = {}
    for k, h in json.loads(raw[8:off]).items():
        if k == "__metadata__":
            continue
        assert h["dtype"] == "F16"
        a, b = h["data_offsets"]
        w[k.removeprefix("gpt_neox.")] = (
            np.frombuffer(raw[off + a : off + b], dtype="<f2")
            .reshape(h["shape"])
            .astype(float)
        )
    tok = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))

    def book(n):
        return np.array(tok.encode((root / f"{n}.txt").read_text()).ids)

    data = book(1342)
    starts = [8192, 32768, 65536]
    tests = {
        k: book(n)[8192:9216].reshape(-1, 128)
        for k, n in [("Alice", 11), ("Frankenstein", 84)]
    }
    pool = mp.get_context("fork").Pool
    with pool(5) as p:
        F = dict(
            p.map(
                feat,
                list(tests.items())
                + [(a, data[a : a + 512].reshape(-1, 128)) for a in starts],
            )
        )
    with pool(6) as p:
        for item in p.imap_unordered(trial, [(a, i) for a in starts for i in range(6)]):
            print(item, flush=True)
    rows = [
        r
        for a in starts
        for i in range(6)
        for b in (3, 4)
        for r in json.loads((cache / f"{a}.{i}.{b}.json").read_text())
    ]
    info = dict(
        fingerprint=sha.hexdigest(),
        versions=[
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            tokenizers.__version__,
        ],
        rows=rows,
        nll={c: {} for c in tests},
    )
    dest = base / "result.json"
    dest.write_text(json.dumps(info, allow_nan=False))
    tags = sorted(set(str(r["bits"]) + "." + r["method"] for r in rows))
    with pool(5) as p:
        for c, tag, z in p.imap_unordered(
            score, [(c, t) for c in tests for t in ["fp"] + tags]
        ):
            info["nll"][c][tag] = z
            dest.write_text(json.dumps(info, allow_nan=False))
            print(c, tag, flush=True)
