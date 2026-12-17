"""Single-host CPU experiment, frozen protocol in docs/BUDGET_FREEZE.md."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import tokenizers
from pythia_cpu import forward

from qcalib.byte_budget import decode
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


from qcalib.finite_rotation import refine_rotation
from qcalib.sign_rotation import pack, unpack


def trial(r):
    a, i = r["offset"], r["layer"]
    X = F[a][i]
    W = w[f"layers.{i}.mlp.dense_h_to_4h.weight"]
    S = X.T @ X / len(X)
    A = S + np.eye(256) * np.trace(S) / 256
    raw = (cache / r["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == r["sha"]
    M, _ = decode(raw)
    R, _ = refine_rotation(W, M, A, 16)
    buf = pack(raw, R)
    name = r["file"].replace(".g5.", ".sign.")
    (cache / name).write_bytes(buf)
    Q, orig = unpack(buf)
    assert orig == raw and len(buf) == len(raw)
    return dict(
        offset=a,
        layer=i,
        bits=r["bits"],
        method="sign",
        file=name,
        size=len(buf),
        sha=hashlib.sha256(buf).hexdigest(),
        **{k: loss(Q - W, F[k][i]) / loss(W, F[k][i]) for k in tests},
    )


def score(item):
    c, b = item
    mats = [
        unpack((cache / f"8192.{i}.{b}.sign.bin").read_bytes())[0] for i in range(6)
    ]
    return c, str(b) + ".sign", forward(tests[c], w, mats)[1]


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
    v = json.loads((base / "result.json").read_text())
    assert v["fingerprint"] == sha.hexdigest()
    with pool(6) as p:
        rows = p.map(trial, [r for r in v["rows"] if r["method"] == "g5"])
    info = dict(rows=rows, nll={c: {} for c in tests})
    with pool(4) as p:
        for c, t, z in p.map(score, [(c, b) for c in tests for b in [3, 4]]):
            info["nll"][c][t] = z
    (base / "sign.json").write_text(json.dumps(info, allow_nan=False))
