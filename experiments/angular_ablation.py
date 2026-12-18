"""V6.2. Only new W3 tests, reusing verified V6.1 payloads."""

import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import angular_g32 as g
import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import solve
from tokenizers import Tokenizer

from qcalib.angular import HEADER, unit_rows
from qcalib.angular_grid import pack, sample_feedback


def raw01(X):
    # Woodbury up to a positive scalar, independent of the tile solver.
    Z = X * np.sqrt(X.shape[1] / np.sum(X * X))
    H = Z @ Z.T + 0.01 * np.eye(len(Z))
    A = np.eye(X.shape[1]) - Z.T @ solve(H, Z, assume_a="pos")
    U = np.linalg.cholesky(A).T
    return U / np.diag(U)[:, None]


def original_grid(buf):
    magic, m, d, b, group = HEADER.unpack_from(buf)
    assert magic == b"QM32" and group == 32 and b == 3
    n = m * d // group
    scale = np.frombuffer(buf, dtype="<f2", count=n, offset=HEADER.size)
    zero = np.frombuffer(buf, dtype="u1", count=n, offset=HEADER.size + 2 * n)
    return scale.astype(float).reshape(m, -1), zero.astype(float).reshape(m, -1)


def extra(i):
    w = g.weights(g.params, i)
    with np.load(old / f"{i}.npz") as act:
        for key, names in g.GROUPS.items():
            X = act[key]
            W = np.vstack([w[name] for name in names])
            params = original_grid((old / f"{i}.raw10.3.{key}.bin").read_bytes())
            for mode in ("raw01", "signCov"):
                out = g.path(i, mode, 3, key)
                if out.exists():
                    continue
                C = (
                    raw01(X)
                    if mode == "raw01"
                    else sample_feedback(unit_rows(X), "raw10")
                )
                g.atomic(out, pack(W, C, 3, params))
                del C
    return i


def evaluate(mode):
    saved = g.cache / f"{mode}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    if mode in ("raw01", "signCov"):
        row = g.flow(g.test, mode, 3)
    else:
        row = {k: v for k, v in base[mode].items() if k not in ("alice", "frank")}
    if mode != "raw01":
        wk = g.flow(wiki, mode, 3)
        assert wk["sha256"] == row["sha256"] and wk["bytes"] == row["bytes"]
        row["wiki"] = wk["alice"]
        assert not wk["frank"]
    g.atomic(saved, json.dumps(row, allow_nan=False).encode())
    return row


if __name__ == "__main__":
    assert __debug__ and os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    root, store = map(Path, sys.argv[1:3])
    model = sys.argv[3]
    manifest = g.OUT / f"{model}.json"
    source = json.loads(manifest.read_text())
    old = store / source["fingerprint"]
    base = {r["mode"]: r for r in source["rows"] if r["bits"] == 3}
    text = "\n\n".join(pq.read_table(root / "wt2_test.parquet")["text"].to_pylist())
    expected = next(
        s.split()[0]
        for s in (g.OUT / "inputs.sha256").read_text().splitlines()
        if s.endswith("wt2_test.parquet")
    )
    assert g.digest((root / "wt2_test.parquet").read_bytes()) == expected
    tok = Tokenizer.from_file(str(root / model / "tokenizer.json"))
    wiki = np.array(
        tok.encode(text, add_special_tokens=False).ids[32768:34816], dtype=np.int64
    ).reshape(-1, 256)
    freeze = Path("docs/ANGULAR_ABLATION_FREEZE.md").read_bytes()
    fingerprint = g.digest(
        manifest.read_bytes() + Path(__file__).read_bytes() + freeze + wiki.tobytes()
    )
    g.cache = store / fingerprint
    g.cache.mkdir(exist_ok=True, parents=True)
    g.params, tokens, g.cfg = g.data(root, model)
    g.depth = g.cfg["num_hidden_layers"]
    g.test = np.vstack((tokens["alice"], tokens["frank"]))
    assert source["tokens"] == {k: g.digest(t.tobytes()) for k, t in tokens.items()}
    for mode in ("raw10", "Tyler2"):
        sha = hashlib.sha256()
        for i in range(g.depth):
            for key in g.GROUPS:
                path = g.path(i, mode, 3, key)
                src = old / path.name
                if not path.exists():
                    os.link(src, path)
                sha.update(path.read_bytes())
        assert sha.hexdigest() == base[mode]["sha256"]
    pool = mp.get_context("fork").Pool
    with pool(3) as p:
        for j, i in enumerate(p.imap_unordered(extra, range(g.depth))):
            if j % 6 == 5:
                print(model, j + 1, flush=True)
    with pool(1 if model == "qwen" else 3) as p:
        rows = p.map(evaluate, ["signCov", "Tyler2", "raw10", "raw01"])
    data = dict(
        model=model, fingerprint=fingerprint, wiki=g.digest(wiki.tobytes()), rows=rows
    )
    g.atomic(
        g.OUT / f"{model}_extra.json",
        (json.dumps(data, allow_nan=False, indent=1) + "\n").encode(),
    )
