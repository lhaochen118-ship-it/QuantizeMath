"""V9.2. Matched shared-index ablation. Only new buffers are evaluated."""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import angular_g32 as g
import numpy as np
import pyarrow.parquet as pq
from angular_real import atomic, digest
from schur_real import BASE, GROUPS, OUT, SOURCES
from scipy.linalg import solve
from tokenizers import Tokenizer

from qcalib.angular import feedback
from qcalib.angular_grid import effective_rows
from qcalib.schur_bank import R, kernel, serialize, unpack

FOLDER = OUT / "schur"
PLAN = BASE / "shared-control" / "FREEZE.md"


def conditional(Z, rel):
    # Only a 32-column Schur block and its cross feedback are needed at each step.
    M = np.eye(len(Z)) / rel
    parts = []
    for end in range(Z.shape[1], 0, -32):
        A = Z[:, end - 32 : end]
        P = A.T @ M
        K = np.eye(32) + P @ A
        parts.append((end - 32, rel * K, -P @ Z[:, end:]))
        M -= P.T @ solve(K, P, assume_a="pos")
        M = (M + M.T) * 0.5
    return reversed(parts)


def shared(W, Z, rel, cuts, fn):
    m, d = W.shape
    U = W.copy()
    grids = np.empty((m, d // 32))
    meta = np.empty((m, d // 32), dtype="u1")
    codes = np.empty((m, d), dtype="u1")
    e = np.empty((4, m, 32))
    loss, s, z, q = (
        np.empty((4, m)),
        np.empty((4, m)),
        np.empty((4, m), "u1"),
        np.empty((4, m, 32), "u1"),
    )
    total = np.zeros(m)
    free = 0.0
    n_ids = 0
    for j, S, B in conditional(Z, rel):
        v = np.ascontiguousarray(U[:, j : j + 32])
        A = R @ S @ R.transpose(0, 2, 1)
        C = np.ascontiguousarray([feedback(a) for a in A])
        p = np.ascontiguousarray(
            np.diagonal(C @ A @ C.transpose(0, 2, 1), axis1=1, axis2=2)
        )
        for k, word in enumerate([0, 4, 5, 6]):
            fn(
                m,
                3,
                2,
                v,
                R,
                C,
                p,
                np.array([word, word], np.int32),
                np.array([0.9, 1.0]),
                e[k],
                loss[k],
                s[k],
                z[k],
                q[k],
            )
        assert np.isfinite(loss).all()
        free += float(loss.min(axis=0).sum())
        for a, b in zip(cuts, cuts[1:]):
            u = slice(a, b)
            k = int(np.argmin(loss[:, u].sum(1)))
            assert np.all(z[k, u] >> 3 == [0, 4, 5, 6][k])
            total[u] += loss[k, u]
            grids[u, j // 32] = s[k, u]
            meta[u, j // 32] = z[k, u]
            codes[u, j : j + 32] = q[k, u]
            if j + 32 < d:
                U[u, j + 32 :] += e[k, u] @ B
            n_ids += 1
    buf = serialize((grids, meta, codes), 3)
    E = unpack(buf) - W
    actual = rel * np.sum(E**2, axis=1) + np.sum((E @ Z.T) ** 2, axis=1)
    np.testing.assert_allclose(actual, total, atol=1e-11, rtol=1e-9)
    assert free <= total.sum() + 1e-11
    return buf, dict(
        ids=n_ids, rows=m, loss=float(total.sum()), relaxed_at_J=free, sha=digest(buf)
    )


def matrix(i, name):
    h = meta[f"model.layers.{i}.{name}.weight"]
    a, b = h["data_offsets"]
    assert h["dtype"] == "BF16"
    data = np.memmap(
        model_file, dtype="<u2", mode="r", offset=start + a, shape=((b - a) // 2,)
    )
    return (data.astype("<u4") << 16).view("<f4").reshape(h["shape"]).astype(float)


def work(i):
    for key, names in GROUPS.items():
        f = dest / f"{i}.{key}.json"
        out = dest / f"{i}.J.3.{key}.bin"
        if f.exists():
            assert digest(out.read_bytes()) == json.loads(f.read_text())["sha"]
            continue
        with np.load(src / f"{i}.npz") as x:
            Z, rel = effective_rows(x[key], "Tyler2")
        W = [matrix(i, n) for n in names]
        cuts = np.cumsum([0] + [len(w) for w in W])
        buf, entry = shared(np.vstack(W), Z, rel, cuts, fn)
        assert len(buf) == 15 + sum(w.size for w in W) * 15 // 32
        atomic(out, buf)
        atomic(f, json.dumps(entry, allow_nan=False).encode())
    return i


def score(key):
    tag, split = key
    path = dest / f"eval.{tag}.{split}.json"
    g.cache = dest if tag == "J" else src
    if not path.exists():
        r = g.flow(test[split], tag, 3)
        if split == "wiki":
            r["wiki"] = r.pop("alice")
            assert not r.pop("frank")
        atomic(path, json.dumps(r, allow_nan=False).encode())
    return json.loads(path.read_text())


def run(root, cache, model, src_key, lib, stage):
    global meta, model_file, start, fn, dest, src, test
    fn = kernel(lib)
    model_file = root / model / "model.safetensors"
    with model_file.open("rb") as f:
        start = 8 + int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(start - 8))
    src = cache / src_key
    sources = {str(p): digest(p.read_bytes()) for p in SOURCES + [Path(__file__), PLAN]}
    dest = cache / (
        "j-"
        + digest(
            json.dumps(
                [sources, src_key, digest(lib.read_bytes())], sort_keys=True
            ).encode()
        )
    )
    dest.mkdir(exist_ok=True)
    depth = json.loads((root / model / "config.json").read_text())["num_hidden_layers"]
    if stage == "encode":
        expected = next(
            l.split()[0]
            for l in (OUT / "g32.sha256").read_text().splitlines()
            if l.endswith(model + "/model.safetensors")
        )
        import hashlib

        with model_file.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected
        with mp.get_context("fork").Pool(3 if model == "smol" else 2) as pool:
            for i in pool.imap_unordered(work, range(depth)):
                print(model, i, flush=True)
        return
    assert stage == "score"
    ref = json.loads((FOLDER / f"{model}.json").read_text())
    assert ref["fingerprint"] == src_key
    g.params, tokens, g.cfg = g.data(root, model)
    g.depth = depth
    g.unpack = unpack
    assert ref["tokens"] == {k: digest(v.tobytes()) for k, v in tokens.items()}
    f = root / "wt2_test.parquet"
    assert any(
        l.split() == [digest(f.read_bytes()), f.name]
        for l in (OUT / "inputs.sha256").read_text().splitlines()
    )
    wiki = "\n\n".join(pq.read_table(f)["text"].to_pylist())
    ids = (
        Tokenizer.from_file(str(root / model / "tokenizer.json"))
        .encode(wiki, add_special_tokens=False)
        .ids
    )
    test = {
        "wiki": np.asarray(ids[131072:133120], dtype=np.int64).reshape(8, 256),
        "books": np.vstack((tokens["alice"], tokens["frank"])),
    }
    with mp.get_context("fork").Pool(2 if model == "qwen" else 3) as pool:
        rows = pool.map(
            score, [("J", "books"), ("J", "wiki"), ("C", "wiki"), ("R", "wiki")]
        )
    assert rows[0]["sha256"] == rows[1]["sha256"]
    for row in rows[2:]:
        assert row["sha256"] == next(
            r["sha256"] for r in ref["rows"] if r["mode"] == row["mode"]
        )
    layers = [
        json.loads((dest / f"{i}.{key}.json").read_text())
        for i in range(depth)
        for key in GROUPS
    ]
    data = dict(
        model=model,
        source=src_key,
        fingerprint=dest.name,
        argv=sys.argv,
        encode_argv=sys.argv[:-1] + ["encode"],
        sources=sources,
        wiki=digest(test["wiki"].tobytes()),
        rows=rows,
        layers=layers,
    )
    atomic(
        FOLDER / f"{model}_shared.json",
        (json.dumps(data, allow_nan=False, indent=1) + "\n").encode(),
    )


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        sys.argv[4],
        Path(sys.argv[5]),
        sys.argv[6],
    )
