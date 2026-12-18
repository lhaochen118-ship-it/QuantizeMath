"""V8.2. Check seven distinct IDs and conditional group updates on a full metric."""

import hashlib
import json
import multiprocessing as mp
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pivot_grid as pg
import pyarrow.parquet as pq
from finite_search import LAYERS, candidates, givens_word, unpack
from smol_cpu import OUT, inputs, teacher, weights
from tokenizers import Tokenizer

from qcalib.bounded_rotation import project_gram
from qcalib.pivot_code import action
from qcalib.plane_code import decode


def distinct(Q, scheme):
    raw = candidates(Q, scheme, 0)
    ids = list(dict.fromkeys(raw[:-1] + [0]))
    if scheme == 1 and len(ids) < 7:
        for perm in permutations(range(4)):
            word = givens_word(Q, perm)
            if word not in ids:
                ids.append(word)
                if len(ids) == 7:
                    break
        # Shift the final angular index, keeping the other five coordinates.
        for offset in (1, -1, 2, -2, 3, -3):
            if len(ids) == 7:
                break
            mask = (1 << pg.SIZES[-1]) - 1
            word = (ids[0] & ~mask) + ((ids[0] + offset) & mask)
            if word not in ids:
                ids.append(word)
    assert len(set(ids)) == len(ids) == 7
    return ids


def optimize(errors, H, start):
    ids = start.copy()
    choices, m, d = errors.shape
    columns = np.arange(d)
    E = errors[ids[columns // 4], :, columns].T.copy()

    def objective():
        return float(np.sum((E @ H) * E))

    history = [objective()]
    for order in (range(d // 4), reversed(range(d // 4))):
        gradient = E @ H
        predicted = history[-1]
        for j in order:
            u = slice(j * 4, j * 4 + 4)
            delta = errors[:, :, u] - E[:, u]
            changes = np.sum(
                delta * (2 * gradient[:, u] + delta @ H[u, u]), axis=(1, 2)
            )
            a = int(np.argmin(changes))
            if changes[a] < -1e-13:
                predicted += changes[a]
                gradient += delta[a] @ H[u, :]
                E[:, u] = errors[a, :, u]
                ids[j] = a
        history.append(objective())
        assert history[-1] <= history[-2] + 1e-9
        np.testing.assert_allclose(history[-1], predicted, rtol=1e-10)
    return ids, E, history


def trial(i):
    W = weights(params, i)["mlp.up_proj"]
    X = np.load(cache / f"{i}.npz")["mlp"]
    G = target[i]
    g = W.shape[1] // 4
    Z = X.reshape(len(X), g, 4)
    S = np.einsum("tgi,tgj->gij", Z, Z) / len(X)
    H = X.T @ X / len(X)
    H += np.eye(len(H)) * (0.1 * np.trace(H) / len(H))
    Q = [project_gram(s, 4) for s in S]
    energy = np.sum((W @ G) * W)
    out = []
    for scheme, method in ((1, "givens"), (2, "plane")):
        codes = np.asarray([distinct(q, scheme) for q in Q])

        def quant(words, b):
            meta = words.astype(">u4").tobytes()
            R = (
                pg.matrices(meta, 1)
                if scheme == 1
                else np.stack([decode(int(x), 4, 32) for x in words])
            )
            F = np.stack([action(q, r) for q, r in zip(Q, R)])
            buf, _ = pg.pack(W, meta, R, F @ R.transpose(0, 2, 1), b, scheme, 2, 0)
            return buf, unpack(buf) - W

        for b in (3, 4):
            errors = np.stack([quant(words, b)[1] for words in codes.T])
            v = errors.reshape(7, len(W), g, 4)
            costs = np.einsum("kmgi,gij,kmgj->kg", v, S, v, optimize=True)
            start = costs.argmin(0)
            raw, E = quant(codes[np.arange(g), start], b)
            base = previous[i, b, method]
            sha = hashlib.sha256(raw).hexdigest()
            if scheme == 2:
                assert base["sha"] == sha
            mse = (
                base["mse"]
                if base["sha"] == sha
                else float(np.sum((E @ G) * E) / energy)
            )
            ids, final, history = optimize(errors, H, start)
            buf, check = quant(codes[np.arange(g), ids], b)
            np.testing.assert_array_equal(final, check)
            assert len(buf) == len(raw) == base["size"]
            changed = int(np.sum(ids != start))
            new = float(np.sum((check @ G) * check) / energy) if changed else mse
            out.append(
                dict(
                    layer=i,
                    bits=b,
                    method=method,
                    sha_before=sha,
                    sha_after=hashlib.sha256(buf).hexdigest(),
                    start=mse,
                    mse=new,
                    history=history,
                    changed=changed,
                    size=len(buf),
                )
            )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    params, _ = inputs(root)
    cache = (
        Path(sys.argv[2]) / json.loads((OUT / "smol.json").read_text())["fingerprint"]
    )
    tok = Tokenizer.from_file(str(root / "smol/tokenizer.json"))
    wiki = "\n\n".join(pq.read_table(root / "wt2_test.parquet")["text"].to_pylist())
    ids = tok.encode(wiki, add_special_tokens=False).ids
    t = np.array(ids[73728:74752], dtype=np.int64).reshape(8, 128)
    ref = json.loads((OUT / "search.json").read_text())
    assert hashlib.sha256(t.tobytes()).hexdigest() == ref["test"]
    previous = {(r["layer"], r["bits"], r["method"]): r for r in ref["rows"]}
    target = {}
    for i, data in teacher(t, params):
        if i in LAYERS:
            X = data["mlp"]
            target[i] = X.T @ X / len(X)
    with mp.get_context("fork").Pool(6) as pool:
        rows = sum(pool.map(trial, LAYERS), [])
    (OUT / "joint.json").write_text(
        json.dumps(dict(test=ref["test"], rows=rows), indent=1, allow_nan=False) + "\n"
    )
