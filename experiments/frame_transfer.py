"""V8.3. Frozen Qwen transfer and search over distinct coordinate frames."""

import hashlib
import json
import sys
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import angular_g32 as g
import numpy as np
import pivot_grid as pg
import pyarrow.parquet as pq
from finite_search import givens_word, unpack
from joint_search import distinct
from smol_cpu import OUT, weights
from tokenizers import Tokenizer

from qcalib.bounded_rotation import project_gram
from qcalib.pivot_code import action
from qcalib.plane_code import decode, encode

LAYERS = (1, 5, 9, 13, 17, 21)


def matrices(ids, scheme):
    if scheme == 1:
        return pg.matrices(np.asarray(ids, dtype=">u4").tobytes(), 1)
    return np.stack([decode(int(word), 4, 32) for word in ids])


def distances(R):
    a = R[:, None] @ R.transpose(0, 2, 1)
    return np.maximum(0, 4 - np.sum(a**4, axis=(2, 3)))


def proposals(q, scheme):
    initial = distinct(q, scheme)
    extra = (
        [givens_word(q, p) for p in permutations(range(4))]
        if scheme == 1
        else [encode(q, 32, i) for i in range(24)]
    )
    pool = list(dict.fromkeys([0] + extra + initial))
    D = distances(matrices(pool, scheme))
    selected = [0]
    while len(selected) < 7:
        near = D[selected].min(0)
        near[selected] = -1
        selected.append(int(near.argmax()))
    idx = [[pool.index(x) for x in initial], selected]
    mins = [D[np.ix_(z, z)][np.triu_indices(7, 1)].min() for z in idx]
    return [initial, [pool[j] for j in selected]], mins


def evaluate(W, X, Y, layer, scheme):
    m, d = W.shape
    groups = d // 4
    Z = X.reshape(len(X), groups, 4)
    S = np.einsum("tgi,tgj->gij", Z, Z) / len(X)
    Q = [project_gram(s, 4) for s in S]
    words, gaps = zip(*(proposals(q, scheme) for q in Q))
    out = []
    for j, mode in enumerate(("start", "spread")):
        codes = np.asarray(words)[:, j, :]
        assert all(len(set(row)) == 7 for row in codes)
        for bits in (3, 4):

            def score(ids):
                R = matrices(ids, scheme)
                F = np.stack([action(q, r) for q, r in zip(Q, R)])
                meta = ids.astype(">u4").tobytes()
                buf, _ = pg.pack(
                    W, meta, R, F @ R.transpose(0, 2, 1), bits, scheme, 2, 0
                )
                E = unpack(buf) - W
                e = E.reshape(m, groups, 4)
                cost = np.einsum("mgi,gij,mgj->g", e, S, e, optimize=True)
                return cost, E, buf

            costs = np.stack([score(row)[0] for row in codes.T])
            ids = codes[np.arange(groups), costs.argmin(0)]
            actual, E, buf = score(ids)
            np.testing.assert_allclose(actual, costs.min(0), rtol=1e-10, atol=1e-12)
            assert (
                len(buf)
                == pg.HEADER.size + 4 * groups + 2 * m * groups + m * d * bits // 8
            )
            # Only the selected payload sees the held-out teacher inputs.
            mse = np.sum((Y @ E.T) ** 2) / np.sum((Y @ W.T) ** 2)
            out.append(
                dict(
                    layer=layer,
                    bits=bits,
                    method=["givens", "plane"][scheme - 1],
                    mode=mode,
                    size=len(buf),
                    sha=g.digest(buf),
                    mse=float(mse),
                    mean_min_sq=float(np.mean(np.asarray(gaps)[:, j])),
                    candidate_sha=g.digest(codes.astype(">u4").tobytes()),
                )
            )
    return out


def main(root, cache):
    base = json.loads((OUT / "qwen.json").read_text())
    g.params, tokens, g.cfg = g.data(root, "qwen")
    g.depth = g.cfg["num_hidden_layers"]
    assert g.digest(tokens["cal"].tobytes()) == base["tokens"]["cal"]
    f = root / "wt2_test.parquet"
    assert any(
        x.split() == [g.digest(f.read_bytes()), f.name]
        for x in (OUT / "inputs.sha256").read_text().splitlines()
    )
    wiki = "\n\n".join(pq.read_table(f)["text"].to_pylist())
    ids = (
        Tokenizer.from_file(str(root / "qwen/tokenizer.json"))
        .encode(wiki, add_special_tokens=False)
        .ids
    )
    t = np.array(ids[98304:99328], dtype=np.int64).reshape(8, 128)
    rows = []
    with TemporaryDirectory(dir=cache) as tmp:
        g.cache = Path(tmp)
        g.flow(t, "fp", 0, cal=True)
        for i in LAYERS:
            W = weights(g.params, i)["mlp.up_proj"]
            X = np.load(cache / base["fingerprint"] / f"{i}.npz")["mlp"]
            Y = np.load(g.cache / f"{i}.npz")["mlp"]
            assert X.shape == (512, 896) and Y.shape == (1024, 896)
            for scheme in (1, 2):
                rows.extend(evaluate(W, X, Y, i, scheme))
            print(i, flush=True)
    freeze = Path("ideas/01-minimax-rotation/frame-diversity/FREEZE.md")
    return dict(
        test=g.digest(t.tobytes()),
        cal=base["tokens"]["cal"],
        fingerprint=base["fingerprint"],
        freeze=hashlib.sha256(freeze.read_bytes()).hexdigest(),
        rows=rows,
    )


if __name__ == "__main__":
    result = main(Path(sys.argv[1]), Path(sys.argv[2]))
    (OUT / "transfer.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
