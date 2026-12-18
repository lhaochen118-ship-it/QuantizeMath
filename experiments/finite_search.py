"""V8.1, seven finite evaluations per group and an equal 32-bit index."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pivot_grid as pg
import pyarrow.parquet as pq
from pivot_control import PAIRS, givens, stream
from plane_study import unpack as unpack_plane
from smol_cpu import OUT, inputs, teacher, weights
from tokenizers import Tokenizer

from qcalib.bounded_rotation import project_gram
from qcalib.pivot_code import action
from qcalib.plane_code import decode, encode
from qcalib.rotation_risk import realize

LAYERS = (1, 6, 12, 18, 24, 28)


def givens_word(Q, perm):
    P = np.eye(4)[list(perm)]
    L = np.linalg.cholesky(P @ Q @ P.T)
    B = np.exp(np.log(np.diag(L)).mean()) * np.linalg.inv(L)
    R = realize(B, (4,))[1] @ P
    ids = []
    for (i, j), width in zip(PAIRS, pg.SIZES):
        x = np.arctan2(R[i, j], R[i, i]) % np.pi
        R = R @ givens(i, j, x)
        ids.append(min((1 << width) - 1, int(x * (1 << width) / np.pi)))
    return int.from_bytes(stream(ids, pg.SIZES), "big")


def candidates(Q, scheme, seed):
    if scheme == 1:
        return [
            givens_word(Q, p)
            for p in [
                (0, 1, 2, 3),
                (1, 2, 3, 0),
                (2, 3, 0, 1),
                (3, 0, 1, 2),
                (0, 3, 2, 1),
                (3, 2, 1, 0),
            ]
        ] + [0]
    if scheme == 2:
        return [encode(Q, 32, x) for x in (0, 1, 2, 3, 5, 7)] + [0]
    return np.random.default_rng(seed).integers(1, 2**32, size=6).tolist() + [0]


def haar(word):
    if word == 0:
        return np.eye(4)
    Q, R = np.linalg.qr(np.random.default_rng(word).standard_normal((4, 4)))
    return Q * np.sign(np.diag(R))


def unpack(buf):
    magic, m, g, b, scheme, mode, seed = pg.HEADER.unpack_from(buf)
    assert magic == b"QM73" and mode == 2 and b in (3, 4)
    if scheme == 1:
        return pg.unpack(buf)[0]
    if scheme == 2:
        return unpack_plane(buf)[0]
    assert scheme == 3
    off = pg.HEADER.size
    words = np.frombuffer(buf, dtype=">u4", count=g, offset=off)
    R = np.stack([haar(int(x)) for x in words])
    off += 4 * g
    s = (
        np.frombuffer(buf, dtype="<f2", count=m * g, offset=off)
        .astype(float)
        .reshape(m, g)
    )
    off += 2 * m * g
    assert len(buf) == off + m * g * 4 * b // 8
    bits = np.unpackbits(np.frombuffer(buf, offset=off, dtype="u1"), bitorder="little")
    z = bits.reshape(m, g, 4, b) @ (1 << np.arange(b))
    return np.einsum(
        "mgi,gij->mgj", (z - (2 ** (b - 1) - 1)) * s[:, :, None], R
    ).reshape(m, -1)


def trial(i):
    W = weights(params, i)["mlp.up_proj"]
    X = np.load(cache / f"{i}.npz")["mlp"]
    G = target[i]
    g = W.shape[1] // 4
    Z = X.reshape(len(X), g, 4)
    S = np.einsum("tgi,tgj->gij", Z, Z) / len(X)
    Q = [project_gram(s, 4) for s in S]
    out = []
    energy = np.sum((W @ G) * W)
    for scheme, method in ((1, "givens"), (2, "plane"), (3, "haar")):
        codes = np.asarray(
            [candidates(q, scheme, 810000 + i * 1000 + j) for j, q in enumerate(Q)]
        )
        distinct = np.array([len(set(row)) for row in codes])

        def score(words, b):
            meta = words.astype(">u4").tobytes()
            if scheme == 1:
                R = pg.matrices(meta, 1)
            elif scheme == 2:
                R = np.stack([decode(int(x), 4, 32) for x in words])
            else:
                R = np.stack([haar(int(x)) for x in words])
            F = np.stack([action(q, r) for q, r in zip(Q, R)])
            C = F @ R.transpose(0, 2, 1)
            buf, _ = pg.pack(W, meta, R, C, b, scheme, 2, 0)
            E = unpack(buf) - W
            e = E.reshape(len(W), g, 4)
            return np.einsum("mgi,gij,mgj->g", e, S, e, optimize=True), buf, E

        for b in (3, 4):
            costs = np.stack([score(words, b)[0] for words in codes.T])
            winners = costs.argmin(0)
            actual, buf, E = score(codes[np.arange(g), winners], b)
            np.testing.assert_allclose(actual, costs.min(0), atol=1e-11)
            out.append(
                dict(
                    layer=i,
                    bits=b,
                    method=method,
                    sha=hashlib.sha256(buf).hexdigest(),
                    size=len(buf),
                    mse=float(np.sum((E @ G) * E) / energy),
                    distinct=float(distinct.mean()),
                    hits=np.bincount(winners, minlength=7).tolist(),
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
    target = {}
    for i, data in teacher(t, params):
        if i in LAYERS:
            X = data["mlp"]
            target[i] = X.T @ X / len(X)
    with mp.get_context("fork").Pool(6) as pool:
        rows = sum(pool.map(trial, LAYERS), [])
    (OUT / "search.json").write_text(
        json.dumps(
            dict(test=hashlib.sha256(t.tobytes()).hexdigest(), rows=rows),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )
