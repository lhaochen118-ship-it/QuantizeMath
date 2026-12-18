"""V6.1. Generate only the new group-32 cells for each checkpoint."""

import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
from angular_real import atomic, digest
from scipy.special import expit, softmax
from smol_cpu import GROUPS, OUT, weights
from tokenizers import Tokenizer

from qcalib.angular_grid import grid, pack, sample_feedback, unpack


def data(root, model):
    for line in (OUT / "g32.sha256").read_text().splitlines():
        sha, name = line.split()
        if (
            name.split("/")[0] in (model, "new")
            and digest((root / name).read_bytes()) != sha
        ):
            raise ValueError(name)
    tok = Tokenizer.from_file(str(root / model / "tokenizer.json"))
    tokens = {}
    for key, num, start, n in [
        ("cal", 1342, 32768, 512),
        ("alice", 11, 24576, 1024),
        ("frank", 84, 24576, 1024),
    ]:
        ids = tok.encode(
            (root / f"new/{num}.txt").read_text(), add_special_tokens=False
        ).ids
        tokens[key] = np.array(ids[start : start + n], dtype=np.int64).reshape(-1, 128)
    p = root / model / "model.safetensors"
    with p.open("rb") as f:
        off = int.from_bytes(f.read(8), "little") + 8
        meta = json.loads(f.read(off - 8))
    params = {}
    for name, h in meta.items():
        if name == "__metadata__":
            continue
        a, b = h["data_offsets"]
        assert h["dtype"] == "BF16"
        raw = np.memmap(p, mode="r", dtype="<u2", offset=off + a, shape=((b - a) // 2,))
        w = (raw.astype("<u4") << 16).view("<f4").reshape(h["shape"])
        params[name.removeprefix("model.").removesuffix(".weight")] = w.astype(float)
    cfg = json.loads((root / model / "config.json").read_text())
    assert (
        cfg["tie_word_embeddings"]
        and cfg["hidden_size"] == 64 * cfg["num_attention_heads"]
    )
    assert len(params) == cfg["num_hidden_layers"] * (12 if model == "qwen" else 9) + 2
    return params, tokens, cfg


def attention(q, k, v, theta):
    b, t, d = q.shape
    repeat = d // k.shape[-1]
    angle = np.arange(t)[:, None] * theta ** (-np.arange(32) / 32)
    cs, sn = np.cos(angle), np.sin(angle)

    def rope(x):
        a, c = np.split(x.reshape(b, t, -1, 64).transpose(0, 2, 1, 3), 2, axis=-1)
        return np.concatenate((a * cs - c * sn, a * sn + c * cs), axis=-1)

    K = np.repeat(rope(k), repeat, axis=1)
    V = np.repeat(v.reshape(b, t, -1, 64).transpose(0, 2, 1, 3), repeat, axis=1)
    score = rope(q) @ K.swapaxes(-1, -2) / 8
    score[..., np.triu(np.ones((t, t), bool), 1)] = -np.inf
    return (softmax(score, axis=-1) @ V).transpose(0, 2, 1, 3).reshape(b, t, d)


def norm(x, w):
    return x * w / np.sqrt((x * x).mean(-1, keepdims=True) + cfg["rms_norm_eps"])


def path(i, mode, b, key):
    return cache / f"{i}.{mode}.{b}.{key}.bin"


def flow(tokens, mode, b, cal=False):
    x = params["embed_tokens"][tokens]
    sha = hashlib.sha256()
    size = 0
    for i in range(depth):
        w = weights(params, i)
        acts = {}

        def linear(key, z):
            nonlocal size
            names = GROUPS[key]
            if cal:
                acts[key] = z.reshape(-1, z.shape[-1])
            if mode == "fp":
                mats = [w[name] for name in names]
            else:
                buf = path(i, mode, b, key).read_bytes()
                size += len(buf)
                sha.update(buf)
                cuts = np.cumsum([w[name].shape[0] for name in names])[:-1]
                mats = np.split(unpack(buf), cuts)
            return [
                z @ W.T + w.get(name + ".bias", 0.0) for W, name in zip(mats, names)
            ]

        q, k, v = linear("attn", norm(x, w["input_layernorm"]))
        x = x + linear("out", attention(q, k, v, cfg["rope_theta"]))[0]
        g, u = linear("mlp", norm(x, w["post_attention_layernorm"]))
        x = x + linear("down", g * expit(g) * u)[0]
        if cal:
            with (cache / f"{i}.tmp").open("wb") as f:
                np.savez(f, **acts)
            (cache / f"{i}.tmp").replace(cache / f"{i}.npz")
    # smol_cpu.nll uses eps=1e-5. Compute logits here with the checkpoint epsilon.
    if cal:
        return
    z = norm(x, params["norm"])
    from scipy.special import logsumexp

    scores = []
    for seq, ids in zip(z, tokens):
        logits = seq[:-1] @ params["embed_tokens"].T
        scores.append(
            float(
                (
                    logsumexp(logits, axis=1) - logits[np.arange(len(ids) - 1), ids[1:]]
                ).mean()
            )
        )
    return dict(
        mode=mode,
        bits=b,
        sha256=sha.hexdigest(),
        bytes=size,
        matrices=depth * 7 if b else 0,
        alice=scores[:8],
        frank=scores[8:],
    )


def work(i):
    w = weights(params, i)
    with np.load(cache / f"{i}.npz") as f:
        for key, names in GROUPS.items():
            if all(path(i, m, b, key).exists() for m in modes for b in bits):
                continue
            X = f[key]
            W = np.vstack([w[name] for name in names])
            grids = {b: grid(W, b) for b in bits}
            for mode in modes:
                C = sample_feedback(X, mode)
                for b in bits:
                    out = path(i, mode, b, key)
                    if not out.exists():
                        atomic(out, pack(W, C, b, grids[b]))
                del C
    return i


def score(job):
    mode, b = job
    out = cache / f"{mode}.{b}.json"
    if not out.exists():
        atomic(out, json.dumps(flow(test, mode, b), allow_nan=False).encode())
    return json.loads(out.read_text())


if __name__ == "__main__":
    if not __debug__ or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise ValueError("use assertions, set OPENBLAS_NUM_THREADS=1")
    root, base = map(Path, sys.argv[1:3])
    model = sys.argv[3]
    assert model in ("smol", "qwen")
    modes = ["raw10", "raw100", "Tyler2"] + ([] if model == "qwen" else ["sqrtCov"])
    bits = [3] if model == "qwen" else [3, 4]
    fingerprint = digest(
        model.encode()
        + b"".join(
            Path(p).read_bytes()
            for p in [
                "experiments/angular_g32.py",
                "experiments/angular_real.py",
                "experiments/smol_cpu.py",
                "qcalib/angular_grid.py",
                "qcalib/angular.py",
                "docs/ANGULAR_G32_FREEZE.md",
                OUT / "g32.sha256",
            ]
        )
    )
    cache = base / fingerprint
    cache.mkdir(exist_ok=True, parents=True)
    params, tokens, cfg = data(root, model)
    depth = cfg["num_hidden_layers"]
    test = np.vstack((tokens["alice"], tokens["frank"]))
    if not all((cache / f"{i}.npz").exists() for i in range(depth)):
        flow(tokens["cal"], "fp", 0, True)
    print("prepared", model, flush=True)
    pool = mp.get_context("fork").Pool
    with pool(3 if model == "qwen" else 5) as p:
        for j, i in enumerate(p.imap_unordered(work, range(depth))):
            if j % 6 == 5:
                print("packed", j + 1, flush=True)
    with pool(3 if model == "qwen" else 4) as p:
        rows = p.map(score, [("fp", 0)] + [(m, b) for m in modes for b in bits])
    result = dict(
        model=model,
        fingerprint=fingerprint,
        tokens={k: digest(x.tobytes()) for k, x in tokens.items()},
        rows=rows,
    )
    atomic(
        OUT / f"{model}.json",
        (json.dumps(result, allow_nan=False, indent=1) + "\n").encode(),
    )
