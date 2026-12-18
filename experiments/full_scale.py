"""V13 Qwen full model. Streaming teacher and checkpointed packing."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import schur_shared as j
from angular_real import atomic, digest
from scale_transfer import attention
from scipy.special import expit, logsumexp
from tokenizers import Tokenizer

from qcalib.angular import feedback
from qcalib.angular_grid import effective_rows
from qcalib.schur_bank import R, kernel, serialize, unpack

PLAN = j.BASE / "full-scale" / "FREEZE.md"


def init(root):
    j.model_file = root / "big/model.safetensors"
    with j.model_file.open("rb") as f:
        j.start = 8 + int.from_bytes(f.read(8), "little")
        j.meta = json.loads(f.read(j.start - 8))
    tok = Tokenizer.from_file(str(root / "big/tokenizer.json"))
    tests = []
    for name in ("1342", "11", "84", "wiki"):
        text = (
            (root / f"new/{name}.txt").read_text()
            if name != "wiki"
            else "\n\n".join(
                pq.read_table(root / "wt2_test.parquet")["text"].to_pylist()
            )
        )
        start = {"1342": 32768, "wiki": 163840}.get(name, 28672)
        tests.append(
            np.array(
                tok.encode(text, add_special_tokens=False).ids[
                    start : start + (128 if name == "1342" else 512)
                ],
                dtype="i8",
            ).reshape(-1, 128)
        )
    return tests[0], np.vstack(tests[1:])


def tensor(name, idx=None):
    h = j.meta["model." + name]
    x = np.memmap(
        j.model_file,
        dtype="<u2",
        offset=j.start + h["data_offsets"][0],
        mode="r",
        shape=tuple(h["shape"]),
    )
    if idx is not None:
        x = x[idx]
    return (x.astype("<u4") << 16).view("<f4").astype(float)


def pack(W, Z, reg, cuts, mode):
    if mode == "J":
        return j.shared(W, Z, reg, cuts, fn)[0]
    m, d = W.shape
    U = W.copy()
    scales = np.zeros((d // 32, m))
    meta = np.zeros((d // 32, m), dtype="u1")
    codes = np.zeros((d // 32, m, 32), dtype="u1")
    E = np.empty((m, 32))
    loss = np.empty(m)
    total = np.zeros(m)
    for t, S, B in j.conditional(Z, reg):
        A = R @ S @ R.transpose(0, 2, 1)
        C = np.ascontiguousarray([feedback(a) for a in A])
        p = np.ascontiguousarray(
            np.diagonal(C @ A @ C.transpose(0, 2, 1), axis1=1, axis2=2)
        )
        k = t // 32
        fn(
            m,
            3,
            8,
            np.ascontiguousarray(U[:, t : t + 32]),
            R,
            C,
            p,
            np.repeat([0, 4, 5, 6], 2).astype("i4"),
            np.tile([0.9, 1.0], 4),
            E,
            loss,
            scales[k],
            meta[k],
            codes[k],
        )
        total += loss
        if B.shape[1]:
            U[:, t + 32 :] += E @ B
    buf = serialize((scales.T, meta.T, codes.transpose(1, 0, 2).reshape(m, d)), 3)
    err = unpack(buf) - W
    np.testing.assert_allclose(
        reg * (err**2).sum(1) + ((err @ Z.T) ** 2).sum(1), total, atol=1e-10, rtol=1e-8
    )
    return buf


def work(i):
    for k, names in j.GROUPS.items():
        with np.load(store / f"{i}.npz") as f:
            Z, reg = effective_rows(f[k], "Tyler2")
        mats = [j.matrix(i, n) for n in names]
        cuts = np.cumsum([0] + [len(w) for w in mats])
        W = np.vstack(mats)
        del mats
        for mode in "RJ":
            file = store / f"{mode}{i}.{k}"
            if not file.exists():
                atomic(file, pack(W, Z, reg, cuts, mode))
        del W
    print("encoded", i, flush=True)
    return i


def forward(tokens, mode):
    x = tensor("embed_tokens.weight", tokens)
    sha = hashlib.sha256()
    size = 0
    for i in range(28):
        acts = {}

        def norm(name):
            return (
                x
                * tensor(f"layers.{i}." + name + "_layernorm.weight")
                / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6)
            )

        def lin(k, z):
            nonlocal size
            if mode == "cal":
                acts[k] = z.reshape(-1, z.shape[-1])
            names = j.GROUPS[k]
            if mode in ("cal", "fp"):
                out = [z @ j.matrix(i, n).T for n in names]
            else:
                buf = (store / f"{mode}{i}.{k}").read_bytes()
                sha.update(buf)
                size += len(buf)
                y = z @ unpack(buf).T
                out = np.split(
                    y, {"attn": [1536, 1792], "mlp": [8960]}.get(k, []), axis=-1
                )
            if k == "attn":
                for a, n in zip(out, names):
                    a += tensor(f"layers.{i}.{n}.bias")
            return out

        q, k, v = lin("attn", norm("input"))
        x += lin("out", attention(q, k, v, 1e6))[0]
        gate, up = lin("mlp", norm("post_attention"))
        x += lin("down", gate * expit(gate) * up)[0]
        if mode == "cal":
            np.savez(store / f"{i}.npz", **acts)
            yield i
    if mode == "cal":
        return
    x = x * tensor("norm.weight") / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6)
    head = tensor("embed_tokens.weight")
    losses = []
    for a, b in zip(x, tokens):
        logits = a[:-1] @ head.T
        losses.append(
            float((logsumexp(logits, axis=1) - logits[np.arange(127), b[1:]]).mean())
        )
    yield dict(mode=mode, nll=losses, sha=sha.hexdigest(), size=size)


def score(mode):
    p = store / (mode + ".json")
    if not p.exists():
        atomic(p, json.dumps(next(forward(test, mode)), allow_nan=False).encode())
    return json.loads(p.read_text())


if __name__ == "__main__":
    root, store, lib = map(Path, sys.argv[1:])
    cal, test = init(root)
    with j.model_file.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha in (j.BASE / "scale-transfer" / "FREEZE.md").read_text()
    fn = kernel(lib)
    store.mkdir(exist_ok=True)
    sig = digest(
        Path(__file__).read_bytes()
        + cal.tobytes()
        + test.tobytes()
        + lib.read_bytes()
        + PLAN.read_bytes()
    )
    if (store / "key").exists():
        assert (store / "key").read_text() == sig
    (store / "key").write_text(sig)
    with mp.get_context("fork").Pool(5) as pool:
        it = range(28) if (store / "cal.done").exists() else forward(cal, "cal")
        jobs = [pool.apply_async(work, (i,)) for i in it]
        (store / "cal.done").touch()
        for job in jobs:
            job.get()
    with mp.get_context("fork").Pool(2) as pool:
        rows = pool.map(score, ["fp", "R", "J"])
    (j.FOLDER / "full.json").write_text(
        json.dumps(
            dict(
                rows=rows,
                sha=sha,
                signature=sig,
                tokens=digest(test.tobytes()),
                argv=sys.argv,
                numpy=np.__version__,
            ),
            indent=1,
        )
        + "\n"
    )
