"""Batch-one greedy token generation with actual RC93 projections and incremental KV."""

import ctypes
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from full_scale import attention, digest, init, j, tensor
from scipy.special import expit, softmax

from qcalib.compact import BASIS, convert, unpack


def norm(x, w):
    return x * w / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def run(root, store, lib):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    cal, test = init(root)
    bank = np.ascontiguousarray(BASIS, dtype="f")
    head = tensor("embed_tokens.weight").astype("f")
    top = tensor("norm.weight").astype("f")
    dll = ctypes.CDLL(str(lib.resolve()))
    F = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    I = ctypes.c_int
    dll.vbmi.argtypes = [I, I, ctypes.c_char_p, F, F, F, I]
    dll.vbmi.restype = None
    dll.dense.argtypes = [I, I, F, F, F]
    dll.dense.restype = None
    bias = []
    ln = []
    for i in range(28):
        bias.append(
            np.concatenate(
                [tensor(f"layers.{i}.self_attn.{p}_proj.bias") for p in "qkv"]
            ).astype("f")
        )
        ln.append(
            [
                tensor(f"layers.{i}.{p}_layernorm.weight").astype("f")
                for p in ("input", "post_attention")
            ]
        )
    angle = np.arange(32)[:, None] * 1e6 ** (-np.arange(64) / 64)
    cs = np.cos(angle).astype("f")
    sn = np.sin(angle).astype("f")

    def rotate(y, pos):
        a, b = np.split(y.reshape(-1, 128), 2, axis=-1)
        return np.concatenate(
            [a * cs[pos] - b * sn[pos], a * sn[pos] + b * cs[pos]], axis=-1
        )

    dims = {"attn": 2048, "out": 1536, "mlp": 17920, "down": 1536}

    def step(token, pos):
        x = head[token].copy()
        for i in range(28):

            def lin(k, t):
                out = np.empty(dims[k], dtype="f")
                dll.vbmi(len(out), len(t), packed[i, k], bank, t, out, 1)
                return out

            qkv = lin("attn", norm(x, ln[i][0])) + bias[i]
            q, k, v = np.split(qkv, [1536, 1792])
            Q = rotate(q, pos).reshape(2, 6, 128)
            K[i, :, :, pos] = rotate(k, pos)
            V[i, :, pos] = v.reshape(2, 128)
            a = softmax((Q @ K[i, :, :, : pos + 1]) * np.float32(128**-0.5), axis=-1)
            x += lin("out", (a @ V[i, :, : pos + 1]).reshape(-1))
            gate, u = np.split(lin("mlp", norm(x, ln[i][1])), 2)
            x += lin("down", gate * expit(gate) * u)
        logits = np.empty(len(head), dtype="f")
        dll.dense(len(head), 1536, head, norm(x, top), logits)
        return logits

    def reference(tokens):
        x = head[tokens].astype(float)[None]
        for i in range(28):

            def lin(k, t):
                return t @ unpack(packed[i, k]).T

            q, k, v = np.split(
                lin("attn", norm(x, ln[i][0])) + bias[i], [1536, 1792], axis=-1
            )
            x += lin("out", attention(q, k, v, 1e6))
            gate, u = np.split(lin("mlp", norm(x, ln[i][1])), 2, axis=-1)
            x += lin("down", gate * expit(gate) * u)
        return head @ norm(x[0, -1], top)

    rows = []
    for mode in ("R", "J"):
        packed = {
            (i, k): convert((store / f"{mode}{i}.{k}").read_bytes())
            for i in range(28)
            for k in dims
        }
        K = np.empty((28, 2, 128, 32), dtype="f")
        V = np.empty((28, 2, 32, 128), dtype="f")
        prompt = test[0, :8]
        ref = reference(prompt)
        for pos, t in enumerate(prompt):
            logits = step(t, pos)
        err = float(np.linalg.norm(ref - logits) / np.linalg.norm(ref))
        assert err < 1e-3 and ref.argmax() == logits.argmax(), err
        for a in [0, 4, 8]:
            prompt = test[a, :8]
            start = perf_counter()
            for pos, t in enumerate(prompt):
                logits = step(t, pos)
            token = int(logits.argmax())
            pre = perf_counter() - start
            seq = [token]
            start = perf_counter()
            for pos in range(8, 20):
                token = int(step(token, pos).argmax())
                seq.append(token)
            seconds = perf_counter() - start
            rows.append(
                dict(
                    mode=mode,
                    source=a,
                    prompt=prompt.tolist(),
                    tokens=seq,
                    decode_seconds=seconds,
                    tokens_per_second=12 / seconds,
                    prefill_seconds=pre,
                    relative_logits_error=err,
                    bytes=sum(map(len, packed.values())),
                )
            )
            print(mode, a, 12 / seconds, flush=True)
        packed.clear()
    out = dict(
        rows=rows,
        argv=sys.argv,
        cpu=cpu,
        library=digest(lib.read_bytes()),
        numpy=np.__version__,
        sources={
            str(p): digest(p.read_bytes())
            for p in [
                Path(__file__),
                Path("qcalib/vbmi.cpp"),
                Path("qcalib/packed_gemv.cpp"),
                Path("experiments/full_scale.py"),
            ]
        },
    )
    (j.FOLDER / "generation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
