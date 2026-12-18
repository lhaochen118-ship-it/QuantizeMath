"""CPU-only FP64 reference restricted to the pinned SmolLM2 checkpoint."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit, logsumexp, softmax
from tokenizers import Tokenizer

OUT = Path("experiments/results/angular")
GROUPS = {
    "attn": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "out": ("self_attn.o_proj",),
    "mlp": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}


def inputs(root):
    for line in (OUT / "inputs.sha256").read_text().splitlines():
        h, name = line.split()
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != h:
            raise ValueError("input mismatch " + name)
    tok = Tokenizer.from_file(str(root / "smol/tokenizer.json"))
    wiki = "\n\n".join(pq.read_table(root / "wt2_test.parquet")["text"].to_pylist())
    tokens = {}
    for key, source, start, n in [
        ("cal", (root / "new/1342.txt").read_text(), 16384, 512),
        ("tiny", (root / "input.txt").read_text(), 4096, 1024),
        ("wiki", wiki, 4096, 1024),
    ]:
        ids = tok.encode(source, add_special_tokens=False).ids
        tokens[key] = np.asarray(ids[start : start + n], dtype=np.int64).reshape(
            -1, 128
        )
    raw = (root / "smol/model.safetensors").read_bytes()
    off = 8 + int.from_bytes(raw[:8], "little")
    params = {}
    for name, h in json.loads(raw[8:off]).items():
        if name == "__metadata__":
            continue
        a, b = h["data_offsets"]
        assert h["dtype"] == "BF16"
        x = np.frombuffer(raw, dtype="<u2", offset=off + a, count=(b - a) // 2)
        params[name.removeprefix("model.").removesuffix(".weight")] = (
            (x.astype("<u4") << 16).view("<f4").reshape(h["shape"]).astype(float)
        )
    assert len(params) == 30 * 9 + 2
    return params, tokens


def norm(x, w):
    return x * w / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def attention(q, k, v):
    b, t, _ = q.shape
    angles = np.arange(t)[:, None] * 100000.0 ** (-np.arange(32) / 32)
    cs, sn = np.cos(angles), np.sin(angles)

    def rope(x):
        y = x.reshape(b, t, -1, 64).transpose(0, 2, 1, 3)
        a, c = np.split(y, 2, axis=-1)
        return np.concatenate((a * cs - c * sn, c * cs + a * sn), axis=-1)

    Q = rope(q)
    K = np.repeat(rope(k), 3, axis=1)
    V = np.repeat(v.reshape(b, t, 3, 64).transpose(0, 2, 1, 3), 3, axis=1)
    scores = Q @ K.swapaxes(-1, -2) / 8
    scores[..., np.triu(np.ones((t, t), dtype=bool), 1)] = -np.inf
    return (softmax(scores, axis=-1) @ V).transpose(0, 2, 1, 3).reshape(b, t, 576)


def layer(x, w, linear):
    h = norm(x, w["input_layernorm"])
    x = x + linear("out", attention(*linear("attn", h)))[0]
    gate, up = linear("mlp", norm(x, w["post_attention_layernorm"]))
    return x + linear("down", gate * expit(gate) * up)[0]


def weights(params, i):
    prefix = f"layers.{i}."
    return {k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix)}


def teacher(tokens, params):
    x = params["embed_tokens"][tokens]
    for i in range(30):
        w = weights(params, i)
        data = {}

        def linear(key, z):
            data[key] = z.reshape(-1, z.shape[-1])
            return [z @ w[name].T for name in GROUPS[key]]

        x = layer(x, w, linear)
        yield i, data


def nll(x, tokens, params):
    z = norm(x, params["norm"])
    out = []
    for seq, ids in zip(z, tokens):
        logits = seq[:-1] @ params["embed_tokens"].T
        out.append(
            float(
                (
                    logsumexp(logits, axis=1) - logits[np.arange(len(ids) - 1), ids[1:]]
                ).mean()
            )
        )
    return out
