"""Minimal GPT-NeoX forward for the pinned 14m model. No network access."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import erf, logsumexp, softmax
from tokenizers import Tokenizer


def inputs(root):
    p = Path(root)
    sha = {
        f: hashlib.sha256((p / f).read_bytes()).hexdigest()
        for f in [
            "config.json",
            "model.safetensors",
            "input.txt",
            "tokenizer.json",
            "wt2_test.parquet",
        ]
    }
    assert list(sha.values()) == [
        "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
        "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        "870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ]
    tok = Tokenizer.from_file(str(p / "tokenizer.json"))
    data = tok.encode((p / "input.txt").read_text()).ids
    wt = "\n\n".join(pq.read_table(p / "wt2_test.parquet")["text"].to_pylist())
    test = {
        "tiny": np.array(data[98304 : 98304 + 2048]).reshape(-1, 128),
        "wiki": np.array(tok.encode(wt).ids[:2048]).reshape(-1, 128),
    }
    raw = (p / "model.safetensors").read_bytes()
    off = 8 + int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8:off])
    w = {}
    for name, h in hdr.items():
        if name == "__metadata__":
            continue
        a, b = h["data_offsets"]
        assert h["dtype"] == "F16"
        w[name.removeprefix("gpt_neox.")] = (
            np.frombuffer(raw, offset=off + a, count=(b - a) // 2, dtype="<f2")
            .reshape(h["shape"])
            .astype(float)
        )
    return w, np.array(data), test, sha


def ln(x, w, p):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(
        x.var(-1, keepdims=True) + 1e-5
    ) * w[p + ".weight"] + w[p + ".bias"]


def attention(x, w, p):
    b, t, d = x.shape
    q, k, v = (
        (x @ w[p + ".query_key_value.weight"].T + w[p + ".query_key_value.bias"])
        .reshape(b, t, d // 32, 3, 32)
        .transpose(3, 0, 2, 1, 4)
    )
    phi = np.arange(t)[:, None] * 10000.0 ** (-np.arange(4) / 4)
    c = np.cos(phi)
    s = np.sin(phi)

    def rope(x):
        u, v = x[..., :4], x[..., 4:8]
        return np.concatenate((u * c - v * s, v * c + u * s, x[..., 8:]), axis=-1)

    scores = rope(q) @ rope(k).swapaxes(-1, -2) / np.sqrt(32)
    scores[..., np.triu(np.ones((t, t), bool), 1)] = -np.inf
    y = (softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
    return y @ w[p + ".dense.weight"].T + w[p + ".dense.bias"]


def forward(tokens, w, replace=None, score=True):
    x = w["embed_in.weight"][tokens]
    features = []
    for i in range(6):
        p = f"layers.{i}."
        attn = attention(ln(x, w, p + "input_layernorm"), w, p + "attention")
        h = ln(x, w, p + "post_attention_layernorm")
        features.append(h.reshape(-1, h.shape[-1]))
        W = w[p + "mlp.dense_h_to_4h.weight"] if replace is None else replace[i]
        z = h @ W.T + w[p + "mlp.dense_h_to_4h.bias"]
        z = 0.5 * z * (1 + erf(z / np.sqrt(2)))
        x = (
            x
            + attn
            + (
                z @ w[p + "mlp.dense_4h_to_h.weight"].T
                + w[p + "mlp.dense_4h_to_h.bias"]
            )
        )
    if not score:
        return features, None
    x = ln(x, w, "final_layer_norm")
    nll = []
    for seq, ids in zip(x, tokens):
        y = seq[:-1] @ w["embed_out.weight"].T
        nll.append(
            float((logsumexp(y, axis=1) - y[np.arange(len(seq) - 1), ids[1:]]).mean())
        )
    return features, nll
