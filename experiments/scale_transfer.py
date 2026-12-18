"""V12. Qwen2.5 1.5B teacher streaming and paired reconstruction."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import schur_shared as j
from angular_real import atomic, digest
from scipy.special import expit, softmax
from tokenizers import Tokenizer

from qcalib.angular_grid import effective_rows
from qcalib.schur_bank import kernel, unpack

PLAN = j.BASE / "scale-transfer" / "FREEZE.md"
LAYERS = (0, 5, 10, 15, 20, 27)


def attention(q, k, v, theta):
    b, t, d = q.shape
    freq = np.arange(t)[:, None] * theta ** (-np.arange(64) / 64)

    def split(z):
        return z.reshape(b, t, -1, 128).transpose(0, 2, 1, 3)

    def rotate(z):
        a, c = np.split(split(z), 2, axis=-1)
        return np.concatenate(
            [a * np.cos(freq) - c * np.sin(freq), a * np.sin(freq) + c * np.cos(freq)],
            axis=-1,
        )

    def repeat(z):
        return z.repeat(6, axis=1)

    K = repeat(rotate(k))
    logits = rotate(q) @ K.swapaxes(-1, -2) / np.sqrt(128)
    logits[..., np.triu(np.ones((t, t), bool), 1)] = -np.inf
    return (
        (softmax(logits, -1) @ repeat(split(v))).transpose(0, 2, 1, 3).reshape(b, t, d)
    )


def run(root, lib):
    j.model_file = root / "big/model.safetensors"
    with j.model_file.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha in PLAN.read_text()
    with j.model_file.open("rb") as f:
        j.start = 8 + int.from_bytes(f.read(8), "little")
        j.meta = json.loads(f.read(j.start - 8))
    config = json.loads((root / "big/config.json").read_text())
    assert (
        config["num_attention_heads"],
        config["num_key_value_heads"],
        config["num_hidden_layers"],
    ) == (12, 2, 28)
    tok = Tokenizer.from_file(str(root / "big/tokenizer.json"))
    groups = []
    files = {}
    for key, start in [
        ("new/1342.txt", 32768),
        ("hold/2701.txt", 24576),
        ("hold/35.txt", 24576),
    ]:
        f = root / key
        files[key] = digest(f.read_bytes())
        assert (
            files[key]
            in (j.OUT / "g32.sha256").read_text()
            + (j.PLAN.parent / "HOLDOUT.md").read_text()
        )
        groups.append(
            np.array(
                tok.encode(f.read_text(), add_special_tokens=False).ids[
                    start : start + 512
                ],
                dtype=np.int64,
            ).reshape(4, 128)
        )
    ids = np.vstack(groups)

    def get(key):
        h = j.meta["model." + key]
        assert h["dtype"] == "BF16"
        x = np.memmap(
            j.model_file,
            mode="r",
            dtype="<u2",
            offset=j.start + h["data_offsets"][0],
            shape=tuple(h["shape"]),
        )
        if key == "embed_tokens.weight":
            x = x[ids]
        return (x.astype("<u4") << 16).view("<f4").astype(float)

    x = get("embed_tokens.weight")
    fn = kernel(lib)
    rows = []
    for i in range(28):

        def w(name):
            return get(f"layers.{i}." + name)

        def norm(z, name):
            return (
                z
                * w(name + ".weight")
                / np.sqrt(np.mean(z * z, -1, keepdims=True) + config["rms_norm_eps"])
            )

        A = norm(x, "input_layernorm")
        q, k, v = [
            A @ w(f"self_attn.{p}_proj.weight").T + w(f"self_attn.{p}_proj.bias")
            for p in "qkv"
        ]
        y = attention(q, k, v, config["rope_theta"])
        if i == 0:
            np.testing.assert_allclose(
                y[:, :17],
                attention(q[:, :17], k[:, :17], v[:, :17], config["rope_theta"]),
                atol=1e-10,
            )
        x += y @ w("self_attn.o_proj.weight").T
        A = norm(x, "post_attention_layernorm")
        U = w("mlp.up_proj.weight")
        if i in LAYERS:
            W = U[np.arange(512) * len(U) // 512]
            cal, moby, time = np.split(A.reshape(-1, 1536), 3)
            Z, rel = effective_rows(cal, "Tyler2")
            for mode, cuts in [("J", [0, 512]), ("R", range(513))]:
                buf, stats = j.shared(W, Z, rel, cuts, fn)
                E = unpack(buf) - W
                rows.append(
                    dict(
                        layer=i,
                        mode=mode,
                        size=len(buf),
                        stats=stats,
                        mse=[
                            float(np.sum((t @ E.T) ** 2) / np.sum((t @ W.T) ** 2))
                            for t in [moby, time]
                        ],
                    )
                )
            print(i, flush=True)
        if i < 27:
            gate = A @ w("mlp.gate_proj.weight").T
            x += (gate * expit(gate) * (A @ U.T)) @ w("mlp.down_proj.weight").T
            del gate
    for key in ("big/config.json", "big/tokenizer.json"):
        files[key] = digest((root / key).read_bytes())
    out = dict(
        revision="8faed761d45a263340a0528343f099c05c9a4323",
        sha=sha,
        files=files,
        tokens=digest(ids.tobytes()),
        argv=sys.argv,
        numpy=np.__version__,
        sources={
            str(p): digest(p.read_bytes())
            for p in [PLAN, Path(__file__), Path(j.__file__), *j.SOURCES]
        },
        rows=rows,
    )
    atomic(
        j.FOLDER / "scale.json",
        (json.dumps(out, indent=1, allow_nan=False) + "\n").encode(),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
