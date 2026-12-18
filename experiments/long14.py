import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from full_scale import atomic, attention, digest, init, j, tensor, unpack
from scipy.special import expit, logsumexp
from tokenizers import Tokenizer

from qcalib.shared_pack import encode, restore


def forward(tokens, mode):
    x = tensor("embed_tokens.weight", tokens)
    sha = hashlib.sha256()
    size = 0
    payload = hashlib.sha256()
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
            names = j.GROUPS[k]
            if mode in ("cal", "fp"):
                out = [z @ j.matrix(i, n).T for n in names]
            else:
                buf = (store / f"{mode[0]}{i}.{k}").read_bytes()
                sha.update(buf)
                if mode in ("J", "R14"):
                    short = encode(buf, mode == "J")
                    expanded = restore(short)
                    if mode == "J":
                        assert expanded == buf
                    else:
                        n = (len(buf) - 15) // 15
                        assert (
                            buf[15 + 2 * n :] == expanded[15 + 2 * n :]
                            and encode(expanded, False) == short
                        )
                    buf = expanded
                else:
                    short = buf
                payload.update(short)
                size += len(short)
                y = z @ unpack(buf).T
                out = np.split(
                    y, {"attn": [1536, 1792], "mlp": [8960]}.get(k, []), axis=-1
                )
            if k == "attn":
                for a, n in zip(out, names):
                    a += tensor(f"layers.{i}.{n}.bias")
            return out

        q, k, v = lin("attn", norm("input"))
        x += lin(
            "out",
            np.concatenate(
                [
                    attention(a, b, c, 1e6)
                    for a, b, c in zip(*(np.split(u, 3) for u in (q, k, v)))
                ]
            ),
        )[0]
        gate, up = lin("mlp", norm("post_attention"))
        x += lin("down", gate * expit(gate) * up)[0]
        print(mode, i, flush=True)
    x = x * tensor("norm.weight") / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6)
    head = tensor("embed_tokens.weight")

    losses = []
    for a, b in zip(x, tokens):
        seq = []
        for t in range(0, 1023, 128):
            target = b[t + 1 : t + 129]
            y = a[t : t + len(target)] @ head.T
            seq.extend(
                (logsumexp(y, axis=1) - y[np.arange(len(target)), target]).tolist()
            )
        losses.append(seq)
    return dict(
        mode=mode,
        nll=losses,
        sha=sha.hexdigest(),
        size=size,
        packed=payload.hexdigest(),
    )


if __name__ == "__main__":
    root, store = map(Path, sys.argv[1:])
    init(root)
    prev = json.loads((j.FOLDER / "full.json").read_text())
    with j.model_file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == prev["sha"]
    tok = Tokenizer.from_file(str(root / "big/tokenizer.json"))
    tokens = []
    for name, start in [("11", 8192), ("84", 8192), ("wiki", 32768)]:
        text = (
            (root / f"new/{name}.txt").read_text()
            if name != "wiki"
            else "\n\n".join(
                pq.read_table(root / "wt2_test.parquet")["text"].to_pylist()
            )
        )
        tokens.append(
            tok.encode(text, add_special_tokens=False).ids[start : start + 1024]
        )
    tokens = np.array(tokens, dtype="<i8")
    assert tokens.shape == (3, 1024)
    for mode in ["J", "R14", "R", "fp"]:
        path = j.FOLDER / f"long14_{mode}.json"
        key = digest(
            tokens.tobytes()
            + Path(__file__).read_bytes()
            + Path("qcalib/shared_pack.py").read_bytes()
            + prev["sha"].encode()
        )
        if path.exists():
            assert json.loads(path.read_text())["key"] == key
            continue
        row = forward(tokens, mode)
        assert row["sha"] == next(
            r["sha"]
            for r in prev["rows"]
            if r["mode"] == ("R" if mode == "R14" else mode)
        )
        row.update(key=key, tokens=digest(tokens.tobytes()), argv=sys.argv)
        atomic(path, json.dumps(row, allow_nan=False).encode() + b"\n")
