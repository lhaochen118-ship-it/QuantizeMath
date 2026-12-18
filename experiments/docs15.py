import hashlib
import json
import re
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
                    for a, b, c in zip(*(np.split(u, 8) for u in (q, k, v)))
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
        for t in range(0, tokens.shape[1] - 1, 128):
            target = b[t + 1 : t + 129]
            assert len(target) > 0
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


def choose(root):
    tok = Tokenizer.from_file(str(root / "big/tokenizer.json"))

    def ids(t):
        return tok.encode(t, add_special_tokens=False).ids

    names = []
    tokens = []
    for book in [
        1661,
        98,
        345,
        174,
        120,
        76,
        5200,
        1260,
        768,
        2600,
        28054,
        514,
        1952,
        2591,
        1184,
        55,
        1250,
        1727,
        4300,
        244,
        74,
        1400,
    ]:
        p = root / f"books/{book}.txt"
        if not p.exists():
            continue
        s = p.read_text(encoding="utf8")
        t = ids(s)
        if len(t) >= 4352:
            names.append([book, s.splitlines()[0], digest(p.read_bytes())])
            tokens.append(t[4096:4352])
        if len(names) == 16:
            break
    assert len(names) == 16
    text = "\n\n".join(pq.read_table(root / "wt2_test.parquet")["text"].to_pylist())
    enc = tok.encode(text, add_special_tokens=False)
    omit = [
        (enc.offsets[a][0], enc.offsets[b - 1][1])
        for a, b in [(32768, 33792), (163840, 164352)]
    ]
    heads = list(re.finditer(r"^ = [^=\n].*? = *$", text, re.M))
    candidates = []
    for i, h in enumerate(heads):
        start = h.start()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        if any(end > a and start < b for a, b in omit):
            continue
        title = h.group().strip()
        article = text[start:end]
        t = ids(article)
        if len(t) >= 512:
            candidates.append(
                (digest(title.encode()), title, digest(article.encode()), t[256:512])
            )
    for key, title, sha, t in sorted(candidates)[:16]:
        tokens.append(t)
        names.append([key, title, sha])
    data = np.asarray(tokens, dtype="<i8")
    assert data.shape == (32, 256) and len(set(tuple(t) for t in tokens)) == 32
    return data, names


if __name__ == "__main__":
    root, store = map(Path, sys.argv[1:])
    tokens, names = choose(root)
    init(root)
    base = json.loads((j.FOLDER / "full.json").read_text())
    with j.model_file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == base["sha"]
    sig = digest(
        tokens.tobytes()
        + Path(__file__).read_bytes()
        + Path("qcalib/shared_pack.py").read_bytes()
    )
    for mode in ["J", "R14"]:
        out = j.FOLDER / f"docs15_{mode}.json"
        if out.exists():
            assert json.loads(out.read_text())["signature"] == sig
            continue
        row = forward(tokens, mode)
        prev = json.loads((j.FOLDER / f"long14_{mode}.json").read_text())
        assert all(prev[k] == row[k] for k in ("packed", "sha", "size"))
        assert np.shape(row["nll"]) == (32, 255)
        row.update(
            sources=names, tokens=digest(tokens.tobytes()), signature=sig, argv=sys.argv
        )
        atomic(out, json.dumps(row, allow_nan=False).encode() + b"\n")
