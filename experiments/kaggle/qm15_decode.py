import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import requests
import torch as t
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load_file
from scipy.linalg import hadamard
from tokenizers import Tokenizer


@triton.jit
def slim(Q, S, Z, X, Y, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    v = i * D + j
    g = v // 32
    u = v % 32
    n = D // 32
    p = i * 3 * n + j // 32
    a0 = tl.load(Q + p, j < D, 0)
    a1 = tl.load(Q + p + n, j < D, 0)
    a2 = tl.load(Q + p + 2 * n, j < D, 0)
    w = ((a0 >> u) & 1) + 2 * ((a1 >> u) & 1) + 4 * ((a2 >> u) & 1)
    t3 = g * 3
    lo = tl.load(Z + t3 // 8, j < D, 0).to(tl.int32)
    hi = tl.load(Z + t3 // 8 + 1, (j < D) & (t3 % 8 > 5), 0).to(tl.int32)
    zero = ((lo + (hi << 8)) >> (t3 % 8)) & 7
    word = tl.load(S + g, j < D, 0)
    sc = (word & 32764).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    a = ((word.to(tl.int32) & 3) << 3) + zero
    x = tl.load(X + (a >> 3) * 32 + (j // 32) * 128 + u, j < D, 0.0)
    tl.store(Y + i, tl.sum((w - (a & 7)) * sc * x, axis=0))


def download(url, name):
    p = Path("/tmp") / name
    for n in range(3):
        try:
            h = hashlib.sha256()
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with p.open("wb") as f:
                    for block in r.iter_content(1 << 20):
                        h.update(block)
                        f.write(block)
            return str(p), h.hexdigest()
        except Exception:
            if n == 2:
                raise


def encode(W, mode):
    m, d = W.shape
    u = W.reshape(m, -1, 32)
    best = t.full(u.shape[:2], t.inf, device="cuda")
    codes = t.zeros_like(u, dtype=t.uint8)
    scales = t.zeros_like(best, dtype=t.half)
    tags = t.zeros_like(best, dtype=t.uint8)
    for i in range(1 if mode == "C" else 4):
        a = u @ bank[i].T
        lo = a.amin(-1).clamp(max=0)
        step = ((a.amax(-1).clamp(min=0) - lo) / 7).clamp(min=1e-6)
        inner = t.full_like(best, t.inf)
        for c in (
            [0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1] if mode == "C" else [0.9, 1.0]
        ):
            s = (step * c).half()
            if mode == "R14":
                h = s.view(t.int16).int()
                s = (
                    (((h + 1 + ((h >> 2) & 1)) >> 2).clamp(1, 7935) << 2)
                    .short()
                    .view(t.float16)
                )
            z = (0.5 * 7 - (a.amax(-1).clamp(min=0) + lo) * 0.5 / s).round().clamp(0, 7)
            code = (a / s[..., None] + z[..., None]).round().clamp(0, 7)
            loss = (a - (code - z[..., None]) * s[..., None]).square().sum(-1)
            if c == (0.75 if mode == "C" else 0.9):
                cq, cz, cs = code.byte(), z.byte(), s
            else:
                win = loss < inner
                cq = t.where(win[..., None], code.byte(), cq)
                cz = t.where(win, z.byte(), cz)
                cs = t.where(win, s, cs)
            inner = t.minimum(inner, loss)
        if mode == "J":
            win = (inner.sum(0) < best.sum(0)).expand_as(inner)
        else:
            win = inner < best
        best = t.where(win, inner, best)
        codes = t.where(win[..., None], cq, codes)
        scales = t.where(win, cs, scales)
        tags = t.where(win, cz + 8 * i, tags)
    ids = tags >> 3
    if mode == "J":
        assert t.all(ids == ids[:1])
    dec = (codes.float() - (tags & 7)[..., None]) * scales[..., None]
    y = t.empty_like(dec)
    for i in range(4):
        sel = ids == i
        y[sel] = dec[sel] @ bank[i]
    return y.reshape(m, d), (codes, tags, scales)


def layout(parts):
    q, z, s = parts
    m, d = q.shape[0], q.shape[1] * 32
    word = (s.view(t.int16) | (z >> 3).short()).contiguous()
    zs = ((z & 7).reshape(-1, 8).long() << (3 * t.arange(8, device="cuda"))).sum(1)
    zeros = (zs[:, None] >> (8 * t.arange(3, device="cuda"))).byte().flatten()
    planes = t.stack(
        [
            (((q.long() >> k) & 1) << t.arange(32, device="cuda")).sum(2).int()
            for k in range(3)
        ],
        dim=1,
    ).contiguous()
    return planes, word, zeros, m, d


def linear(x, weights, mode):
    if mode == "packed":
        data, word, zeros, m, d = weights
        y = t.empty(m, device="cuda")
        rot = x.reshape(-1, 32) @ bank.reshape(128, 32).T
        slim[(m,)](
            data,
            word,
            zeros,
            rot,
            y,
            d,
            triton.next_power_of_2(d),
            num_warps=2 if d <= 1024 else 4,
        )
        return y.view(1, 1, -1)
    if mode == "half":
        return F.linear(x.half(), weights).float()
    return F.linear(x, weights)


def norm(x, w):
    return x * t.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w


def model(tokens, weights, mode="dense", pos=None):
    b, l = tokens.shape
    x = head[tokens]
    p = slice(0, l) if pos is None else pos

    def split(y):
        return y.view(b, l, -1, 64).transpose(1, 2)

    def rope(y):
        l0, l1 = split(y).chunk(2, -1)
        return t.cat([l0 * cs[p] - l1 * sn[p], l0 * sn[p] + l1 * cs[p]], -1)

    for i, (qkv, out, mlp, down) in enumerate(weights):
        q, k, v = (linear(norm(x, ln[i][0]), qkv, mode) + bias[i]).split(
            [896, 128, 128], -1
        )
        q, k, v = rope(q), rope(k), split(v)
        if pos is not None:
            K[i].index_copy_(2, pos, k)
            V[i].index_copy_(2, pos, v)
            k, v = K[i], V[i]
        a = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(7, 1),
            v.repeat_interleave(7, 1),
            attn_mask=None if pos is None else mask_idx <= pos,
            is_causal=pos is None,
        )
        x = x + linear(a.transpose(1, 2).reshape(b, l, 896), out, mode)
        gate, up = linear(norm(x, ln[i][1]), mlp, mode).chunk(2, -1)
        x = x + linear(F.silu(gate) * up, down, mode)
    return norm(x, top)


def measure():
    half = [[w.half() for w in row] for row in decoded]
    choices = [("packed", packed), ("dense", decoded), ("half", half)]
    tok = t.zeros(1, dtype=t.long, device="cuda")
    pos = t.zeros_like(tok)
    out = t.zeros(40, device="cuda", dtype=t.long)

    def step(weights, mode):
        logits = model(tok.view(1, 1), weights, mode, pos).flatten() @ head.T
        tok.copy_(logits.argmax().view(1))
        out.index_copy_(0, pos, tok)
        pos.add_(1)

    def reset(weights, mode, j):
        K.zero_()
        V.zero_()
        pos.zero_()
        for a in range(8):
            tok.copy_(test[j, a : a + 1])
            step(weights, mode)

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    graphs = []
    with t.cuda.stream(stream):
        for mode, w in choices:
            reset(w, mode, 0)
            for _ in range(3):
                step(w, mode)
    stream.synchronize()
    for mode, w in choices:
        g = t.cuda.CUDAGraph()
        with t.cuda.graph(g, stream=stream):
            step(w, mode)
        graphs.append(g)
    rows = []
    for j in (0, 11, 22):
        for rep in range(5):
            for a in range(3):
                ix = (a + rep + j) % 3
                mode, w = choices[ix]
                reset(w, mode, j)
                t.cuda.synchronize()
                start = perf_counter()
                for _ in range(32):
                    graphs[ix].replay()
                t.cuda.synchronize()
                sec = perf_counter() - start
                assert pos.item() == 40
                rows.append(
                    dict(
                        mode=mode,
                        prompt=j,
                        rep=rep,
                        seconds=sec,
                        tokens=out[7:].tolist(),
                    )
                )
    return rows


def save():
    with open("decode15.json", "w") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    t.set_grad_enabled(False)
    t.manual_seed(1515)
    t.backends.cuda.matmul.allow_tf32 = False
    url = "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/"
    wt, wsha = download(
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "wiki.parquet",
    )
    tokenizer, tsha = download(url + "tokenizer.json", "tok.json")
    text = "\n\n".join(pq.read_table(wt)["text"].to_pylist())
    test = t.tensor(
        Tokenizer.from_file(tokenizer)
        .encode(text, add_special_tokens=False)
        .ids[98304:106496],
        device="cuda",
    ).view(32, 256)
    path, sha = download(url + "model.safetensors", "model.safetensors")
    assert sha == "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
    sd = load_file(path)
    head = sd["model.embed_tokens.weight"].cuda().float()
    top = sd["model.norm.weight"].cuda().float()
    ang = t.arange(256, device="cuda")[:, None] * 1e6 ** (
        -t.arange(32, device="cuda") / 32
    )
    cs, sn = ang.cos(), ang.sin()
    K = t.empty((24, 1, 2, 40, 64), device="cuda")
    V = t.empty_like(K)
    ln, bias, original = [], [], []
    groups = [
        ["self_attn." + k + "_proj" for k in "qkv"],
        ["self_attn.o_proj"],
        ["mlp.gate_proj", "mlp.up_proj"],
        ["mlp.down_proj"],
    ]
    for i in range(24):

        def get(n):
            return sd[f"model.layers.{i}." + n].cuda().float()

        ln.append([get(n + "_layernorm.weight") for n in ("input", "post_attention")])
        bias.append(t.cat([get(n + ".bias") for n in groups[0]]))
        original.append([[get(n + ".weight") for n in g] for g in groups])
    j = (np.arange(32) * 11 + 3) % 32
    bank = t.tensor(
        np.stack(
            [np.eye(32)]
            + [
                hadamard(32)
                @ np.diag([(-1) ** bin(int(x) & a).count("1") for x in j])
                / np.sqrt(32)
                for a in (7, 13, 25)
            ]
        ),
        device="cuda",
        dtype=t.float32,
    )
    result = dict(
        device=t.cuda.get_device_name(),
        torch=str(t.__version__),
        triton=triton.__version__,
        seed=1515,
        rows=[],
    )

    result.update(sha=sha, wiki=wsha, tok=tsha, nll={})
    mask_idx = t.arange(40, device="cuda").view(1, 40)
    for mode in ["R14"]:
        decoded, packed = [], []
        for layer in original:
            dense_row, packed_row = [], []
            for group in layer:
                pairs = [encode(w, mode) for w in group]
                dense_row.append(t.cat([z[0] for z in pairs]))
                if mode == "R14":
                    packed_row.append(
                        layout([t.cat(z) for z in zip(*(a[1] for a in pairs))])
                    )
            decoded.append(dense_row)
            packed.append(packed_row)

    result["generation"] = measure()
    save()
