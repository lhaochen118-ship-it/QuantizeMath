import hashlib
import json
import struct

import numpy as np
import requests
import torch as t
import triton
import triton.language as tl
from scipy.linalg import hadamard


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


def fetch(start, stop):
    url = "https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/8faed761d45a263340a0528343f099c05c9a4323/model.safetensors"
    for retry in range(3):
        try:
            r = requests.get(
                url,
                headers={"Range": f"bytes={start}-{stop - 1}"},
                timeout=90,
                stream=True,
            )
            assert r.status_code == 206 and r.headers["Content-Range"].startswith(
                f"bytes {start}-{stop - 1}/"
            )
            data = r.content
            assert len(data) == stop - start
            return data
        except Exception:
            if retry == 2:
                raise


def trial(names):
    blocks = []
    sha = hashlib.sha256()
    for name in names:
        info = meta0["model.layers.14." + name + ".weight"]
        assert info["dtype"] == "BF16"
        raw = fetch(*(base + p for p in info["data_offsets"]))
        sha.update(raw)
        blocks.append(
            t.from_numpy(np.frombuffer(raw, "<u2").copy())
            .view(t.bfloat16)
            .reshape(*info["shape"])
            .cuda()
            .float()
        )
    W = t.cat(blocks)
    m, d = W.shape
    x = t.randn(d, device="cuda")
    U = W.reshape(-1, 32)
    best = t.full((len(U),), t.inf, device="cuda")
    q = t.zeros_like(U, dtype=t.uint8)
    z = t.zeros_like(best, dtype=t.uint8)
    s = t.zeros_like(best, dtype=t.half)
    for idx in range(4):
        Y = U @ bank[idx].T
        lo = Y.amin(1).clamp(max=0)
        step = ((Y.amax(1).clamp(min=0) - lo) / 7).clamp(min=1e-6).half()
        zero = (-lo / step).round().clamp(0, 7)
        code = (Y / step[:, None] + zero[:, None]).round().clamp(0, 7)
        err = (Y - (code - zero[:, None]) * step[:, None]).square().sum(1)
        pick = err < best
        q[pick] = code[pick].byte()
        z[pick] = zero[pick].byte() + 8 * idx
        s[pick] = step[pick]
        best = t.minimum(err, best)
    z = z.reshape(m, -1)
    ids = z >> 3
    s = s.reshape(m, -1)
    hist = t.bincount(ids.long().flatten(), minlength=4).tolist()
    h = s.view(t.int16).int()
    h = ((h + 1 + ((h >> 2) & 1)) >> 2) << 2
    s = h.short().view(t.float16)
    word = (h | ids.int()).short()
    zs = ((z & 7).reshape(-1, 8).long() << (3 * t.arange(8, device="cuda"))).sum(1)
    zeros = (zs[:, None] >> (8 * t.arange(3, device="cuda"))).byte().flatten()
    assert zeros.numel() * 8 + word.numel() * 16 == 19 * m * d // 32
    v = (q.reshape(m, -1, 32).float() - (z & 7)[:, :, None]) * s[:, :, None]
    dense = t.empty_like(v)
    for i in range(4):
        dense[ids == i] = v[ids == i] @ bank[i]
    dense = dense.view(m, d)
    ref = dense @ x
    y = t.empty(m, device="cuda")
    vals = q.reshape(m, -1, 32).long()
    data = t.stack(
        [
            (((vals >> k) & 1) << t.arange(32, device="cuda")).sum(2).int()
            for k in range(3)
        ],
        dim=1,
    ).contiguous()
    assert data.numel() * 4 * 8 == m * d * 3

    def rotate():
        return x.view(-1, 32) @ bank.view(128, 32).T

    half = dense.half()
    xh = x.half()

    def baseline():
        return half @ xh

    def small():
        X = rotate()
        slim[(m,)](data, word, zeros, X, y, d, triton.next_power_of_2(d), num_warps=4)

    def packed():
        X = rotate()
        slim[(m,)](data, word, zeros, X, y, d, triton.next_power_of_2(d), num_warps=2)

    for _ in range(10):
        packed()
        assert float((ref - y).norm() / ref.norm()) < 1e-4
        small()
        baseline()
    err = float((ref - y).norm() / ref.norm())
    assert err < 1e-4, err
    graphs = []
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for fn in (small, baseline, packed):
            for _ in range(5):
                fn()
    stream.synchronize()
    for fn in (small, baseline, packed):
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph, stream=stream):
            fn()
        graphs.append(graph)
    y.zero_()
    graphs[0].replay()
    assert float((ref - y).norm() / ref.norm()) < 1e-4
    times = [[], [], []]
    for i in range(31):
        for j in range(3):
            k = (i + j) % 3
            a = t.cuda.Event(enable_timing=True)
            b = t.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                graphs[k].replay()
            b.record()
            b.synchronize()
            times[k].append(a.elapsed_time(b) / 50)
    return dict(
        m=m, d=d, err=err, ms=times, hist=hist, sha=sha.hexdigest(), names=names
    )


if __name__ == "__main__":
    t.manual_seed(1515)
    t.backends.cuda.matmul.allow_tf32 = False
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
    base = 8 + struct.unpack("<Q", fetch(0, 8))[0]
    meta0 = json.loads(fetch(8, base))
    for names in [
        ["self_attn." + k + "_proj" for k in "qkv"],
        ["self_attn.o_proj"],
        ["mlp.gate_proj", "mlp.up_proj"],
        ["mlp.down_proj"],
    ]:
        result["rows"].append(trial(names))
        with open("real15.json", "w") as f:
            json.dump(result, f)
