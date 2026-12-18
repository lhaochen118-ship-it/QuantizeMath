import json

import numpy as np
import torch as t
import triton
import triton.language as tl
from scipy.linalg import hadamard


@triton.jit
def mv(Q, S, Z, X, Y, D: tl.constexpr, B: tl.constexpr):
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
    t5 = g * 5
    lo = tl.load(Z + t5 // 8, j < D, 0).to(tl.int32)
    hi = tl.load(Z + t5 // 8 + 1, (j < D) & (t5 % 8 > 3), 0).to(tl.int32)
    a = ((lo + (hi << 8)) >> (t5 % 8)) & 31
    sc = tl.load(S + g, j < D, 0.0).to(tl.float32)
    x = tl.load(X + (a >> 3) * 32 + (j // 32) * 128 + u, j < D, 0.0)
    tl.store(Y + i, tl.sum((w - (a & 7)) * sc * x, axis=0))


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


def trial(m, d):
    x = t.randn(d, device="cuda")
    q = t.randint(0, 8, (m, d), device="cuda", dtype=t.uint8)
    z = t.randint(0, 32, (m, d // 32), device="cuda", dtype=t.uint8)
    s = (0.001 + 0.02 * t.rand(m, d // 32, device="cuda")).half()
    hist = (
        [520744, 740645, 735879, 755244]
        if m == 2048
        else [5511858, 6168665, 6127811, 6276146]
    )
    ids = (
        t.multinomial(
            t.tensor(hist, device="cuda", dtype=t.float32),
            m * d // 32,
            replacement=True,
        )
        .byte()
        .reshape(m, -1)
    )
    z = (ids << 3) | (z & 7)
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
    meta = (z.reshape(-1, 8).long() << (5 * t.arange(8, device="cuda"))).sum(1)
    z = (meta[:, None] >> (8 * t.arange(5, device="cuda"))).byte().flatten()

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
        mv[(m,)](data, s, z, X, y, d, triton.next_power_of_2(d), num_warps=4)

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
    return dict(m=m, d=d, err=err, ms=times, hist=hist)


if __name__ == "__main__":
    t.manual_seed(1401)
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
        seed=1401,
        rows=[],
    )
    for m, d in [(2048, 1536), (17920, 1536)]:
        result["rows"].append(trial(m, d))
        with open("fused.json", "w") as f:
            json.dump(result, f)
