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
    bit = v * 3
    b = tl.load(Q + bit // 8, j < D, 0).to(tl.int32)
    c = tl.load(Q + bit // 8 + 1, (j < D) & ((bit % 8) > 5), 0).to(tl.int32)
    w = ((b + (c << 8)) >> (bit % 8)) & 7
    t5 = g * 5
    lo = tl.load(Z + t5 // 8, j < D, 0).to(tl.int32)
    hi = tl.load(Z + t5 // 8 + 1, (j < D) & (t5 % 8 > 3), 0).to(tl.int32)
    a = ((lo + (hi << 8)) >> (t5 % 8)) & 31
    sc = tl.load(S + g, j < D, 0.0).to(tl.float32)
    x = tl.load(X + (a >> 3) * 32 + (j // 32) * 128 + u, j < D, 0.0)
    tl.store(Y + i, tl.sum((w - (a & 7)) * sc * x, axis=0))


def trial(m, d):
    x = t.randn(d, device="cuda")
    q = t.randint(0, 8, (m, d), device="cuda", dtype=t.uint8)
    z = t.randint(0, 32, (m, d // 32), device="cuda", dtype=t.uint8)
    s = (0.001 + 0.02 * t.rand(m, d // 32, device="cuda")).half()
    ids = z >> 3
    v = (q.reshape(m, -1, 32).float() - (z & 7)[:, :, None]) * s[:, :, None]
    dense = t.empty_like(v)
    for i in range(4):
        dense[ids == i] = v[ids == i] @ bank[i]
    dense = dense.view(m, d)
    ref = dense @ x
    half = dense.half()
    xh = x.half()
    codes = (q[:, :].reshape(-1, 8).long() << (3 * t.arange(8, device="cuda"))).sum(1)
    data = (codes[:, None] >> (8 * t.arange(3, device="cuda"))).byte().flatten()
    y = t.empty(m, device="cuda")

    meta = (z.reshape(-1, 8).long() << (5 * t.arange(8, device="cuda"))).sum(1)
    z = (meta[:, None] >> (8 * t.arange(5, device="cuda"))).byte().flatten()

    def rotate():
        return x.view(-1, 32) @ bank.view(128, 32).T

    cached = rotate()

    def core():
        mv[(m,)](data, s, z, cached, y, d, triton.next_power_of_2(d))

    def packed():
        X = rotate()
        mv[(m,)](data, s, z, X, y, d, triton.next_power_of_2(d))

    def baseline():
        return half @ xh

    for _ in range(10):
        packed()
        baseline()
    err = float((ref - y).norm() / ref.norm())
    assert err < 1e-4, err
    graphs = []
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for fn in (packed, baseline, core):
            for _ in range(5):
                fn()
    stream.synchronize()
    for fn in (packed, baseline, core):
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
    return dict(m=m, d=d, err=err, ms=times)


if __name__ == "__main__":
    t.manual_seed(1337)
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
        seed=1337,
        rows=[],
    )
    for m, d in [
        (896, 896),
        (4864, 896),
        (896, 4864),
        (1536, 1536),
        (8960, 1536),
        (1536, 8960),
    ]:
        result["rows"].append(trial(m, d))
        with open("graph.json", "w") as f:
            json.dump(result, f)
