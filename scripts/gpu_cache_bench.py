"""NEXT_RUNS A3 (PyTorch-level micro-benchmark, NOT a fused-kernel claim).

For Mamba2 layer shapes (130m / 370m / 1.3b) and batch sizes, time one decode
step of the SSM state update  h <- a h + dt x B^T,  y = h C  with the state
cache stored as
  fp32, bf16, int8 (per-row absmax scale; dequant -> update -> requant),
  int8 + certificate (adds the realized-defect norm and the O(1) T1-chain
  recursion per step),
and time an exact replay of a partial chunk (L = 255 tokens, chunked SSD from
an fp32 boundary state, as in vLLM RFC 55524). Also reports state bytes per
sequence per layer. Writes JSON lines to OUT.

  python scripts/gpu_cache_bench.py OUT.jsonl [--quick] [--wave5]

--wave5 (NEXT_RUNS R2e/R3b) times ONLY the configurations not measured before,
plus the fp32 step as the in-session reference: int4 rank-1 g32 state
(R2: per-(p, 32-group) scale times per-column c_n; one extra broadcast
multiply), with and without the realized-defect certificate, and an exact
replay of L = 16 tokens (ReplaySSM-style buffer) next to L = 255.
"""
import json
import sys
import time

import torch

SHAPES = {"130m": (24, 24, 64, 128), "370m": (48, 32, 64, 128), "1.3b": (48, 64, 64, 128)}  # layers, H, P, N


def timeit(fn, it, dev):
    for _ in range(3):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / it


def q4r1(h, g=32):
    """int4 rank-1 g32: c_n = sqrt(column absmax over P), row-group absmax scales on h / c."""
    c = h.abs().amax(-2, keepdim=True).clamp_min(1e-30).sqrt()            # (B,H,1,N)
    y = (h / c).unflatten(-1, (-1, g))                                    # (B,H,P,N/g,g)
    s = y.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 7
    return torch.round(y / s).to(torch.int8), s, c


def dq4r1(q, s, c):
    return (q.float() * s).flatten(-2) * c


def q8(x):
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    return torch.round(x / s).to(torch.int8), s


def main(out, quick):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    it = 20 if quick else 200
    rows = []
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for size, (nl, H, P, N) in SHAPES.items():
        for Bt in ([1] if quick else [1, 8, 32]):
            g = torch.Generator(device=dev).manual_seed(0)
            a = torch.rand(Bt, H, 1, 1, device=dev, generator=g) * 0.1 + 0.9
            dt = torch.rand(Bt, H, 1, 1, device=dev, generator=g) * 0.1
            x = torch.randn(Bt, H, P, 1, device=dev, generator=g)
            Bv = torch.randn(Bt, 1, 1, N, device=dev, generator=g)
            Cv = torch.randn(Bt, 1, N, 1, device=dev, generator=g)
            h32 = torch.randn(Bt, H, P, N, device=dev, generator=g)
            st = {"fp32": h32.clone(), "bf16": h32.to(torch.bfloat16)}
            hq, hs = q8(h32)
            st["int8"] = [hq, hs]
            det = torch.zeros(Bt, H, device=dev)

            def step_fp32():
                h = st["fp32"]
                h.mul_(a).add_(dt * x * Bv)
                return h @ Cv

            def step_bf16():
                h = st["bf16"].float() * a + dt * x * Bv
                st["bf16"] = h.to(torch.bfloat16)
                return h @ Cv

            def step_int8(cert=False):
                hq, hs = st["int8"]
                h = hq.float() * hs * a + dt * x * Bv
                y = h @ Cv
                nq, ns = q8(h)
                st["int8"] = [nq, ns]
                if cert:
                    nonlocal_det = (nq.float() * ns - h).flatten(2).norm(dim=-1)  # realized defect
                    det.mul_(a[..., 0, 0]).add_(nonlocal_det)
                return y

            L = 255
            xs = torch.randn(Bt, L, H, P, device=dev, generator=g)
            Bs = torch.randn(Bt, L, N, device=dev, generator=g)
            Cs = torch.randn(Bt, L, N, device=dev, generator=g)
            dts = torch.rand(Bt, L, H, device=dev, generator=g) * 0.1
            Al = -torch.rand(H, device=dev, generator=g)

            def replay():
                cum = torch.cumsum(dts * Al, 1)                          # (B,L,H)
                seg = cum[:, :, None, :] - cum[:, None, :, :]            # (B,t,s,H)
                mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))[None, :, :, None]
                Lm = torch.where(mask, torch.exp(seg.clamp(max=0)), torch.zeros_like(seg))
                G = torch.einsum("btn,bsn->bts", Cs, Bs)[..., None] * Lm
                y = torch.einsum("btsh,bsh,bshp->bthp", G, dts, xs)
                y = y + torch.einsum("btn,bhpn->bthp", Cs, h32) * torch.exp(cum)[..., None]
                w = torch.exp(cum[:, -1:, :] - cum) * dts                 # final state
                hT = torch.exp(cum[:, -1])[..., None, None] * h32 + torch.einsum("bsh,bshp,bsn->bhpn", w, xs, Bs)
                return y, hT

            st["int4r1"] = list(q4r1(h32))

            def step_int4r1(cert=False):
                h = dq4r1(*st["int4r1"]) * a + dt * x * Bv
                y = h @ Cv
                st["int4r1"] = list(q4r1(h))
                if cert:
                    d_ = (dq4r1(*st["int4r1"]) - h).flatten(2).norm(dim=-1)
                    det.mul_(a[..., 0, 0]).add_(d_)
                return y

            def make_replay(L):
                xs = torch.randn(Bt, L, H, P, device=dev, generator=g)
                Bs = torch.randn(Bt, L, N, device=dev, generator=g)
                Cs = torch.randn(Bt, L, N, device=dev, generator=g)
                dts = torch.rand(Bt, L, H, device=dev, generator=g) * 0.1
                Al = -torch.rand(H, device=dev, generator=g)
                mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))[None, :, :, None]

                def rp():
                    cum = torch.cumsum(dts * Al, 1)
                    seg = cum[:, :, None, :] - cum[:, None, :, :]
                    Lm = torch.where(mask, torch.exp(seg.clamp(max=0)), torch.zeros_like(seg))
                    G = torch.einsum("btn,bsn->bts", Cs, Bs)[..., None] * Lm
                    y = torch.einsum("btsh,bsh,bshp->bthp", G, dts, xs)
                    y = y + torch.einsum("btn,bhpn->bthp", Cs, h32) * torch.exp(cum)[..., None]
                    w = torch.exp(cum[:, -1:, :] - cum) * dts
                    hT = torch.exp(cum[:, -1])[..., None, None] * h32 + torch.einsum("bsh,bshp,bsn->bhpn", w, xs, Bs)
                    return y, hT
                return rp

            if WAVE5:
                r = dict(device=gpu, size=size, layers=nl, H=H, P=P, N=N, batch=Bt, wave=5,
                         ms_step_fp32=1e3 * timeit(step_fp32, it, dev),
                         ms_step_int4r1g32=1e3 * timeit(step_int4r1, it, dev),
                         ms_step_int4r1g32_cert=1e3 * timeit(lambda: step_int4r1(True), it, dev),
                         ms_replay_16=1e3 * timeit(make_replay(16), it, dev),
                         ms_replay_255=1e3 * timeit(make_replay(255), max(3, it // 20), dev),
                         bytes_state_seq_layer=dict(fp32=H * P * N * 4, int4r1g32=H * P * N // 2 + H * P * (N // 32) * 4 + H * N * 4),
                         bytes_replay16_seq_layer=H * P * N * 4 + 16 * (H * P + 2 * N + H) * 2)
                rows.append(r)
                print(json.dumps(r), flush=True)
                continue
            r = dict(device=gpu, size=size, layers=nl, H=H, P=P, N=N, batch=Bt,
                     ms_step_fp32=1e3 * timeit(step_fp32, it, dev),
                     ms_step_bf16=1e3 * timeit(step_bf16, it, dev),
                     ms_step_int8=1e3 * timeit(step_int8, it, dev),
                     ms_step_int8_cert=1e3 * timeit(lambda: step_int8(True), it, dev),
                     ms_replay_255=1e3 * timeit(replay, max(3, it // 20), dev),
                     bytes_state_seq_layer=dict(fp32=H * P * N * 4, bf16=H * P * N * 2, int8=H * P * N + H * P * 4),
                     bytes_replay_seq_layer=H * P * N * 4 + (L) * (H * P + 2 * N + H) * 2)
            rows.append(r)
            print(json.dumps(r), flush=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


WAVE5 = "--wave5" in sys.argv

if __name__ == "__main__":
    main(sys.argv[1], "--quick" in sys.argv)
