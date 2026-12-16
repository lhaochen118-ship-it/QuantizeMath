"""Mamba2 (HF transformers) recurrence adapter.

Per layer and head h the SSD recurrence is
    dt_t  = clamp(softplus(dt_raw_t + dt_bias_h), time_step_limit)
    a_t   = exp(dt_t * A_h),   A_h = -exp(A_log_h)
    H_t   = a_t H_{t-1} + dt_t x_t B_t^T          (P x N state, P=head_dim)
    y_t   = H_t C_t + D_h x_t
i.e. an affine recurrence in the scalar-decay algebra with b_t = vec(dt_t x_t B_t^T).
B, C are shared by the heads of a group (n_groups).

This module (1) captures the exact inputs of every mixer's scan from a real
forward pass, (2) builds token or chunk summaries, (3) re-implements the SSD
chunked forward with an injectable inter-chunk scan (for quantized boundary
states), and (4) calls the framework's own reference implementation in fp64
(by neutralising its hard-coded ``.float()`` casts) for the M14 parity test.
"""
import contextlib

import torch
import torch.nn.functional as F

from .affine_summary import DT, Summary

MODEL_IDS = {"130m": "AntonV/mamba2-130m-hf", "370m": "AntonV/mamba2-370m-hf",
             "780m": "AntonV/mamba2-780m-hf", "1.3b": "AntonV/mamba2-1.3b-hf"}


def load_model(size="130m", dtype=torch.float64):
    from transformers import Mamba2ForCausalLM
    m = Mamba2ForCausalLM.from_pretrained(MODEL_IDS[size], dtype=dtype)
    m.eval()
    return m


@contextlib.contextmanager
def capture_scans(store):
    """Record (layer_idx, x, B, C, dt_raw) for every mixer scan call."""
    import transformers.models.mamba2.modeling_mamba2 as mm
    orig = mm.mamba2_scan_forward

    def wrapped(module, hidden_states, B, C, dt, cache, **kw):
        store[module.layer_idx] = dict(x=hidden_states.detach().clone(), B=B.detach().clone(),
                                       C=C.detach().clone(), dt_raw=dt.detach().clone(),
                                       module=module)
        return orig(module, hidden_states, B, C, dt, cache, **kw)

    mm.mamba2_scan_forward = wrapped
    try:
        yield store
    finally:
        mm.mamba2_scan_forward = orig


@contextlib.contextmanager
def replace_scan(fn):
    """Replace the mixer scan by fn(module, x, B, C, dt_raw) -> y (b,T,H*P)."""
    import transformers.models.mamba2.modeling_mamba2 as mm
    orig = mm.mamba2_scan_forward

    def wrapped(module, hidden_states, B, C, dt, cache, **kw):
        return fn(module, hidden_states, B, C, dt)

    mm.mamba2_scan_forward = wrapped
    try:
        yield
    finally:
        mm.mamba2_scan_forward = orig


@contextlib.contextmanager
def fp64_float_noop():
    """Make Tensor.float() a no-op on float64 tensors (framework reference in fp64)."""
    orig = torch.Tensor.float

    def f(self, *a, **k):
        return self if self.dtype == torch.float64 else orig(self, *a, **k)

    torch.Tensor.float = f
    try:
        yield
    finally:
        torch.Tensor.float = orig


def ssm_inputs(module, x, B, C, dt_raw):
    """Return per-head tensors (batch 1): x (T,H,P), B,C (T,H,N), dt (T,H), A (H,), D (H,)."""
    H, P, N, G = module.num_heads, module.head_dim, module.ssm_state_size, module.n_groups
    T = x.shape[1]
    lo, hi = module.time_step_limit
    dt = F.softplus(dt_raw[0].to(DT) + module.dt_bias.to(DT))
    dt = torch.clamp(dt, min=lo, max=hi)
    xs = x[0].to(DT).reshape(T, H, P)
    if G == 1:   # stride-0 view instead of an (T,H,N) copy (memory: 2*T*H*N*8 bytes per layer)
        Bs = B[0].to(DT).reshape(T, 1, N).expand(T, H, N)
        Cs = C[0].to(DT).reshape(T, 1, N).expand(T, H, N)
    else:
        Bs = B[0].to(DT).reshape(T, G, N).repeat_interleave(H // G, dim=1)
        Cs = C[0].to(DT).reshape(T, G, N).repeat_interleave(H // G, dim=1)
    A = -torch.exp(module.A_log.to(DT))
    D = module.D.to(DT)
    return xs, Bs, Cs, dt, A, D


def token_leaf_fn(xs, Bs, dt, A):
    """Callable t -> (a_t (H,), b_t (H, P*N)) for streaming decode."""
    def f(t):
        a = torch.exp(dt[t] * A)
        b = (dt[t][:, None, None] * xs[t][:, :, None] * Bs[t][:, None, :]).reshape(xs.shape[1], -1)
        return a, b
    return f


def token_leaves(xs, Bs, dt, A, h0=None):
    T, H, P = xs.shape
    N = Bs.shape[-1]
    a = torch.exp(dt * A)
    b = (dt[:, :, None, None] * xs[:, :, :, None] * Bs[:, :, None, :]).reshape(T, H, P * N)
    h0 = torch.zeros(H, P * N, dtype=DT) if h0 is None else h0
    return Summary(torch.cat([torch.zeros(1, H, dtype=DT), a]), torch.cat([h0[None], b]))


def chunk_leaves(xs, Bs, dt, A, chunk, h0=None):
    """Exact fp64 chunk summaries (A_c, b_c) plus an init leaf. The last chunk
    may be partial. b_c = sum_s exp(sum_{s<j<=e} dt_j A) dt_s x_s B_s^T."""
    T, H, P = xs.shape
    N = Bs.shape[-1]
    As, bs = [], []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        la = dt[s:e] * A                                  # (l,H) log-decays
        cum = torch.cumsum(la, 0)
        tail = cum[-1][None] - cum                        # sum_{s<j<=e}
        w = torch.exp(tail) * dt[s:e]                     # (l,H)
        bc = torch.einsum("lh,lhp,lhn->hpn", w, xs[s:e], Bs[s:e]).reshape(H, P * N)
        As.append(torch.exp(cum[-1]))
        bs.append(bc)
    h0 = torch.zeros(H, P * N, dtype=DT) if h0 is None else h0
    return Summary(torch.cat([torch.zeros(1, H, dtype=DT), torch.stack(As)]),
                   torch.cat([h0[None], torch.stack(bs)]))


def exact_recurrence(xs, Bs, Cs, dt, A, D, h0=None):
    """Sequential fp64 recurrence: returns y (T,H,P) and final state (H,P,N)."""
    T, H, P = xs.shape
    N = Bs.shape[-1]
    h = torch.zeros(H, P, N, dtype=DT) if h0 is None else h0.reshape(H, P, N).clone()
    ys = []
    for t in range(T):
        a = torch.exp(dt[t] * A)
        h = a[:, None, None] * h + dt[t][:, None, None] * xs[t][:, :, None] * Bs[t][:, None, :]
        ys.append(torch.einsum("hpn,hn->hp", h, Cs[t]) + D[:, None] * xs[t])
    return torch.stack(ys), h


def ssd_forward(xs, Bs, Cs, dt, A, D, chunk, boundary_fn=None, with_abs=False):
    """Chunked SSD forward (fp64) with injectable boundary states.

    boundary_fn(leaves) -> list of states entering each chunk, shape
    (n_chunks, H, P*N); default = exact sequential scan over chunk leaves.
    Returns y (T,H,P), boundary states used (and, with ``with_abs``, the
    same computation on absolute values, sum|terms| (T,H,P), from which the
    fp64 rounding of y is bounded by gamma_K * sum|terms|, K = chunk + N + 8).
    """
    T, H, P = xs.shape
    N = Bs.shape[-1]
    leaves = chunk_leaves(xs, Bs, dt, A, chunk)
    nc = leaves.A.shape[0] - 1
    if boundary_fn is None:
        st = [torch.zeros(H, P * N, dtype=DT)]
        for c in range(1, nc):
            st.append(leaves.A[c][:, None] * st[-1] + leaves.b[c])
        states = torch.stack(st)
    else:
        states = boundary_fn(leaves)
    ys, yabs = [], []
    for c, s in enumerate(range(0, T, chunk)):
        e = min(T, s + chunk)
        la = dt[s:e] * A
        cum = torch.cumsum(la, 0)                           # (l,H)
        seg = cum[:, None, :] - cum[None, :, :]             # (t,s,H): sum_{s<j<=t}
        mask = torch.tril(torch.ones(e - s, e - s, dtype=torch.bool))
        Lm = torch.where(mask[:, :, None], torch.exp(seg.clamp(max=0)), torch.zeros_like(seg))
        G = torch.einsum("thn,shn->tsh", Cs[s:e], Bs[s:e])
        y_diag = torch.einsum("tsh,sh,shp->thp", G * Lm, dt[s:e], xs[s:e])
        h0 = states[c].reshape(H, P, N)
        y_off = torch.einsum("thn,hpn->thp", Cs[s:e], h0) * torch.exp(cum)[:, :, None]
        ys.append(y_diag + y_off + D[None, :, None] * xs[s:e])
        if with_abs:
            Ga = torch.einsum("thn,shn->tsh", Cs[s:e].abs(), Bs[s:e].abs())
            ya = torch.einsum("tsh,sh,shp->thp", Ga * Lm, dt[s:e], xs[s:e].abs())
            ya = ya + torch.einsum("thn,hpn->thp", Cs[s:e].abs(), h0.abs()) * torch.exp(cum)[:, :, None]
            yabs.append(ya + D.abs()[None, :, None] * xs[s:e].abs())
    if with_abs:
        return torch.cat(ys), states, torch.cat(yabs)
    return torch.cat(ys), states


def framework_reference(module, x, B, C, dt_raw):
    """The framework's own chunked SSD (mamba2_chunk_scan) evaluated in fp64."""
    import transformers.models.mamba2.modeling_mamba2 as mm
    H, P, N, G = module.num_heads, module.head_dim, module.ssm_state_size, module.n_groups
    bsz, T, _ = x.shape
    with fp64_float_noop():
        y, fs = mm.mamba2_chunk_scan(
            x.to(DT).view(bsz, T, H, P), dt_raw.to(DT), -torch.exp(module.A_log.to(DT)),
            B.to(DT).view(bsz, T, G, N), C.to(DT).view(bsz, T, G, N),
            chunk_size=module.chunk_size, D=module.D.to(DT), dt_bias=module.dt_bias.to(DT),
            dt_softplus=True, dt_limit=module.time_step_limit, return_final_states=True)
    return y[0], fs[0]
