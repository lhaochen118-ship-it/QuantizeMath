"""Perplexity with a replaced (quantized) SSD scan in every Mamba2 layer."""
import math

import torch
import torch.nn.functional as F

from ..model import mamba2_adapter as ma


def tokens_from_parquet(tok, path, n_windows, seqlen):
    import pyarrow.parquet as pq
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = min(n_windows, ids.numel() // seqlen)
    return [ids[i * seqlen:(i + 1) * seqlen][None] for i in range(n)]


def ppl(model, windows, scan_fn=None):
    nll, cnt = 0.0, 0
    for ids in windows:
        with torch.no_grad():
            if scan_fn is None:
                logits = model(ids).logits
            else:
                with ma.replace_scan(scan_fn):
                    logits = model(ids).logits
        lp = F.cross_entropy(logits[0, :-1].double(), ids[0, 1:], reduction="sum")
        nll += float(lp); cnt += ids.shape[1] - 1
    return math.exp(nll / cnt)


def make_scan_fn(chunk, boundary_fn_factory=None, token_state_q=None):
    """Return fn(module, x, B, C, dt_raw) computing the SSD output in fp64.

    boundary_fn_factory(layer_idx) -> boundary_fn(leaves) (quantized
    inter-chunk scan); token_state_q: quantizer for a token-level recurrence
    (decode-style) instead of the chunked form."""
    def fn(module, x, B, C, dt_raw):
        xs, Bs, Cs, dt, A, D = ma.ssm_inputs(module, x, B, C, dt_raw)
        T, H, P = xs.shape
        N = Bs.shape[-1]
        if token_state_q is not None:
            h = torch.zeros(H, P * N, dtype=torch.float64)
            ys = []
            for t in range(T):
                a = torch.exp(dt[t] * A)
                b = (dt[t][:, None, None] * xs[t][:, :, None] * Bs[t][:, None, :]).reshape(H, -1)
                h = token_state_q(a[:, None] * h + b).value
                ys.append(torch.einsum("hpn,hn->hp", h.reshape(H, P, N), Cs[t]) + D[:, None] * xs[t])
            y = torch.stack(ys)
        else:
            bf = None if boundary_fn_factory is None else boundary_fn_factory(module.layer_idx)
            y, _ = ma.ssd_forward(xs, Bs, Cs, dt, A, D, chunk, bf)
        return y.reshape(1, T, H * P).to(x.dtype)
    return fn
