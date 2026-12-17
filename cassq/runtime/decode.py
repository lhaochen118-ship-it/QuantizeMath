"""Streaming token-by-token decode (left-deep chain) for the scalar-decay
algebra, with state quantization after every step.

Chain DAG: P_0 = init leaf, P_t = P_{t-1} o leaf_t. Per step
    a^_t  = Q_A(a_t)                       (leaf A defect, deterministic)
    x_t   = fl(a^_t h^_{t-1} + b_t)        (fp64 compose)
    h^_t  = Q_b(x_t)                       (state quantization)
T1 specialised to the chain (suffix gain of step k for output t is
prod_{j=k+1..t} |a^_j|) gives the O(1)-per-step recursion
    Det_t = |a^_t| Det_{t-1} + |a^_t - a_t| H_{t-1} + fp_t + q_t
    V_t   = a^_t^2 V_{t-1} + c_t^2          (SR part, T7)
which equals the T1 sum exactly (proof: unroll; PROOF_LEDGER, Cor. T1-chain).
"""
import math

import torch

from ..model.affine_summary import U64, gamma
from ..quant.summary_quantizer import Identity


def run_decode(leaf_fn, T, h0, state_q, decay_q=None, g=None, record_every=1,
               shadow_sr_caps=None, delta_caps=None, sr_form="bernstein", defect="bound"):
    """leaf_fn(t) -> (a_t (H,), b_t (H,d)) exact fp64 token map, t = 0..T-1.

    Returns dict of per-recorded-step tensors (steps, H): observed error,
    deterministic certificate (T1-chain), SR root-sum-square sqrt(V_t) and
    max weighted increment M_t (T7 v3, realized and run-time computable),
    a priori state-norm bound, exact norm.

    T7 v3: the SR defect at step j has ||eps_j|| <= c_j = qr.bound, computed
    from the scale actually used (predictable: fixed before the SR draw). Its
    weight at output t is prod_{i=j+1..t} a^_i (deterministic decays), so
    V_t = a^_t^2 V_{t-1} + c_t^2 and M_t = max(|a^_t| M_{t-1}, c_t).
    (shadow_sr_caps / delta_caps: T7 v2 arguments, no longer used; v2 caps
    grow geometrically, counterexamples CE-02/CE-03.)
    """
    decay_q = decay_q or Identity()
    h = h0.clone()          # exact
    hh = h0.clone()         # implemented
    H, d = h0.shape
    Hb = torch.linalg.vector_norm(h0, dim=-1)   # bound on ||h_{t-1}||
    det = torch.zeros(H, dtype=torch.float64)
    var = torch.zeros(H, dtype=torch.float64)
    mx = torch.zeros(H, dtype=torch.float64)
    rec = {k: [] for k in ("t", "obs", "det", "sr_dev", "sr_max", "Hb", "hnorm")}
    stochastic = getattr(state_q, "mode", None) == "sr"
    for t in range(T):
        a, b = leaf_fn(t)
        qa = decay_q(a[:, None])
        ah = qa.value[:, 0]
        dA = qa.realized if (defect == "realized" and qa.realized is not None) else qa.bound   # >= |a^ - a|
        x = ah[:, None] * hh + b
        fp = gamma(2) * (ah.abs() * torch.linalg.vector_norm(hh, dim=-1)
                         + torch.linalg.vector_norm(b, dim=-1))
        qr = state_q(x)
        hnew = qr.value
        # deterministic recursion (T1 on the chain); incoming-state bound
        # min(a priori Hb, a posteriori ||h^_{t-1}|| + |error_{t-1}| bound)
        Huse = Hb if stochastic else torch.minimum(Hb, (torch.linalg.vector_norm(hh, dim=-1) + det) * (1 + 4 * U64))
        # SR: E[q(x)|past] = fl(x/s) s, a deterministic bias <= u ||x|| (in det)
        loc = (qr.realized if (defect == "realized" and qr.realized is not None) else qr.bound) if not stochastic else (qr.sr_bias if qr.sr_bias is not None else U64 * torch.linalg.vector_norm(x, dim=-1) * (1 + 1e-12))
        det = (ah.abs() * det + dA * Huse + fp + loc) * (1 + 4 * U64)
        if stochastic:
            if sr_form == "bernstein":    # per-entry steps, predictable variance (T7 v3b)
                var = ah ** 2 * var + qr.sr_var
                mx = torch.maximum(ah.abs() * mx, qr.sr_max)
            else:                          # Azuma form (T7 v3)
                var = ah ** 2 * var + qr.bound ** 2
                mx = torch.maximum(ah.abs() * mx, qr.bound)
        # exact state and bound
        Hb = (a.abs() * Hb + torch.linalg.vector_norm(b, dim=-1)) * (1 + 8 * U64)
        h = a[:, None] * h + b
        hh = hnew
        if (t + 1) % record_every == 0 or t == T - 1:
            rec["t"].append(t)
            rec["obs"].append(torch.linalg.vector_norm(hh - h, dim=-1))
            rec["det"].append(det * (1 + 1e-9))
            rec["sr_dev"].append(torch.sqrt(var) * (1 + 1e-9))
            rec["sr_max"].append(mx * (1 + 1e-9))
            rec["Hb"].append(Hb.clone())
            rec["hnorm"].append(torch.linalg.vector_norm(h, dim=-1))
    out = {k: (torch.tensor(v) if k == "t" else torch.stack(v)) for k, v in rec.items()}
    out["final_state"] = hh
    out["exact_final_state"] = h
    return out


def prob_cert(out, delta):
    """T7 v3 certificate at every recorded step (failure prob <= delta per step)."""
    from ..bounds.certificate import realized_dev
    return out["det"] + realized_dev(out["sr_dev"] ** 2, out["sr_max"], delta)
