"""Minimal real-layer validation of the calibration theory (CPU).

EXP-A  (n-sweep): for fixed real matrices, vary the number n of calibration tokens and the
       damping; compare deterministic GPTQ's measured in-sample and held-out errors with
       the Theorem 1 predictions, and record the calibration-only CV damping choice.
EXP-B  (MoE natural routing): for every expert of a Granite MoE layer, with a fixed token
       budget, compare held-out error of RTN, GPTQ with the default 1% damping, and GPTQ
       with the calibration-only CV damping.

usage: python experiments/layerwise_validation.py --act ACT_DIR --cache HF_CACHE \
           --out experiments/results [--exp A B] [--bits 4 3]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcalib.torch_ops import (DT, cv_choose, damped, gptq, predicted_rel_err,  # noqa: E402
                              rel_err, rtn)

RELS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
torch.set_grad_enabled(False)


def load(act, name):
    return torch.from_numpy(np.load(os.path.join(act, name)).astype(np.float32))


def granite_weights(cache, layers):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.0-1b-a400m-base",
                                             cache_dir=cache, dtype=torch.float32)
    out = {}
    for L in layers:
        lay = m.model.layers[L]
        out[L] = dict(q=lay.self_attn.q_proj.weight.detach().clone(),
                      gate_up=lay.block_sparse_moe.experts.gate_up_proj.detach().clone(),
                      down=lay.block_sparse_moe.experts.down_proj.detach().clone())
    return out


def expert_inputs(X, topk, e):
    return X[(topk == e).any(1)]


def down_inputs(Xe, Wgu):
    g, u = (Xe @ Wgu.T).chunk(2, dim=-1)
    return torch.nn.functional.silu(g) * u


def sweep_matrix(W, Xpool, Xval, ns, bits_list, seed=0):
    """EXP-A core for one matrix."""
    Hval = (Xval.to(DT).T @ Xval.to(DT)) / Xval.shape[0]
    rows = []
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(Xpool.shape[0], generator=g)
    for n in ns:
        X = Xpool[perm[:n]].to(DT)
        H = X.T @ X / n
        cv_rel, _ = cv_choose(X, RELS)
        for bits in bits_list:
            rec = dict(n=n, d=W.shape[1], bits=bits, cv_rel=cv_rel,
                       rtn_val=rel_err(W, rtn(W, bits), Hval), by_rel={})
            for r in RELS + ([cv_rel] if cv_rel not in RELS else []):
                A = damped(H, r)
                Q = gptq(W, A, bits)
                rec["by_rel"][f"{r:.3g}"] = dict(
                    act_in=rel_err(W, Q, H), act_val=rel_err(W, Q, Hval),
                    pred_in=predicted_rel_err(W, A, H, bits), pred_val=predicted_rel_err(W, A, Hval, bits))
            rows.append(rec)
            best = min(rec["by_rel"].items(), key=lambda kv: kv[1]["act_val"])
            print(f"  n={n:6d} n/d={n / W.shape[1]:6.2f} b={bits} RTN={rec['rtn_val']:.4f} "
                  f"default(1e-2) val={rec['by_rel']['0.01']['act_val']:.4f} in={rec['by_rel']['0.01']['act_in']:.4f} | "
                  f"CV rel={cv_rel:.2g} val={rec['by_rel'][f'{cv_rel:.3g}']['act_val']:.4f} | "
                  f"oracle rel={best[0]} val={best[1]['act_val']:.4f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp", nargs="+", default=["A", "B"])
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 3])
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 12, 20])
    ap.add_argument("--budgets", type=int, nargs="+", default=[2048, 8192, 32768])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Wts = granite_weights(a.cache, a.layers)

    if "A" in a.exp:
        res = {}
        for L in a.layers:
            Xc, Xv = load(a.act, f"granite_L{L}_attn_cal.npy"), load(a.act, f"granite_L{L}_attn_val.npy")
            d = Xc.shape[1]
            ns = [n for n in [d // 2, d, 2 * d, 4 * d, 8 * d, 32 * d] if n <= Xc.shape[0]]
            print(f"[A] granite L{L} q_proj d={d}", flush=True)
            res[f"granite_L{L}_q"] = sweep_matrix(Wts[L]["q"], Xc, Xv, ns, a.bits)
            # the most-used expert of this layer: gate_up (d=1024) and down (d=512)
            Mc, Mv = load(a.act, f"granite_L{L}_moe_cal.npy"), load(a.act, f"granite_L{L}_moe_val.npy")
            Tc = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_topk_cal.npy")).astype(np.int64))
            Tv = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_topk_val.npy")).astype(np.int64))
            e = int(torch.bincount(Tc.flatten(), minlength=32).argmax())
            Xe, Xev = expert_inputs(Mc, Tc, e), expert_inputs(Mv, Tv, e)
            ns = [n for n in [d // 2, d, 2 * d, 4 * d, 8 * d] if n <= Xe.shape[0]]
            print(f"[A] granite L{L} expert {e} gate_up d={d} pool={Xe.shape[0]}", flush=True)
            res[f"granite_L{L}_e{e}_gate_up"] = sweep_matrix(Wts[L]["gate_up"][e], Xe, Xev, ns, a.bits)
            Dc, Dv = down_inputs(Xe, Wts[L]["gate_up"][e]), down_inputs(Xev, Wts[L]["gate_up"][e])
            dd = Dc.shape[1]
            ns = [n for n in [dd // 2, dd, 2 * dd, 4 * dd, 8 * dd, 16 * dd] if n <= Dc.shape[0]]
            print(f"[A] granite L{L} expert {e} down d={dd}", flush=True)
            res[f"granite_L{L}_e{e}_down"] = sweep_matrix(Wts[L]["down"][e], Dc, Dv, ns, a.bits)
            json.dump(res, open(os.path.join(a.out, "expA.json"), "w"), indent=1)

    if "B" in a.exp:
        res = []
        for L in a.layers:
            Mc, Mv = load(a.act, f"granite_L{L}_moe_cal.npy"), load(a.act, f"granite_L{L}_moe_val.npy")
            Tc = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_topk_cal.npy")).astype(np.int64))
            Tv = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_topk_val.npy")).astype(np.int64))
            for N in a.budgets:
                t0 = time.time()
                for e in range(32):
                    Xe = expert_inputs(Mc[:N], Tc[:N], e)
                    Xev = expert_inputs(Mv, Tv, e)
                    if Xe.shape[0] < 8 or Xev.shape[0] < 64:
                        continue
                    for mat in ["gate_up", "down"]:
                        W = Wts[L][mat][e]
                        if mat == "gate_up":
                            Xc_, Xv_ = Xe, Xev
                        else:
                            Xc_, Xv_ = down_inputs(Xe, Wts[L]["gate_up"][e]), down_inputs(Xev, Wts[L]["gate_up"][e])
                        Xc_ = Xc_.to(DT)
                        H = Xc_.T @ Xc_ / Xc_.shape[0]
                        Hv = Xv_.to(DT).T @ Xv_.to(DT) / Xv_.shape[0]
                        cv_rel, _ = cv_choose(Xc_, RELS) if Xc_.shape[0] >= 16 else (1.0, None)
                        for bits in a.bits:
                            pred = {f"{r:.3g}": predicted_rel_err(W, damped(H, r), Hv, bits) for r in RELS}
                            rec = dict(layer=L, budget=N, expert=e, mat=mat, n=Xc_.shape[0], d=W.shape[1],
                                       bits=bits, cv_rel=cv_rel, pred_val=pred,
                                       rtn=rel_err(W, rtn(W, bits), Hv),
                                       gptq_default=rel_err(W, gptq(W, damped(H, 1e-2), bits), Hv),
                                       gptq_cv=rel_err(W, gptq(W, damped(H, cv_rel), bits), Hv),
                                       in_default=rel_err(W, gptq(W, damped(H, 1e-2), bits), H))
                            res.append(rec)
                print(f"[B] L{L} budget={N} done in {time.time() - t0:.0f}s", flush=True)
                json.dump(res, open(os.path.join(a.out, "expB.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
