"""Stein-GPTQ on real layers (Granite-3.0-1B-A400M, CPU).

Compares held-out layer error (Theorem-1 prediction AND measured deterministic 4-bit GPTQ)
of: undamped GPTQ (rel. damping 1e-6), default (1e-2), calibration-only CV damping,
Stein-GPTQ on the undamped fit, and Stein on top of CV damping (heuristic combination).
Calibration rows are sampled as whole 512-token windows.

usage: python experiments/stein_real.py --act ACT_DIR --cache HF --out experiments/results
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcalib.torch_ops import (DT, cv_choose, damped, gptq_scaled, rel_err,  # noqa: E402
                              rtn, stein_factors, step_risks_scaled)
from layerwise_validation import RELS, down_inputs, expert_inputs, granite_weights  # noqa: E402

torch.set_grad_enabled(False)


def windows(Xc, n, seed):
    g = torch.Generator().manual_seed(seed)
    nw = int(np.ceil(n / 512))
    w = torch.randperm(Xc.shape[0] // 512, generator=g)[:nw]
    idx = (w[:, None] * 512 + torch.arange(512)[None, :]).flatten()[:n]
    return Xc[idx]


def evaluate(W, Xc, Xv, n, draws=3, bits=4):
    Hv = Xv.to(DT).T @ Xv.to(DT) / Xv.shape[0]
    d = W.shape[1]
    acc = {}
    for s_ in range(draws):
        X = windows(Xc, n, s_).to(DT)
        H = X.T @ X / X.shape[0]
        cv_rel, _ = cv_choose(X, RELS)
        one = torch.ones(d, dtype=DT)
        cfg = {
            "undamped": (1e-6, one),
            "default_1e-2": (1e-2, one),
            "cv": (cv_rel, one),
            "stein_undamped": (1e-6, stein_factors(damped(H, 1e-6), H, n)),
            "stein_cv": (cv_rel, stein_factors(damped(H, cv_rel), H, n)),
        }
        for k, (r, s) in cfg.items():
            A = damped(H, r)
            pred = step_risks_scaled(A, Hv, s).sum().item() / Hv.diagonal().sum().item()
            act = rel_err(W, gptq_scaled(W, A, bits, s), Hv)
            acc.setdefault(k, []).append((pred, act))
    out = {k: dict(pred_over_rtn=float(np.mean([a for a, _ in v])), act_val=float(np.mean([b for _, b in v])))
           for k, v in acc.items()}
    out["rtn_act_val"] = rel_err(W, rtn(W, bits), Hv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 12, 20])
    a = ap.parse_args()
    Wts = granite_weights(a.cache, a.layers)
    res = {}
    for L in a.layers:
        load = lambda nm: torch.from_numpy(np.load(os.path.join(a.act, nm)).astype(np.float32))
        Xc, Xv = load(f"granite_L{L}_attn_cal.npy"), load(f"granite_L{L}_attn_val.npy")
        Mc, Mv = load(f"granite_L{L}_moe_cal.npy"), load(f"granite_L{L}_moe_val.npy")
        Tc = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_topk_cal.npy")).astype(np.int64))
        Tv = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_topk_val.npy")).astype(np.int64))
        e = int(torch.bincount(Tc.flatten(), minlength=32).argmax())
        Xe, Xev = expert_inputs(Mc, Tc, e), expert_inputs(Mv, Tv, e)
        mats = {
            "q": (Wts[L]["q"], Xc, Xv),
            f"e{e}_down": (Wts[L]["down"][e], down_inputs(Xe, Wts[L]["gate_up"][e]), down_inputs(Xev, Wts[L]["gate_up"][e])),
        }
        for nm, (W, C_, V_) in mats.items():
            d = W.shape[1]
            for ratio in [1.25, 2, 4, 8]:
                n = int(ratio * d)
                if n > C_.shape[0] - 512:
                    continue
                r = evaluate(W, C_, V_, n)
                res[f"L{L}_{nm}_n{n}"] = dict(d=d, n=n, **r)
                print(f"L{L} {nm} d={d} n/d={ratio}: " + "  ".join(
                    f"{k}={v['act_val']:.4f}({v['pred_over_rtn']:.3f})" for k, v in r.items() if isinstance(v, dict))
                    + f"  RTN={r['rtn_act_val']:.4f}", flush=True)
                json.dump(res, open(os.path.join(a.out, "stein_real.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
