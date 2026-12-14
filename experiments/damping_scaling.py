"""How does the best GPTQ damping scale with the number n of calibration tokens on real
layers? Theory (Proposition 5.4): delta* = theta*/n + o(1/n) as n -> infinity, i.e. the
relative damping decays like d/n; the bound-minimizing heuristic of George & Saab (2026)
scales like (d/n)^{1/3}. We locate delta*(n) on a fine grid using the Theorem-1 held-out
error (quantization-free, weight-independent), average over draws, and fit the slope of
log delta* against log n. theta* is computed from the full pool covariance.

usage: python experiments/damping_scaling.py --act ACT_DIR --out experiments/results
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.linalg import solve_triangular

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcalib.torch_ops import DT, damped, step_risks  # noqa: E402

torch.set_grad_enabled(False)
GRID = np.logspace(-6, 1, 36)


def theta_star(S):
    """theta* = sum_t D_t tr(S_F^{-1}) / sum_t beta_t^T S_F^{-1} beta_t (F = later coords),
    via the reversed Cholesky S = U U^T with U upper triangular."""
    d = S.shape[0]
    J = np.arange(d)[::-1]
    Lr = np.linalg.cholesky(S[np.ix_(J, J)])
    U = Lr[np.ix_(J, J)]                      # upper triangular, S = U U^T
    Ui = solve_triangular(U, np.eye(d), lower=False)
    col = (Ui ** 2)
    num = den = 0.0
    for t in range(d - 1):
        F = slice(t + 1, d)
        trinv = col[F, F].sum()
        D = U[t, t] ** 2
        beta = solve_triangular(U[F, F].T, U[t, F], lower=True)          # U_FF^{-T} U_{t,F}^T
        w = solve_triangular(U[F, F], beta, lower=False)                # U_FF^{-1} beta
        num += D * trinv
        den += w @ w
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 12, 20])
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    res = {}
    for L in a.layers:
        Xc = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_attn_cal.npy")).astype(np.float64))
        Xv = torch.from_numpy(np.load(os.path.join(a.act, f"granite_L{L}_attn_val.npy")).astype(np.float64))
        d = Xc.shape[1]
        Hv = Xv.T @ Xv / Xv.shape[0]
        Hp = Xc.T @ Xc / Xc.shape[0]
        md = Hp.diagonal().mean().item()
        th = theta_star(Hp.numpy())
        ns = [int(d * r) for r in [0.25, 0.5, 1, 2, 4, 8, 16, 32] if d * r <= Xc.shape[0]]
        out = []
        for n in ns:
            curves = []
            for s in range(a.draws):
                g = torch.Generator().manual_seed(100 + s)
                # sample whole 512-token windows (independent units) to respect token dependence
                nw = max(1, n // 512)
                if n >= 512:
                    wins = torch.randperm(Xc.shape[0] // 512, generator=g)[:nw]
                    idx = (wins[:, None] * 512 + torch.arange(512)[None, :]).flatten()
                else:
                    w0 = torch.randint(0, Xc.shape[0] // 512, (1,), generator=g).item()
                    idx = torch.arange(w0 * 512, w0 * 512 + n)
                X = Xc[idx]
                H = X.T @ X / X.shape[0]
                curves.append([step_risks(damped(H, r), Hv).sum().item() for r in GRID])
            cur = np.mean(curves, 0)
            k = int(np.argmin(cur))
            out.append(dict(n=int(len(idx)), best_rel=float(GRID[k]), curve=cur.tolist(),
                            theta_rel_over_n=float(th / len(idx) / md), rtn=float(Hv.diagonal().sum())))
            print(f"L{L} d={d} n={len(idx):6d} n/d={len(idx) / d:5.2f} best rel damp={GRID[k]:.2e} "
                  f"(theta*/n rel={th / len(idx) / md:.2e}) err(best)/err(1e-2)={cur[k] / np.interp(np.log(1e-2), np.log(GRID), cur):.3f}",
                  flush=True)
        nn = np.array([o["n"] for o in out])
        bb = np.array([o["best_rel"] for o in out])
        sel = nn >= 2 * d
        slope = float(np.polyfit(np.log(nn[sel]), np.log(bb[sel]), 1)[0]) if sel.sum() >= 2 else None
        res[f"granite_L{L}_q"] = dict(d=d, theta_rel=th / md, points=out, slope_n_ge_2d=slope)
        print(f"L{L}: fitted slope d log delta*/d log n (n>=2d) = {slope}", flush=True)
        json.dump(res, open(os.path.join(a.out, "damping_scaling.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
