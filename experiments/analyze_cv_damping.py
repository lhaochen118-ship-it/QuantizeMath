"""Analyse the damping chosen by K-fold CV in the Kaggle GPU runs (files *_damping/damping_cv_*.json).

    python experiments/analyze_cv_damping.py > experiments/results/cv_damping_analysis.txt

For every CV run it reports (1) the share of matrices whose chosen relative damping sits at the top
of the search grid (rel = 0.75 = 1.0 * (K-1)/K) or at its bottom (0.00075); (2) per matrix type the
median chosen rel and the median of rel / (d / n); (3) the empirical exponent alpha in rel ~ n^-alpha
between 16 and 128 calibration sequences (from medians in log10; the grid has half-decade steps,
so alpha is coarse).
"""
import collections
import glob
import json
import math
import os
import statistics as st

K = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "kaggle")
TOP, BOT = 0.75, 0.00075


def mtype(m):
    return m.split(":")[1]


def load(f):
    return [r for r in json.load(open(f)) if r.get("n", 0) > 0]


print("== share of matrices at the edges of the CV grid ==")
print(f"{'file':60s} {'mats':>5s} {'at top':>7s} {'at bottom':>9s}")
for f in sorted(glob.glob(os.path.join(K, "*_damping", "damping_cv_*.json"))):
    d = load(f)
    top = sum(abs(r["rel"] - TOP) < 1e-4 for r in d) / len(d)
    bot = sum(abs(r["rel"] - BOT) < 1e-6 for r in d) / len(d)
    print(f"{os.path.relpath(f, K):60s} {len(d):5d} {top:7.2f} {bot:9.2f}")

print("\n== per matrix type: median rel, share at top, median rel/(d/n) ==")
for f in sorted(glob.glob(os.path.join(K, "*_damping", "damping_cv_b3_*.json"))):
    g = collections.defaultdict(list)
    for r in load(f):
        g[mtype(r["m"])].append(r)
    print(os.path.relpath(f, K))
    for k, rs in g.items():
        rel = [r["rel"] for r in rs]
        ratio = [r["rel"] / (r["d"] / r["n"]) for r in rs]
        print(f"   {k:8s} n_mats {len(rs):5d}  median rel {st.median(rel):.4f}  at top {sum(abs(x - TOP) < 1e-4 for x in rel) / len(rel):.2f}"
              f"  median rel/(d/n) {st.median(ratio):.2f} (min {min(ratio):.2f}, max {max(ratio):.2f})")

print("\n== exponent alpha in rel ~ n^-alpha, 16 -> 128 sequences (medians of log10 rel) ==")
for pre in ["qwen7b_damping/damping_cv_b3_g128_n", "olmoe_damping/damping_cv_b3_g128_n",
            "olmoe_seeds_damping/damping_cv_b3_g128_n{}_s1", "olmoe_seeds_damping/damping_cv_b3_g128_n{}_s2"]:
    med = {}
    for n in (16, 128):
        p = os.path.join(K, (pre.format(n) if "{}" in pre else pre + str(n)) + ".json")
        if not os.path.exists(p):
            break
        g = collections.defaultdict(list)
        for r in load(p):
            g[mtype(r["m"])].append(math.log10(r["rel"]))
        med[n] = {k: st.median(v) for k, v in g.items()}
    if len(med) < 2:
        continue
    out = {k: f"{10 ** med[16][k]:.4f} -> {10 ** med[128][k]:.4f}, alpha {-(med[128][k] - med[16][k]) / math.log10(8):.2f}"
           for k in med[16]}
    print(pre.replace("{}", "N"), out)
