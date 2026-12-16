"""Summarise all CASS-Q run outputs into research/cassq/reports/RESULTS_SUMMARY.md (stdout).

  python scripts/summarize_cassq.py > research/cassq/reports/RESULTS_SUMMARY.md
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "cassq", "runs")


def rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def f(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, (int, np.integer)):
        return str(x)
    if x == 0:
        return "0"
    return ("%.*g" % (d, x))


def med(st, k="median"):
    return None if st is None else st.get(k)


out = []
P = out.append

# ---------------------------------------------------------------- synthetic
SR_LABEL = {"synthetic_run1": "SR: T7 v1 (worst-case caps)", "synthetic_run2": "SR: T7 v2 (probabilistic caps)",
            "synthetic_run3_t7v3": "SR: T7 v3 (realized variance, Azuma)", "synthetic_run4_t7v3b": "SR: T7 v3b (Bernstein) - current"}
for path in sorted(glob.glob(os.path.join(ROOT, "wave1", "synthetic_run*.jsonl"))):
    run = os.path.basename(path)[:-6]
    R = rows(path)
    if not R:
        continue
    P(f"## Wave 1 — {run} ({len(R)} configurations; {SR_LABEL.get(run, '')})\n")
    nchk = sum(r.get("n_checks", 0) for r in R)
    nv = sum(r.get("violations", 0) for r in R)
    fc = sum(1 for r in R if "error" in r)
    P(f"checks: {nchk}; certificate violations: **{nv}**; fail-closed / errored configurations: {fc}\n")
    g = defaultdict(list)
    gn = defaultdict(list)
    gd = defaultdict(list)
    for r in R:
        if r.get("srdet_over_cert"):
            gd[(r["alg"], r["quant"])].append(r["srdet_over_cert"]["median"])
        if r.get("cert_over_obs"):
            g[(r["alg"], r["quant"])].append(r["cert_over_obs"]["median"])
        if r.get("naive_over_cert"):
            gn[(r["alg"], r["quant"])].append(r["naive_over_cert"]["median"])
    P("| algebra | quant | configs | median of per-config median cert/obs | max of medians | median naive/cert | SR: median (SR-as-deterministic / T7) |")
    P("|---|---|---|---|---|---|---|")
    for k in sorted(g):
        v = np.array(g[k])
        P(f"| {k[0]} | {k[1]} | {len(v)} | {f(np.median(v))} | {f(v.max())} | {f(np.median(gn[k])) if gn[k] else '–'} | {f(np.median(gd[k])) if gd[k] else '–'} |")
    P("")

# ---------------------------------------------------------------- cert
for path in sorted(glob.glob(os.path.join(ROOT, "**", "cert_*.jsonl"), recursive=True)):
    R = rows(path)
    P(f"## Chunk-level prefill certificates — `{os.path.relpath(path, ROOT)}`\n")
    P("| size | T | chunk | topology | quant | cert | state checks | viol. | y checks | y viol. | cert/obs med | r_head med | r_head p90 | rel cert med | rel cert max | rel obs med | y bound/obs med | frac heads rel cert ≤ 1e-2 |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R:
        P(f"| {r['size']} | {r['seqlen']} | {r['chunk']} | {r['topology']} | {r['quant']} | {r['certificate']} | {r['checks']} | {r['violations']} | "
          f"{r['y_checks']} | {r['y_violations']} | {f(med(r['cert_over_obs']))} | {f(med(r['r_head']))} | {f(med(r['r_head'], 'p90'))} | "
          f"{f(med(r['rel_cert']))} | {f(med(r['rel_cert'], 'max'))} | {f(med(r['rel_obs']))} | {f(med(r['y_bound_over_obs']))} | {f(r['frac_heads_cert_rel_le_1e_2'])} |")
    P("")

# ---------------------------------------------------------------- decode
for path in sorted(glob.glob(os.path.join(ROOT, "**", "decode_*.jsonl"), recursive=True)):
    R = rows(path)
    P(f"## Token-level decode chain — `{os.path.relpath(path, ROOT)}`\n")
    g = defaultdict(list)
    for r in R:
        g[r["quant"]].append(r)
    P("| quant | cert | (window, layer) | checks | viol. | cert/obs med | r_head@256 | r_head@512 | r_head@1024 | r_head@2048 | rel cert final med | rel obs final med | T3 viol. | T3 bound/disc med |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for q, L in g.items():
        def m(fn):
            v = [fn(r) for r in L if fn(r) is not None]
            return float(np.median(v)) if v else None
        ks = sorted(L[0]["r_head_at"], key=int)
        rh = [m(lambda r, k=k: med(r["r_head_at"][k])) for k in ks]
        P(f"| {q} | {L[0]['certificate']} | {len(L)} | {sum(r['checks'] for r in L)} | {sum(r['violations'] for r in L)} | "
          f"{f(m(lambda r: med(r['cert_over_obs'])))} | " + " | ".join(f(x) for x in rh) +
          f" | {f(m(lambda r: med(r['rel_cert_final'])))} | {f(m(lambda r: med(r['rel_obs_final'])))} | "
          f"{sum(r['t3_violations'] for r in L)} | {f(m(lambda r: med(r['t3_bound_over_disc'])))} |")
    P("")

# ---------------------------------------------------------------- alloc
for path in sorted(glob.glob(os.path.join(ROOT, "**", "alloc_*.jsonl"), recursive=True)):
    R = rows(path)
    P(f"## Decay-aware allocation over scan nodes — `{os.path.relpath(path, ROOT)}`\n")
    g = defaultdict(list)
    for r in R:
        g[r["target_rel"]].append(r)
    P("| target rel | (window, layer) | alloc meets target | avg bits alloc | uniform (per layer, CHOICES) | saving | uniform per head (CHOICES) | saving | uniform per head (all ints) | saving (strictest) | frac ≥ 30 % (strictest) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for t, L in sorted(g.items()):
        a = np.array([r["avg_bits_alloc"] for r in L])
        u = [r["uniform_bits"] for r in L if r["uniform_bits"] is not None]
        s1 = [r["saving"] for r in L if r["saving"] is not None]
        uh = np.array([r.get("avg_bits_uniform_per_head", np.nan) for r in L])
        s2 = np.array([r.get("saving_vs_uniform_per_head", np.nan) for r in L])
        ui = np.array([r.get("avg_bits_uniform_int_per_head", np.nan) for r in L])
        s3 = np.array([r.get("saving_vs_uniform_int_per_head", np.nan) for r in L])
        P(f"| {t:g} | {len(L)} | {sum(r['alloc_meets_target'] for r in L)}/{len(L)} | {f(a.mean())} | {f(np.mean(u)) if u else '–'} | "
          f"{f(np.median(s1)) if s1 else '–'} | {f(np.nanmean(uh))} | {f(np.nanmedian(s2))} | {f(np.nanmean(ui))} | {f(np.nanmedian(s3))} | "
          f"{int(np.nansum(s3 >= 0.3))}/{int(np.isfinite(s3).sum())} |")
    P("")

# ---------------------------------------------------------------- ppl
for path in sorted(glob.glob(os.path.join(ROOT, "**", "ppl_*.jsonl"), recursive=True)):
    R = rows(path)
    P(f"## Perplexity — `{os.path.relpath(path, ROOT)}` (WikiText-2 test)\n")
    ref = next((r["ppl"] for r in R if r["cfg"] == "exact_fp64"), None)
    P("| cfg | windows × T | ppl | Δ vs exact fp64 scan |")
    P("|---|---|---|---|")
    for r in R:
        d = "–" if ref is None else "%+.3f %%" % (100 * (r["ppl"] / ref - 1))
        P(f"| {r['cfg']} | {r['windows']} × {r['seqlen']} | {r['ppl']:.4f} | {d} |")
    P("")

print("# CASS-Q — mechanical results summary\n\nGenerated by `scripts/summarize_cassq.py` from `research/cassq/runs/`. "
      "Do not edit by hand.\n")
print("\n".join(out))
