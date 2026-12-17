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

# ---------------------------------------------------------------- Wave 5 A4 (H_mode = best)
for path in sorted(glob.glob(os.path.join(ROOT, "wave5", "synthetic_a4_*.jsonl"))):
    R = rows(path)
    P(f"## Wave 5 A4 — `{os.path.relpath(path, ROOT)}` ({len(R)} configurations)\n")
    ok = [r for r in R if "error" not in r]
    P(f"checks (a priori + best): {sum(r['n_checks'] * (2 if r.get('violations_best') is not None else 1) for r in ok)}; "
      f"violations: **{sum(r['violations'] + (r.get('violations_best') or 0) for r in ok)}**; fail-closed configurations: {len(R) - len(ok)}\n")
    g = defaultdict(list)
    for r in ok:
        if r.get("cert_over_obs_best"):
            g[(r["alg"], r["family"], r["quant"], r["T"])].append(r)
    P("| algebra | family | quant | T | configs | median cert/obs (a priori H) | median cert/obs (H_mode best) | max best/apriori |")
    P("|---|---|---|---|---|---|---|---|")
    for k in sorted(g):
        L = g[k]
        P(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(L)} | {f(np.median([r['cert_over_obs']['median'] for r in L]))} | "
          f"{f(np.median([r['cert_over_obs_best']['median'] for r in L]))} | {f(max(r['best_over_apriori']['max'] for r in L))} |")
    P("")

# ---------------------------------------------------------------- cert
for path in sorted(glob.glob(os.path.join(ROOT, "**", "cert_*.jsonl"), recursive=True)):
    R = rows(path)
    P(f"## Chunk-level prefill certificates — `{os.path.relpath(path, ROOT)}`\n")
    r0 = R[0]
    P(f"scope: {r0.get('scope', 'all')}; defect: {r0.get('defect', 'bound')}; layers: {r0.get('layers', 'all')}; "
      f"windows: {r0.get('windows')} starting at {r0.get('win_start', 0)}\n")
    P("| size | T | chunk | topology | quant | cert | state checks | viol. | y checks | y viol. | cert/obs med | r_head med | r_head p90 | rel cert med | rel cert max | rel obs med | y bound/obs med | frac heads rel cert ≤ 1e-2 | fail-closed |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R:
        if not r.get("cert_over_obs"):
            P(f"| {r['size']} | {r['seqlen']} | {r['chunk']} | {r['topology']} | {r['quant']} | {r['certificate']} | {r['checks']} | {r['violations']} | "
              f"{r['y_checks']} | {r['y_violations']} | – | – | – | – | – | – | – | – | {r.get('failed_closed_layer_windows', 0)} |")
            continue
        P(f"| {r['size']} | {r['seqlen']} | {r['chunk']} | {r['topology']} | {r['quant']} | {r['certificate']} | {r['checks']} | {r['violations']} | "
          f"{r['y_checks']} | {r['y_violations']} | {f(med(r['cert_over_obs']))} | {f(med(r['r_head']))} | {f(med(r['r_head'], 'p90'))} | "
          f"{f(med(r['rel_cert']))} | {f(med(r['rel_cert'], 'max'))} | {f(med(r['rel_obs']))} | {f(med(r['y_bound_over_obs']))} | {f(r['frac_heads_cert_rel_le_1e_2'])} | {r.get('failed_closed_layer_windows', 0)} |")
    P("")

# ---------------------------------------------------------------- decode
for path in sorted(glob.glob(os.path.join(ROOT, "**", "decode_*.jsonl"), recursive=True)):
    R = rows(path)
    P(f"## Token-level decode chain — `{os.path.relpath(path, ROOT)}`\n")
    g = defaultdict(list)
    for r in R:
        g[r["quant"]].append(r)
    # the r_head columns follow the recorded token positions (T/8, T/4, T/2, T); before Wave 5 the header was
    # fixed at 256..2048, which mislabelled the 8K tables
    ks0 = sorted(R[0]["r_head_at"], key=int)
    P("| quant | cert | (window, layer) | checks | viol. | cert/obs med | " + " | ".join(f"r_head@{k}" for k in ks0) +
      " | rel cert final med | rel obs final med | T3 viol. | T3 bound/disc med |")
    P("|---|---|---|---|---|---|" + "---|" * len(ks0) + "---|---|---|---|")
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
    src = "same file"
    if ref is None:          # same model, T, windows and start in another file (e.g. a run split over kernels)
        k = (R[0]["size"], R[0]["seqlen"], R[0]["windows"], R[0].get("win_start", 0))
        for p2 in sorted(glob.glob(os.path.join(ROOT, "**", "ppl_*.jsonl"), recursive=True)):
            for r2 in rows(p2):
                if r2["cfg"] == "exact_fp64" and (r2["size"], r2["seqlen"], r2["windows"], r2.get("win_start", 0)) == k:
                    ref, src = r2["ppl"], "`" + os.path.relpath(p2, ROOT) + "`"
                    break
            if ref is not None:
                break
    P(f"reference exact fp64 ppl: {src if ref is not None else 'none found'}\n")
    P("| cfg | scope | chunk | windows × T | ppl | Δ vs exact fp64 scan |")
    P("|---|---|---|---|---|---|")
    for r in R:
        if r["ppl"] is None:
            P(f"| {r['cfg']} | {r.get('scope', 'all')} | {r.get('chunk', 256)} | {r['windows']} × {r['seqlen']} | failed closed | – |")
            continue
        d = "–" if ref is None else "%+.3f %%" % (100 * (r["ppl"] / ref - 1))
        P(f"| {r['cfg']} | {r.get('scope', 'all')} | {r.get('chunk', 256)} | {r['windows']} × {r['seqlen']} | {r['ppl']:.4f} | {d} |")
    P("")

print("# CASS-Q — mechanical results summary\n\nGenerated by `scripts/summarize_cassq.py` from `research/cassq/runs/`. "
      "Do not edit by hand.\n")
print("\n".join(out))
