"""Turn the JSON outputs of the real-model experiments into markdown tables.

    python experiments/summarize_results.py > experiments/results/summary.md

Missing result files are skipped. Every number printed here is read from
experiments/results/*.json[l]; nothing is typed in by hand.
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

R = os.path.join(os.path.dirname(__file__), "results")


def jload(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def ceiling(c):
    """Corollary 3.2: sup over spectra of E[test]/E[in-sample] (undamped, Haar), c = d/n < 1."""
    return math.log(1 / (1 - c)) / (c * (1 - c / 2))


def exp_a():
    d = jload("expA.json")
    if d is None:
        return
    print("## E1 — Lemma 1 on real layers (deterministic GPTQ vs dither prediction)\n")
    print("| subset | quantity | #configs | median actual/predicted | 5%–95% | max abs deviation |")
    print("|---|---|---|---|---|---|")
    subsets = [("4-bit", lambda r, rel: r["bits"] == 4), ("3-bit", lambda r, rel: r["bits"] == 3),
               ("4-bit, rel damping ≥ 1e-2", lambda r, rel: r["bits"] == 4 and float(rel) >= 1e-2),
               ("4-bit, rel damping < 1e-2, n/d ≤ 1", lambda r, rel: r["bits"] == 4 and float(rel) < 1e-2 and r["n"] <= r["d"])]
    for snm, f in subsets:
        rv, ri = [], []
        for recs in d.values():
            for r in recs:
                for rel, v in r["by_rel"].items():
                    if f(r, rel):
                        rv.append(v["act_val"] / v["pred_val"])
                        ri.append(v["act_in"] / v["pred_in"])
        for nm, x in [("held-out", np.array(rv)), ("in-sample", np.array(ri))]:
            print(f"| {snm} | {nm} | {len(x)} | {np.median(x):.3f} | {np.quantile(x, .05):.3f}–{np.quantile(x, .95):.3f} "
                  f"| {np.max(np.abs(x - 1)) * 100:.1f}% |")
    print()

    print("## E2 — In-sample optimism (held-out / in-sample, nearly undamped rel=1e-4, 4-bit)\n")
    print("| matrix | " + " | ".join(f"n/d={x}" for x in ["0.5", "1", "2", "4", "8", "16", "32"]) + " |")
    print("|---|" + "---|" * 7)
    for k, recs in d.items():
        row = {}
        for r in recs:
            if r["bits"] != 4:
                continue
            v = r["by_rel"]["0.0001"]
            row[r["n"] / r["d"]] = v["act_val"] / v["act_in"]
        cells = [f"{row[x]:.2f}" if x in row else "–" for x in [0.5, 1, 2, 4, 8, 16, 32]]
        print(f"| {k} | " + " | ".join(cells) + " |")
    print("| Cor. 3.2 ceiling (Haar) | ∞ | ∞ | " + " | ".join(f"{ceiling(1 / x):.2f}" for x in [2, 4, 8, 16, 32]) + " |")
    print()

    print("## E2b — Held-out error relative to RTN (lower is better): default 1% damping vs CV vs oracle grid\n")
    print("| matrix | bits | n/d | RTN | GPTQ 1% | GPTQ‑CV (rel) | oracle grid (rel) | CV gain vs 1% |")
    print("|---|---|---|---|---|---|---|---|")
    for k, recs in d.items():
        for r in sorted(recs, key=lambda r: (r["bits"], r["n"])):
            byr = r["by_rel"]
            dflt = byr["0.01"]["act_val"]
            cv = byr[f"{r['cv_rel']:.3g}"]["act_val"]
            ok, ov = min(((kk, vv["act_val"]) for kk, vv in byr.items()), key=lambda t: t[1])
            print(f"| {k} | {r['bits']} | {r['n'] / r['d']:.2g} | {r['rtn_val']:.4f} | {dflt:.4f} | "
                  f"{cv:.4f} ({r['cv_rel']:.2g}) | {ov:.4f} ({ok}) | {(1 - cv / dflt) * 100:+.1f}% |")
    print()


def exp_b():
    b = jload("expB.json")
    if b is None:
        return
    print("## E5a — MoE per-expert (WikiText-2, granite), mean held-out error / RTN\n")
    print("Buckets by n_e/d (calibration tokens routed to the expert / input dim).\n")
    print("| layer | budget (tokens) | matrix | n_e/d bucket | #experts | GPTQ 1% / RTN | GPTQ‑CV / RTN | CV better than 1% |")
    print("|---|---|---|---|---|---|---|---|")
    groups = defaultdict(list)
    for r in b:
        c = r["n"] / r["d"]
        bucket = "<0.25" if c < .25 else "0.25–1" if c < 1 else "1–4" if c < 4 else "≥4"
        groups[(r["layer"], r["budget"], r["mat"], r["bits"], bucket)].append(r)
    order = ["<0.25", "0.25–1", "1–4", "≥4"]
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3], order.index(k[4]))):
        L, B, m, bits, bk = key
        if bits != 4:
            continue
        rs = groups[key]
        dr = np.mean([r["gptq_default"] / r["rtn"] for r in rs])
        cr = np.mean([r["gptq_cv"] / r["rtn"] for r in rs])
        win = np.mean([r["gptq_cv"] < r["gptq_default"] for r in rs])
        print(f"| {L} | {B} | {m} | {bk} | {len(rs)} | {dr:.3f} | {cr:.3f} | {win * 100:.0f}% |")
    print()


def refined_argmin(grid, curve):
    """Parabolic interpolation of the curve in log(delta) around its grid minimum."""
    lg, c = np.log(grid), np.asarray(curve)
    k = int(np.argmin(c))
    if k == 0 or k == len(c) - 1:
        return float(grid[k])
    y0, y1, y2 = c[k - 1], c[k], c[k + 1]
    h = lg[k + 1] - lg[k]
    off = 0.5 * h * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(np.exp(lg[k] + off))


def scaling():
    s = jload("damping_scaling.json")
    if s is None:
        return
    print("## E3 — Damping law: best relative damping vs n (q_proj; held-out Lemma-1 risk; mean of 3 draws of whole 512-token windows)\n")
    print("| matrix | n/d | δ* (grid) | δ* (refined) | θ*/n | δ*/(θ*/n) | err(δ*)/err(1%) |")
    print("|---|---|---|---|---|---|---|")
    fits = {}
    for k, v in s.items():
        nn, rr = [], []
        for p in v["points"]:
            grid = np.logspace(-6, 1, len(p["curve"]))
            ref = refined_argmin(grid, p["curve"])
            e1 = np.interp(np.log(1e-2), np.log(grid), p["curve"])
            print(f"| {k} | {p['n'] / v['d']:.3g} | {p['best_rel']:.3g} | {ref:.3g} | {p['theta_rel_over_n']:.3g} | "
                  f"{ref / p['theta_rel_over_n']:.2f} | {min(p['curve']) / e1:.3f} |")
            nn.append(p["n"]); rr.append(ref)
        nn, rr = np.array(nn), np.array(rr)
        sel = nn >= 2 * v["d"]
        fits[k] = (np.polyfit(np.log(nn[sel]), np.log(rr[sel]), 1)[0], v["slope_n_ge_2d"])
    print()
    print("| matrix | slope of log δ* vs log n, n ≥ 2d (refined) | same, raw grid argmin | theory (Thm 4d) | (d/n)^{1/3} rule |")
    print("|---|---|---|---|---|")
    for k, (a, b) in fits.items():
        print(f"| {k} | {a:.2f} | {b:.2f} | −1 | −0.33 |")
    print()


def stein():
    s = jload("stein_real.json")
    if s is None:
        return
    keys = ["undamped", "default_1e-2", "cv", "stein_undamped", "stein_cv"]
    print("## E4 — Stein‑GPTQ on real layers (4-bit, held-out error, mean of 3 draws)\n")
    print("| case | RTN | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for k, v in s.items():
        best = min(v[x]["act_val"] for x in keys)
        cells = [(f"**{v[x]['act_val']:.4f}**" if v[x]["act_val"] == best else f"{v[x]['act_val']:.4f}") for x in keys]
        print(f"| {k} (n/d={v['n'] / v['d']:.3g}) | {v['rtn_act_val']:.4f} | " + " | ".join(cells) + " |")
    su = sum(v["stein_undamped"]["act_val"] <= v["undamped"]["act_val"] for v in s.values())
    sc = sum(v["stein_cv"]["act_val"] <= v["cv"]["act_val"] * 1.005 for v in s.values())
    print(f"\nStein ≤ undamped in {su}/{len(s)} cases; Stein+CV within 0.5% of or better than CV in {sc}/{len(s)} cases.\n")


def e2e():
    p = os.path.join(R, "e2e.jsonl")
    if not os.path.exists(p):
        return
    rows = [json.loads(line) for line in open(p) if line.strip()]
    print("## E5b — End-to-end perplexity (granite MoE, WikiText-2 test, 40×512 tokens)\n")
    print("| method | bits | calibration seqs × 512 | ppl | mean chosen rel damping | frac. matrices with n<d | minutes |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        mr = f"{r['mean_rel']:.3g}" if r.get("mean_rel") is not None else "–"
        fr = f"{r['frac_n_lt_d']:.2f}" if r.get("frac_n_lt_d") is not None else "–"
        print(f"| {r['method']} | {r['bits'] if r['method'] != 'fp' else '16'} | {r['ncal']} | {r['ppl']:.3f} | {mr} | {fr} | {r['secs'] / 60:.0f} |")
    print()


QWEN_FILES = ["qwen7b_run1.jsonl", "qwen7b_results.jsonl", "qwen7b_4bit_results.jsonl", "qwen7b_fp32_results.jsonl"]
# (files, label, keep(row)); Qwen runs from all kernels are merged, fp32-compute reruns shown separately
KAGGLE_MODELS = [(["olmoe_results.jsonl"], "OLMoE-1B-7B (64 experts, top-8)", lambda r: True),
                 (QWEN_FILES, "Qwen2.5-7B (dense), fp16 compute, seed 0, all kernels merged",
                  lambda r: r.get("prec") != "fp32"),
                 (QWEN_FILES, "Qwen2.5-7B (dense), fp32 compute (diagnostic reruns)",
                  lambda r: r.get("prec") == "fp32")]


def kaggle():
    """E6: GPU end-to-end runs (Kaggle T4). Calibration = C4 train, 2048-token sequences."""
    for fnames, label, keep in KAGGLE_MODELS:
        ps = [os.path.join(R, "kaggle", f) for f in fnames]
        rows = [json.loads(line) for p in ps if os.path.exists(p) for line in open(p) if line.strip()]
        rows = [r for r in rows if r.get("ppl_wikitext2") is not None and keep(r)]
        if not rows:
            continue
        fp = next((r for r in rows if r["method"] == "fp"), None)
        print(f"## E6 — {label}: perplexity WikiText-2 / C4 (2048-token windows)\n")
        if fp:
            print(f"Unquantized: {fp['ppl_wikitext2']:.3f} / {fp['ppl_c4']:.3f}\n")
        print("| bits | group | calib seqs | RTN | GPTQ rel=1% | GPTQ-CV | Stein-GPTQ-CV | mean log10 rel (CV) | frac n<d |")
        print("|---|---|---|---|---|---|---|---|---|")
        cfgs = sorted({(r["bits"], r.get("group") or 0) for r in rows if r["method"] != "fp"})
        for b, g in cfgs:
            sel = [r for r in rows if r.get("bits") == b and (r.get("group") or 0) == g]
            rt = next((r for r in sel if r["method"] == "rtn"), None)
            rts = f"{rt['ppl_wikitext2']:.3f} / {rt['ppl_c4']:.3f}" if rt else "–"
            for n in sorted({r.get("ncal") for r in sel if r.get("ncal")}):
                cell = {}
                for m in ("default", "cv", "stein_cv"):
                    r = next((r for r in sel if r["method"] == m and r.get("ncal") == n), None)
                    cell[m] = r
                vals = {m: (r["ppl_wikitext2"] if r and math.isfinite(r["ppl_wikitext2"]) else math.inf)
                        for m, r in cell.items()}
                best = min(vals, key=vals.get)
                def f(m):
                    r = cell[m]
                    if r is None:
                        return "–"
                    t = f"{r['ppl_wikitext2']:.3f} / {r['ppl_c4']:.3f}"
                    return f"**{t}**" if m == best and math.isfinite(vals[m]) else t
                cv = cell["cv"] or cell["stein_cv"]
                lr = f"{cv['mean_log10_rel']:.2f}" if cv and cv.get("mean_log10_rel") is not None else "–"
                fr = next((f"{r['frac_n_lt_d']:.3f}" for r in (cell["cv"], cell["stein_cv"], cell["default"])
                           if r and r.get("frac_n_lt_d") is not None), "–")
                print(f"| {b} | {g or 'per-channel'} | {n} | {rts} | {f('default')} | {f('cv')} | {f('stein_cv')} | {lr} | {fr} |")
        print()


def kaggle_seeds():
    """E6 across calibration seeds: seed 0 from olmoe_results.jsonl, others from olmoe_seeds_results.jsonl."""
    K = os.path.join(R, "kaggle")
    p0, p1 = os.path.join(K, "olmoe_results.jsonl"), os.path.join(K, "olmoe_seeds_results.jsonl")
    if not (os.path.exists(p0) and os.path.exists(p1)):
        return
    rows = [json.loads(line) for p in (p0, p1) for line in open(p) if line.strip()]
    rows = [r for r in rows if r.get("ncal") and r.get("ppl_wikitext2") is not None]
    by = defaultdict(list)
    for r in rows:
        by[(r["bits"], r.get("group") or 0, r["ncal"], r["method"])].append(r)
    print("## E6 — OLMoE-1B-7B across calibration seeds: mean ± sd (number of seeds)\n")
    print("| bits | group | calib seqs | GPTQ rel=1% | GPTQ-CV | Stein-GPTQ-CV | paired diff 1% − Stein (WikiText-2) |")
    print("|---|---|---|---|---|---|---|")
    for b, g, n in sorted({k[:3] for k in by}):
        def cell(m):
            rs = by.get((b, g, n, m), [])
            if not rs:
                return "–"
            w = np.array([r["ppl_wikitext2"] for r in rs]); c = np.array([r["ppl_c4"] for r in rs])
            sd = lambda x: x.std(ddof=1) if len(x) > 1 else float("nan")
            return f"{w.mean():.3f}±{sd(w):.3f} / {c.mean():.3f}±{sd(c):.3f} ({len(rs)})"
        d0 = {r.get("seed", 0): r["ppl_wikitext2"] for r in by.get((b, g, n, "default"), [])}
        d1 = {r.get("seed", 0): r["ppl_wikitext2"] for r in by.get((b, g, n, "stein_cv"), [])}
        diffs = np.array([d0[k] - d1[k] for k in d0 if k in d1])
        ds = (f"{diffs.mean():.3f}, min {diffs.min():.3f}, max {diffs.max():.3f} ({len(diffs)} seeds)"
              if len(diffs) else "–")
        print(f"| {b} | {g or 'per-channel'} | {n} | {cell('default')} | {cell('cv')} | {cell('stein_cv')} | {ds} |")
    print()


def kaggle_fixed():
    """Fixed-damping baseline vs default / CV / Stein+CV, per model, seed and configuration."""
    K = os.path.join(R, "kaggle")
    sets = [("OLMoE-1B-7B", ["olmoe_results.jsonl", "olmoe_seeds_results.jsonl", "olmoe_fixed_results.jsonl",
                             "olmoe_fixed_seeds_results.jsonl"]),
            ("Qwen2.5-7B", ["qwen7b_run1.jsonl", "qwen7b_results.jsonl", "qwen7b_4bit_results.jsonl",
                            "qwen7b_fixed_results.jsonl"])]
    for label, files in sets:
        rows = [json.loads(line) for f in files if os.path.exists(os.path.join(K, f))
                for line in open(os.path.join(K, f)) if line.strip()]
        rows = [r for r in rows if r.get("ncal") and r.get("prec") != "fp32"]
        if not any(r["method"] == "fixed" for r in rows):
            continue
        rels = sorted({r["rel"] for r in rows if r["method"] == "fixed"})
        cols = ["default"] + [f"fixed{x:g}" for x in rels] + ["cv", "stein_cv"]
        print(f"## E6 — {label}: fixed-damping baseline, perplexity WikiText-2 / C4 (best fixed in bold)\n")
        print("| bits | group | seqs | seed | " + " | ".join(cols) + " | best fixed vs CV (WT2) |")
        print("|" + "---|" * (len(cols) + 5))
        keys = sorted({(r["bits"], r.get("group") or 0, r["ncal"], r.get("seed", 0)) for r in rows})
        for b, g, n, sd in keys:
            sel = {(r["method"] + (f"{r['rel']:g}" if r["method"] == "fixed" else "")): r for r in rows
                   if (r["bits"], r.get("group") or 0, r["ncal"], r.get("seed", 0)) == (b, g, n, sd)}
            fx = {c: sel[c]["ppl_wikitext2"] for c in cols if c.startswith("fixed") and c in sel
                  and math.isfinite(sel[c]["ppl_wikitext2"])}
            if not fx:
                continue
            best = min(fx, key=fx.get)
            cells = []
            for c in cols:
                r = sel.get(c)
                t = "–" if r is None else f"{r['ppl_wikitext2']:.3f} / {r['ppl_c4']:.3f}"
                cells.append(f"**{t}**" if c == best else t)
            cv = sel.get("cv")
            dv = f"{fx[best] - cv['ppl_wikitext2']:+.3f}" if cv else "–"
            print(f"| {b} | {g or 'per-channel'} | {n} | {sd} | " + " | ".join(cells) + f" | {dv} |")
        print()


if __name__ == "__main__":
    exp_a()
    scaling()
    stein()
    exp_b()
    e2e()
    kaggle()
    kaggle_seeds()
    kaggle_fixed()
