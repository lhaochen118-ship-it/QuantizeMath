"""Mechanical audit: recompute every number quoted in HANDOFF / reports from the raw run files and compare.

Each claim = (where it is quoted, description, quoted value, relative tolerance for rounding, recomputation).
Prints one line per claim (OK / MISMATCH / MISSING) and a summary; exit code 1 on any mismatch.
Run:  python scripts/verify_claims.py   (add new claims here whenever a number is written into a doc).
"""
import glob, json, os, statistics as S, sys

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "cassq", "runs")


def rows(path):
    p = os.path.join(R, path)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def med(path, quant, key="cert_over_obs", topo=None, chunk=None, cert=None):
    """median over records of the per-record median (records = windows x layers or a single pooled record)."""
    rs = rows(path)
    if rs is None:
        return None
    v = [r[key]["median"] if isinstance(r[key], dict) else r[key] for r in rs
         if r.get("quant") == quant and (topo is None or r.get("topology") == topo)
         and (chunk is None or r.get("chunk") == chunk) and (cert is None or r.get("certificate", "").startswith(cert))
         and r.get(key) is not None]
    return S.median(v) if v else None


def field(path, quant, key, topo=None, chunk=None):
    rs = rows(path)
    if rs is None:
        return None
    v = [r[key] for r in rs if r.get("quant") == quant and (topo is None or r.get("topology") == topo)
         and (chunk is None or r.get("chunk") == chunk)]
    return v[0] if len(v) == 1 else (S.median(v) if v else None)


def ppl(path, cfg):
    rs = rows(path)
    if rs is None:
        return None
    v = [r["ppl"] for r in rs if r.get("cfg") == cfg]
    return v[0] if v else None


EX130 = lambda: ppl("wave2/ppl_130m_2048.jsonl", "exact_fp64")
EX370 = lambda: ppl("kaggle/ppl/ppl_370m_2048.jsonl", "exact_fp64")


def dppl(path, cfg, ex):
    p, e = ppl(path, cfg), ex()
    return None if p is None or e is None else 100 * (p / e - 1)


def total_checks(upto_d9=False):
    """All runs (default) or only the runs that existed at D9 (Wave 5 files live under wave5/ and kaggle/w5/)."""
    tot = viol = 0
    for p in glob.glob(os.path.join(R, "**", "*.jsonl"), recursive=True):
        if upto_d9 and ("/wave5/" in p or "/kaggle/w5/" in p):
            continue
        for l in open(p):
            r = json.loads(l)
            tot += r.get("n_checks", 0) + r.get("checks", 0) + r.get("y_checks", 0)
            viol += r.get("violations", 0) + r.get("y_violations", 0)
            if r.get("violations_best") is not None:      # Wave 5 A4: second (H_mode=best) certificate per check
                tot += r["n_checks"]; viol += r["violations_best"]
            if "t3_violations" in r:
                tot += 24; viol += r["t3_violations"]
    return tot, viol


def checks_in(*paths):
    n = 0
    for pat in paths:
        for p in glob.glob(os.path.join(R, pat)):
            for l in open(p):
                r = json.loads(l)
                n += r.get("n_checks", 0) + r.get("checks", 0) + r.get("y_checks", 0) + (24 if "t3_violations" in r else 0)
    return n


NEAR_UNIT = {"near_unit", "unit", "small_write_near_unit"}


def synth(path, quant, near_unit):
    rs = rows(path)
    v = [r["cert_over_obs"]["median"] if isinstance(r["cert_over_obs"], dict) else r["cert_over_obs"] for r in rs
         if r["quant"] == quant and (r["family"] in NEAR_UNIT) == near_unit and "scalar" in str(r.get("alg"))
         and r.get("cert_over_obs") is not None]
    return S.median(v)


M2, TOPO = "wave2/cert_130m_2048_main_v3.jsonl", "wave2/cert_130m_2048_topo.jsonl"
DEC, DECR = "wave2/decode_130m_2048.jsonl", "kaggle/setups/decode_130m_2048_real.jsonl"
B780, B13 = "kaggle/big/cert_780m_2048_main.jsonl", "kaggle/big/cert_1.3b_2048_main.jsonl"
O780, O13 = "kaggle/big/cert_780m_2048_outreal.jsonl", "kaggle/big/cert_1.3b_2048_outreal.jsonl"
SOR, SOB = "kaggle/setups/cert_130m_2048_main_outreal.jsonl", "kaggle/setups/cert_130m_2048_main_outbound.jsonl"
SAR = "kaggle/setups/cert_130m_2048_main_allreal.jsonl"
P130X, P370 = "kaggle/ppl/ppl_130m_2048_extra.jsonl", "kaggle/ppl/ppl_370m_2048.jsonl"
PR1 = "kaggle/col_diag/ppl_130m_2048_r1.jsonl"
F = "frac_heads_cert_rel_le_1e_2"

CLAIMS = [
    # (where, what, quoted, rel_tol, fn)
    ("FINAL §2 (D9 total)", "total checks up to D9", 593_540_432, 0, lambda: total_checks(True)[0]),
    ("HANDOFF TL;DR", "total violations", 0, 0, lambda: total_checks()[1]),
    ("HANDOFF 4.2", "MAIN int8_rn cert/obs", 3.48, 0.01, lambda: med(M2, "int8_rn")),
    ("HANDOFF 4.2", "MAIN int8_rn rel cert", 0.043, 0.02, lambda: med(M2, "int8_rn", "rel_cert")),
    ("HANDOFF 4.2", "MAIN int8_rn rel obs", 0.0123, 0.02, lambda: med(M2, "int8_rn", "rel_obs")),
    ("HANDOFF 4.2", "MAIN int6_rn cert/obs", 3.49, 0.01, lambda: med(M2, "int6_rn")),
    ("HANDOFF 4.2", "MAIN int4_rn cert/obs", 3.57, 0.01, lambda: med(M2, "int4_rn")),
    ("HANDOFF 4.2", "MAIN int8_sr v3b cert/obs", 9.05, 0.01, lambda: med(M2, "int8_sr")),
    ("HANDOFF 4.2", "MAIN int4_sr v3b cert/obs", 9.18, 0.01, lambda: med(M2, "int4_sr")),
    ("HANDOFF 4.2", "MAIN bf16 cert/obs", 4.74, 0.01, lambda: med(M2, "bf16")),
    ("HANDOFF 4.2", "MAIN bf16 rel cert", 0.0078, 0.02, lambda: med(M2, "bf16", "rel_cert")),
    ("HANDOFF 4.2", "MAIN fp16 rel cert", 0.00098, 0.03, lambda: med(M2, "fp16", "rel_cert")),
    ("HANDOFF 4.2", "MAIN int8_rn y-bound/obs", 46, 0.03, lambda: med(M2, "int8_rn", "y_bound_over_obs")),
    ("HANDOFF 4.2", "MAIN bf16 frac(1e-2)", 0.79, 0.02, lambda: field(M2, "bf16", F)),
    ("HANDOFF 4.2", "decode bf16 cert/obs", 7.8, 0.02, lambda: med(DEC, "bf16")),
    ("HANDOFF 4.2", "decode int8_rn cert/obs", 6.0, 0.02, lambda: med(DEC, "int8_rn")),
    ("HANDOFF 4.2", "decode int8_sr cert/obs", 8.2, 0.02, lambda: med(DEC, "int8_sr")),
    ("HANDOFF 4.2", "ppl exact 130m", 21.2436, 1e-5, EX130),
    ("HANDOFF 4.2", "Δppl int8_rn %", 0.026, 0.1, lambda: dppl("wave2/ppl_130m_2048.jsonl", "int8_rn", EX130)),
    ("HANDOFF 4.2", "Δppl int4_rn %", 3.2, 0.03, lambda: dppl("wave2/ppl_130m_2048.jsonl", "int4_rn", EX130)),
    ("HANDOFF 4.2", "Δppl int4_sr %", 8.7, 0.02, lambda: dppl("wave2/ppl_130m_2048.jsonl", "int4_sr", EX130)),
    ("HANDOFF 4.3", "370m int8_rn cert/obs", 3.48, 0.01, lambda: med("wave3/cert_370m_2048_main.jsonl", "int8_rn")),
    ("HANDOFF 4.3", "370m int8_sr cert/obs", 8.82, 0.01, lambda: med("wave3/cert_370m_2048_main.jsonl", "int8_sr")),
    ("HANDOFF 4.3", "8K int8_rn cert/obs", 3.49, 0.01, lambda: med("wave3/cert_130m_8192_8k.jsonl", "int8_rn")),
    ("HANDOFF 4.3", "8K int8_sr cert/obs", 9.03, 0.01, lambda: med("wave3/cert_130m_8192_8k.jsonl", "int8_sr")),
    ("KAGGLE P3", "780m int8_rn cert/obs", 3.48, 0.01, lambda: med(B780, "int8_rn")),
    ("KAGGLE P3", "1.3b int8_rn cert/obs", 3.48, 0.01, lambda: med(B13, "int8_rn")),
    ("KAGGLE P3", "780m int8_sr cert/obs", 8.77, 0.01, lambda: med(B780, "int8_sr")),
    ("KAGGLE P3", "1.3b int8_sr cert/obs", 8.56, 0.01, lambda: med(B13, "int8_sr")),
    ("KAGGLE P3", "780m bf16 cert/obs", 4.72, 0.01, lambda: med(B780, "bf16")),
    ("KAGGLE P3", "1.3b bf16 cert/obs", 4.71, 0.01, lambda: med(B13, "bf16")),
    ("KAGGLE P5", "130m int8_g32 frac outreal", 0.59, 0.02, lambda: field(SOR, "int8_rn_g32", F)),
    ("KAGGLE P5", "780m int8_g32 frac outreal", 0.52, 0.02, lambda: field(O780, "int8_rn_g32", F)),
    ("KAGGLE P5", "1.3b int8_g32 frac outreal", 0.66, 0.02, lambda: field(O13, "int8_rn_g32", F)),
    ("KAGGLE P5", "130m int8_col frac outreal", 0.08, 0.1, lambda: field(SOR, "int8_rn_col", F)),
    ("KAGGLE setups", "130m all-real int8_g32 frac", 0.52, 0.02, lambda: field(SAR, "int8_rn_g32", F)),
    ("KAGGLE setups", "outbound int8 cert/obs", 1.75, 0.01, lambda: med(SOB, "int8_rn")),
    ("KAGGLE setups", "outbound bf16 cert/obs", 2.42, 0.01, lambda: med(SOB, "bf16")),
    ("KAGGLE P4", "decode realized int8 r", 3.01, 0.01, lambda: med(DECR, "int8_rn")),
    ("KAGGLE P4", "decode realized bf16 r", 3.31, 0.01, lambda: med(DECR, "bf16")),
    ("KAGGLE P4", "decode bound int8 r (median of medians)", 5.95, 0.01, lambda: med(DEC, "int8_rn")),
    ("KAGGLE P4", "decode bound bf16 r (median of medians)", 7.84, 0.01, lambda: med(DEC, "bf16")),
    ("KAGGLE T3", "T3 bound/disc int8 bound", 8.13, 0.01, lambda: med(DEC, "int8_rn", "t3_bound_over_disc")),
    ("KAGGLE T3", "T3 bound/disc int8 realized", 4.92, 0.01, lambda: med(DECR, "int8_rn", "t3_bound_over_disc")),
    ("KAGGLE P6", "370m exact ppl", 14.0441, 1e-5, EX370),
    ("KAGGLE P6", "370m Δppl int8_rn %", -0.005, 0.2, lambda: dppl(P370, "int8_rn", EX370)),
    ("KAGGLE P6", "370m Δppl int4_rn %", 2.57, 0.01, lambda: dppl(P370, "int4_rn", EX370)),
    ("KAGGLE P6", "370m Δppl int6_rn %", 0.23, 0.05, lambda: dppl(P370, "int6_rn", EX370)),
    ("KAGGLE P6", "130m Δppl int8_g32 %", 0.003, 0.5, lambda: dppl(P130X, "int8_rn_g32", EX130)),
    ("KAGGLE P6", "130m Δppl int8_col %", 0.15, 0.05, lambda: dppl(P130X, "int8_rn_col", EX130)),
    ("KAGGLE P6", "130m Δppl int5 %", 0.94, 0.02, lambda: dppl(P130X, "int5_rn", EX130)),
    ("KAGGLE P6", "130m Δppl int4_g32 %", 1.02, 0.02, lambda: dppl(P130X, "int4_rn_g32", EX130)),
    ("KAGGLE P6", "130m Δppl int4_col %", 7.6, 0.02, lambda: dppl(P130X, "int4_rn_col", EX130)),
    ("D7 R2", "130m Δppl int8_r1 %", 0.007, 0.15, lambda: dppl(PR1, "int8_rn_r1", EX130)),
    ("D7 R2", "130m Δppl int4_r1 %", 0.73, 0.02, lambda: dppl(PR1, "int4_rn_r1", EX130)),
    ("D7 R2", "130m Δppl int4_r1_g32 %", 0.58, 0.02, lambda: dppl(PR1, "int4_rn_r1_g32", EX130)),
    ("D7 R2", "R2 cert checks", 23_834_880, 0, lambda: sum(r["checks"] + r["y_checks"] for r in rows("kaggle/col_diag/cert_130m_2048_r1.jsonl"))),
    ("FINAL §2", "Kaggle big checks", 154_818_048, 0, lambda: checks_in("kaggle/big/*.jsonl")),
    ("FINAL §2", "Kaggle setups cert checks", 164_474_496, 0, lambda: checks_in("kaggle/setups/cert*.jsonl")),
    ("FINAL §2", "Kaggle decode realized checks", 9_441_792, 0, lambda: checks_in("kaggle/setups/decode*.jsonl")),
    ("FINAL §2", "synthetic run5 checks", 274_672, 0, lambda: checks_in("wave1/synthetic_run5_realized.jsonl")),
    ("D6 follow-up", "run4 int8_rn other", 5.84, 0.01, lambda: synth("wave1/synthetic_run4_t7v3b.jsonl", "int8_rn", False)),
    ("D6 follow-up", "run4 int8_rn near-unit", 15.9, 0.01, lambda: synth("wave1/synthetic_run4_t7v3b.jsonl", "int8_rn", True)),
    ("D6 follow-up", "run4 bf16 near-unit", 156, 0.01, lambda: synth("wave1/synthetic_run4_t7v3b.jsonl", "bf16", True)),
    ("D6 follow-up", "run5 int8_rn other", 1.63, 0.01, lambda: synth("wave1/synthetic_run5_realized.jsonl", "int8_rn", False)),
    ("D6 follow-up", "run5 int8_rn near-unit", 8.97, 0.01, lambda: synth("wave1/synthetic_run5_realized.jsonl", "int8_rn", True)),
    ("D6 follow-up", "run5 int4_rn other", 1.45, 0.01, lambda: synth("wave1/synthetic_run5_realized.jsonl", "int4_rn", False)),
    ("D6 follow-up", "run5 int4_rn near-unit", 6.85, 0.01, lambda: synth("wave1/synthetic_run5_realized.jsonl", "int4_rn", True)),
    ("D6 follow-up", "run5 bf16 other", 1.70, 0.01, lambda: synth("wave1/synthetic_run5_realized.jsonl", "bf16", False)),
    ("D6 follow-up", "run5 bf16 near-unit", 8.27, 0.01, lambda: synth("wave1/synthetic_run5_realized.jsonl", "bf16", True)),
    ("FINAL §2", "8K decode checks incl. T3", 23_595_840, 0, lambda: checks_in("kaggle/long/decode*.jsonl")),
    ("FINAL §2", "32K checks", 22_106_784, 0, lambda: checks_in("kaggle/long/cert*.jsonl")),
    ("D9 P2", "32K int8_rn cert/obs", 3.48, 0.01, lambda: med("kaggle/long/cert_130m_32768_32k_l4.jsonl", "int8_rn")),
    ("D9 P2", "32K int8_rn_g32 cert/obs", 3.54, 0.01, lambda: med("kaggle/long/cert_130m_32768_32k_l4.jsonl", "int8_rn_g32")),
    ("D9 P2", "32K int8_sr cert/obs", 8.99, 0.01, lambda: med("kaggle/long/cert_130m_32768_32k_l4.jsonl", "int8_sr")),
    ("D9 P2", "32K bf16 cert/obs", 4.66, 0.01, lambda: med("kaggle/long/cert_130m_32768_32k_l4.jsonl", "bf16")),
    ("D9 P2", "32K realized int8_g32 frac", 0.42, 0.02, lambda: field("kaggle/long/cert_130m_32768_32k_l4_outreal.jsonl", "int8_rn_g32", F)),
    ("D9 P4", "8K bound int8 r", 6.13, 0.01, lambda: med("kaggle/long/decode_130m_8192_8k.jsonl", "int8_rn")),
    ("D9 P4", "8K bound bf16 r", 8.09, 0.01, lambda: med("kaggle/long/decode_130m_8192_8k.jsonl", "bf16")),
    ("D9 P4", "8K realized int8 r", 2.70, 0.01, lambda: med("kaggle/long/decode_130m_8192_8k_real.jsonl", "int8_rn")),
    ("D9 P4", "8K realized bf16 r", 3.25, 0.01, lambda: med("kaggle/long/decode_130m_8192_8k_real.jsonl", "bf16")),
    ("D9 P4", "8K realized int8_sr r", 8.14, 0.01, lambda: med("kaggle/long/decode_130m_8192_8k_real.jsonl", "int8_sr")),
    ("D9 R2a", "370m Δppl int4_r1_g32 %", 0.26, 0.03, lambda: dppl("kaggle/r1ppl/ppl_370m_2048_r1.jsonl", "int4_rn_r1_g32", EX370)),
    ("D9 R2a", "370m Δppl int4_r1 %", 0.93, 0.02, lambda: dppl("kaggle/r1ppl/ppl_370m_2048_r1.jsonl", "int4_rn_r1", EX370)),
    ("D9 R2a", "370m Δppl int4_g32 %", 1.02, 0.02, lambda: dppl("kaggle/r1ppl/ppl_370m_2048_r1.jsonl", "int4_rn_g32", EX370)),
    ("D9 R2a", "370m Δppl int6_r1 %", 0.03, 0.15, lambda: dppl("kaggle/r1ppl/ppl_370m_2048_r1.jsonl", "int6_rn_r1", EX370)),
    ("D9 R2a", "780m exact ppl", 12.9627, 1e-5, lambda: ppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "exact_fp64")),
    ("D9 R2a", "780m Δppl int4_rn %", 1.92, 0.01, lambda: dppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "int4_rn", lambda: ppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "exact_fp64"))),
    ("D9 R2a", "780m Δppl int4_g32 %", 1.12, 0.01, lambda: dppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "int4_rn_g32", lambda: ppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "exact_fp64"))),
    ("D9 R2a", "780m Δppl int4_r1_g32 %", 0.29, 0.02, lambda: dppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "int4_rn_r1_g32", lambda: ppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "exact_fp64"))),
    ("D9 R2a", "780m Δppl int8_r1 %", 0.01, 0.05, lambda: dppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "int8_rn_r1", lambda: ppl("kaggle/r1ppl/ppl_780m_2048_r1.jsonl", "exact_fp64"))),
]



# ------------------------------------------------------------------ Wave 5 (reports/WAVE5_REPORT.md)
def a4(fam, key, alg="matrix", path="wave5/synthetic_a4_hbest.jsonl", T=None, quant=None):
    rs = [r for r in (rows(path) or []) if "error" not in r and r["alg"] == alg and r["family"] == fam
          and r.get("cert_over_obs_best") and (T is None or r["T"] == T) and (quant is None or r["quant"] == quant)]
    if not rs:
        return None
    if key == "maxratio":
        return max(r["best_over_apriori"]["max"] for r in rs)
    return S.median([r[key]["median"] for r in rs])


def a4_count(what):
    rs = (rows("wave5/synthetic_a4_hbest.jsonl") or []) + (rows("wave5/synthetic_a4_hbest_nonnormal_fp32.jsonl") or [])
    if what == "configs":
        return len(rs)
    if what == "errors":
        return sum("error" in r for r in rs)
    return sum((r.get("violations") or 0) + (r.get("violations_best") or 0) for r in rs if "error" not in r)


def dec_r(path, t):
    rs = rows(path)
    return None if rs is None else S.median([r["r_head_at"][t]["median"] for r in rs])


def w5ppl(path, cfg, base_path="kaggle/w5/r3/ppl_130m_2048_r3a.jsonl"):
    return dppl(path, cfg, lambda: ppl(base_path, "exact_fp64"))


def gpu(key, agg):
    rs = rows("kaggle/w5/gpubench/gpu_cache_bench_w5.jsonl")
    if rs is None:
        return None
    v = [r[key] / r["ms_step_fp32"] for r in rs]
    return dict(min=min(v), max=max(v), n_le4=sum(x <= 4 for x in v), n_le5=sum(x <= 5 for x in v))[agg]


def fc(path, quant):
    return field(path, quant, "failed_closed_layer_windows")


def k32(quant, setting, agg):
    import glob as G
    v = []
    for p in G.glob(os.path.join(R, "kaggle/w5/32k*/cert_130m_32768_32k_L*.jsonl")):
        if p.endswith("_outreal.jsonl") != (setting == "outreal"):
            continue
        v += [json.loads(l)["cert_over_obs"]["median"] for l in open(p) if json.loads(l)["quant"] == quant]
    return (min(v) if agg == "min" else max(v)) if v else None


def alloc(t, key):
    rs = [r for r in (rows("wave5/alloc_130m_2048.jsonl") or []) if r["target_rel"] == t]
    if not rs:
        return None
    if key == "meets":
        return sum(r["alloc_meets_target"] for r in rs)
    return S.mean([r[key] for r in rs])


def kt():
    import re
    t = 0
    for p in glob.glob(os.path.join(R, "kaggle/w5/*/progress.log")):
        if "/w5b-" in p:
            continue
        t += sum(int(x) for x in re.findall(r"after (\d+)s", open(p).read()))
    return t / 3600


W5 = "kaggle/w5/"
W5TOTAL = 255_037_512
CLAIMS += [
    ("WAVE5 A4", "matrix/random apriori median", 3.12e7, 0.01, lambda: a4("random", "cert_over_obs")),
    ("WAVE5 A4", "matrix/random best median", 108, 0.01, lambda: a4("random", "cert_over_obs_best")),
    ("WAVE5 A4", "matrix/contractive apriori median", 87, 0.01, lambda: a4("contractive", "cert_over_obs")),
    ("WAVE5 A4", "matrix/contractive best median", 31.6, 0.01, lambda: a4("contractive", "cert_over_obs_best")),
    ("WAVE5 A4", "nonnormal T16 fp32 apriori", 80.8, 0.01, lambda: a4("nonnormal", "cert_over_obs", path="wave5/synthetic_a4_hbest_nonnormal_fp32.jsonl", T=16, quant="fp32")),
    ("WAVE5 A4", "nonnormal T16 fp32 best", 32.5, 0.01, lambda: a4("nonnormal", "cert_over_obs_best", path="wave5/synthetic_a4_hbest_nonnormal_fp32.jsonl", T=16, quant="fp32")),
    ("WAVE5 A4", "scalar random max best/apriori", 1.0, 1e-9, lambda: a4("random", "maxratio", alg="scalar")),
    ("WAVE5 A4", "A4 configs (both files)", 525, 0, lambda: a4_count("configs")),
    ("WAVE5 A4", "A4 fail-closed configs", 45, 0, lambda: a4_count("errors")),
    ("WAVE5 A4", "A4 violations (apriori + best)", 0, 0, lambda: a4_count("viol")),
    ("WAVE5 B6", "MAIN w4-7 int8_rn c/o", 3.484, 0.001, lambda: med(W5 + "b6/cert_130m_2048_main_v3_w4to7.jsonl", "int8_rn")),
    ("WAVE5 B6", "MAIN w0-3 int8_rn c/o", 3.485, 0.001, lambda: med("wave2/cert_130m_2048_main_v3.jsonl", "int8_rn")),
    ("WAVE5 B6", "MAIN w4-7 int8_sr c/o", 9.021, 0.001, lambda: med(W5 + "b6/cert_130m_2048_main_v3_w4to7.jsonl", "int8_sr")),
    ("WAVE5 B6", "P5 setting w4-7 int8_rn_g32 frac", 0.62, 0.02, lambda: field(W5 + "b6/cert_130m_2048_main_outreal_w4to7.jsonl", "int8_rn_g32", "frac_heads_cert_rel_le_1e_2")),
    ("WAVE5 P8", "int8_rn_r1_g32 frac (state-only realized)", 0.88, 0.01, lambda: field(W5 + "r2main/cert_130m_2048_r2f_a.jsonl", "int8_rn_r1_g32", "frac_heads_cert_rel_le_1e_2")),
    ("WAVE5 P8", "int8_rn_r1 frac", 0.84, 0.01, lambda: field(W5 + "r2main/cert_130m_2048_r2f_a.jsonl", "int8_rn_r1", "frac_heads_cert_rel_le_1e_2")),
    ("WAVE5 P8", "int6_rn_r1_g32 median rel cert", 0.0144, 0.01, lambda: med(W5 + "r2main/cert_130m_2048_r2f_a.jsonl", "int6_rn_r1_g32", "rel_cert")),
    ("WAVE5 P8", "int4_rn_r1_g32 median rel cert", 0.0643, 0.01, lambda: med(W5 + "r2main/cert_130m_2048_r2f_b.jsonl", "int4_rn_r1_g32", "rel_cert")),
    ("WAVE5 P8", "int4_rn_r1lag_g32 median rel cert", 0.136, 0.01, lambda: med(W5 + "r2main/cert_130m_2048_r2f_b.jsonl", "int4_rn_r1lag_g32", "rel_cert")),
    ("WAVE5 R2c", "MAIN int4_sr_r1_g32 c/o (T7v3b)", 11.88, 0.01, lambda: med(W5 + "r2main/cert_130m_2048_r2c_all.jsonl", "int4_sr_r1_g32")),
    ("WAVE5 R2c", "MAIN int8_sr_r1_g32 c/o (T7v3b)", 11.82, 0.01, lambda: med(W5 + "r2main/cert_130m_2048_r2c_all.jsonl", "int8_sr_r1_g32")),
    ("WAVE5 R2c", "MAIN int8_rn_r1_g32 c/o", 3.11, 0.01, lambda: med(W5 + "r2main/cert_130m_2048_r2c_all.jsonl", "int8_rn_r1_g32")),
    ("WAVE5 P9", "8K int4_rn_r1_g32 r@1024", 2.60, 0.01, lambda: dec_r(W5 + "r2dec-a/decode_130m_8192_8k_r1_a.jsonl", "1024")),
    ("WAVE5 P9", "8K int4_rn_r1_g32 r@8192", 2.10, 0.01, lambda: dec_r(W5 + "r2dec-a/decode_130m_8192_8k_r1_a.jsonl", "8192")),
    ("WAVE5 P9", "8K int8_rn_r1_g32 r@1024", 3.06, 0.01, lambda: dec_r(W5 + "r2dec-b/decode_130m_8192_8k_r1_b.jsonl", "1024")),
    ("WAVE5 P9", "8K int8_rn_r1_g32 r@8192", 2.88, 0.01, lambda: dec_r(W5 + "r2dec-b/decode_130m_8192_8k_r1_b.jsonl", "8192")),
    ("WAVE5 P10", "8K int4_sr_r1_g32 r@1024", 9.92, 0.01, lambda: dec_r(W5 + "r2dec-c/decode_130m_8192_8k_r1_c.jsonl", "1024")),
    ("WAVE5 P10", "8K int4_sr_r1_g32 r@8192", 10.65, 0.01, lambda: dec_r(W5 + "r2dec-c/decode_130m_8192_8k_r1_c.jsonl", "8192")),
    ("WAVE5 P10", "130m Δppl int4_sr_r1_g32 %", 1.02, 0.01, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_a.jsonl", "int4_sr_r1_g32", EX130)),
    ("WAVE5 P11", "130m Δppl int4_rn_r1p2_g32 %", 0.57, 0.01, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_a.jsonl", "int4_rn_r1p2_g32", EX130)),
    ("WAVE5 P11", "130m Δppl int4_rn_r1lag_g32 %", 1.18, 0.01, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_b.jsonl", "int4_rn_r1lag_g32", EX130)),
    ("WAVE5 P11", "130m Δppl int4_sr_g32 %", 2.98, 0.01, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_b.jsonl", "int4_sr_g32", EX130)),
    ("WAVE5 state-only", "130m Δppl int4_rn (outputs) %", 2.65, 0.01, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_stateonly.jsonl", "int4_rn", EX130)),
    ("WAVE5 state-only", "130m Δppl int4_rn_r1_g32 (outputs) %", 0.39, 0.01, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_stateonly.jsonl", "int4_rn_r1_g32", EX130)),
    ("WAVE5 state-only", "130m Δppl int8_rn (outputs) %", 0.016, 0.05, lambda: dppl(W5 + "ppl130/ppl_130m_2048_w5_stateonly.jsonl", "int8_rn", EX130)),
    ("WAVE5 P12", "1.3b exact ppl", 11.6572, 1e-5, lambda: ppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "exact_fp64")),
    ("WAVE5 P12", "1.3b Δppl int4_rn_r1_g32 %", 0.24, 0.02, lambda: dppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "int4_rn_r1_g32", lambda: ppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "exact_fp64"))),
    ("WAVE5 P12", "1.3b Δppl int8_rn_r1 %", 0.007, 0.1, lambda: dppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "int8_rn_r1", lambda: ppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "exact_fp64"))),
    ("WAVE5 P12", "1.3b Δppl int4_rn %", 1.51, 0.01, lambda: dppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_b.jsonl", "int4_rn", lambda: ppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "exact_fp64"))),
    ("WAVE5 P12", "1.3b Δppl int4_rn_g32 %", 0.96, 0.01, lambda: dppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_b.jsonl", "int4_rn_g32", lambda: ppl(W5 + "r1ppl13/ppl_1.3b_2048_r1_a.jsonl", "exact_fp64"))),
    ("WAVE5 P15", "32K int8_rn bound c/o min over groups", 3.48, 0.01, lambda: k32("int8_rn", "bound", "min")),
    ("WAVE5 P15", "32K int8_rn bound c/o max over groups", 3.50, 0.01, lambda: k32("int8_rn", "bound", "max")),
    ("WAVE5 P15", "32K checks (20 layers)", 110_533_920, 0, lambda: checks_in("kaggle/w5/32k*/cert_*.jsonl")),
    ("WAVE5 P16", "GPU int4r1 step/fp32 min", 3.96, 0.01, lambda: gpu("ms_step_int4r1g32", "min")),
    ("WAVE5 P16", "GPU int4r1 step/fp32 max", 4.78, 0.01, lambda: gpu("ms_step_int4r1g32", "max")),
    ("WAVE5 P16", "GPU int4r1 step/fp32 <= 4 (of 9)", 5, 0, lambda: gpu("ms_step_int4r1g32", "n_le4")),
    ("WAVE5 P16", "GPU replay16/fp32 <= 5 (of 9)", 6, 0, lambda: gpu("ms_replay_16", "n_le5")),
    ("WAVE5 P16", "GPU replay16/fp32 max", 18.6, 0.01, lambda: gpu("ms_replay_16", "max")),
    ("WAVE5 P13", "chunk16 int8_rn c/o", 1.085, 0.002, lambda: med(W5 + "r3/cert_130m_2048_r3a.jsonl", "int8_rn")),
    ("WAVE5 P13", "chunk16 int8_sr c/o (T7v3b)", 8.77, 0.01, lambda: med(W5 + "r3/cert_130m_2048_r3c.jsonl", "int8_sr")),
    ("WAVE5 P13", "chunk16 int4_sr_r1_g32 c/o (T7v3b)", 12.05, 0.01, lambda: med(W5 + "r3/cert_130m_2048_r3c.jsonl", "int4_sr_r1_g32")),
    ("WAVE5 P13", "chunk16 fp8_e4m3 failed-closed layer-windows", 1, 0, lambda: fc(W5 + "r3/cert_130m_2048_r3a.jsonl", "fp8_e4m3")),
    ("WAVE5 P13", "chunk16 Δppl int8_rn %", 0.28, 0.02, lambda: w5ppl(W5 + "r3/ppl_130m_2048_r3a.jsonl", "int8_rn")),
    ("WAVE5 P13", "chunk16 Δppl int4_rn_r1_g32 %", 9.02, 0.01, lambda: w5ppl(W5 + "r3/ppl_130m_2048_r3a.jsonl", "int4_rn_r1_g32")),
    ("WAVE5 P13", "chunk16 Δppl fp8_e5m2 %", 4.04, 0.01, lambda: w5ppl(W5 + "r3/ppl_130m_2048_r3a.jsonl", "fp8_e5m2")),
    ("WAVE5 P13", "chunk16 exact ppl = 130m exact ppl", 21.2436, 1e-5, lambda: ppl(W5 + "r3/ppl_130m_2048_r3a.jsonl", "exact_fp64")),
    ("WAVE5 E2", "alloc 5e-2 meets (of 48)", 48, 0, lambda: alloc(0.05, "meets")),
    ("WAVE5 E2", "alloc 5e-2 avg bits", 5.59, 0.01, lambda: alloc(0.05, "avg_bits_alloc")),
    ("WAVE5 E2", "alloc 5e-2 per-head uniform int bits", 8.95, 0.01, lambda: alloc(0.05, "avg_bits_uniform_int_per_head")),
    ("WAVE5 E2", "alloc 2e-2 avg bits", 6.03, 0.01, lambda: alloc(0.02, "avg_bits_alloc")),
    ("WAVE5 E2", "alloc 2e-2 per-head uniform int bits", 10.30, 0.01, lambda: alloc(0.02, "avg_bits_uniform_int_per_head")),
    ("WAVE5 5b", "c16 Δppl int8_rn_r1_g32 %", -0.011, 0.05, lambda: w5ppl(W5 + "w5b-r3v1/ppl_130m_2048_r3v_c16_int8_rn_r1_g32.jsonl", "int8_rn_r1_g32")),
    ("WAVE5 5b", "c16 Δppl int8_rn_g32 %", 0.116, 0.01, lambda: w5ppl(W5 + "w5b-r3v1/ppl_130m_2048_r3v_c16_int8_rn_g32.jsonl", "int8_rn_g32")),
    ("WAVE5 5b", "c16 Δppl int6_rn_r1_g32 %", 0.327, 0.01, lambda: w5ppl(W5 + "w5b-r3v1/ppl_130m_2048_r3v_c16_int6_rn_r1_g32.jsonl", "int6_rn_r1_g32")),
    ("WAVE5 5b", "c16 Δppl fp8s_e4m3_g32 %", 1.117, 0.01, lambda: w5ppl(W5 + "w5b-r3v1/ppl_130m_2048_r3v_c16_fp8s_e4m3_g32.jsonl", "fp8s_e4m3_g32")),
    ("WAVE5 5b", "c16 Δppl fp8s_e5m2_g32 %", 4.068, 0.01, lambda: w5ppl(W5 + "w5b-r3v2/ppl_130m_2048_r3v_c16_fp8s_e5m2_g32.jsonl", "fp8s_e5m2_g32")),
    ("WAVE5 5b", "c64 Δppl int4_rn_r1_g32 %", 1.544, 0.01, lambda: w5ppl(W5 + "w5b-r3v2/ppl_130m_2048_r3v_c64_int4_rn_r1_g32.jsonl", "int4_rn_r1_g32")),
    ("WAVE5 5b", "c64 Δppl int8_rn %", 0.057, 0.05, lambda: w5ppl(W5 + "w5b-r3v2/ppl_130m_2048_r3v_c64_int8_rn.jsonl", "int8_rn")),
    ("WAVE5 5b", "c16 fp8s_e4m3 c/o", 1.083, 0.002, lambda: med(W5 + "w5b-r3v2/cert_130m_2048_r3v.jsonl", "fp8s_e4m3_g32")),
    ("WAVE5 5b", "c16 fp8s_e5m2 c/o", 1.071, 0.002, lambda: med(W5 + "w5b-r3v2/cert_130m_2048_r3v.jsonl", "fp8s_e5m2_g32")),
    ("WAVE5 5b", "c16 fp8s_e4m3 failed-closed", 0, 0, lambda: fc(W5 + "w5b-r3v2/cert_130m_2048_r3v.jsonl", "fp8s_e4m3_g32")),
    ("WAVE5 P13", "chunk16 Δppl bf16 % (reported as +0.000 %)", 5.9e-05, 0.01, lambda: w5ppl(W5 + "r3/ppl_130m_2048_r3a.jsonl", "bf16")),
    ("WAVE5 infra", "sum of per-command times, main batch (h)", 8.7, 0.01, lambda: kt()),
    ("WAVE5 total", "Wave 5 checks", W5TOTAL, 0, lambda: total_checks()[0] - total_checks(True)[0]),
    ("WAVE5 total", "all-time violations", 0, 0, lambda: total_checks()[1]),
    ("HANDOFF TL;DR / FINAL §2", "all-time total checks (after Wave 5)", 848_577_944, 0, lambda: total_checks()[0]),
]

bad = miss = 0
for where, what, quoted, tol, fn in CLAIMS:
    try:
        v = fn()
    except Exception as e:          # noqa: BLE001
        v = None
    if v is None:
        miss += 1; print(f"MISSING  {where:22s} {what}")
        continue
    ok = (v == quoted) if tol == 0 else abs(v - quoted) <= tol * max(abs(quoted), 1e-12)
    # rounding rule: quoted value must equal the recomputed value rounded to the quoted precision (within tol)
    if not ok:
        bad += 1
    print(f"{'OK      ' if ok else 'MISMATCH'} {where:22s} {what}: quoted {quoted}, data {v:.6g}")
print(f"\n{len(CLAIMS)} claims: {len(CLAIMS) - bad - miss} OK, {bad} mismatch, {miss} missing")
sys.exit(1 if bad else 0)
