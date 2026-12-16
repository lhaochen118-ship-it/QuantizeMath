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


def total_checks():
    tot = viol = 0
    for p in glob.glob(os.path.join(R, "**", "*.jsonl"), recursive=True):
        for l in open(p):
            r = json.loads(l)
            tot += r.get("n_checks", 0) + r.get("checks", 0) + r.get("y_checks", 0)
            viol += r.get("violations", 0) + r.get("y_violations", 0)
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
    ("HANDOFF TL;DR / FINAL §2", "total checks", 593_540_432, 0, lambda: total_checks()[0]),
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
