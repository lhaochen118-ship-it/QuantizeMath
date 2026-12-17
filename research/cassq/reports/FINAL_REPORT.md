# CASS-Q — Final report (execution of the V2 research specification)

Date: 16/12/2026. Branch `research/cassq-v1`. Everything ran on a 4-core CPU with 15 GB RAM and no GPU.

## 0. One-paragraph verdict

The certificates are **valid** everywhere they were tested: **0 violations in 194 993 920 certificate checks**, counted mechanically by `scripts/count_checks.py`
(§2). On the real Mamba2 SSD scan they are **tight for states**: 3.5–4.7× the observed error for deterministic
rounding and ~9× for stochastic rounding. They are **loose for outputs** (46–115×) and **topology-sensitive**
(up to 3× between prefix networks, while the true error is the same). The mathematics of T1/T2 is not new: it is
prefix-product perturbation analysis. The one candidate contribution, the SR certificate, needed four versions.
v1 and v2 blew up to 1e67 and 1e138 (CE-02, CE-03). v3b is a realised-variance Bernstein bound that is valid,
run-time computable, and ≤ 11.2× observed in every synthetic configuration. But close prior art exists
(DAG martingales for SR, arXiv 2411.13601; Bernstein bounds for rounding, 2404.12556), so its novelty is
incremental. Decay-aware bit allocation saves a median 50 % of bits against the strictest uniform baseline, but
only for the prefill→decode final-state handoff. **Pre-registered criteria: 5 PASS (1, 2, 5, 6, 7), 2 FAIL (3, 4).
Of 13 sub-predictions, 9 were correct and 4 wrong.**

## 1. What was built

| Module | Content |
|---|---|
| `cassq/model` | affine summaries (scalar-decay and matrix algebras), 11 synthetic recurrence families, HF Mamba2 adapter (scan capture, fp64 parity ~1e-16, chunk and token leaves, chunked SSD forward with injectable boundary states) |
| `cassq/scan` | scan DAGs: sequential, Kogge–Stone, Sklansky, Brent–Kung, Blelloch, left/right/balanced/random reductions, chunked; optimal-tree DP (T6) |
| `cassq/quant` | INT RN/SR with absmax scales (fp32 rounded up), fp32/bf16/fp16 casts, fail-closed static scales; continuous allocator (KKT bisection = cvxpy = SLSQP) and exact integer branch-and-bound |
| `cassq/bounds` | T1-c node certificate with suffix gains, T2 depth bound, T3 discrepancy, T5 readout, **T7 v3/v3b** |
| `cassq/runtime` | prefill DAG evaluation, decode chain with O(1)-per-step T1-chain and T7 recursions |
| `tests/` | 282 tests (M01–M14, T6, T7), all passing |

## 2. Test cases, positive vs negative

"Check" = one (output, head) comparison of a certificate against the observed error, or one token output for T5.

| group | checks | violations | positive / negative outcome |
|---|---|---|---|
| unit tests (at D5) | 282 tests | 0 failures | positive |
| Wave 1 synthetic, 4 sweeps × 864 configs | 1 098 688 | 0 | validity positive; matrix families negative (cert/obs ~3e7) |
| Wave 2 MAIN 130m (states + readout), current | 145 152 + 33 030 144 | 0 | states positive; readout loose (negative) |
| Wave 2 MAIN 130m, first run (v2 SR, superseded) | 145 152 + 33 030 144 | 0 | — |
| Wave 2 TOPO | 570 240 + 35 389 440 | 0 | topology criterion negative |
| Wave 2 decode | 9 437 184 | 0 | positive (no √T growth) |
| Wave 2 T3 | 4 608 | 0 | positive |
| 370m MAIN (states + readout) | 193 536 + 44 040 192 | 0 | replication positive |
| scale groups g ∈ {64, 32, 16} (130m MAIN) | 5 × (20 736 + 4 718 592) = 23 696 640 | 0 | A2 hypothesis negative (still > 1e-2) |
| 8K tokens (130m, 1 window) | 3 × (19 008 + 4 718 592) = 14 212 800 | 0 | positive (ratios unchanged at 4× length) |
| *subtotal (waves 1–3, as of D5)* | *194 993 920* | *0* | |
| Wave 1 synthetic run 5 (realized defects) | 274 672 | 0 | positive (informative on near-unit chains) |
| Kaggle 780m / 1.3b MAIN + state-only/realized | 154 818 048 | 0 | replication positive (P3) |
| Kaggle 130m alternative setups (6 cert files) | 164 474 496 | 0 | topology and state-only positive; P5 mild miss |
| Kaggle decode 2K realized (incl. T3) | 9 441 792 | 0 | positive (P4) |
| R2 rank-1 certificate (130m, 1 window, all 24 layers, chunks 256/64) | 23 834 880 | 0 | positive |
| Kaggle decode 8K (bound + realized) | 23 595 840 (incl. T3) | 0 | positive (P4) |
| 32K local rerun, 4 layers (bound + realized) | 22 106 784 | 0 | positive (P2) |
| **total (D9)** | **593 540 432** | **0** | |
| Wave 5 + 5b (17/12; `WAVE5_REPORT.md`) | 255 037 512 | 0 | 12 PASS, 6 mildly negative, 1 negative, 0 FAIL over 19 graded cases |
| **total (after Wave 5)** | **848 577 944** | **0** | |
| unit tests (now) | 776 tests | 0 failures | positive |

Pre-registered criteria (D4) vs outcome:

| # | criterion | prediction(s) | outcome | prediction correct? |
|---|---|---|---|---|
| 1 | validity: 0 violations | 0 and 0 | 0 everywhere | ✔ |
| 2 | usefulness: median r ≤ 10 | chunk PASS (3–10) | 3.48 | ✔ |
| | | decode RN FAIL (r ~ √T > 10) | r ≈ 6, flat in t: **PASS** | ✘ (better than predicted) |
| | | T7 keeps r < 10 in both | chunk SR 9.15 (p90 10.2), decode SR 8.16 | ✔ |
| 3 | rel. cert ≤ 1e-2 everywhere at 2K | INT8 chunk PASS | rel cert 0.043 median, 0 % of groups pass | ✘ |
| | | INT4 FAIL | FAIL | ✔ |
| | | bf16 decode PASS | rel cert 0.022 median: FAIL | ✘ |
| 4 | topology < 2× | PASS | up to 2.4× (INT8) and 3.0× (bf16): **FAIL** | ✘ |
| 5 | Δppl: INT8 < 0.1 %, bf16 < 0.1 %, INT4 > 1 % | all three | +0.026 %, +0.001 %, +3.2 % | ✔ ✔ ✔ |
| 6 | allocation saves ≥ 30 % | PASS | median 50 % vs strictest baseline (44/48 ≥ 30 %) | ✔ |
| 7 | 370m reproduces 1–3 | yes | same outcomes as 130m on 1, 2, 3 (including the criterion-3 failure) | ✔ |

## 3. Positive findings
1. Validity holds at scale: 0 violations in ~1.95e8 checks across 9 topologies, 11 synthetic families, 2 real
   models, 8 number formats, chunk and token level.
2. State certificates on Mamba2 are within 3.5× (INT8 RN) to 4.7× (bf16) of the true error, with p90 ≤ 6.7.
3. The decode chain's certificate/observed ratio does not grow with sequence length (r ≈ 6–8 from t = 256 to
   2048).
4. T7 v3b is valid, run-time computable and needs no caps. It tightens the SR certificates from 24.7 (INT8) and
   157 (INT4, tail 1e8) to ~9, and has the lightest decode tail (max 12 vs 195).
5. Prefill/decode consistency (T3) is certified at 4–9× the true discrepancy.
6. Final-state bit allocation over scan nodes saves 50 % (target 1e-2) and 59 % (target 1e-3) of bits against
   the strictest uniform baseline.
7. Quality: INT8 boundary states cost +0.026 % ppl. An INT8 state cache is ~12 % of the bytes of exact replay
   (analytic estimate only).

## 4. Negative findings
1. **No new theorem in T1/T2.** They are prefix-product perturbation analysis (Mathias 1995 likely covers the
   core; full text not read).
2. **T7 novelty is incremental** given arXiv 2411.13601 and 2404.12556.
3. The **output bound is loose** (46–115×), and **INT8 per-row** states cannot meet a 1e-2 relative-state
   target. That target is also a poor proxy for ppl.
4. **Topology sensitivity** of deterministic certificates: up to 3×, with identical true errors.
5. **Matrix / non-normal recurrences:** the certificates are useless (cert/obs up to 5.7e14). The scope is limited
   to scalar/diagonal decays.
6. Allocation helps only the final-state handoff. It is not a prefill speedup, and at 1e-3 fp32 decays make half
   the cases infeasible.
7. **No hardware result:** no low-bit kernel, no GPU timing, no speed claim.
8. The first T7 versions (v1, v2) were wrong in practice (geometric blow-up). This was caught by the synthetic
   sweep, not by a proof.

## 5. Honest acceptance assessment
- **Top venue (NeurIPS/ICML/ICLR main track): low, ~5–10 %.** The theory is classical or incremental, there are
  no kernels or speedups, and one model family was tested on CPU.
- **Workshop (efficient ML / numerical methods for ML): reasonable, ~40–60 %,** as "certified bounded
  prefill/decode consistency for SSM state caches, with a run-time SR certificate".
- **Numerical-analysis venue (SISC/IMA JNA): possible only after** the full-text prior-art reads (Mathias 1995;
  arXiv 2411.13601). It would need T7 v3b to be shown genuinely distinct, plus the lower-bound/tightness theorem
  (NEXT_RUNS C2).
- What would most raise the odds: NEXT_RUNS A3 (vLLM replay vs certified INT8 cache on GPU: memory and latency),
  A2 (finer scale groups meeting 1e-2), C4 (a tight output bound), and C2 (tightness).

## 6. Paper outline (if pursued; workshop version)
1. Problem: prefill/decode inconsistency in SSM serving (vLLM RFC #55524); exact replay costs ~2× memory.
2. Background: affine scans; the node-defect decomposition (credited to prefix-product analysis).
3. Certificates: T1-c with suffix gains; T3 consistency; T7 v3b (run-time SR certificate, predictable scales,
   realised-variance Bernstein bound). CE-02/CE-03 explain why caps fail.
4. Experiments: Wave 1 validity/tightness; Mamba2 130m/370m state, decode and readout certificates; topology;
   ppl; allocation for the handoff.
5. Limitations: everything in §4. No hardware.

**Plan update after D7–D9 (recommended framing).** "Run-time certificates for quantized SSM state caches", positioned
*on top of* existing schemes rather than as a new quantizer:
- (a) certificates (T1-c, T1-chain, T7 v3b, realized-defect R1) that are valid for any scan topology: 593.5 M checks,
  0 violations, on Mamba2 130m → 1.3b and 2K → 32K;
- (b) certified versions of the state-cache schemes practitioners use: per-row / g32 INT8, bf16, SR, and Q-Mamba-style
  decoupled (rank-1) scales (Lemma R2; int4_r1_g32 Δppl +0.26–0.58 % on 3 sizes);
- (c) certified prefill/decode consistency (T3) as an alternative to exact replay. Here, the next experiment is R3: the
  ReplaySSM regime with a low-precision checkpoint plus a short replay buffer.
Missing for a full paper: a fused kernel or vLLM numbers (A3), a tightness theorem (C2), other scan models (B4),
the Q-Mamba DSQ formula as a baseline (R2g), and the readout bound (C4). Workshop-ready now; main-track needs A3 + C2
at minimum.

## 7. Replication and scale runs

**370m (2 windows × 2048, 48 layers × 32 heads), chunk 256, sequential.**

| quant | state checks / viol. | cert/obs | r median | rel cert median | rel obs median | y-bound/obs | frac ≤ 1e-2 |
|---|---|---|---|---|---|---|---|
| int8_rn | 27 648 / 0 | 3.48 | 3.48 | 0.041 | 0.012 | 44.4 | 0 |
| int4_rn | 27 648 / 0 | 3.59 | 3.65 | 0.75 | 0.21 | 50.1 | 0 |
| int8_sr (T7 v3b) | 27 648 / 0 | 8.82 | 8.94 | 0.15 | 0.017 | 108 | 0 |
| bf16 | 27 648 / 0 | 4.72 | 4.67 | 0.0078 | 0.0017 | 58.7 | 0.85 |
| fp16 | 27 648 / 0 | 4.74 | 4.68 | 0.00098 | 0.00021 | 58.3 | 1.00 |

These match 130m to two digits (int6_rn and int4_sr are in RESULTS_SUMMARY). Criterion 7: PASS.

**8K tokens (130m, 1 window, 32 chunks):** int8_rn cert/obs 3.49 and rel cert 0.044; int8_sr 9.03; bf16 4.74,
frac 0.78. No degradation with 4× length.

**Scale groups (A2, 130m MAIN):** the median rel cert of INT8 is 0.043 (g = 128), 0.036 (64), 0.030 (32) and
0.024 (16). frac ≤ 1e-2 = 0 for all g. The INT8 group-size hypothesis is **rejected**. The observed error at
g = 16 (0.0067) would meet the target, but the certificate (3.6×) does not.

**Engineering findings during the runs:**
- The framework's chunked scan casts to fp32 inside an fp64 model (1.2e-6 relative effect on captured inputs).
- The fp64 capture first needed ~9–14 GB because B and C were materialised per head and the framework reference
  scan builds an (l, l, h, n) tensor. Stride-0 views plus a lean capture (our fp64 SSD) cut the peak to
  ~4.4–7.4 GB. Two OOM kills happened before this fix (370m and 8K, first attempts); both were re-run.

## 8. Re-grading under the new verdict scale (D6, 16/12/2026; user rule: FAIL only when clearly bad)

| # | old verdict | code review | alternative setup tried | new verdict |
|---|---|---|---|---|
| 3 (INT8 ≤ 1e-2) | FAIL | no bug; certificate double-counts nearly idempotent leaf + node quantization | state-only scope + realized defects: INT8 g32 meets 1e-2 for 71–100 % of heads, bf16 100 % (3-layer diagnostic; full run in Kaggle `cassq-setups`) | **PARTIAL** (PASS in the realized setup) |
| 4 (topology < 2×) | FAIL | no bug; worst-case terms from intermediate nodes add almost no real error | state-only scope: Kogge–Stone vs sequential 1.04× | **PASS** (state-only) / PARTIAL (all-nodes worst case) |
| A2 (scale groups) | FAIL | no bug; absmax ~ sqrt(2 ln g) explains the slow gain | realized defects: g = 32 meets the target | **PARTIAL → PASS (realized)** |
| T7 v1/v2 | FAIL | not a bug: caps compound geometrically | v3, v3b | stays FAIL (superseded by v3b, PASS) |
| matrix families | negative | not a bug: H and κ norm products | — (O1 queued) | FAIL for this scope |

Updated summary: **criteria 1, 2, 4, 5, 6, 7 PASS; 3 PARTIAL**. A new candidate tool was found while
re-examining: the realized-defect certificate (R1 in HANDOFF §3), with an explicit caveat that it is near-trivial
when decays vanish.


## 9. Kaggle batch, R2 and self-audit (16/12/2026; details in `KAGGLE_BATCH_REPORT.md`, DECISION_LOG D7–D8)
- Checks: 547 837 808 in total, **0 violations** (the Kaggle runs add 352 569 216).
- Predictions: P1 PASS, P3 PASS (780m/1.3b within 6 % of 130m: int8_rn 3.48 = 3.48, SR 8.56–8.77 vs 9.05, bf16 4.71–4.72 vs 4.74), P4 PASS (decode realized 2.0–2.4× tighter, flat),
  P5 MISS (mild: INT8 g32 frac(1e-2) 0.52–0.66 < 0.7), P6 MOSTLY PASS, P7 MIXED (certificate overhead +39–55 %
  unfused). P2 PASS (32K, 4 layers, after an OOM fix; D9). R2 replicates on 370m (+0.26 %) and 780m (+0.29 %).
- New positive result: R2 rank-1 scales, int4 Δppl +0.58 % (per-row +3.23 %), certified. Negative for novelty: the scheme
  is Q-Mamba DSQ (prior art, missed before D8). Column scales alone: mildly negative (no bug).
- Self-audit D8 found 13 errors (bookkeeping, a stale handoff, a missed prior-art paper, a wrong overhead figure, and a
  3e-14-size rigor gap in the RN bound) and fixed them all. No earlier verdict changes.
- Acceptance odds: unchanged (top venue about 5–10 %, workshop about 40–60 %). The best framing is now "certificates for
  existing state-cache schemes (DSQ scales, low-precision checkpoint + replay as in ReplaySSM)".


## 10. Wave 5 (17/12/2026; details in `WAVE5_REPORT.md`, DECISION_LOG D12)
- **What changed in the case for a paper.**
  - The periodic-checkpoint regime (R3; Nemotron 3 Ultra-style, not ReplaySSM's scheme — PRIOR_ART_AUDIT §9) now has
    a clean, certified operating point: INT8 rank-1 g32 checkpoints every 16
    tokens give Δppl −0.011 % (130m), and the certificate is at 1.08× the observed error.
  - INT8-r1-g32 meets the pre-registered rel ≤ 1e-2 target for 88 % of heads (P5 closed).
  - The 1.3b ppl result completes the size sweep: int4-r1-g32 +0.24 %.
  - O1 is resolved for deterministic certificates (H_mode = best: matrix families 3.1e7 → 108).
  - C4 is closed as a tightness statement rather than a new bound.
- **Still missing for main track:** a fused kernel or vLLM numbers (A3 / W6-7, W6-8), C2, B4, and R2g. The unfused GPU
  numbers (int4-r1 step 4–4.8× fp32; 16-token replay 1.9–4.5× at batch ≥ 8) are not a latency claim.
- **Updated framing for §6 (c):** "certified low-precision checkpoints". The compounding of requantization error,
  FP8-e4m3 being worse and SR helping are already reported (Nemotron 3 Super/Ultra, ReplaySSM). What we add is the
  certificate, plus the observation that the quantizer choice decides the cost (per-row INT8 +0.28 % vs rank-1 INT8
  −0.01 % at the same checkpoint frequency). Whether that observation is new is unchecked (W6-12).
- **Odds:** unchanged for top venue (~5–10 %; still no kernel). Workshop odds rise somewhat (~50–65 %), because the
  checkpoint result gives the paper one concrete practical recommendation. These are subjective estimates.
