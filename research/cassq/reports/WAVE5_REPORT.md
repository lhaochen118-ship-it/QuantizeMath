# CASS-Q Wave 5 report (17/12/2026)

Wave 5 ran every NEXT_RUNS item that needed only compute or code: R2b–f, R3a–c, B1 (all 24 layers), B6, A4, E2 and
R2e/R3b, plus a round of variations for the mildly negative R3a result (Wave 5b). Predictions P8–P17 were written in
`NEXT_RUNS.md` before the results came in. P17 is the one exception: one A4 smoke configuration had already been seen.
Every number in this file is re-derived from the raw files by `scripts/verify_claims.py` (claims "WAVE5 …").

Infrastructure: 11 + 2 Kaggle CPU/GPU kernels over 4 accounts, with 2–4 processes per kernel (runner `par`). A4 and E2
ran locally at the same time. The main batch took 92 min of wall-clock time
(first push to the last kernel finishing). The per-command wall times in the `progress.log` files sum to 8.7 h,
so parallelism gave about a 5.7× wall-clock saving (processes run with fewer threads each, so this is not a pure
speed-up of one command).

Raw data: `runs/kaggle/w5/<job>/` (Kaggle) and `runs/wave5/` (local). The commands are in `REPRODUCE.md` §Wave 5.

## Summary: positive vs negative

| id | item | result | grade |
|---|---|---|---|
| P8 | R2f: INT8 rank-1 g32, state-only + realized, 130m MAIN | frac(rel cert ≤ 1e-2) = **0.88** (int8_rn_r1: 0.84; per-row g32 earlier: 0.59) | **PASS** (closes the P5 miss) |
| P9 | R2b: decode 8K, int4_rn_r1_g32 realized | 0 / 4 718 592 violations; r 2.60 (t = 1024) → 2.10 (t = 8192); int8_rn_r1_g32 3.06 → 2.88 | **PASS** |
| P10 | R2c: rank-1 SR (`int4_sr_r1_g32`, T7 v3b) | 0 violations (MAIN, decode 8K, chunk 16); cert/obs 11.88 (MAIN), r 9.92 → 10.65 (8K); Δppl +1.02 % | **PASS** |
| P11 | R2d: power-of-two c_n / lagged c_n | Δppl +0.57 % (pow2, same as r1 +0.58 %) / +1.18 % (lag) | **PASS** |
| P12 | R2a on 1.3b | int4_rn_r1_g32 **+0.24 %**, int8_rn_r1 +0.007 %, per-row int4 +1.51 %, int4_g32 +0.96 % | **PASS** |
| P13 | R3a/c: checkpoints every 16 tokens | certificates valid (0 violations; INT8 cert/obs 1.085; SR T7 v3b 8.77 / 12.05). ppl: INT8 **+0.28 %** (predicted ≤ 0.05 %), bf16 +0.000 %, int4-r1 +9.0 %, FP8-e5m2 +4.0 %, FP8-e4m3 **failed closed** (range) | **PARTIAL** → variations in Wave 5b |
| P14 | B6: MAIN windows 4–7 | 0 violations; every median within 0.4 % of windows 0–3 | **PASS** |
| P15 | B1: 32K on the remaining 20 layers | 0 / 110 533 920 violations; INT8 cert/obs 3.48–3.50 in every layer group | **PASS** |
| P16 | R2e/R3b: T4 GPU (PyTorch level, unfused) | int4-r1-g32 step 3.96–4.78× the fp32 step (≤ 4× in 5/9 shapes); 16-token replay ≤ 5× in 6/9 (batch 1: 13.8–18.6×, launch-bound); state bytes 0.172× fp32 | **PARTIAL** (mild miss) |
| P17 | A4: H_mode = best | matrix/random median cert/obs **3.12e7 → 108**, contractive 87 → 31.6, nonnormal (T = 16, fp32) 80.8 → 32.5; scalar families unchanged (best/apriori ≤ 1.000); 0 violations | **PASS** |
| E2 | ppl-aware allocation target | at rel 5e-2: 48/48 layer-windows meet the target with 5.59 avg bits vs 8.95 per-head uniform (−38 %); at 2e-2: 6.03 vs 10.30 | **PARTIAL**: savings shown; end-to-end ppl of the allocated bits not yet measured |

Count: 8 PASS, 3 PARTIAL, 0 FAIL among the 11 graded items of the main batch. Certificate validity: 0 violations in every Wave 5 run
(totals in §6).

## 1. R2 (rank-1 two-sided scales) — what changed
- **P5 is closed by R2.** In the setting where P5 missed (state-only + realized defects), the certified relative state
  error is ≤ 1e-2 for 88 % of heads with INT8-r1-g32 (median rel cert 0.0035), against 59 % with per-row g32. INT6-r1-g32
  has a median rel cert of 0.0144, so its frac is 0.00. INT4 cannot reach 1e-2 (0.064).
- **1.3b replicates the 370m/780m pattern.** int4-r1-g32 gives +0.24 % (per-row INT4 +1.51 %). The ratio of per-row INT4 Δppl
  to int4-r1-g32 Δppl is 5.6× (130m), 9.9× (370m), 6.6× (780m), 6.3× (1.3b): it does not trend with size. R2 remains prior art as a scheme
  (Q-Mamba DSQ). The new part is only the certificate (Lemmas R2 and R2c).
- **Power-of-two column scales cost nothing** (+0.57 % vs +0.58 %), and they make the divide/multiply exact. That is a
  hardware-friendly variant; prior art is the general practice of power-of-two (shift) scales, e.g. the OCP MX formats.
- **Lagged (static) column scales** taken from the previous chunk double the error (median rel cert 0.136 vs 0.064) and
  cost +1.18 % ppl. They are usable, but not free.
- **SR with rank-1 scales** costs +1.02 % ppl (RN: +0.58 %). It is still 3× better than SR with per-group scales
  (+2.98 %). It is certified by T7 v3b at ~12× observed (Lemma R2c).
- **The state-only scope helps INT4 more than INT8** (130m, chunk 256): int4-r1-g32 +0.39 % (all nodes: +0.58 %), per-row
  int4 +2.65 % (all nodes: +3.23 %), int8 +0.016 %.

## 2. R3 (periodic quantized checkpoints every 16 tokens)
**Naming correction (prior-art check after the runs, PRIOR_ART_AUDIT §9).** This setting quantizes the checkpoint that
drives the recurrence. That is the periodic-checkpointing regime explored in the Nemotron 3 Ultra report
(arXiv 2606.15007). It is not ReplaySSM's scheme, which keeps the recurrence in high precision and quantizes only a
read copy. The effects below (compounding with frequency, FP8-e4m3 worse, SR helps) are **already reported there**. What
is ours is the certificate and the rank-1 observation, whose novelty is unchecked.

- **Certificates stay tight** at 8× more checkpoints: INT8 cert/obs 1.085, and bf16 1.084 with realized defects. T7 v3b
  certifies SR checkpoints at 8.8× (INT8) and 12× (INT4-r1).
- **Quality degrades with checkpoint frequency, because the requantization error compounds.** INT8 costs +0.28 % at
  chunk 16 against +0.016 % at chunk 256; int4-r1-g32 costs +9.0 % against +0.39 %. bf16 checkpoints are free
  (+0.000 %).
- **Plain FP8-e4m3 failed closed.** One layer-window of the certificate run and the ppl run hit a state entry above 448.
  This is the intended behaviour. torch would have silently saturated it, which is why the explicit range check was added
  (D12 item 8). FP8-e5m2 has the range, but its 2-bit mantissa costs +4.0 %.
- Variations (Wave 5b): power-of-two-scaled FP8 per 32 entries (= the OCP MXFP8 layout), INT8 g32 / r1 at chunk 16,
  and sparser checkpoints (chunk 64). See §7.

## 3. A4 (a posteriori incoming-state bound)
H_mode = best replaces the a priori ‖h‖ bound, a norm product that explodes for matrix recurrences, by ‖ĥ‖ + cert from
the implemented prefix state. For matrix families this removes the 1e7 looseness: median cert/obs 108 on random
matrices. For scalar decays it changes nothing, as expected (the a priori bound is already exact there). The nonnormal
family at T = 64 overflows even fp32 (states > 3.4e38). This is a property of the family, not a bug: every quantizer
fails closed. At T = 8 and T = 16 it behaves like the others. Status of O1: **resolved for the deterministic
certificate**. H_mode = best is not yet defined for T7 (SR), because the incoming bound would depend on the realized SR
noise. Queued as A4-SR.

## 4. C4 (readout bound): a tightness argument instead of a new bound
The measured y-bound/obs of ~46× (Wave 2) factors into the state cert/obs (~3.5) times ‖C_t‖‖Δh‖_F / ‖Δh C_t‖ (≈ √N/…
for unstructured Δh). Given only a norm certificate ‖Δh‖_F ≤ c, the bound c·‖C_t‖·e^{cum} is **attained** by the
rank-1 error Δh = c·v C_tᵀ/‖C_t‖. So no readout bound that uses only the state certificate can be tighter in the worst
case. Closing the gap needs direction information about Δh, and in the worst case that needs memory comparable to the
state itself. Status: C4 is closed as "tight given norm-only information". A per-column certificate cannot help either:
by Cauchy–Schwarz the triangle inequality over columns is never better. A realized readout check (computing Δy against
an fp32 shadow) is possible, but it is not a certificate without an exact state.

## 5. GPU (T4, PyTorch-level micro-benchmark, not a fused kernel)
int4-r1-g32 state: 17.2 % of the fp32 bytes (4-bit values, an fp32 scale per (p, 32-group), fp32 c_n). One decode step
takes 3.96–4.78× the fp32 in-place step, and 5.3–6.8× with the realized-defect certificate. An unfused PyTorch
dequantize/requantize is expected to be slower than an in-place fp32 update. A fused kernel is needed for any latency
claim (not done). Exact replay of 16 tokens costs 1.85–4.5× one fp32 step at batch ≥ 8 and 13.8–18.6× at batch 1
(launch-bound). Replay of 255 tokens costs 19–45×.

## 6. Validity totals
Wave 5 adds the checks counted by `verify_claims.py` ("WAVE5 total"), all with 0 violations. This includes the second
(H_mode = best) certificate per synthetic check.

## 7. Wave 5b (R3a variations; predictions P13v written before the runs)
Δppl is measured against the exact fp64 ppl of the same 16 windows (`r3/ppl_130m_2048_r3a.jsonl`). Scope is
state-only.

| config | checkpoint every | Δppl | prediction | grade |
|---|---|---|---|---|
| int8_rn_r1_g32 | 16 tokens | **−0.011 %** | ≤ +0.05 % | PASS |
| int8_rn_g32 | 16 | +0.116 % | ≤ +0.10 % | mild miss |
| int6_rn_r1_g32 | 16 | +0.327 % | ≤ +0.30 % | mild miss |
| fp8s_e4m3_g32 (MXFP8 layout) | 16 | +1.117 %, never fails closed | ≤ +1 % | mild miss |
| fp8s_e5m2_g32 | 16 | +4.068 % | ≤ +2 % | miss |
| int4_rn_r1_g32 | 64 | +1.544 % | ≤ +2 % | PASS |
| int8_rn | 64 | +0.057 % | ≤ +0.10 % | PASS |

Certificates at chunk 16 (realized, state-only): 0 violations for every new quantizer; cert/obs 1.071–1.083; no
fail-closed event with scaled FP8.

**Finding.** Frequent requantization (periodic quantized checkpoints, Nemotron 3 Ultra-style) amplifies per-row INT8 error 17× (+0.016 % at chunk
256 → +0.28 % at chunk 16). Rank-1 scales remove it completely at INT8 (−0.011 %, within window noise). (The compounding itself is
prior art: Nemotron 3 Super/Ultra, ReplaySSM.) So R3a moves
from PARTIAL to **PASS in the rank-1 setup**: INT8-r1-g32 checkpoints every 16 tokens are free in quality and carry a
certificate at 1.08× the observed error. Scaled FP8-e4m3 is usable (+1.1 %), but worse than INT8-r1. FP8-e5m2 is
limited by its 2-bit mantissa, not by its range (scaling changed nothing: +4.04 % → +4.07 %).

Wave 5 + 5b totals: 11 main items, plus 7 Wave 5b ppl rows, plus the Wave 5b certificate check (P13v-d, PASS), for
19 graded test cases. Result: **12 positive (PASS), 6 mildly negative (PARTIAL or mild miss), 1 negative
(fp8s_e5m2: +4.07 % against a ≤ +2 % prediction), 0 FAIL**. No case is bad enough to FAIL a direction (rule 13).
After the variation, P13 itself is positive in the rank-1 setup.
