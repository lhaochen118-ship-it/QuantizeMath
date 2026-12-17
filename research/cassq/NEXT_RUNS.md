# CASS-Q — queue of directions for the next batch (run them all at once, without stopping to ask)

Each item lists: the hypothesis, why it is worth testing, the exact procedure, the kill/success criterion, and the
cost. Items come from things observed while running Waves 0–2 (see reports/), and are ordered by expected value.

## Status of every item (updated in D12 / Wave 5; the detailed text below is kept for history)
| item | status |
|---|---|
| A1 run-time T7 caps | DONE (T7 v3/v3b) |
| A1' full-text check vs 2411.13601 / 2404.12556 | DONE (PRIOR_ART_AUDIT §6: incremental but defensible); Pinelis page check (O4) still OPEN |
| A2 finer INT8 groups | worst-case defects: did not reach the target. Realized + state-only: PARTIAL (frac 0.52–0.66 on MAIN) |
| A2' column scales | DONE: mildly negative (D7). Variation R2 (rank-1) is positive but prior art (Q-Mamba DSQ); R2f (Wave 5) closes P5: frac 0.88 |
| A3 GPU replay vs cache | PARTIAL: PyTorch micro-benchmarks (P7, P16 in Wave 5); vLLM comparison and a fused kernel OPEN |
| A4 matrix families with H_mode best | DONE (Wave 5, P17 PASS: random 3.1e7 → 108); A4-SR (H_mode best for T7) OPEN |
| B1 32K | DONE on all 24 layers (P2 + Wave 5 P15: 0 / 110.5M violations, INT8 3.48–3.50) |
| B2 streamed / lean capture | DONE (lean capture + stride-0 B/C) |
| B3 780m / 1.3b | DONE (P3 PASS) |
| B4 other scan models | OPEN |
| B5 ppl 370m | DONE (P6) |
| B6 MAIN at 8 windows | DONE (Wave 5, P14 PASS: within 0.4 %) |
| C1 Mathias 1995 | OPEN (full text not accessible) |
| C2 lower-bound family | OPEN |
| C3 Freedman/Bernstein T7 | DONE as T7 v3b |
| C4 readout bound | CLOSED: the norm-only bound is attained (WAVE5_REPORT §4) |
| E1 topology-robust certificate | DONE via state-only scope (spread ≤ 1.05×) |
| E2 ppl-aware target | PARTIAL (Wave 5: 5.59 vs 8.95 bits at rel 5e-2); E2b end-to-end ppl of the allocation OPEN |
| E3 decode 8K (bound + realized) | DONE (P4, P9, P10 PASS); 32K decode OPEN |
| E4 Kaggle batch | DONE except vLLM |
| R2a–g, R3a–c | R2a–f DONE (Wave 5); R3a/R3c DONE (PASS with rank-1 INT8: −0.011 %); R3b DONE (P16); R2g (Q-Mamba exact DSQ baseline) OPEN |

## A. Directions that most affect whether a paper exists

### A1. Run-time T7 caps (open item O3). **DONE this batch: T7 v3/v3b (no caps at all, run-time).**
Kept below for the record. Its follow-up is A1' (next item).

### A1'. Full-text check of T7 v3b against arXiv 2411.13601 and 2404.12556 (new, top priority)
- Decide whether "predictable realised quantization scales + Hilbert-space suffix-weighted increments +
  realised-variance supermartingale" is new. If 2411.13601 already has predictable-variance bounds on DAGs, drop
  the novelty claim and keep T7 v3b only as a tool.
- Also verify the Pinelis step inequality at page level (O4).

### A1 (original text)
- **Hypothesis.** The T7 v2 stopped-martingale caps can be computed from implemented values alone (ĥ plus a
  certified bound on |ĥ − h|), without the exact fp64 reference, and stay within 2× of the shadow-mode caps.
- **Why.** Shadow-mode caps use exact values, so today T7 is an *analysis* tool, not a deployable certificate.
  A run-time T7 is the only candidate contribution that is not classical (see PRIOR_ART_AUDIT §3).
- **Procedure.** Replace `hn_ex` in `runtime/decode.py` and `ex` in `bounds/local_defect.sr_caps` with
  |ĥ| + (det + z·√V). This is a fixed-point bound and needs one extra union bound. Re-prove it in PROOF_LEDGER as
  T7-rt. Rerun M09/M10 and decode at 2048 and 8192.
- **Success:** 0 violations, and r(T7-rt)/r(T7-shadow) ≤ 2. **Kill:** the ratio exceeds 10 or the proof needs
  exact values.
- **Cost:** about 1 day of math and 1 h of CPU.

### A2. Finer INT8 scale groups to reach the 1e-2 certified-relative target
- **Observation (Wave 2).** Per-row (N = 128) INT8 RN chunk states give certified relative error ~4e-2, so the
  pre-registered criterion 3 fails. The certificate is only 3–5× the observed error, so the failure is mostly
  *real* error, not looseness.
- **Hypothesis.** Groups of 32 or 16 along N, or per-(P, N-block) scales as in LoReS, bring rel_cert ≤ 1e-2 at
  INT8 for at least 90 % of heads, at +6 % / +12 % scale overhead.
- **Procedure.** Add a `group` parameter to `IntQuantizer` (scale per g contiguous elements; the bound becomes
  Σ_groups). Sweep g ∈ {128, 64, 32, 16} in the `cert` MAIN setting.
- **Success:** a frac_heads ≥ 0.9 configuration with total bits/elt ≤ 9.
- **Outcome (run this batch, `cert_130m_2048_groups.jsonl`): FAIL.** Median rel cert at g = 128/64/32/16 is
  0.043/0.036/0.030/0.024, and frac_heads = 0 for every g. The observed error at g = 16 is 0.0067 (median), but
  the certificate is still 3.6× that. The gain in g is only ~g^0.3, not g^0.5: absmax scales of small groups
  remain dominated by outliers.
- **New A2'.** Scale along the *value* axis P (one scale per (p, all n), as in LoReS) instead of along N. Or try
  per-head static scales calibrated on the decay-weighted absmax. Or relax the target to the ppl-relevant one: the
  INT8 g128 state error of 1.2 % costs only +0.026 % ppl.

### A3. Certified vs exact replay: a memory/latency table on GPU (Kaggle)
- **Why.** The spec's Wave 4 gate. This project has no low-bit scan kernel, so only an analytic memory account
  exists (reports/WAVE3_4_STATUS.md).
- **Procedure.** On a Kaggle T4/P100, run vLLM ≥ 0.2x with Mamba2-370m/1.3b and `mamba_ssm_cache_dtype` ∈
  {float32, bfloat16}, with exact replay on and off. Log per-step decode latency, cache bytes, and
  prefill/decode state mismatch. Compare with the CASS-Q certificate for an INT8 boundary cache.
- **Success:** INT8 + certificate costs < 50 % of the replay bytes, with a certificate ≤ 1e-2 relative.
- **Risk:** vLLM install time on Kaggle; Mamba2 kernels need a GPU with sm ≥ 7.0 (T4 is fine).

### A4. Tighter a priori state bound for matrix families (open item O1)
- **Observation (Wave 1).** For nonnormal / matrix recurrences, cert/obs has a median ~1e7, because ‖A‖-products
  overestimate ‖prefix(A)‖ and the a priori H uses norm products.
- **Hypothesis.** H_mode="best" (a posteriori ‖ĥ‖ + cert) plus κ computed from actual suffix *products* (already
  done) brings cert/obs to ≤ 1e3.
- **Procedure.** `run_synthetic.py --hmode best` (flag to be added). Compare with the run2 matrix rows.
- **Success:** median cert/obs ≤ 1e3 on nonnormal, with 0 violations.

## B. Scaling and replication (pure compute, batchable)

| ID | Run | Command / notes | Est. cost |
|---|---|---|---|
| B1 | 32K-token chunk-level cert, 130m | `cert --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --quants int8_rn,bf16`. CPU RAM needed for 2048 tokens is ~9 GB (fp64 HF reference forward), so 32K needs a Kaggle CPU session (30 GB) or a streamed capture (B2) | Kaggle CPU 2–4 h |
| B2 | Streamed per-layer capture | rewrite `eval/fp64_reference.capture_layers` to hook one layer at a time (forward to layer l, then free). Cuts peak RAM about 24×; prerequisite for B1 and 1.3b | 0.5 day |
| B3 | Mamba2-780m / 1.3b replication of criteria 1–3 | after B2; `--size 780m` / `1.3b` | CPU 2–6 h each |
| B4 | Other SSM-scan models (Mamba-1 selective scan with diagonal A, RWKV-6/7, GLA with diagonal gates) | needs an adapter like `model/mamba2_adapter.py`. The diagonal-decay algebra is already in `affine_summary.ScalarDecayAlgebra` (per-channel extension needed) | 1 day per model |
| B5 | ppl for 370m and token-level state configs (`tok_bf16`, `tok_int8_rn`) | `ppl --size 370m --windows 8 --ppl_cfgs exact_fp64,int8_rn,int4_rn,bf16` | CPU ~2 h |
| B6 | Wave 2 MAIN at 8 windows instead of 4 (tighter percentiles) | same as MAIN with `--windows 8` | CPU 25 min |

## C. Theory items

- **C1.** Mathias (1995) full text. Required before any statement about T1/T2 novelty. Get it via a library
  proxy or interlibrary loan, and check whether Mathias has the exact per-node expansion and topology-dependent
  constants.
- **C2.** A lower-bound family. Construct an adversarial rounding sequence showing the T1-c certificate is tight
  up to a factor ≤ 2 for sequential and balanced trees. This would make "the certificate is near-optimal" a
  theorem rather than an observation.
- **C3.** T7 with Freedman/Bernstein (variance-adaptive) instead of Azuma–Pinelis. The expected gain is √(log)
  factors, which matters only if A1 succeeds.
- **C4.** A readout bound (T5) that avoids the ‖C‖·exp(cum) product per token. The measured y-bound/obs is ~46×
  (median). Use the actual chunk-local output operator norm instead of the factorised bound.

## E. New directions found in this batch
- **E1. A topology-robust deterministic certificate.** Certificates differ by up to 3× across prefix networks
  while true errors are identical. Try a "correlated-error" bound that treats the rounding at successive
  Kogge–Stone levels of the same leaf jointly, or just use T7 v3b, which already varies only 1.3×.
- **E2. ppl-aware target.** Calibrate which certified relative state error corresponds to Δppl < 0.1 %. Wave 2
  suggests ~5e-2 is harmless. Then re-run the allocation with that target.
- **E3. Decode at 8K/32K with T7 v3b** (r was flat up to 2048; confirm it at longer contexts). Needs the
  memory-light capture, which now exists (B/C expand views + lean capture: 130m/2048 dropped from ~9 GB to
  ~4.4 GB peak).
- **E4. Kaggle batch.** 1.3b/2.7b models, 32K contexts, and the vLLM replay comparison (A3). These are the only
  items that need more compute than this 15 GB CPU host. Run them all in one Kaggle batch.

## D. Already run, with outcomes (so they are not re-queued)

See reports/WAVE1_REPORT.md and reports/WAVE2_REPORT.md. Topology robustness, INT8/INT4/bf16/fp16 certificates
at 2048, decode chain, ppl at 2048 (130m), integer and continuous allocation, and 370m MAIN are done.

## R2: rank-1 scales (added after D7; run in the next batch)
- R2a: ppl 370m/780m/1.3b, 2048 × 8: `--ppl_cfgs exact_fp64,int4_rn,int4_rn_g32,int4_rn_r1,int4_rn_r1_g32,int8_rn_r1,int6_rn_r1`.
- R2b: decode 8K with `int4_rn_r1_g32` and `--defect realized`: does r(t) stay flat?
- R2c: SR variant `int4_sr_r1` (implement sr_var = Σ p(1−p) s² c_n², sr_max = max s c_n max(p, 1−p)) and T7 v3b.
- R2d: power-of-two c_n (shift-only dequant) and c_n from a calibration window (static), with a fail-closed check.
- R2e: GPU cost of r1 dequant in `scripts/gpu_cache_bench.py` (one extra broadcast multiply).
- R2f: MAIN setting (4 windows, all layers, state-only + realized) for `int8_rn_r1,int8_rn_r1_g32,int4_rn_r1_g32`: does frac(1e-2) reach the
  P5 target of 0.7 that int8_rn_g32 missed (0.52–0.66)?
- R2g (prior art, D8): read the Q-Mamba PDF body (fetch failed, > 10 MB) and implement its exact DSQ formula as a baseline next to R2.
  R2 is presented only as a *certified* DSQ-style quantizer.

## R3: certified replay / low-precision checkpoint (from ReplaySSM, arXiv 2610.13778; added in D8)
- R3a (Wave 5 note: what was run is periodic quantized checkpoints, not this; see PRIOR_ART_AUDIT §9 and W6-13): certify ReplaySSM-style state = γ·S_ckpt + Σ γ v kᵀ with an INT8/FP8 checkpoint and an L = 16 fp32 buffer. The T1-chain
  bound with a single checkpoint defect is ‖Π a‖·defect(ckpt) + buffer fp-error. Measure cert/obs and ppl on 130m and 370m.
- R3b: GPU bench with L = 16 replay (vs our 255-token replay) in `scripts/gpu_cache_bench.py`.
- R3c: compare with their "independent errors" analysis: does T7 v3b with SR checkpoints give a rigorous version?

## Wave 5 (17/12/2026): batch launched for R2b–f, R3a–c, B1 (all 24 layers), B6, A4, R2e/R3b
Predictions were written **before** any Wave 5 result, except P17: one smoke configuration of A4
(matrix/random/sequential/fp16, T = 64) had already been seen (median cert/obs 1.6e7 → 81).
| id | item | prediction (PASS criterion) |
|---|---|---|
| P8 | R2f | `int8_rn_r1_g32`, state-only + realized, 130m MAIN: frac_heads(rel cert ≤ 1e-2) ≥ 0.7 (int8_rn_g32 gave 0.59) |
| P9 | R2b | decode 8K realized, `int4_rn_r1_g32`: 0 violations; median r_head at 8192 ≤ 1.5 × the value at 1024 (flat) |
| P10 | R2c | `int4_sr_r1_g32` with T7 v3b: 0 violations, median cert/obs ≤ 15; Δppl(130m) ≤ +1.5 % |
| P11 | R2d | Δppl(130m): `int4_rn_r1p2_g32` ≤ +0.9 % (r1_g32: +0.58 %), `int4_rn_r1lag_g32` ≤ +1.6 % |
| P12 | R2a | 1.3b: Δppl(`int4_rn_r1_g32`) ≤ +0.5 % while per-row `int4_rn` ≥ +1.5 % |
| P13 | R3a/c | checkpoints every 16 tokens (state-only, realized): 0 violations; INT8 cert/obs median ≤ 1.1; Δppl INT8 ≤ +0.05 %, FP8-e4m3 ≤ +1 % (or fails closed on range, which is then reported); SR checkpoints certified by T7 v3b with 0 violations |
| P14 | B6 | MAIN windows 4–7: 0 violations; per-quantizer median cert/obs within 10 % of windows 0–3 |
| P15 | B1 | 32K on the 20 remaining layers: 0 violations; INT8-RN median cert/obs in [3, 4] for every layer group |
| P16 | R2e/R3b | T4 GPU: int4-r1-g32 step ≤ 4 × fp32 step; replay of 16 tokens ≤ 5 × fp32 step |
| P17 | A4 | H_mode = best: matrix families median cert/obs ≤ 1e3 with 0 violations (scalar families: ratio best/apriori ≤ 1) |

Code changes made for this batch (all covered by tests): rank-1 SR (`int*_sr_r1*`), power-of-two and lagged c_n
(`*_r1p2*`, `*_r1lag*`), FP8 formats with an explicit range check (torch saturates e4m3fn casts), `--win_start`,
`ppl --scope outputs`, `run_synthetic.py --a4`, `gpu_cache_bench.py --wave5`, parallel Kaggle runner (`par`),
SR bias term for the 2^-53 granularity of `torch.rand` (see DECISION_LOG D12).

### Wave 5b: variations of R3a (mildly negative: INT8 checkpoints every 16 tokens cost +0.28 % ppl, FP8-e4m3 failed closed)
Predictions written before these runs:
| id | prediction |
|---|---|
| P13v-a | chunk 16, state-only: `int8_rn_g32` Δppl ≤ +0.10 %, `int8_rn_r1_g32` ≤ +0.05 %, `int6_rn_r1_g32` ≤ +0.30 % |
| P13v-b | power-of-two-scaled FP8 (`fp8s_e4m3_g32`, new ScaledFloatQuantizer) never fails closed and gives Δppl ≤ +1 % at chunk 16; `fp8s_e5m2_g32` ≤ +2 % |
| P13v-c | sparser checkpoints (chunk 64): `int4_rn_r1_g32` ≤ +2 %, `int8_rn` ≤ +0.10 % |
| P13v-d | certificates for the new quantizers at chunk 16: 0 violations, cert/obs median ≤ 1.1 (realized) |


## Wave 6 queue (new directions from Wave 5; run them all in one batch)
| id | hypothesis / why | procedure | success |
|---|---|---|---|
| W6-1 E2b | the allocation at rel 5e-2 keeps Δppl < 0.1 % | add `ppl --alloc_target 5e-2` (per-node bits from `alloc`), 130m 16 windows | Δppl ≤ +0.1 % at ≤ 6 avg bits |
| W6-2 A4-SR | an a posteriori incoming bound for T7 v3b (needs a union bound over the SR noise of earlier outputs) | prove the variant in PROOF_LEDGER; `--a4` with int4_sr/int8_sr | 0 violations; no loss on scalar families |
| W6-3 R3 at 370m/780m | INT8-r1-g32 checkpoints every 16 tokens are free beyond 130m | `ppl --chunk 16 --scope outputs --ppl_cfgs exact_fp64,int8_rn_r1_g32,int8_rn` on 370m (8 windows), 780m (4 windows) | Δppl ≤ +0.05 % |
| W6-4 INT6/INT4 r1 at chunk 32/64 | the trade-off curve between checkpoint frequency and bits (int4-r1: +0.39 % at 256, +1.54 % at 64, +9.0 % at 16) | chunks 32, 128 for int4/int6 r1 g32 | a Pareto table (bits × checkpoint interval × Δppl) |
| W6-5 FP8 e4m3 with rank-1 c_n | MXFP8 with column pre-scaling may close the gap to INT8-r1 (+1.12 % → ?) | new `fp8s_..._r1` quantizer (c_n then pow2 group scale) | ≤ +0.3 % at chunk 16 |
| W6-6 decode 32K with T7 v3b | r(t) stays flat to 32K (checked to 8K) | decode `--seqlen 32768 --layers 0,6,12,18` (memory: keep) | flat r, 0 violations |
| W6-7 fused GPU kernel | the 4× unfused overhead of int4-r1 is launch/memory-bound | a Triton kernel for dequant → update → requant + defect norm | ≤ 1.5× fp32 step |
| W6-8 vLLM comparison (A3) | the replay-vs-cache comparison inside a real serving stack | vLLM ≥ 0.2x on a Kaggle T4, `mamba_ssm_cache_dtype` | see A3 |
| W6-9 R2g | the exact Q-Mamba DSQ formula as a baseline next to R2 | needs the Q-Mamba PDF body (fetch failed, > 10 MB) | same-table comparison |
| W6-10 B4 | other scan models (Mamba-1, RWKV-6/7, GLA) | per-channel decay adapter | 0 violations, same cert/obs range |
| W6-11 C2 | a lower-bound family for T1-c (near-optimality theorem) | math | factor ≤ 2 |
| W6-12 prior art | decide whether "rank-1 scales remove the periodic-checkpoint penalty" is new | read the full texts of Nemotron 3 Ultra (2606.15007, state-cache section), Nemotron 3 Super (2604.12374) and ReplaySSM | label new / prior art |
| W6-13 ReplaySSM's actual scheme | certify a high-precision driving checkpoint + low-precision read copy; compare its memory and ppl with INT8-r1 driving checkpoints | `ppl --scope outputs` with a read-only quantizer (new flag) | read-copy ppl and cert vs the R3a numbers |
