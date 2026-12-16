# CASS-Q — queue of directions for the next batch (run them all at once, without stopping to ask)

Each item lists: the hypothesis, why it is worth testing, the exact procedure, the kill/success criterion, and the
cost. Items come from things observed while running Waves 0–2 (see reports/), and are ordered by expected value.

## Status of every item (updated in D9; the detailed text below is kept for history)
| item | status |
|---|---|
| A1 run-time T7 caps | DONE (T7 v3/v3b) |
| A1' full-text check vs 2411.13601 / 2404.12556 | DONE (PRIOR_ART_AUDIT §6: incremental but defensible); Pinelis page check (O4) still OPEN |
| A2 finer INT8 groups | worst-case defects: did not reach the target. Realized + state-only: PARTIAL (frac 0.52–0.66 on MAIN) |
| A2' column scales | DONE: mildly negative (D7). Variation R2 (rank-1) is positive but prior art (Q-Mamba DSQ) |
| A3 GPU replay vs cache | PARTIAL: PyTorch micro-benchmark only (P7); vLLM comparison OPEN |
| A4 matrix families with H_mode best | OPEN |
| B1 32K | DONE on 4 layers (P2 PASS); all 24 layers still OPEN (needs ~8 GB per extra 4 layers at 32K, or streaming) |
| B2 streamed / lean capture | DONE (lean capture + stride-0 B/C) |
| B3 780m / 1.3b | DONE (P3 PASS) |
| B4 other scan models | OPEN |
| B5 ppl 370m | DONE (P6) |
| B6 MAIN at 8 windows | OPEN |
| C1 Mathias 1995 | OPEN (full text not accessible) |
| C2 lower-bound family | OPEN |
| C3 Freedman/Bernstein T7 | DONE as T7 v3b |
| C4 readout bound | OPEN |
| E1 topology-robust certificate | DONE via state-only scope (spread ≤ 1.05×) |
| E2 ppl-aware target | OPEN (data now available: Δppl < 0.1 % up to int6_g32 / int4_r1_g32 ≈ 0.6 %) |
| E3 decode 8K (bound + realized) | DONE (P4 PASS); 32K decode OPEN |
| E4 Kaggle batch | DONE except vLLM |
| R2a–g, R3a–c | R2a DONE (PASS on 370m/780m); the others OPEN |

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
- R3a: certify ReplaySSM-style state = γ·S_ckpt + Σ γ v kᵀ with an INT8/FP8 checkpoint and an L = 16 fp32 buffer. The T1-chain
  bound with a single checkpoint defect is ‖Π a‖·defect(ckpt) + buffer fp-error. Measure cert/obs and ppl on 130m and 370m.
- R3b: GPU bench with L = 16 replay (vs our 255-token replay) in `scripts/gpu_cache_bench.py`.
- R3c: compare with their "independent errors" analysis: does T7 v3b with SR checkpoints give a rigorous version?
