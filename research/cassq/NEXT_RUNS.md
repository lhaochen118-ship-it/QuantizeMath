# CASS-Q — queue of directions for the next batch (run them all at once, without stopping to ask)

Each item lists: the hypothesis, why it is worth testing, the exact procedure, the kill/success criterion, and the
cost. Items come from things observed while running Waves 0–2 (see reports/), and are ordered by expected value.

## A. Directions that most affect whether a paper exists

### A1. Run-time T7 caps (open item O3). Highest priority.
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

## D. Already run, with outcomes (so they are not re-queued)

See reports/WAVE1_REPORT.md and reports/WAVE2_REPORT.md. Topology robustness, INT8/INT4/bf16/fp16 certificates
at 2048, decode chain, ppl at 2048 (130m), integer and continuous allocation, and 370m MAIN are done.
