# CASS-Q — Wave 1 report (modules, tests M01–M14, synthetic sweeps)

Date: 16/12/2026. Hardware: 4-core CPU, 15 GB RAM, no GPU. Versions are in `runs/wave1/pytest_M01_M14_run2.log`
(python 3.13, torch 2.15 CPU, numpy 2.5, scipy 1.18, cvxpy 1.9.4, transformers 5.27.1).

## 1. Test suite

- **282/282 tests pass.** The current suite is the 277 tests of run 1/run 2 plus 5 T7 v3/v3b tests added after
  CE-03; the run-2 log records the earlier 277.
- The 11 reference tests shipped with the specification package pass when run from `research/cassq/package_v2`
  with `--rootdir=.`.

| Spec test | What | Where | Result |
|---|---|---|---|
| M01/M02 | affine monoid: associativity, identity, non-commutativity, init leaf | `test_affine_monoid.py` | pass |
| M03/M11 | exact node decomposition (T1) equals the actual error to fp64 accuracy, over 9 topologies × 8 scalar + 3 matrix families; deterministic certificate ≥ actual | `test_node_decomposition.py` | pass |
| M04 | suffix gain equals a finite-difference sensitivity | `test_suffix_gain.py` | pass (tolerance fixed, see §4) |
| M05/M06 | T2 depth bound and uniform-contraction corollary; fail closed when ρ ≥ 1 | `test_balanced_tree_bound.py` | pass (assumption corrected, CE-01) |
| M07/M08 | quantizer bounds: INT RN/SR, fp32/bf16/fp16, static scale fail-closed or clipping term, overflow fail-closed | `test_quantizer.py` | pass |
| M09/M10 | topology robustness, chunk alignments, T3 prefill/decode/chunking discrepancy | `test_topology_robustness.py` | pass |
| M12 | continuous allocation: KKT closed form = cvxpy (CLARABEL → SCS fallback) = SLSQP | `test_precision_allocator.py` | pass |
| M13 | integer allocation: branch-and-bound = exhaustive | `test_integer_allocator.py` | pass |
| T6 | tree DP = brute force over all binary trees (small L) | `test_tree_dp.py` | pass |
| M14 | Mamba2 parity: our sequential fp64 recurrence and `ssd_forward` vs the framework in fp64, rel. error ~1e-16 | `test_mamba2_parity.py` | pass |
| T7 | v2 frequency; **v3/v3b frequency on all 5 prefix topologies at δ = 0.05**; v3b ≤ v3 always; INT4-SR 1024-step chain not geometric | `test_topology_robustness.py` | pass |

## 2. Synthetic sweeps (864 configurations each, 274 672 output×head checks each)

Grid: 9 topologies (5 prefix networks and 4 reductions) × families (8 scalar-decay, 3 matrix) × T ∈ {64, 256} ×
quantizers {int8_rn, int4_rn, int8_sr, int4_sr, bf16; matrix: bf16, fp16} × seeds. Full table:
`reports/RESULTS_SUMMARY.md`.

**Validity (positive).** **0 violations** in each of the 4 sweeps (4 × 274 672 = 1 098 688 checks). 36
configurations fail closed by design: nonnormal matrix families overflow in bf16/fp16 casts, and the quantizer
raises `CertificateFailure` instead of issuing a certificate.

**Tightness, deterministic certificates (scalar families).**

| quant | median cert/obs | worst per-config median | naive (κ = 1) / cert |
|---|---|---|---|
| int8_rn | 8.65 | 455 | 10.1 |
| int4_rn | 10.2 | 435 | 9.98 |
| bf16 | 14.5 | 2.95e3 | 10.1 |

- Suffix weighting makes the certificate ~10× tighter than the naive sum of local errors. Caveat: the naive bound
  is only *valid* when all suffix products have norm ≤ 1.
- By family: near-unit and unit decays give cert/obs ≈ 19.5. Strongly decaying families give 5–6.
- T2 (depth bound) over T1 (node certificate) at the last output: median 143 for sequential and reduce-left,
  2.7–3.3 for log-depth trees, and 7.4 (Brent–Kung) and 15 (Blelloch). T2 is a design-time bound, not a usable
  certificate.

**Tightness, matrix families (negative).** cert/obs median 88 for contractive matrices and **3e7** for random
matrices (worst 5.7e14). The cause is the a priori state bound H and norm-product suffix gains (open item O1).
For random/nonnormal matrices the suffix-weighted certificate is *not* tighter than the naive one (ratio 0.75),
because suffix gains exceed 1. **CASS-Q certificates are only practically useful for scalar/diagonal decays, i.e.
Mamba2-style SSD.** This is a scope restriction for any paper.

**Stochastic rounding: four versions of T7** (cert/obs median; worst per-config median):

| version | int8_sr | int4_sr | note |
|---|---|---|---|
| v1: worst-case caps | 21.4; 3.2e6 | 806; **1.1e67** | caps compound (CE-02) |
| v2: probabilistic caps | 26.6; 5.9e6 | 3.6e5; **8.4e138**, 11 overflows | worse than v1 (CE-03) |
| v3: realized variance, Azuma | 39.9; 179 | 47; 319 | finite, run-time, but ~4× looser than treating SR deterministically |
| **v3b: Bernstein, predictable per-entry variance** | **9.56; 11.2** | **9.98; 11.0** | tighter than deterministic SR in 51–69 % of configs (median ratio 1.15–1.39, up to 1.8 at T = 256) |

Positive: T7 v3b is the first version that is valid, run-time computable (no exact values, no caps) and tight
(≤ 11.2× observed in *every* configuration). Negative: on short trees (T ≤ 64) it gains little over the
deterministic bound. The √n advantage needs long chains, which the Wave 2 decode test checks.

## 3. Bugs and counterexamples found by the tests (all recorded)

| ID | What | Effect | Fix |
|---|---|---|---|
| CE-01 | a test used max leaf decay as the T2 envelope | false "violation" of T2 | test used the wrong assumption; T2 holds with certified gains |
| CE-02 | T7 v1 caps compound along chains | useless certificate (1e67) | v2, then v3 |
| CE-03 | T7 v2 caps compound even faster | useless certificate (1e138) | v3/v3b (no caps) |
| — | M04 tolerance too tight (fp64 cancellation) | false failure | perturbation 1e-3, tolerance 1e-9·‖pred‖ + 1e-13·‖base‖ |
| — | cvxpy CLARABEL failed on one instance | solver error | constraint scaled by ε; SCS fallback |
| — | T5 readout "violations" at 1e-16 (70/294 912) | the fp64 rounding of the readout itself was not bounded | ε_readout = γ_K(‖abs_q‖ + ‖abs_ex‖), K = chunk + N + 8; then 0 |
| — | `alloc` crashed on `.numpy()` of a grad tensor | runtime error before the run | `torch.set_grad_enabled(False)` |
