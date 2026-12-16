# CASS-Q — Decision log

Entries are append-only and in time order (UTC dates). Each entry records what was decided, why,
and what evidence would reverse it.

## D0 — 15/12/2026 · Package received, branch created
- Input: `QuantizeMath_CASSQ_Research_Execution_V2.zip`. Its contents are kept verbatim in `research/cassq/package_v2/`;
  the specification is also at `research/cassq/SPECIFICATION.md`.
- Branch `research/cassq-v1` was created from `origin/main` (tree `838af7e`, README only), as the package asks.
  The earlier GPTQ work stays on `claude/gptq-calibration-minimax-free-probability` and is not mixed in.
- The user's standing working rules are in `docs/RULES.md`, copied from the GPTQ branch. In particular: do not stop
  to ask for research decisions. Where the specification says "request a research decision", the decision is made
  here, with reasons, and work continues.

## D1 — 16/12/2026 · Wave 0 novelty verdict: PARTIAL OVERLAP, continue with a narrowed claim
See `PRIOR_ART_AUDIT.md`.
- The specification's own kill criterion 1 is "the central node-defect theorem is already established in prior
  work". Our finding is that T1 is not a new theorem:
  - An affine map is the augmented matrix [[A, b], [0, 1]], so a scan of affine maps is a prefix product of
    matrices.
  - Error analysis of parallel-prefix *matrix products* is classical. Mathias (SIAM J. Sci. Comput. 16(4), 1995)
    gives error bounds for parallel-prefix partial products. Its full text could not be obtained (SIAM returned
    403), so the exact form of its theorems is **unverified**.
  - T1 itself is the exact telescoping (perturbation) identity for a product evaluated along a tree. This is a
    standard device in backward/forward error analysis (Higham, Ch. 3).
- No source we found applies this to *quantized* scan summaries in recurrent LMs, or uses suffix weights for
  precision allocation, or for a prefill/decode certificate. Sources checked: LoReS, DAMP, STEPQuant, LinQuant,
  SSDi8, Quamba(2), Q-Mamba, Preserving-Updates, the vLLM exact-replay RFC/PRs, ScanWeaver.
- Decision: do NOT claim T1 or T2 as new mathematics. Treat C1/C2 as "classical tool, new application". Continue
  Waves 1–2, because the specification's other kill criteria (T1 false, certificate useless, no benefit over
  replay) are empirical and cheap to test. Also add one candidate contribution that is new in this setting:
  **T7**, a stochastic-rounding concentration certificate that removes the linear-in-node-count slack of the
  deterministic bound (see PROOF_LEDGER).
- Reverse if: the Mathias full text (or another paper) already contains a suffix-weighted, topology-specific
  bound for quantized summaries together with an allocation. That would kill C2 as well.

## D2 — 16/12/2026 · Certificate semantics
- Run-time (deterministic) certificate = T1 corollary. It is computed from:
  - quantities the implementation holds: the realised quantization scales, the implemented (rounded) transition
    values, and the fp64 composition-rounding bounds;
  - an a priori state bound H, computed from exact leaf maps via H_k = ||A_k|| H_{k-1} + ||b_k||.
  No exact state is used.
- T7 certificate = deterministic part + sqrt(2 ln(2/δ))·B. Here B uses caps computed from fp64 exact node values,
  so it is an **offline / shadow-mode** certificate. Reason: Pinelis' Hilbert-space Azuma bound needs
  deterministic caps. A run-time version would need predictable caps plus a peeling argument; this is listed as
  open item O3.
- An observed error is never reported as a bound.

## D3 — 16/12/2026 · Test-design error preserved
- `CE-01` (`counterexamples/CE-01_leaf_envelope.md`): the max leaf decay is not a valid suffix envelope under bf16
  node rounding. The test was wrong, T2 is unaffected. Kept as a lesson.

## D4 — 16/12/2026 · Wave 2 pre-registration (written BEFORE any Mamba2 certificate run)
Model, data and protocol:
- Mamba2-130m (`AntonV/mamba2-130m-hf`) on the main set; Mamba2-370m for replication.
- Data: WikiText-2 raw test, windows of 512 / 2048 / 8192 tokens.
- fp64 forward to capture the exact scan inputs of every layer; certificates in fp64 (CPU).

Main validation set ("MAIN"):
- 130m, 4 windows × 2048 tokens, all 24 layers × 24 heads, chunk 256.
- Chunk summaries and inter-chunk states quantized INT8 RN, per row of N = 128.
- Decays in fp32. Topology `sequential`, i.e. Mamba2's own state passing.

Pre-registered criteria and predictions:
1. **Validity:** zero violations of every deterministic certificate, over all checks
   (layer × head × output × window × config). For T7 at δ = 1e-6 per check: at most δ·N + 3 violations.
   *Prediction: 0 and 0.*
2. **Usefulness gate (spec Wave 2):** per (layer, head, window) define r = max_t cert_t / max_t obs_t; PASS if
   median r ≤ 10 on MAIN, with the full distribution reported.
   *Prediction: PASS for chunk-level prefill (few nodes per output, median r in 3–10). FAIL for the token-level
   decode chain with RN state rounding: r grows roughly like √T, and r > 10 at T = 2048. The T7 SR certificate
   keeps r < 10 in both.*
3. **Nontrivial configuration meets target:** target = certified relative boundary-state error
   cert/||h|| ≤ 1e-2 for every layer, head and boundary at 2048 tokens.
   *Prediction: INT8 chunk states PASS; INT4 FAIL; bf16 decode state PASS at 2K, but the certificate grows with T.*
4. **Topology:** at chunk level (≤ 33 leaves) the certificate differs by < 2× across sequential / Brent–Kung /
   Blelloch / Kogge–Stone / Sklansky, and observed errors are of the same order.
5. **Quality:** Δppl versus the exact fp64 scan, on WikiText-2 test (2048-token windows): INT8 RN boundaries
   < 0.1 %; bf16 boundaries < 0.1 %; INT4 RN boundaries > 1 %.
6. **Decay-aware allocation** (final-state certificate, chunk 64, 2048 tokens): at the same certified target,
   allocating bits over scan nodes by suffix gain saves ≥ 30 % of chunk-state bits compared with the cheapest
   uniform bit-width meeting the target.
7. **Replication:** 370m reproduces criteria 1–3.

Not done (no hardware path), stated now so the metric cannot be changed later:
- Wave 4 speed/memory gates need a low-bit scan kernel, which this project does not have. Only an analytic memory
  account versus exact replay will be reported. No speed claim.

## D5 — 16/12/2026 · Changes made after the D4 pre-registration (disclosed)
1. **T7 v2 → v3.** Synthetic run 2 showed that the v2 probabilistic caps compound geometrically (CE-03). T7 was
   re-derived as a realized-variance supermartingale bound (PROOF_LEDGER, T7 v3). It needs no caps and is
   computable at run time.
   - The Wave 2 `cert_main` run had already started with v2 code. Its SR rows (`int8_sr`, `int4_sr`) are kept
     but marked **superseded**.
   - SR is re-run with v3 under tag `_main_srv3`.
   - `cert_topo` and `decode` started after the change and use v3.
   - Criterion 1's δ budget is unchanged (δ = 1e-6 per check).
2. **Allocation baselines.** A smoke test (256 tokens) showed that the pre-registered baseline ("cheapest uniform
   width", chosen per layer from CHOICES = {4, 5, 6, 8, 10, 12, 16}) is inflated by the coarse grid (10 → 12) and
   by taking the maximum over heads. Two stricter baselines were added *before* the 2048-token alloc run:
   - (b) cheapest uniform width per head, from CHOICES;
   - (c) cheapest uniform width per head, from all integers 4..16.
   Criterion 6 is reported against all three; **the verdict uses (c), the strictest**.
3. **Run splitting.** For CPU/RAM reasons (~9 GB per fp64 capture, 15 GB in total), Wave 2 cert was split into
   MAIN (chunk 256, sequential, 4 windows, all quants) and TOPO (chunk 64, 5 prefix topologies, 2 windows;
   int8_rn, int8_sr, bf16). These are exactly the settings pre-registered for criteria 1–3 and criterion 4.
4. **T7 v3 → v3b (Bernstein form).** Synthetic run 3 (v3) showed that v3 is valid and finite but ~5× *looser*
   than treating SR defects deterministically (median srdet/cert ≈ 0.2) at T ≤ 256. v3b uses the predictable
   per-entry SR variance and is provably never looser than v3. All later SR model results use v3b:
   - `cert_main_v3` (re-run of MAIN with all quants);
   - `cert_groups`;
   - `decode`, which started after the change.
   `cert_topo` started before the change, so its int8_sr rows use v3 (Azuma); this is marked in the report.
   The criterion-1 budget is unchanged.

## D6 — 16/12/2026 · New verdict scale (user rule) + re-examination of earlier FAILs + Kaggle batch pre-registration

**Verdict scale (from now on; the user asked for a lower FAIL threshold).**
- PASS: meets the criterion.
- PARTIAL: misses it only mildly (within ~3× of target), or meets it in a reasonable alternative setup.
- NOT YET: inconclusive or setup-dependent; variations are queued.
- FAIL: reserved for directions that are *clearly* bad after (i) a careful code review and (ii) at least one
  alternative setup. Examples: T7 v1/v2 (1e67, 1e138), certificates for non-normal matrices (1e14).

**Re-examination of the D4 FAILs (code reviewed; no bug found; diagnostic on 130m layers 0/8/12/16/23):**
- *Criterion 3 (INT8 at 1e-2) and criterion 4 (topology):* at chunk level most heads have decays ≈ 0, so an
  output node ≈ its last leaf. Quantizing the leaf summary and then the node is then almost *idempotent* (same
  absmax, same grid): the true error does not add up, but the certificate counts both defects.
  - Quantizing only the scan *outputs* (the stored states, i.e. the state-cache setting) halves the certificate:
    cert/obs 3.5 → 1.75, and makes Kogge–Stone and sequential agree within 1.04× (was 2.4–3×).
  - A run-time "realized defect" certificate (local defect = certified ‖q(x) − x‖, known when x is quantized,
    instead of the worst case s/2 per entry) gives cert/obs ≈ 1.0 at chunk level.
  - With realized defects, INT8 with groups of 32 meets 1e-2 for 71–100 % of heads, and bf16 for 100 %.
  - Verdict change: criterion 3 FAIL → PARTIAL (setup-dependent); criterion 4 FAIL → PASS in the state-only
    setup / PARTIAL in the all-nodes worst-case setup.
- *A2 (scale groups):* not a bug. An absmax over g entries shrinks only like sqrt(2 ln g), which matches the
  measured ~g^0.3. Verdict FAIL → PARTIAL: with realized defects g = 32 meets the target.
- Caveat written down *before* the Kaggle results: cert/obs ≈ 1 is partly trivial. When decays are tiny the
  boundary error *is* the last quantization defect, which the quantizer knows. The realized certificate is
  informative only when many defects propagate (near-unit decays, decode chains). Watch the decode `_real` runs.

**Kaggle batch (kernels cassq-long / -big / -setups / -ppl / -gpubench) — predictions:**
- P1: 0 violations everywhere (all setups, 32K, 780m, 1.3b).
- P2: 32K chunk-level cert/obs is the same as at 2K/8K (int8_rn 3.5 ± 0.2; realized/outputs ≈ 1.0–1.3).
- P3: 780m/1.3b reproduce the 130m/370m numbers within 10 % (int8_rn cert/obs 3.5; int8_sr 8.5–9.5).
- P4: the 8K decode r(t) stays flat (median ≤ 10) for int8_rn and bf16. The realized-defect decode certificate
  is 2–4× tighter than the bound version but **not** ≈ 1, because errors accumulate along the chain.
- P5: state-only + realized: INT8 g32 has frac(1e-2) ≥ 0.7 on MAIN (4 windows); int8_rn_col is no better than
  g32.
- P6: ppl 370m: INT8 +< 0.1 %, INT4 > 1 %. 130m extra: int8_rn_g32 and int8_rn_col +< 0.03 %; int5_rn ≈ +0.5 %;
  int4_rn_g32 < int4_rn (+3.2 %).
- P7 (GPU micro-benchmark, PyTorch-level): an INT8 cache step costs 1.5–3× an fp32 step without a fused kernel;
  the certificate adds ≤ 30 %. One replay of 255 tokens costs ≥ 20 fp32 decode steps.

### D6 follow-up (16/12/2026): is the realized-defect certificate informative beyond "the last defect"?
Synthetic run 5 (`runs/wave1/synthetic_run5_realized.jsonl`) has the same grid as run 4, with
`CASSQ_DEFECT=realized`: 274 672 checks, **0 violations**. cert/obs medians, worst-case defects (run 4) →
realized defects (run 5):

| quant | fast-decay families | near-unit families (near_unit, unit, small_write_near_unit) |
|---|---|---|
| int8_rn | 5.84 → 1.63 | 15.9 → 8.97 |
| int4_rn | 6.81 → 1.45 | 17.0 → 6.85 |
| bf16 | 9.56 → 1.70 | 156 → 8.27 |
| int*_sr | unchanged (T7 v3b; realized defects apply to deterministic rounding only) | |

So on long-memory chains the realized certificate is **not** trivial: it is 7–9× observed, set by the triangle
inequality over many propagated defects. It is still 2–19× tighter than worst-case defects. Answer to the
caveat: informative, verdict **PASS** as a tool. On near-unit chains, deterministic-realized (≈ 9) and T7 v3b SR
(≈ 8.7) are about equally tight. Natural next step: a combined certificate (realized deterministic + v3b
concentration over the RN defects, *treated as unknown signs*) is NOT valid, because RN defects are not random.
Keep the two separate.

## D7 (16/12/2026): Kaggle `cassq-ppl` result, the column-axis miss, and a new direction R2 (rank-1 scales)
**cassq-ppl** (`runs/kaggle/ppl/`). 370m, 2048 × 8 windows, exact 14.0441: int8_rn −0.005 %, int8_rn_g32 −0.001 %,
int6_rn +0.23 %, int4_rn +2.57 %, bf16 +0.001 %. 130m extra, 2048 × 16 windows, exact 21.2436 (wave2): int8_rn_g32 +0.003 %,
int8_rn_col **+0.15 %**, int5_rn +0.94 %, int6_rn_g32 +0.11 %, int4_rn_g32 +1.02 %, int4_rn_col **+7.6 %**.
P6 graded: **MOSTLY PASS**. Misses: int8_col (> 0.03 %), int5 (+0.94 % vs ≈ 0.5 % predicted), and int4_col (much worse
than per-row).

**Code review of the col miss (rule 14):** state layout is (P, N) row-major (`mamba2_adapter.py`, `reshape(H,P,N)`).
ColIntQuantizer transposes correctly. Groups are of size P (64), versus N (128) for per-row. No bug. Diagnostic
`scripts/col_axis_diag.py` (`runs/kaggle/col_diag/col_axis_130m.jsonl`, end-of-window states, 24 layers): outlier
ratio max/median of axis absmax is 6.8 along P (value channels) and 10.4 along N. End-state relative error: int8 row
0.0111 / col 0.0118 / g32 0.0082; int4 row 0.193 / col 0.191 / g32 0.138. Both axes carry outliers, so neither
single-axis grouping is right. *Unverified hypothesis*: grouping along P is worse on chunk summaries b = Σ w x Bᵀ,
where x outlier channels dominate whole columns (not measured on the summaries themselves).

**Variation (rule 15): R2, rank-1 two-sided scales** (`Rank1IntQuantizer`, names `int{b}_rn_r1[_gNN]`): divide by
c_n = sqrt(column absmax), RN-quantize rows, multiply back. Certified entrywise bound |e_pn| ≤ s_{p,g} c_n / 2 plus
an fp64 slack of 4u. Test: `tests/test_realized_defect.py::test_rank1_quantizer_bound_valid`.
- End-state error: int8 0.0046 (row 0.0111), int8 r1_g32 0.0037; int4 0.086 (row 0.193), int4 r1_g32 0.066.
- **ppl 130m, 16 windows** (`runs/kaggle/col_diag/ppl_130m_2048_r1.jsonl`): int8_rn_r1 +0.007 %, int4_rn_r1 **+0.73 %**,
  int4_rn_r1_g32 **+0.58 %**. Compare int4_rn +3.23 % and int4_rn_g32 +1.02 %. INT4 degradation is 5.6× smaller than
  per-row.
- **Certificate** (`cert_130m_2048_r1.jsonl`; 1 window, layers 0/6/12/18, sequential + Kogge–Stone, state-only +
  realized): 23 834 880 checks, **0 violations**, cert/obs 1.0. Median relative certificate: int4 row 0.21 → r1 0.085 →
  r1_g32 0.064. int8_r1 frac(1e-2) 0.73–0.97.
- Overhead (corrected in D8; the first version said "+1.6 %", which was wrong): c_n adds N fp16 scales per head, i.e.
  16·128/8192 = 0.25 bit/element. Bits per element: int4_rn 4.125, int4_rn_r1 4.375, int4_rn_g32 4.5, int4_rn_r1_g32 4.75,
  int5_rn 5.125. Iso-memory comparison: int4_rn_r1 (4.375 b, +0.73 %) beats int4_rn_g32 (4.5 b, +1.02 %) and int5_rn
  (5.125 b, +0.94 %).
- Verdict: **PASS (promising, single model)**. **Prior-art correction (D8):** two-sided state/channel scales for the
  Mamba state cache are already in Q-Mamba DSQ (Findings ACL 2025). R2 is NOT a new quantization scheme; only the
  certified bound and its use inside the scan certificate are ours. Next: 370m/780m ppl, decode chains with r1, and r1 with SR (needs a
  v3b variance with the c_n weights: p(1−p)s²c_n²).

## D8 (16/12/2026): self-audit (13 errors) after the user asked "is anything still missing?" — every error found, and the Kaggle grades
**Errors found in my own work and fixed (in order found):**
1. `HANDOFF.md` linked `reports/KAGGLE_BATCH_REPORT.md`, which did not exist → written now.
2. `HANDOFF.md` was stale: 604 tests, "4 kernels running", no D7/R2, A2' still "NOT YET" → updated.
3. `research/cassq/kaggle/make_cassq_kernels.py` (new job `cassq-r1ppl`) was pushed to Kaggle but not committed → committed.
4. `pytest` from the repository root failed to collect `research/cassq/package_v2/tests` (the uploaded package was
   not importable) → `package_v2/tests/conftest.py` adds its path; 616 tests pass (605 + 11).
5. `scripts/count_checks.py` globbed only `runs/wave*`, so all Kaggle and col_diag checks were silently left out of
   the total → now recursive. TOTAL 547 837 808 checks, 0 violations (was reported as 195 268 592).
6. **Rigor gap (pre-existing since wave 1):** the IntQuantizer RN bound was Σ(s/2)² only. With y = fl(x/s) the true
   entrywise bound is s/2 + u|x| (q·s is exact in fp64). Fixed: bound ← (bound + u‖x‖)(1 + γ_{n+4}). Effect ≤
   2u·qmax ≈ 3·10⁻¹⁴ relative, far below every observed cert/obs margin (min cert/obs over all runs ≥ 1.0000000010),
   so no earlier verdict changes, but previous runs used the slightly-too-small bound. Realized-defect results were
   never affected (realized_norm is rigorous and is used through min(bound, realized)).
7. R2 Rank1IntQuantizer slack was 4u‖x‖, which misses O(u²) terms and the fp evaluation of the norms → now
   (‖ent‖ + 5u‖x‖)(1 + γ_{d+8}); proof in PROOF_LEDGER §R2.
8. D7 overhead figure "+1.6 %" was wrong → 0.25 bit/element (bits table in D7).
9. D7 presented an explanation of the col miss as fact → now labelled as an unverified hypothesis.
10. **Prior art missed for R2:** Q-Mamba (Chen et al., Findings ACL 2025, DOI 10.18653/v1/2025.findings-acl.551)
    proposes Decoupled Scale Quantization: separate scales along state and channel dimensions for a 4-bit Mamba state
    cache (Mamba2-2.7B W8A8H4: −2.13 % average zero-shot accuracy). R2 is not novel as a scheme. Also missed:
    ReplaySSM (arXiv 2610.13778): "Cache SSM inputs, not state", a checkpoint plus a buffer of L = 16 inputs, replayed.
    It is directly related to our T3/replay question and the GPU replay bench, and it has no certified bound.
    See PRIOR_ART_AUDIT §7.
11. The int5 miss in P6 (+0.94 % vs ≈ +0.5 % predicted) was not explained in D7: the prediction was badly calibrated.
    Per-row int4 +3.23 % and int6 about +0.2 % give a geometric interpolation of ≈ +0.8 % for int5, which is close to
    what was observed. No bug.
12. `scripts/summarize_cassq.py` also globbed only `runs/wave*`, so `RESULTS_SUMMARY.md` had no Kaggle rows → recursive;
    regenerated (358 lines).
13. While drafting `KAGGLE_BATCH_REPORT.md` I first quoted the T3 bound/disc from window 0 / layer 0 only → replaced by
    medians over all 48 pairs (int8 8.13 → 4.92, bf16 5.45 → 4.09). The cert frac/cert-obs tables were checked: each file
    has exactly one record per (quant, topology, chunk), so those numbers are the full-run values.
Note: `cassq-long` and `cassq-r1ppl` were built before fix 6 (RN u‖x‖ term) and fix 7 (R2 slack). Their bounds are smaller
by ≤ 3·10⁻¹⁴ relative. This is irrelevant to the verdicts, but it must be stated.

**Kaggle batch graded against D6 P1–P7** (details: `reports/KAGGLE_BATCH_REPORT.md`):
- P1 0 violations: **PASS** so far (setups, big, ppl-side cert, col_diag; `cassq-long` pending).
- P2 32K: pending (`cassq-long`).
- P3 780m/1.3b: **PASS**. int8_rn cert/obs 3.48 / 3.48; int8_sr 8.77 / 8.56; bf16 4.72 / 4.71 (130m: 3.48 / 9.05 / 4.74).
- P4 decode with realized defects (2K, setups): **PASS**. Median r: int8_rn 5.95 → 3.01 (2.0×), bf16 7.84 → 3.31 (2.4×),
  fp16 7.84 → 3.32. Flat from t = 256 to 2048 and not ≈ 1, as predicted. The 8K part is pending (`cassq-long`).
- P5 INT8 g32 frac(1e-2) ≥ 0.7 on MAIN (4 windows, all layers), state-only + realized: **MISS (mild)**. Observed 0.59
  (130m), 0.52 (780m), 0.66 (1.3b). The earlier 71–100 % came from the 1-window, 3-layer diagnostic and does not
  carry over to all layers. Second half: int8_rn_col is no better than g32 (0.08 vs 0.59): **PASS**. Variation already
  run: int8_rn_r1 0.73–0.97 on 1 window × 4 layers (not yet on MAIN) → next batch R2f.
- P6 ppl: **MOSTLY PASS** (D7).
- P7 GPU bench (T4): an INT8 step costs 3.15× fp32 at batch 1 (just above the predicted 1.5–3×) and 2.68× at batch 32
  (inside). Certificate overhead +55 % (batch 1) and +39 % (batch 32), above the ≤ 30 % prediction: **MISS (mild;
  unfused PyTorch)**. Replay of 255 tokens costs 41 (batch 1) and 45 (batch 32) fp32 steps, as predicted (≥ 20):
  **PASS**. Also, bf16 is slower than fp32 on T4 (0.092 vs 0.067 ms; T4 has no native bf16).
