# CASS-Q — Handoff (everything from this chat, for a new session to evaluate and continue)

Last updated: 17/12/2026 (Wave 5). Branch: `research/cassq-v1`.

This file was written by re-reading the session's own records (transcript, run logs, result files), not from
memory. A sibling research line on GPTQ damping lives on branch `claude/gptq-calibration-minimax-free-probability`
(`docs/HANDOFF.md` on that branch, not on this one). Working rules are in `docs/RULES.md`; rules 13–16 (lower FAIL threshold, code review
plus an alternative setup before any FAIL, variations for mildly negative results) were added in this chat.

---

## 0. TL;DR for the next session

| Item | State |
|---|---|
| Library + tests | `cassq/` (scan DAGs, quantizers, certificates T1–T7, allocators, Mamba2 adapter), **1184 tests pass** (incl. 11 package_v2 reference tests; 776 before Wave 5; `pytest` from the repo root). Every number quoted in this file and the reports is re-derived from raw data by `scripts/verify_claims.py` (D9) |
| Validity | **0 violations in 848 577 944 certificate checks** (593 540 432 up to D9 + 255 037 512 in Wave 5: 32K on all 24 layers, 8K rank-1 decode, chunk-16 checkpoints, A4); counted by `scripts/count_checks.py` and re-checked by `scripts/verify_claims.py` (167 claims) |
| Strongest positive | (a) T7 v3b: a run-time stochastic-rounding certificate, ≤ 11.2× observed in every synthetic configuration and ~9× on Mamba2; (b) realized-defect + state-only certificates: cert/obs ≈ 1.0–1.75 at chunk level, topology spread ≤ 1.05×; on decode chains the realized certificate is informative and flat to 8K (r ≈ 2.7–3.3 vs 6–8 worst-case); (c) final-state bit allocation saves a median 50 % of bits; (d) everything replicates from 130m to 1.3b and from 2K to 32K (P2/P3); (e) R2 certified two-sided scales: INT4 Δppl ≤ 0.6 % on 3 sizes |
| Strongest negative | T1/T2 are classical (prefix-product perturbation analysis); T7 has close prior art (arXiv 2411.13601, 2404.12556); R2 and the two-axis outlier observation are prior art (Q-Mamba DSQ; also SSDi8); replay as an alternative is already engineered (ReplaySSM, L = 16); the chunk-level realized certificate is near-trivial (= last defect); INT8 does not reliably reach the 1e-2 certified target (P5: 0.52–0.66); readout bound 46–115× loose; matrix/non-normal recurrences hopeless; no fused kernel (unfused certificate overhead +39–55 % on T4) |
| Pre-registered criteria (D4), re-graded under the new scale (D6) | 1 PASS · 2 PASS · 3 PARTIAL (setup-dependent; PASS for INT8 g32/bf16 with realized defects) · 4 PASS in the state-only setup / PARTIAL worst-case · 5 PASS · 6 PASS · 7 PASS |
| Kaggle batch | all 6 kernels done (`cassq-long` 32K cert was OOM-killed on Kaggle and re-run locally after a fix, D9). Graded P1 PASS, P2 PASS (4 layers), P3 PASS, P4 PASS (2K + 8K), P5 MISS (mild), P6 MOSTLY PASS, P7 MIXED → `reports/KAGGLE_BATCH_REPORT.md`, D8–D9 |
| Wave 5 (17/12) | `reports/WAVE5_REPORT.md`. 19 graded test cases: **12 PASS, 6 mildly negative, 1 negative, 0 FAIL**. Highlights: INT8 rank-1 g32 meets rel ≤ 1e-2 for 88 % of heads (closes P5); 1.3b int4-r1-g32 Δppl +0.24 % (per-row +1.51 %); rank-1 SR certified (Lemma R2c), +1.02 %; pow2 c_n free; **INT8-r1-g32 checkpoints every 16 tokens: −0.011 % ppl** (per-row INT8 +0.28 %; the compounding effect itself is prior art: Nemotron 3 Super/Ultra, ReplaySSM, PRIOR_ART_AUDIT §9); A4 H_mode=best: matrix cert/obs 3.1e7 → 108; 32K all layers 0 violations; C4 shown tight for norm-only information. Negative/mild: plain FP8-e4m3 fails closed (range), FP8-e5m2 +4 %, unfused GPU int4-r1 step 4–4.8× fp32. Code review D12: 10 findings (one tiny SR rigor gap, one latent SR-name bug, reporting bugs), all fixed. Next batch: NEXT_RUNS "Wave 6 queue" |
| New this round | R2 rank-1 (two-sided) scales, int4_rn_r1_g32 Δppl: 130m +0.58 %, 370m +0.26 %, 780m +0.29 % (per-row +3.23 / +2.57 / +1.92 %), certified (Lemma R2), **but the scheme is prior art (Q-Mamba DSQ)**. Self-audits D8 (13 errors) and D9 (13 errors) fixed bookkeeping, a silently ignored `--layers` flag, the 32K OOM, and a tiny rigor gap in the RN bound (u‖x‖ term). `REPRODUCE.md` gives exact commands; `scripts/verify_claims.py` re-derives every quoted number |
| Acceptance odds (honest) | top venue ~5–10 %; workshop ~40–60 %; see `reports/FINAL_REPORT.md` §5 |

---

## 1. Requests and constraints (chronological, this research line)

1. The user uploaded `QuantizeMath_CASSQ_Research_Execution_V2.zip`, a research specification. They asked for it
   to be executed (Waves 0–4, tests M01–M14) under these working rules:
   - minimal screen output, only a % progress bar;
   - when mostly done, report positive vs negative over N test cases;
   - write new directions into the repo for batch runs;
   - don't stop to ask, and don't warn about tokens;
   - ask only for environment problems or extra Kaggle accounts.
   The specification and package are copied to `SPECIFICATION.md` and `package_v2/`.
2. "Chạy tiếp đi" (continue).
3. "Chạy tiếp các hướng trong NEXT_RUNS trên Kaggle đi" (run the NEXT_RUNS directions on Kaggle).
4. A mid-run instruction: lower the FAIL threshold; FAIL only when a direction is really bad; review the code
   thoroughly whenever something fails; for mildly negative results, test variations, because an idea can fail in
   one setup and succeed in another.
5. Then: put *all* results of this chat on the repo (hypotheses, reasoning, directions, next work, findings,
   experiments), complete, by re-reading the records, so that another chat can evaluate them and propose next
   steps. This file is the answer to that request.
6. Later the same day: "Kiểm tra lại xem còn sót gì ko?" (three times, with the complaint that every check turned up
   new errors) → self-audits D8 (13 errors) and D9 (13 errors), `scripts/verify_claims.py`, rules 17–20 in `docs/RULES.md`.
7. "Phải làm đầy đủ hết … để 1 khung chat khác đọc và đánh giá, đưa ra hướng phát triển tiếp theo và sau này reproduce,
   kiểm chứng code, viết paper nếu cần. Những thông tin khác ko liên quan, thì ko cần up lên." → `REPRODUCE.md`, the
   paper-plan update (FINAL_REPORT §6), the completeness audit in §10 below, and the removal of irrelevant files.
8. The same request repeated twice more, plus "Kiểm tra lại 1 lần nữa xem bạn có bỏ sót gì nữa ko?" (twice) → audits D10 and D11.
9. (17/12) The same package was uploaded again (`…_V2_1.zip`, byte-identical to V2). Request: run the remaining
   directions, apply every optimisation rule, and miss no unoptimised or buggy spot however small. Also: record the
   rules in the repo (minimal output, a % bar, report positive/negative over N cases, write new directions to the
   repo, don't ask, no token warnings, ask only about environment or extra accounts, don't rerun benchmarks that
   already have numbers, a lower FAIL threshold, code review before any FAIL, variations for mild negatives, minimise
   time with Kaggle CPU/GPU parallelism). Done: `docs/RULES.md` rules 21–23 (on both branches), code review D12,
   Wave 5 + 5b (`reports/WAVE5_REPORT.md`), Wave 6 queue in `NEXT_RUNS.md`.

Security: credentials (HF token, Kaggle tokens) exist only in the container (`chmod 600`) and are never written
to the repo. Kaggle account names are not written to the repo either. Two greps run before every commit (see
`docs/RULES.md` rule 10). A new session will not have the tokens; the user must supply them again.

---

## 2. Research question and plan

When the summaries (A, b) of an affine associative scan are quantized (Mamba2's chunked SSD: chunk summaries
and inter-chunk states), can we issue **certificates**? A certificate is a computable bound on state and output
errors that:
- (i) holds for any scan topology,
- (ii) is tight enough to be useful,
- (iii) supports allocating precision across scan nodes,
- (iv) certifies prefill/decode consistency as an alternative to exact replay?

Waves, as specified:
- 0: prior art + proof ledger;
- 1: modules + tests M01–M14 + synthetic sweeps;
- 2: Mamba2-130m real-model certificates;
- 3: 370m replication / scale;
- 4: hardware gates (not attempted: no low-bit kernel, no GPU timing in the plan; analytic memory only).

---

## 3. Hypotheses, reasoning and their status

| ID | Hypothesis / claim | Reasoning | Status (graded per D6) | Evidence |
|---|---|---|---|---|
| T0 | affine composition is associative, not commutative | classical | proved | M01/M02 |
| T1 | exact node-defect decomposition: error = Σ_v S_v(E_v h_in + e_v) with suffix operators S_v | telescoping over the dependency tree (D1: each output's dependencies form a tree over a partition of [0, t]) | proved; **not new** as mathematics (prefix-product analysis, Mathias 1995 likely) | M03/M11 to fp64 accuracy |
| T1-c | deterministic certificate Σ κ_v(‖E_v‖H + ‖e_v‖) | triangle inequality on T1 | proved | 0 violations everywhere |
| T1-chain | O(1)-per-step decode recursion = T1 sum | algebra | proved | decode runs |
| T2 | depth bound, uniform-contraction corollary | geometric series | proved after CE-01 (the test used the wrong envelope) | M05/M06; T2/T1 = 143 (sequential), 2.7–15 (log-depth) |
| T3 | prefill/decode discrepancy ≤ E_P + E_D | triangle inequality | proved | 0 / 4 608 violations; bound/disc 4–9 |
| T4 | convex continuous allocation, KKT closed form | convex analysis | proved | M12 (KKT = cvxpy = SLSQP) |
| T5 | readout bound | Cauchy–Schwarz | proved; **loose** (46–115×) | 0 / ~1e8 readout violations |
| T6 | optimal-tree DP | DP | proved (= brute force) | `test_tree_dp.py` |
| T7 v1 | SR concentration with worst-case caps | Pinelis Hilbert-space Azuma | valid but **FAIL in practice** (caps compound to 1e67) | CE-02 |
| T7 v2 | probabilistic stopped-martingale caps | union bound on caps | valid but **FAIL** (1e138, worse than v1) | CE-03 |
| T7 v3 | realized-variance supermartingale (no caps; predictable increment bounds; Ville + λ-grid) | the scale an SR node uses is fixed before its draw | proved (conditional on O4); finite, but ~4× looser than deterministic SR on short trees | Wave 1 run 3 |
| **T7 v3b** | Bernstein form: per-entry predictable variance p(1−p)s² and range s·max(p, 1−p) | Bennett's lemma inside the v3 proof | proved (O4); **PASS**: ≤ 11.2× observed in every config; ~9× on Mamba2 130m/370m; lightest decode tail (max 12 vs 195) | runs 4, `_main_v3`, decode, 370m |
| R1 (new, this chat) | **realized-defect certificate**: local defect = certified ‖q(x) − x‖ (run-time computable) instead of the worst case s/2 per entry | the quantizer knows x and q(x); only the triangle inequality across nodes remains | implemented and tested; chunk-level cert/obs = 1.0 for every RN/float quantizer on all MAIN/TOPO/780m/1.3b realized runs (SR rows keep T7 v3b, ≈ 9) (near-trivial there: the error is the last defect). **Informative on chains**: decode 2K median r int8 5.95 → 3.01, bf16 7.84 → 3.31 (flat in t); synthetic near-unit families 15.9 → 8.97 (int8), 156 → 8.27 (bf16) → **PASS** | `tests/test_realized_defect.py`, diag in D6 |
| S1 (new) | **state-only quantization scope** (quantize only the stored scan outputs, internal summaries fp32) | in a state cache only stored states are low precision; avoids double, nearly idempotent quantization | diagnostic: cert/obs 3.5 → 1.75; Kogge–Stone vs sequential 1.04× (was 2.4–3×) | D6; Kaggle `cassq-setups` |
| A2 | finer INT8 scale groups reach the 1e-2 certified target | smaller absmax | with worst-case defects PARTIAL (g = 16 still 0.024; gain ~g^0.3 because absmax ~ sqrt(2 ln g)); with realized defects, state-only: diagnostic 71–100 % but on MAIN (all layers, 4 windows) frac 0.59 (130m), 0.52 (780m), 0.66 (1.3b) → **PARTIAL** (P5 missed the 0.7 target) | `cert_130m_2048_groups.jsonl`, `runs/kaggle/setups`, `runs/kaggle/big`, D6, D8 |
| A2' | column (value-axis) scales | LoReS-style grouping | **mildly negative, no bug** (D7): frac(1e-2) 0.08 vs 0.59 for g32; Δppl int8 +0.15 %, int4 +7.6 % (worse than per-row); outliers exist along both axes (6.8× along P, 10.4× along N) | `runs/kaggle/ppl`, `runs/kaggle/col_diag`, D7 |
| R2 (variation of A2') | rank-1 two-sided scales c_n = sqrt(col absmax), RN rows | handles outliers on both axes | **PASS (3 sizes)**: end-state error int4 0.193 → 0.066 (r1_g32); Δppl 130m int8_r1 +0.007 %, int4_r1 +0.73 %, int4_r1_g32 +0.58 %; 370m int4_r1_g32 +0.26 %; 780m +0.29 % (D9); at equal memory (int4_r1 4.375 bit) it beats int4_g32 (4.5 bit) and int5 (5.125 bit); certified bound proved (Lemma R2), 23.8 M checks, 0 violations. **Not novel as a quantizer: Q-Mamba DSQ (Findings ACL 2025)** | D7, D8, `runs/kaggle/col_diag` |
| C-ppl | relative state error is a good quality proxy | — | **no**: INT8 state error 1.2 % costs only +0.026 % ppl | ppl table |
| Alloc | decay-aware node allocation saves ≥ 30 % of bits | early chunks are attenuated by decays (tiny κ) | **PASS** for the final-state handoff: median 50 % (1e-2), 59 % (1e-3, 25 feasible cases), vs the strictest baseline | `alloc_130m_2048.jsonl` |
| Decode-growth | deterministic decode r(t) grows like √T | worst-case sums accumulate | **wrong (good news)**: r flat at ~6–8 from t = 256 to 2048 (decays bound the effective window) | decode table |
| Matrix | certificates useful for matrix / non-normal recurrences | — | **FAIL** (clearly bad after a code check): cert/obs median 3e7, max 5.7e14; scope restricted to scalar/diagonal decays | synthetic runs |

Full statements and proofs: `PROOF_LEDGER.md` (incl. Lemma Q-RN and Lemma R2, added in D8). Decisions and pre-registrations: `DECISION_LOG.md` D0–D8.

---

## 4. Experiments and findings (numbers; all raw data under `runs/`)

### 4.1 Wave 1 (synthetic; 4 sweeps × 864 configs × 274 672 checks)
- **0 violations** in each sweep. 36 configurations fail closed by design (bf16/fp16 overflow on non-normal
  matrices).
- Deterministic, scalar families (cert/obs median): int8_rn 8.65, int4_rn 10.2, bf16 14.5. Suffix weighting is
  ~10× tighter than the naive κ = 1 sum (the naive sum is valid only for contractive suffixes).
- SR, cert/obs median and worst per-config median:

  | version | int8_sr | int4_sr |
  |---|---|---|
  | v1 | 21.4, 3.2e6 | 806, 1.1e67 |
  | v2 | 26.6, 5.9e6 | 3.6e5, 8.4e138 (11 overflows) |
  | v3 | 39.9, 179 | 47, 319 |
  | v3b | **9.6, 11.2** | **10.0, 11.0** |

  v3b is tighter than deterministic SR in 51–69 % of configurations.
- Matrix families: 88 (contractive) and 3e7 (random) → O1.

### 4.2 Wave 2 (Mamba2-130m, WikiText-2 test, 2048 tokens, fp64 capture)
- An early trial at 512 tokens / chunk 64 (before the full runs) already showed:
  - int8_rn cert/obs 3.5, rel cert 4.4e-2, rel obs 1.3 %;
  - bf16 rel cert 7.8e-3;
  - y-bound/obs ~46.
  The full runs confirmed all of these.
- MAIN (chunk 256, 4 windows; 145 152 state + 33 030 144 readout checks, 0 violations):

  | quant | cert/obs | rel cert | rel obs |
  |---|---|---|---|
  | int8_rn | 3.48 | 0.043 | 0.0123 |
  | int6_rn | 3.49 | 0.18 | — |
  | int4_rn | 3.57 | 0.78 | — |
  | int8_sr (v3b) | 9.05 | — | — |
  | int4_sr (v3b) | 9.18 | — | — |
  | bf16 | 4.74 | 0.0078 | — |
  | fp16 | 4.74 | 0.00098 | — |

  y-bound/obs: 46 (int8_rn) to 115 (int4_sr). Fraction of groups with every boundary ≤ 1e-2: int8 0, bf16 0.79,
  fp16 1.0.
- TOPO (chunk 64, 5 prefix networks; 0 violations): certified rel error at int8 ranges 0.045 (sequential,
  Blelloch) to 0.109 (Kogge–Stone); at bf16, 0.0078 to 0.0234. Observed errors are identical. Diagnosed in D6:
  quantizing intermediate nodes adds worst-case terms but almost no real error.
- Decode (2048 steps, 9 437 184 checks, 0 violations):

  | cache | cert/obs | r p90 / max | rel cert final |
  |---|---|---|---|
  | bf16 | 7.8 | 22.6 / 99.5 | 0.022 |
  | int8_rn | 6.0 | 18.3 / 195 | 0.10 |
  | int8_sr (v3b) | 8.2 | 9.4 / 12.1 | 0.23 |

  T3: 0 / 4 608 violations, bound/disc 3.8–8.8.
- Allocation (chunk 64, 65 nodes, final-state certificate): see §3. At 1e-3, 23/48 cases are infeasible for
  every method (fp32 decay rounding).
- ppl (16 × 2048) vs the exact fp64 scan:

  | format | Δppl |
  |---|---|
  | int8_rn | +0.026 % |
  | int6_rn | +0.18 % |
  | int4_rn | +3.2 % |
  | int8_sr | +0.039 % |
  | int4_sr | +8.7 % |
  | bf16 | +0.001 % |
  | fp16 | −0.000 % |

  Framework fp32 = exact fp64 = 21.2436.
- Scale groups g = 128/64/32/16 (worst-case defects): rel cert 0.043/0.036/0.030/0.024.

### 4.3 Wave 3 (scale)
- 370m (2 windows): reproduces 130m to two digits (int8_rn 3.48, int8_sr 8.82, bf16 4.72, fp16 4.74).
  0 violations in 193 536 state + 44 040 192 readout checks.
- 8K tokens (130m): cert/obs unchanged (int8_rn 3.49, int8_sr 9.03, bf16 4.74).
- Analytic memory per sequence (`runs/wave3/analytic_memory.json`):

  | model | fp32 state | INT8 state | exact replay |
  |---|---|---|---|
  | 130m | 18 MiB | 4.6 MiB | 39 MiB |
  | 370m | 48 MiB | 12.4 MiB | 103 MiB |

### 4.4 GPU micro-benchmark (Kaggle T4, PyTorch-level, not a fused kernel) — `runs/kaggle/gpu_cache_bench.jsonl`
1.3b layer shapes, batch 1:

| operation | ms |
|---|---|
| fp32 step | 0.067 |
| bf16 step | 0.092 |
| int8 step (dequant → update → requant) | 0.211 |
| int8 step + certificate | 0.328 |
| one replay of 255 tokens | 2.75 (≈ 41 fp32 steps) |

At batch 32: 1.97 / 2.85 / 5.27 / 7.34 / 88 ms. P7: INT8 step 3.15× / 2.68× fp32 (prediction 1.5–3×), certificate +55 % / +39 % (prediction ≤ 30 %: miss, unfused), replay = 41 / 45 fp32 steps (PASS). Note ReplaySSM (arXiv 2610.13778) replays only L = 16 inputs, a cheaper regime. Details: `reports/KAGGLE_BATCH_REPORT.md`.

### 4.4b Kaggle batch results (16/12/2026) — `runs/kaggle/{big,setups,ppl,col_diag}`
- 780m / 1.3b MAIN (2 windows): int8_rn cert/obs 3.48 / 3.48, int8_rn_g32 3.52 / 3.52, int8_sr (v3b) 8.77 / 8.56, bf16 4.72 / 4.71. State-only + realized: cert/obs 1.0; frac(1e-2) int8 0.05 / 0.06, int8_g32 0.52 / 0.66, bf16 1.0 / 1.0. 0 violations.
- 130m setups: MAIN state-only + bound cert/obs 1.75 (int8), 2.42 (bf16); state-only + realized 1.0, frac(1e-2) int8_g32 0.59, int8_col 0.08, bf16 1.0; all-nodes + realized 1.0, int8_g32 0.52. TOPO (5 networks, chunk 64) state-only + bound: int8 1.74–1.77, bf16 2.37–2.49; realized 1.0 for every topology; v3b SR 8.98–9.21. Topology robustness confirmed (spread ≤ 1.05×).
- ppl 370m (8 × 2048, exact 14.0441): int8 −0.005 %, int8_g32 −0.001 %, int6 +0.23 %, int4 +2.57 %, bf16 +0.001 %. 130m extra (16 × 2048, exact 21.2436): int8_g32 +0.003 %, int8_col +0.15 %, int5 +0.94 %, int6_g32 +0.11 %, int4_g32 +1.02 %, int4_col +7.6 %; R2: int8_r1 +0.007 %, int4_r1 +0.73 %, int4_r1_g32 +0.58 %.
- Decode 2K realized: see R1 row. Decode 8K (1 window, 24 layers): worst-case r int8 6.13, bf16 8.09; realized int8 2.70, bf16 3.25; SR v3b 8.14; flat from t = 1024 to 8192.
- 32K (layers 0/6/12/18): int8_rn 3.48, int8_g32 3.54, int8_sr 8.99, bf16 4.66; realized 1.0.
- R2a ppl: 370m int4_r1_g32 +0.26 %, int6_r1 +0.03 %, int8_r1 −0.002 %; 780m (exact 12.9627) int4 +1.92 %, int4_g32 +1.12 %, int4_r1_g32 +0.29 %.

### 4.5 Engineering findings
- The framework's chunked SSD hard-casts to fp32 even in an fp64 model: captured inputs differ by 1.2e-6
  relative. The lean capture (our own fp64 SSD) is the more exact reference.
- Memory: B/C were materialised per head (`repeat_interleave`, ~170 MB/layer), and the framework reference
  builds an (l, l, h, n) tensor. Stride-0 `expand` views plus the lean capture cut the peak from 9–14 GB to
  4–7 GB. Before this fix, two runs (370m, 8K) were killed by OOM and then re-run.
- Running several model jobs in parallel on the 15 GB host caused OOM kills. Rule: one heavy job at a time.
- Thread oversubscription: pytest took 381 s with default threads and 30 s with `CASSQ_THREADS=1`.
- The package's own reference tests now also run from the repo root (`package_v2/tests/conftest.py`, D8).
- Mathias 1995 full text: SIAM returned 403, and the eScholarship PDF was a different paper → still unread.

---

## 5. Prior art (abstract-level; see `PRIOR_ART_AUDIT.md`)
- Verified to exist:
  - scan / SSM quantization and caching: LinQuant 2610.39418, LoReS 2611.01864, DAMP 2608.27513,
    Preserving Updates 2610.15709, STEPQuant 2609.38169, SSDi8 (ICLR 2026);
  - engineering: vLLM RFC #55524 and its PRs (exact replay), TensorRT-LLM #22294;
  - classical analysis: Mathias 1995 (prefix products), Higham's textbook, Mezzarobba 2011.00827.
- SR concentration (added this chat):
  - El Arar et al. 2207.10321 and 2304.05177 (variance / Azuma for SR);
  - de Oliveira Castro et al. **2411.13601** (DAG martingales for SR; closest);
  - **2404.12556** (Bernstein bounds for independent rounding errors).
- Added in D8 (missed before; `PRIOR_ART_AUDIT.md` §7): Q-Mamba DSQ (two-sided state/channel scales for a 4-bit Mamba state cache, i.e. R2), ReplaySSM 2610.13778 (cache inputs + checkpoint, replay L = 16), Quamba/Quamba2, Mamba-PTQ, SmoothQuant/KIVI.
- Full-text comparison with 2411.13601 and 2404.12556 done (§6).
- Verdict: T1/T2 not new; T7 v3b incremental; R2 not new as a quantizer. What is specific to this work:
  - predictable realised quantization scales;
  - Hilbert-space suffix-weighted increments;
  - run-time computability.
  Confirmed by the full-text reads of 2411.13601 and 2404.12556 (§6).

---

## 6. Kaggle batch (16/12/2026; CPU sessions unless noted) — status per row

| kernel | content | output files expected (copy into `runs/kaggle/`) |
|---|---|---|
| cassq-long (DONE; both 32K cert commands OOM-killed → re-run locally with `--layers 0,6,12,18`, D9) | 32K chunk-level cert (default + state-only/realized); 8K decode (realized + bound) | `cert_130m_32768_32k*.jsonl`, `decode_130m_8192_8k*.jsonl` |
| cassq-big (DONE → `runs/kaggle/big/`) | 780m and 1.3b MAIN (default + state-only/realized) | `cert_780m_2048_*.jsonl`, `cert_1.3b_2048_*.jsonl` |
| cassq-setups (DONE → `runs/kaggle/setups/`) | alternative setups for the old FAILs: MAIN state-only/realized (10 quants incl. g32, col), all-nodes/realized, state-only/bound; TOPO state-only/realized, state-only/bound, all/realized; decode 2048 realized | `cert_130m_2048_main_*`, `cert_130m_2048_topo_*`, `decode_130m_2048_real.jsonl` |
| cassq-ppl (DONE → `runs/kaggle/ppl/`) | ppl 370m (6 formats); 130m extra (g32, col, int5, int6_g32, int4_g32, int4_col) | `ppl_370m_2048.jsonl`, `ppl_130m_2048_extra.jsonl` |
| cassq-gpubench (T4, DONE) | GPU micro-benchmark | `gpu_cache_bench.jsonl` |
| cassq-r1ppl (DONE → `runs/kaggle/r1ppl/`) | R2a: r1 ppl on 370m (8 windows) and 780m (4 windows, with exact fp64) | `ppl_370m_2048_r1.jsonl`, `ppl_780m_2048_r1.jsonl` → copy to `runs/kaggle/r1ppl/` |

- Builder: `research/cassq/kaggle/make_cassq_kernels.py OUTDIR USER JOB...`. It embeds code and data, pins
  transformers 5.27.1, runs the commands sequentially and writes `/kaggle/working/out` plus `progress.log`.
- Fetch with `kaggle kernels output <account>/<kernel> -p DIR`. This only works after the kernel stops. The user
  knows which account ran which kernel; the names are not in the repo.
- Predictions for this batch were written before the results (D6 P1–P7).

---

## 7. Next directions (ordered; the batch queue is `NEXT_RUNS.md`)
1. Remaining reads: Pinelis 1994 page check (O4); Mathias 1995 vs T1/T2; **Q-Mamba PDF body** (exact DSQ formula, R2g). (2411.13601 / 2404.12556 done: §6.)
2. Realized-defect certificate on long chains: answered for synthetic near-unit and 2K decode (informative, D6 follow-up, D8); 8K decode done (P4 PASS). A combined bound must keep RN (deterministic) and SR (v3b) defects separate.
2b. R2f (r1 on MAIN, target frac ≥ 0.7), R2b–e, and R3 certified replay with a low-precision checkpoint (ReplaySSM regime): `NEXT_RUNS.md`.
3. Readout bound (C4). Norm-only certificates cannot see the near-orthogonality of C_t and the error. Options:
   per-row certificates or an SR/v3b-style probabilistic readout.
4. GPU systems comparison (A3) with real vLLM exact replay vs an INT8 cache plus certificate (needs vLLM on a
   GPU; the PyTorch micro-benchmark is only a proxy).
5. A ppl-aware target (E2): find which certified state error keeps Δppl < 0.1 % (Wave 2 suggests ~5e-2), and
   re-run the allocation with that target.
6. Tightness theorem (C2): a lower-bound family showing T1-c is within a constant factor of the worst case.
7. Other scan models (Mamba-1, RWKV-6/7, GLA) via new adapters (B4).
8. Matrix recurrences (O1): only if an a posteriori H plus product-based κ changes 1e7 → ≤ 1e3.

## 8. Open questions for the evaluator
1. Is "certified bounded prefill/decode consistency" (instead of bitwise replay) a contribution reviewers value,
   given exact replay exists?
2. Is the realized-defect certificate too close to "measuring the error"? Where exactly is it informative?
3. Does T7 v3b survive the comparison with arXiv 2411.13601?
4. Should the paper target numerical analysis (needs a tightness theorem) or ML systems (needs GPU numbers)?
5. Given Q-Mamba DSQ and ReplaySSM, is "certified versions of existing state-cache schemes (DSQ scales, low-precision
   checkpoints + replay)" a stronger framing than proposing new quantizers?

## 9. File map
- `README.md`: reading order.
- `reports/FINAL_REPORT.md`: verdict and odds.
- `reports/WAVE1_REPORT.md`, `reports/WAVE2_REPORT.md`, `reports/WAVE3_4_STATUS.md`.
- `reports/KAGGLE_BATCH_REPORT.md`: Kaggle batch results and P1–P7 grades.
- `reports/WAVE5_REPORT.md`: Wave 5 + 5b results and P8–P17, P13v grades.
- `reports/RESULTS_SUMMARY.md`, `reports/CHECK_COUNTS.txt`: mechanical.
- `PROOF_LEDGER.md`, `DECISION_LOG.md`, `PRIOR_ART_AUDIT.md`, `counterexamples/CE-0{1,2,3}`, `NEXT_RUNS.md`.
- `runs/wave1|wave2|wave3|wave5|kaggle/` (Wave 5 Kaggle: `kaggle/w5/<job>/`): raw JSON lines, progress, stdout tails.
- `scripts/`: `run_synthetic.py`, `run_model_eval.py` (`--scope`, `--defect`, `_gNN`, `_col` quant names),
  `gpu_cache_bench.py`, `summarize_cassq.py`, `count_checks.py`, `col_axis_diag.py` (row/col/g32/rank-1 state error on real states; quant names `_r1`, `_r1_gNN`).
- `kaggle/make_cassq_kernels.py` (parallel runner `par` since Wave 5). `scripts/verify_claims.py`: 167 mechanical claims.
- New quantizers (Wave 5): `Rank1IntQuantizer(mode="sr", cmode="pow2"|"lag")`, `ScaledFloatQuantizer` (MXFP8 layout), FP8 formats in `FloatQuantizer` (explicit range check).


## 10. Completeness audit for this handoff (16/12/2026, rule 20)
Done mechanically, not by re-reading from memory:
1. Every assistant message of the session (170 text blocks, 14–16/12/2026, both the GPTQ and CASS-Q lines) was
   extracted from the transcript. Every number in them was compared with the text of both branches after thousands
   separators were normalized. Two misses: one was a tokenization artefact (both totals are present in D9 #13). The
   other, the GPTQ calibration seeds 1 and 2, is present in `docs/HANDOFF.md` §5.2b on the GPTQ branch.
2. Identifiers (arXiv ids, P/R/E/C ids, CE ids, quoted code terms) were checked the same way. The only items missing
   are, on purpose: Kaggle account names (never written to the repo), commit hashes (in git history), progress bars.
   "A2b" (GPTQ fixed-damping baseline) was later run and is documented in GPTQ `docs/HANDOFF.md` §5.6 under that name.
3. Scratchpad files that are not in the repo, by category:
   - Kaggle kernel folders/metadata: account-specific, rebuilt by the builder scripts.
   - Copies of papers (arXiv 2610.18139, 2609.31560, Zenodo 24281200): cited, not redistributed.
   - Smoke and quick tests (`smoke/`, `w2test/`, `syn_quick.jsonl`, `fake.jsonl`): superseded by the full runs.
   - Draft notes (`assessment.md`, `results_section.md`, `e5b.md`, `sum.md`): superseded by `docs/RESEARCH.md`,
     `experiments/results/summary.md` and `reports/RESULTS_SUMMARY.md`.
   - HF cache, and the session's own transcript extracts.
   - The GPTQ Kaggle logs in the scratchpad are the raw JSON-stream form of the kernel stdout already in GPTQ
     `experiments/results/kaggle/*_kernel_stdout.log`. Two were checked line by line: the counts of DONE/diag/layer lines
     are identical.
   None of these carries a result that is absent from the repo.
4. Numbers: `python scripts/verify_claims.py`, 91/91 claims match the raw files. Checks:
   `python scripts/count_checks.py`, 593 540 432, 0 violations. Tests: 776 pass.
5. Third pass (D10): subagent reports, ad-hoc analysis outputs, code-to-doc coverage, stale summaries, and the full web
   search log. It found and fixed one unrecorded prior-art paper (GPTQ line: MaCa, arXiv 2602.07465), the missing CASS-Q
   search log (`PRIOR_ART_AUDIT.md` §8), stale TL;DR rows, and the missing open-item status in PROOF_LEDGER.
6. Fourth pass (D11): each of the user's 21 messages (plus the mid-turn instructions) was matched to its record in a
   HANDOFF §1 or in RULES: all present. Numbers and ids in my 100 non-empty internal reasoning blocks were checked
   against the repo; nothing new appeared, only a tokenization artefact and a GPU-placement detail that is already in GPTQ HANDOFF §7.2.
   Every error type raised during the CASS-Q phase (OOM ×6, solver, grad, import, API, value/type errors in my own
   snippets) was checked: each is documented (WAVE1_REPORT incident table, D8/D9, REPRODUCE §3) or was a
   throw-away typo. The one new useful item, the transformers 5.27 cache API, went into REPRODUCE §11.
   All 6 CASS-Q Kaggle kernels have their outputs in `runs/kaggle/`.


## 11. Wave 5 audit (17/12/2026)
- Every Wave 5 number in WAVE5_REPORT, HANDOFF TL;DR and NEXT_RUNS is a `verify_claims.py` claim. Result: 167/167 OK.
- All 13 Kaggle kernels show exit 0 for every command (`runs/kaggle/w5/*/progress.log`). Only `out/` and the progress
  logs were copied; the code tree that the first kernels left in their output was not.
- Local runs: `runs/wave5/` (A4 + A4 nonnormal variations, E2 allocation). No other Wave 5 result exists outside
  the repo; the scratchpad holds only smoke tests (tiny configs, used to check that the code runs).
- Predictions P8–P17 and P13v were committed in NEXT_RUNS before the results. The one exception is P17 (one smoke
  configuration had been seen) and is stated there.
