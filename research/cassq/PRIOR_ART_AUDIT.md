# CASS-Q — Prior-art audit (Wave 0)

Date: 16/12/2026.

**Depth of reading (stated honestly).** The specification asks for full texts and appendices. This audit is
based on:
- web-search results;
- arXiv/abstract pages and repository READMEs, as summarised by the search tool;
- one full-text fetch attempt.

No full paper text was read. Every row below is therefore marked **abstract-level**. The one paper whose theorems
could decide kill criterion 1 (Mathias 1995) could not be obtained: SIAM returned HTTP 403, and the eScholarship
PDF found turned out to be a different paper (fast matrix multiplication). A next session must read the full texts
marked "MUST READ" before any novelty claim is written into a paper.

## 1. Sources checked

| # | Work | Verified existence | Scope (from abstract / README) | Overlap with CASS-Q |
|---|---|---|---|---|
| 1 | Mathias, *The Instability of Parallel Prefix Matrix Multiplication*, SIAM J. Sci. Comput. 16(4):956–973, 1995, doi 10.1137/0916056 | yes (SIAM, researchr) | error bounds for parallel-prefix computation of partial products of a matrix sequence; instability in a bisection eigenvalue code | **High for T1/T2 as mathematics**: an affine scan is a prefix product of augmented matrices [[A, b], [0, 1]]. Full text not read, so we do not know whether it has the exact per-node expansion or topology-specific weights. **MUST READ** |
| 2 | Higham, *Accuracy and Stability of Numerical Algorithms* (2nd ed.), Ch. 3–4, 8 | standard reference | forward/backward error of products, summation trees (pairwise vs recursive), triangular systems | the telescoping identity behind T1, and the "tree shape changes the bound" observation for summation (depth log n vs n), are textbook material |
| 3 | Mezzarobba, *Rounding error analysis of linear recurrences using generating series*, arXiv 2011.00827 | yes | sequential linear recurrences; errors "largely cancel" | sequential only; no scan topology, no quantization |
| 4 | Connolly, Higham, Mary, stochastic rounding probabilistic error analysis (SISC 2021) — *known to the author, not re-fetched* | not re-verified this session | Azuma-type bounds for SR in inner products / recursive summation | the SR concentration idea behind T7 is known; applying it to scan DAGs and summary quantization is the incremental part |
| 5 | LoReS, arXiv 2611.01864 (Nazari, Tumma, Rus, Rusch) | yes (arXiv, GitHub camail-official/LoReS) | recurrent-state quantization during decode: value-axis scale groups, decay-based mixed precision, stochastic rounding; 8-bit state on Qwen-3.5 9B, Nemotron-H 8B, Kimi-Linear | **decay-aware precision + SR for recurrent states are taken**. No topology / prefill-scan certificate reported in the abstract |
| 6 | DAMP, arXiv 2608.27513 | yes (v2 30/09/2026) | GDN/KDA state compression; keeps high-risk channels in FP16 by quantization error × decay-based retention | decay-aware *state-cache* bit allocation is taken |
| 7 | STEPQuant, arXiv 2609.38169 | yes | lifetime-aware bit allocation for delta-rule states; error "feeds back through each update"; heads with longer half-life accumulate more | **closest in spirit to suffix weights** (error × retention). Applies to state-cache channels, not to scan-tree nodes. **MUST READ** for any claim about suffix weighting |
| 8 | Preserving Updates (LRB/BDR), arXiv 2610.15709 | aggregator listing only (arXiv page not reached) | small updates lost under repeated requantization; low-rank bypass; directional rounding | decode-chain requantization error; empirical |
| 9 | LinQuant, arXiv 2610.39418 (Tumma, Nazari, Cherukuri, Rus, Rusch) | yes (arXiv, GitHub) | seven functional invariances for low-precision recurrent *prefill*; builds on SSDi8 | low-precision prefill is taken; no certificate mentioned |
| 10 | SSDi8, ICLR 2026 (arXiv id 2608.21952 per one listing; unusual, verify) | ICLR page yes | persistent INT8 path inside SSD; W4A8/W8A8, 1.4× | low-precision chunked SSD arithmetic is taken |
| 11 | Quamba (ICLR 2025), Quamba2 (ICML 2025), Q-Mamba (Findings ACL 2025) | per specification (not re-fetched) | SSM PTQ, state-group quantization, state-cache quantization | taken, as the specification says |
| 12 | Control-theoretic view of Mamba (ICML 2026) | per specification | BIBO / LPV / CQLF certificates | stability certificates, not rounding certificates |
| 13 | vLLM RFC #55524 + PRs #55525, #55627, #55905, #57539; TensorRT-LLM PR #22294; vLLM PR #68337 (fp32 SSM cache default) | yes (GitHub listings) | exact replay: fp32 boundary state + replay of the partial chunk ⇒ bitwise prefill/decode equality; reports 0.80–1.05 ms vs 0.37–0.40 ms per layer and ~43 MiB extra per sequence for one config; bf16 cache gave 0/88 matching steps after a boundary | the engineering baseline. CASS-Q gives *bounded*, not bitwise, consistency |
| 14 | Megatron-LM PR #8975 (independent SSM oracles) | yes (listing) | notes the prefill reference rounds incoming state and C·B blocks to bf16 | evidence that real prefill paths contain internal rounding nodes, i.e. local defects exist |
| 15 | ScanWeaver, arXiv 2606.00601 | per specification | compiler lowering of affine recurrences to associative scans | no numerical certificate known |
| 16 | Other 2026 state-quantization papers surfaced by the search: Joint KV+state (2611.38968), Low-Bit GDN with gradient-aware allocation (2610.39931), Scale–State feedback (2610.15139, NeurIPS 2026), DASC (2608.30386), PACE (2610.29545), Low-Bit Recurrent States in Hybrid LMs (2609.30950), GDN shared value basis (2612.02307) | listed by search only | recurrent-state quantization in decode | crowded field for state-cache quantization; none appeared to target scan-topology certificates |

Searches run (web): LinQuant; LoReS; DAMP; "rounding error analysis parallel prefix scan … tree topology linear
recurrence"; Mathias parallel prefix; vLLM exact replay; "Mamba chunked scan numerical error certificate prefill
decode …"; Preserving Updates; STEPQuant; SSDi8; recursive doubling / Sameh–Brent. No search found a
topology-dependent rounding certificate for quantized scans in recurrent LMs. The Sameh–Brent recursive-doubling
stability analysis was not found and should be checked by a next session.

## 2. The specification's seven audit questions

| Q | Question | Answer (abstract-level) |
|---|---|---|
| 1 | Local-node error decomposition for quantized affine scans? | As *mathematics*: almost certainly yes in substance, via prefix-product error analysis (Mathias 1995, Higham). For *quantized scan summaries in recurrent LMs*: none found. |
| 2 | Bound over all parenthesizations using suffix-gain weights? | Not found. Higham's summation-tree analysis is the scalar-sum analogue (depth-dependent constants). |
| 3 | PTQ optimizing precision across *internal scan nodes*? | Not found. LoReS/DAMP/STEPQuant allocate across state channels / heads in the decode cache. |
| 4 | Compact certified alternative to vLLM exact replay? | Not found. Exact replay gives bitwise equality; no bounded-consistency certificate found. |
| 5 | LinQuant / SSDi8 topology-robust certificate? | Not mentioned in their abstracts / READMEs. **MUST READ** full texts. |
| 6 | Tighter than a naïve sum-of-errors bound? | Measured (Wave 1/2): the naïve κ = 1 bound is ~10× looser than the suffix-weighted one on scalar-decay families (median). But it must be compared with the *right* naïve baseline; see the Wave 1 report. |
| 7 | Certifies a nontrivial low-precision configuration on an actual model? | Wave 2 report. |

## 3. Novelty decision (also DECISION_LOG D1)

- **Not novel.** T0 (classical); T1/T2 as mathematics (prefix-product perturbation identity); T3 (triangle
  inequality); T4 (standard convex analysis); T5.
- **Possibly novel as an application package:** suffix-weighted certificates for quantized *scan summaries* in
  recurrent LMs; certified prefill/decode discrepancy as a compact alternative to replay; allocation over scan
  nodes; T7 SR concentration for scan DAGs.
- **Strongest threat:** STEPQuant/LoReS-style "error × retention" weighting is the same intuition as κ_v for the
  decode chain. CASS-Q's difference is the scan-tree topology and the certificate (bound) semantics, versus their
  empirical allocation. This difference is real but narrow.
- **Kill criterion 1** ("central theorem already established") is met for T1 *as a theorem*. Under the
  specification's rule this calls for a pivot memo, which is section 4 below. The work continues on the narrowed
  claim, because the specification's remaining kill criteria are empirical and cheap to test.

## 4. Pivot memo (short)

Do not sell CASS-Q as "a new error theorem for scans". If the paper is pursued, the defensible claims are
empirical/systems claims backed by valid certificates:
1. Certified bounded prefill/decode consistency for Mamba2 at a stated memory cost, compared with exact replay.
2. Topology-aware node-level precision allocation that saves bits at a fixed certified target.
3. T7, if the run-time caps (O3) can be made computable without the exact reference.

Whether these hold is decided by Waves 2–3. See `reports/WAVE2_REPORT.md`.

## 5. Addendum (16/12/2026, after T7 v3/v3b): prior art on stochastic-rounding concentration

Searched: "stochastic rounding variance probabilistic error bound Bernstein martingale"; "stochastic rounding
error analysis Freedman Bernstein inequality martingale". Abstract-level only.

| Work | Content (abstract-level) | Overlap with T7 v3b |
|---|---|---|
| El Arar, Sohier, de Oliveira Castro, Petit, *Stochastic rounding variance and probabilistic bounds: a new approach*, arXiv 2207.10321 (SISC 2023) | variance lemma + Bienaymé–Chebyshev for SR; inner product, Horner | variance-based SR bounds are known (Chebyshev, i.e. polynomial tails) |
| El Arar et al., *Bounds on non-linear errors for variance computation with SR*, arXiv 2304.05177 (SISC 2024) | variance route and Azuma–Hoeffding martingale route; pairwise summation gives a log(n)·u-type bound | martingale + tree-shaped (pairwise) computations under SR are known |
| de Oliveira Castro et al., *Error analysis of sum-product algorithms under stochastic rounding*, arXiv 2411.13601 (2024, rev. 2025) | **errors in computation DAGs form a martingale**; recursive bound on the increments; Azuma–Hoeffding; Doob–Meyer split into martingale + predictable drift | **high**: the DAG-martingale structure of T7 is already there for floating-point SR. **MUST READ** |
| *Bias- and variance-aware probabilistic rounding error analysis*, arXiv 2404.12556 | Bernstein inequality with the first two moments of rounding errors, assuming *independent* errors | the variance-adaptive (Bernstein) idea is known for independent errors |
| Connolly, Higham, Mary (SISC 2021) | Azuma for SR in recursive summation / inner products | the base result |

**Revised novelty of T7 v3b: incremental.** Martingale structure on DAGs (2411.13601) and Bernstein-type
variance-aware SR bounds (2404.12556) both exist. What remains specific to CASS-Q:
1. SR of *quantized summaries*, whose scale (absmax/q_max) depends on earlier errors. CE-02/CE-03 show why a
   naive cap fails. The fix is to use the *predictable realised* scale.
2. Vector-valued (Hilbert-space, dimension-free) increments, weighted by certified suffix gains of a scan DAG.
3. A run-time computable, realised-variance bound (supermartingale + Ville + λ-grid). It needs no prior bound on
   the increments.

Whether (1)–(3) are new needs a full-text read of 2411.13601 and 2404.12556. Until then, T7 v3b should be
presented as "a careful application/adaptation", not as new probability theory.

## 6. Full-text check (A1', 16/12/2026): arXiv 2411.13601 v2 and 2404.12556 v3 (HTML versions)

| Question | 2411.13601 (de Oliveira Castro, El Arar, Petit, Sohier; v2 28/08/2025) | 2404.12556 (Bhola, Duraisamy; v3 07/03/2026) | T7 v3b (this work) |
|---|---|---|---|
| Inequality | Azuma–Hoeffding (their Lemma 4), with *deterministic* increment bounds uC_i (Lemma 7); Doob–Meyer for drift | Bernstein (Lemma 4, Thm 5) for **i.i.d.** per-operation errors (explicitly "differs from stochastic rounding"); Hoeffding variant | supermartingale + Ville with **predictable** per-entry variance p(1−p)s² (Bennett) and a λ-grid |
| Value space | scalar outputs (relative error) | scalar / componentwise | **Hilbert-space** (vector state) norms, dimension-free |
| Structure | computation DAGs/trees (sum-product); sensitivity via a propagated condition number K | dot products / matvec | scan DAGs with certified suffix gains κ_v |
| Rounding model | floating-point unit roundoff u | floating-point u | **integer grids with data-dependent absmax scales** (the scale depends on earlier errors; CE-02/CE-03 show why caps fail) |
| Run time | a priori form (K uses exact magnitudes) | mostly a priori | **a posteriori**: every quantity comes from the realised scales and computed values |

**Conclusion.** The DAG-martingale idea (2411.13601) and Bernstein-type variance awareness (2404.12556) are prior
art and must be cited. The combination in T7 v3b is not in either paper:
- predictable realised variance of integer stochastic rounding with data-dependent scales;
- Hilbert-space suffix-weighted increments;
- run-time computability.

T7 v3b is therefore a **defensible incremental contribution** (an application/adaptation with a new technical
ingredient), not new probability theory. The status of item A1' changes from "MUST READ" to done.

Still open: the Pinelis (1994) page check (O4) and Mathias (1995).

## §7 State-cache quantization and replay for SSMs (added in audit D8: missed before)
| Work | What it does | Overlap with CASS-Q | What CASS-Q adds |
|---|---|---|---|
| Q-Mamba (Chen T., Chen Y., Wang, Xu, Zhu, Cheng; Findings ACL 2025, DOI 10.18653/v1/2025.findings-acl.551) | PTQ of Mamba weights, activations **and the state cache**. *Decoupled Scale Quantization* (DSQ): separate scales along the state and channel dimensions, against outliers in both. *Efficient Selectivity Reconstruction* for parallel scans. Mamba2-2.7B W8A8H4: 50 % memory saving, −2.13 % average zero-shot accuracy | **R2 (rank-1 scales) is essentially DSQ**. Our col-axis diagnostic (outliers along both P and N) restates their observation | certified per-step defect bound for two-sided scales (Lemma R2) and its use in the T1/T1-chain certificate; ppl numbers on Mamba2 130m with exact fp64 reference. Only the abstract was read (PDF too large to fetch): the exact DSQ scale formula (product form? sqrt balancing? static vs dynamic) is UNVERIFIED |
| ReplaySSM (arXiv 2610.13778) | "Cache SSM inputs, not state": a checkpoint plus a buffer of the last L = 16 inputs (α_j, v_j, k_j), and the state rebuilt by replay; flush folds the buffer into a high-precision checkpoint. Halves state traffic; vLLM, Mamba-2 and GDN models up to 120B. Error analysis assumes independent errors; no certified bound. Mentions Q-Mamba decoupled scales as complementary | our T3 (prefill/decode discrepancy) and the GPU replay bench (replay of 255 tokens costs about 41 fp32 steps) study the same trade-off. Their L = 16 makes replay cheap; our 255-token replay is a different regime | T1-chain/T7 certificates could certify the replayed state and a low-precision checkpoint: a concrete next direction (NEXT_RUNS R3) |
| Quamba (arXiv 2410.13229), Quamba2 (ICML 2025, arXiv 2503.22879) | PTQ for selective SSMs: W8A8, W4A8, W4A16; Quamba2 sort-and-cluster of heads/channels for x, per-state-group quantization of B/C | quantization of SSM inputs and parameters, not a certified state cache | certificates |
| SSDi8 (arXiv 2608.21952) | 8-bit quantization of State Space Duality: two axes with distinct outlier distributions, per-channel error correction | same two-axis outlier observation | certificates |
| Mamba-PTQ (arXiv 2407.12397) | outlier channels in recurrent LLMs (< 1 % of channels in in/x/out projections) | outlier observation | — |
| SmoothQuant (Xiao et al. 2023), KIVI (Liu et al. 2024) | per-channel smoothing with sqrt (α = 0.5) migration; KV cache with per-channel keys and per-token values | the sqrt(column absmax) migration in R2 is the SmoothQuant α = 0.5 recipe; row/column axis choice mirrors KIVI | — |

Net effect on the novelty claim: unchanged for T1/T1-chain/T7 v3b (certificates). **R2 and the column-axis study are
not new as quantization ideas** and must be presented as "certified version of Q-Mamba-style decoupled scales".

## §8 Search log for the CASS-Q line (exact queries, in order; added in the D10 audit, extracted from the session log)
Web searches, 15/12/2026, Wave 0:
1. LinQuant functional invariances low-precision linear recurrences arXiv
2. "Quantizing Recurrent Language Models Is Easier Than You Think" LoReS
3. DAMP decay-aware mixed-precision recurrent state quantization arXiv 2026
4. rounding error analysis parallel prefix scan associative scan floating point bound tree topology linear recurrence
5. Mathias "instability of parallel prefix matrix multiplication" SIAM
6. vLLM Mamba2 exact replay prefill decode consistency FP32 boundary state RFC 55524
7. Mamba chunked scan numerical error certificate prefill decode discrepancy bound quantized chunk state SSD
8. "Preserving Updates in Low-Bit Recurrent State Quantization" low-rank bypass bounded directional rounding
9. STEPQuant "When and Where Errors Matter" delta-rule recurrent state quantization error propagation
10. SSDi8 Mamba-2 low-precision prefill INT8 SSD kernel
11. recursive doubling linear recurrence rounding error analysis Sameh Brent stability parallel triangular solver Higham

16/12/2026, T7 novelty (§5–6):

12. stochastic rounding variance probabilistic error bound Bernstein martingale El Arar Sohier Castro Petit
13. stochastic rounding error analysis Freedman Bernstein inequality martingale variance-adaptive bound

16/12/2026, R2 / state-cache prior art (§7):

14. Quamba2 SSM state quantization Mamba2 per-head per-channel state cache int4
15. quantizing Mamba SSM hidden state cache two-sided scaling outlier channels state dimension
16. Q-Mamba state cache quantization decoupled scale arXiv 2025

Full-text reads via the web-fetch subagent, with outcomes:
| read | outcome |
|---|---|
| Mathias 1995, parallel prefix matrix multiplication (SIAM) | **failed**: SIAM 403; the eScholarship PDF was a different paper → C1 still open |
| SR DAG martingale paper (arXiv 2411.13601) and 2404.12556 | read; comparison in §6 |
| Q-Mamba DSQ (ACL Anthology preview PDF) | **failed** (HTTP 404) |
| Q-Mamba landing page + PDF; ReplaySSM (arXiv 2610.13778) | Q-Mamba: abstract only (PDF > 10 MB limit) → exact DSQ formula UNVERIFIED (R2g). ReplaySSM: HTML read (first ~40k characters verbatim, the rest summarized by the subagent; the 1.8× vs 1.85×/2.10× throughput figures disagree on batch size and need a check against the paper's tables) |

What a next session should search that was not searched: "certified" or "a posteriori" bounds for quantized KV/state
caches in serving systems; Kahan-style compensated scans; interval or affine arithmetic for SSM inference; RWKV-7 and GLA
state quantization (B4).


## 9. Wave 5 prior-art labels (17/12/2026, rule 19)
Two web searches, standard mode. Queries:
- "Mamba SSM state checkpoint quantization requantization error accumulation replay low precision state cache";
- "state space model hidden state cache quantization per-channel scaling decode error accumulation INT8 Mamba2".

The new hits below were seen only as **search-result excerpts**. The full text was not read.
- **Nemotron 3 Super** (arXiv 2604.12374) and **Nemotron 3 Ultra** (arXiv 2606.15007). These NVIDIA reports on hybrid
  Mamba-Transformer models say that:
  - state-cache quantization error **compounds over decode steps**;
  - FP16 round-to-nearest has a recurrent rounding bias, and FP16 + stochastic rounding matches the FP32 cache;
  - block-scaled INT8 + SR is close to FP32, while **FP8 E4M3 degrades accuracy**;
  - **periodic checkpointing** (store and quantize the state every C steps, replay the cached inputs) was explored.
- **ReplaySSM** (2610.13778; already in §7). Its argument is that periodic checkpointing still puts a quantized state
  into the recurrence. Its fix: a high-precision checkpoint drives the recurrence, and a low-precision copy is used only
  for outputs. **Correction to our own wording:** Wave 5 "R3a" quantizes the checkpoint that drives the recurrence. That
  is the periodic-checkpointing regime of Nemotron 3 Ultra, the one ReplaySSM argues against. It is *not* ReplaySSM's
  scheme. In ReplaySSM's scheme our certificate reduces to one realized read-copy defect per step (cert/obs ≈ 1,
  already the state-only + realized setting).

Labels for Wave 5 items:
| item | label |
|---|---|
| error grows with requantization frequency (R3a: per-row INT8 +0.016 % → +0.28 %) | **prior art** (Nemotron 3 Super/Ultra, ReplaySSM) — our numbers only confirm it |
| FP8-e4m3 state cache is worse than INT8 / fails closed on range | **prior art** in substance (Nemotron 3 Ultra: E4M3 degrades); the fail-closed certificate behaviour is ours |
| SR helps state caches | **prior art** (Nemotron 3 Ultra FP16+SR, block INT8+SR); our certificate for SR (T7 v3b, Lemma R2c) is the addition |
| rank-1 INT8 removes the frequent-checkpoint penalty (−0.011 % at chunk 16) | **not found** in the excerpts. The scale scheme is Q-Mamba DSQ (prior art); whether Q-Mamba or Nemotron measured it under periodic checkpointing is **unchecked** (full texts not read) |
| power-of-two scales, `fp8s_*_g32` | **prior art** (OCP MX formats, shift scales); engineering only |
| lagged / static column scales | **prior art** (static calibrated scales are standard, e.g. Quamba) |
| Lemma R2c, Lemma SR-grain, FP8 fail-closed lemma | **ours**, incremental (extensions of T7 v3b / Lemma R2) |
| H_mode = best (A4) | an **a posteriori running bound**: a classical technique (running error analysis); its use for scan certificates is unchecked |
| C4 tightness for norm-only information | **elementary** (one-line attainment argument) |

To read next: the full text of Nemotron 3 Ultra §(state cache) and of ReplaySSM, to decide the "rank-1 removes the
checkpoint penalty" label (queued as W6-12).
