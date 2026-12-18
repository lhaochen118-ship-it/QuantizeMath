# QuantizeMath · Minimax rotation and finite-grid feedback

[Sổ tay 10 hướng và các biến thể](ideas/README.md) · [Bàn giao bài 1](ideas/01-minimax-rotation/README.md) · [Protocol for new ideas](AGENTS.md)

**V9–V10** · [Per-row group rotations](ideas/01-minimax-rotation/schur-bank/README.md) · [Matched control](ideas/01-minimax-rotation/shared-control/README.md) · [Compact buffers](ideas/01-minimax-rotation/compact-coset/README.md) · [Finite-grid sharing bound](ideas/01-minimax-rotation/sharing-limit/README.md)

V6–V8 · Direction 1 · [Paper draft](docs/ROTATION_PAPER.md) · [Main theorem on rotation bits](docs/PIVOT_THEOREM.md) · [Angular calibration](docs/ANGULAR_THEORY.md) · [Results](docs/ANGULAR_RESULTS.md) · [Reproduction](docs/ANGULAR_REPRO.md)

For a fixed partition of d dimensions into k blocks, we derive a rotation-codebook excess term of order 2 raised to the power −2B/(d−k) at a fixed nontrivial condition cap. The finite-grid GPTQ experiments test the effect of calibration magnitudes separately. See [audited measurements](experiments/results/angular/summary.md). Run `python experiments/angular_audit.py` with NumPy. The draft and proofs await outside review.

V5 · [Bounded-condition minimax proofs](docs/BOUNDED_THEORY.md) · [V5 results and execution spec](docs/BOUNDED_RESULTS.md) · [Audited numbers](experiments/results/bounded/summary.txt). Run `python experiments/bounded_audit.py` from the repository root with NumPy.

[V4 generalization and equal-byte tests](docs/BUDGET_RESULTS.md) · [paired results](experiments/results/budget/summary.txt).

Branch `research/minimax-rotation-feedback`. Start with the [V3 findings and execution notes](docs/QuantizeMath_V3.md), [minimax paper draft](docs/QuantizeMath_Research.md), [second proof of T2](docs/rotation_proof_audit.md) and [execution specification](docs/Research_Execution_Specification.md).

The finite-grid pilot tests six MLP up projections of Pythia-14M. Code refinement explains most of the gain over strongly damped GPTQ. The smaller incremental gain from block rotations, storage costs and negative findings are in the [paired audit](experiments/results/rotation3/summary.txt). The Gaussian minimax guarantee uses different assumptions. See [working rules](docs/RULES.md) before scheduling experiments. No model download is needed to check the saved results.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python experiments/rotation_audit.py --repo
python experiments/finite_smoke.py
python experiments/finite_audit.py
```

---

## Earlier work on GPTQ calibration


**The price of calibration: an exact theory (minimax, free probability, Stein) of GPTQ‑type second‑order quantization.**

GPTQ/OBS/LDLQ (equivalently Babai nearest plane) compensate rounding errors using a Hessian estimated from `n` calibration tokens. Viewed this way, quantization is a *statistical estimation* problem. The gap between calibration (in‑sample) error and held‑out error is largest exactly where practice now operates: rare MoE experts, wide `down_proj`, and small calibration sets. This branch develops an exact theory of that gap and checks it on a real MoE model.

The full write‑up (Vietnamese, Parts I–IX, with theorems, proofs, assumptions, counterexamples, prior art and an honest assessment) is in [`docs/RESEARCH.md`](docs/RESEARCH.md).

A complete hand‑off for a follow‑up session (hypotheses, reasoning, positive and negative findings, failed runs, infrastructure lessons, pending runs, ranked next steps) is in [`docs/HANDOFF.md`](docs/HANDOFF.md). Working rules for follow‑up sessions: [`docs/RULES.md`](docs/RULES.md).

## Main results

| # | Statement | Status |
|---|---|---|
| Thm 1 | Exact finite‑sample law of undamped GPTQ under Gaussian inputs: E test = Δ²/12 Σ_t D_t (n−1)/(n−1−p_t), E in‑sample = Δ²/12 Σ_t D_t (n−p_t)/n. With isotropic inputs GPTQ loses to RTN out of sample by a factor (1/c)·ln(1/(1−c)), where c = d/n | proved; Monte Carlo agreement ≤ 0.02% |
| Thm 2 | Over all covariances with given pivots (D_t), undamped GPTQ is **minimax and an equalizer** among all linear feedback rules learned from calibration. The minimax risk is +∞ when n ≤ d, and **every fixed damping has unbounded worst case** | proved; checked (S7) |
| Thm 3 | After a Haar rotation, the pivot profile converges to D(α) = 1/S_μ(−α), where S_μ is Voiculescu's S‑transform. **Universal optimism ceiling:** test/in‑sample ≤ ln(1/(1−c)) / (c(1−c/2)), which equals 1.85 at c = ½. Corollary: price of a random rotation vs the optimal one | proved; checked (S3) |
| Thm 4 | Damping: the derivative at 0⁺ is negative for every Σ; a diagonal Σ makes RTN optimal; δ* = θ*/n + o(1/n) with explicit θ*, i.e. a **1/n law (not (d/n)^{1/3})**. The value of damping is Θ(n⁻²), while the cost of calibration is Θ(n⁻¹) | (a)–(c) proved, (d) sketch; checked (S4–S6, E3) |
| Prop 5 | **Stein‑GPTQ:** a Baranchik shrinkage of each step's compensation, s_t = (1 − (p_t−2)/(n−p_t+3)·(1−R_t²)/R_t²)₊. No hyper‑parameters, O(d) extra cost. Conditional domination is proved; unconditional domination is Conjecture 1 | proved (conditional); 20/20 synthetic wins |
| Cor 6 | MoE: starvation threshold n_e ≤ d; at first order, natural and balanced calibration allocation tie; optimal allocation follows a square‑root law n_e ∝ √(π_e K_e) | proved |

**Prior art, credited and not claimed:**
- The decomposition "GPTQ error = sum of ridge prediction errors", used here as Lemma 1, and unit cross‑validation of the damping are due to Chen & Yeh (Zenodo 10.5281/zenodo.24281200).
- Generalization *bounds* are due to George & Saab (arXiv:2609.31560).
- The rotation–feedback optimum d·det(H)^{1/d} is due to Keung et al. (arXiv:2610.18139).

See `docs/RESEARCH.md` Part VI.

## Real‑model validation (Granite‑3.0‑1B‑A400M MoE, CPU, WikiText‑2)

See `docs/RESEARCH.md` Part VII.2 and `experiments/results/summary.md`. All numbers in both are generated by `experiments/summarize_results.py` from the raw JSON files.

## End‑to‑end GPU results (Kaggle T4)

OLMoE‑1B‑7B, perplexity WikiText‑2 / C4, calibration seed 0 (3‑seed means in `experiments/results/summary.md`). FP16: 7.488 / 11.808.

| bits | group | calib seqs | RTN | GPTQ rel=1% | GPTQ‑CV | Stein+CV |
|---|---|---|---|---|---|---|
| 3 | 128 | 16 | 9.883 / 13.963 | 10.303 / 13.894 | 9.433 / 13.362 | **9.372 / 13.325** |
| 3 | 128 | 128 | 9.883 / 13.963 | 9.239 / 13.256 | 9.205 / 13.208 | **9.137 / 13.203** |
| 4 | per‑channel | 16 | 8.426 / 12.718 | 8.542 / 12.612 | 8.306 / 12.509 | **8.296 / 12.499** |
| 4 | per‑channel | 128 | 8.426 / 12.718 | 8.278 / 12.478 | 8.235 / 12.454 | **8.235** / 12.466 |

Over 3 calibration seeds: with 16 sequences, Stein+CV beats GPTQ‑1% on every seed (closing 22–28% of the gap
to FP16) and cuts the seed‑to‑seed spread up to ~3.7×; GPTQ‑1% is worse than RTN on average on WikiText‑2 but
not on every seed. With 128 sequences the gain is ~5% at 3 bit (same sign on all seeds) and absent at 4 bit
per‑channel. A negative CPU result
(Granite, 3 bit, 64 sequences: CV loses to 1%) is reported in `docs/RESEARCH.md` and `docs/HANDOFF.md`.
Qwen2.5‑7B (dense, 1 seed): at 3 bit / 16 sequences Stein+CV closes 36% of the GPTQ‑1% gap to FP16 on WikiText‑2
(8.940 → 8.189; FP16 6.833) and 32% on C4; CV picks damping 0.75 for `down_proj` (d = 18944). At 128 sequences
GPTQ‑1% gave NaN in fp16 (all of layer‑3 `down_proj` became non‑finite; fp32 compute gives 8.163) while CV gave 8.052. At 4 bit per‑channel / 16 sequences:
GPTQ‑1% 8.052, CV 7.718, Stein+CV 7.700 (WikiText‑2; on C4 Stein+CV 12.860 is slightly worse than CV 12.844). Details in `docs/HANDOFF.md` §5.3; the
fp32 diagnostic rerun and the two missing 4‑bit runs (jobs `qcal-qwen7b-fp32`, `qcal-qwen7b-4bit`) are described in §5.4.

Caveat found afterwards: the CV grid tops out at rel = 0.75 and 97–98% of OLMoE matrices at 16 sequences hit that
ceiling (`experiments/results/cv_damping_analysis.txt`). **Negative result for CV (41 test cases, `docs/HANDOFF.md` §5.6):**
a single fixed damping rel = 1.0 beats CV in 8/11 configurations on WikiText‑2 (6/11 on C4), so the end‑to‑end gain
comes mostly from using much larger damping than 1%, not from CV's per‑matrix adaptivity. Stein+CV still beats the
best fixed damping (picked in hindsight) in 8/11 configurations on WikiText‑2.

Run on Kaggle (credentials stay in the Kaggle CLI config, never in the repo):

```bash
python experiments/kaggle/make_kernels.py OUTDIR KAGGLE_USER qcal-olmoe
kaggle kernels push -p OUTDIR/qcal-olmoe --accelerator NvidiaTeslaT4
kaggle kernels output KAGGLE_USER/qcal-olmoe -p RESULTS_DIR   # after it finishes
```

## Layout

```
qcalib/core.py            numpy reference: GPTQ, Lemma 1 predictor, free-probability profiles (Thm 3), ridge deterministic equivalents (Thm 4e)
qcalib/torch_ops.py       float64 torch GPTQ (lazy batch), held-out predictor, K-fold CV damping, Stein-GPTQ
experiments/synthetic_checks.py      S1–S8 (all theorems, Monte Carlo)
experiments/theory_numbers.py        closed-form numbers quoted in the text
experiments/collect_activations.py   hook-based layer-input collection (granite / qwen)
experiments/layerwise_validation.py  E1/E2 (n-sweep) and E5a (per expert)
experiments/damping_scaling.py       E3 (empirical δ* vs n, θ*/n law)
experiments/stein_real.py            E4 (Stein-GPTQ on real layers)
experiments/e2e_moe_ppl.py           E5b (end-to-end perplexity, sequential layer-wise quantization)
experiments/summarize_results.py     JSON -> markdown tables
experiments/analyze_cv_damping.py    which damping CV picked (grid-ceiling share, rel/(d/n), n-exponent)
experiments/kaggle/                  self-contained GPU pipeline (OLMoE, Qwen), kernel generator, watch scripts
experiments/tests/                   correctness tests for the GPU pipeline incl. fp32/diag mode (tiny models)
experiments/explorations/            first exploratory scripts (superseded by synthetic_checks.py)
experiments/cpu_queues/              CPU run order actually used
experiments/results/                 raw outputs; logs/ = CPU run logs; kaggle/ = GPU results, failed_runs/
docs/HANDOFF.md                      full hand-off for a follow-up session
```

## Reproduce

```bash
pip install -r experiments/requirements.txt   # exact versions used
bash experiments/download_data.sh WORKDIR       # WORKDIR/data = DATA_DIR
python experiments/synthetic_checks.py            # S1–S8, a few minutes on CPU
python experiments/theory_numbers.py
python experiments/collect_activations.py --model granite --layers 4 12 20 --out ACT_DIR --data DATA_DIR
python experiments/layerwise_validation.py --act ACT_DIR --out experiments/results
python experiments/damping_scaling.py --act ACT_DIR --out experiments/results
python experiments/stein_real.py --act ACT_DIR --out experiments/results
python experiments/e2e_moe_ppl.py --data DATA_DIR --method cv --bits 3 --ncal 8
python experiments/summarize_results.py > experiments/results/summary.md
```

`DATA_DIR` must contain `wt2_train.parquet` and `wt2_test.parquet` (WikiText‑2 raw, from the HF dataset `Salesforce/wikitext`). Activations (several GB) are not committed. Model: `ibm-granite/granite-3.0-1b-a400m-base`.
