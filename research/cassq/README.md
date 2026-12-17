# CASS-Q — Certified Associative-Scan Quantization (research branch `research/cassq-v1`)

Research question (from `SPECIFICATION.md`): when the summaries of an associative (affine) scan, as in Mamba2's
chunked SSD, are quantized, can we issue *certificates*? A certificate is a computable bound on the state and
output error. The bound should hold for any scan topology, be tight enough to be useful, and support allocating
precision across scan nodes.

## Read in this order
0. `HANDOFF.md`: the complete handoff of this chat (hypotheses, findings, Kaggle batch, next steps).
0b. `REPRODUCE.md`: environment, data (URL + SHA-256), and the exact command behind every file in `runs/`.
    `python scripts/verify_claims.py` re-derives every quoted number from the raw files.
1. `reports/FINAL_REPORT.md`: the verdict, positive/negative counts, and honest acceptance assessment.
2. `PRIOR_ART_AUDIT.md`: what is already known (T1/T2 as mathematics are not new).
3. `PROOF_LEDGER.md`: statements and proofs T0–T7 (T7 v3b is the candidate contribution), plus open items.
4. `DECISION_LOG.md`: D0–D12, including the Wave 2 pre-registration (D4), every change after it (D5), the re-grading (D6),
   the R2 rank-1 direction (D7), the self-audits with all errors found and fixed (D8–D11) and the Wave 5 code review (D12).
5. `reports/WAVE1_REPORT.md`, `reports/WAVE2_REPORT.md`, `reports/WAVE3_4_STATUS.md`, `reports/KAGGLE_BATCH_REPORT.md`,
   `reports/WAVE5_REPORT.md` (Wave 5 + 5b, 17/12/2026).
6. `reports/RESULTS_SUMMARY.md`: a mechanical table of every run (`python scripts/summarize_cassq.py`).
7. `counterexamples/`: CE-01..CE-03.
8. `NEXT_RUNS.md`: the queue of directions for the next batch (latest: "Wave 6 queue").

## Code
- `cassq/`: library (model adapter, scan DAGs, quantizers, bounds, allocators, runtime, eval).
- `tests/`: M01–M14 + T6/T7 (`python -m pytest -q tests`, ~1 min with `CASSQ_THREADS=1`).
- `scripts/run_synthetic.py`: Wave 1 sweep. The `CASSQ_SR` environment variable selects the SR certificate
  version: v2 / v3 / v3b.
- `scripts/run_model_eval.py`: Wave 2/3 on HF Mamba2 (cert / decode / alloc / ppl).
- `scripts/summarize_cassq.py`: regenerates `reports/RESULTS_SUMMARY.md` (all of `runs/`, Kaggle included).
- `scripts/count_checks.py > reports/CHECK_COUNTS.txt`: total checks and violations.
- `scripts/col_axis_diag.py SIZE T OUT`: row/col/g32/rank-1 state-quantization error on real Mamba2 states (`CASSQ_DATA`).
- `research/cassq/package_v2/`: the specification package as received (its reference tests pass).

## Reproduce
Data: WikiText-2 raw parquet (`wt2_test.parquet`) in `$CASSQ_DATA`. Models `AntonV/mamba2-130m-hf` and
`AntonV/mamba2-370m-hf` are fetched from the HF hub.

Peak RAM is ~9 GB for 130m at 2048 tokens with the framework capture. The lean capture is used automatically
above that size. Run **one model job at a time** on a 15 GB host.
