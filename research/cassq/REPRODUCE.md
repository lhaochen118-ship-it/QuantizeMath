# CASS-Q — how to reproduce every result

Written 16/12/2026 (audit D9). Every command here produced a file under `runs/`. The commands were recovered from the
session log and from `kaggle/make_cassq_kernels.py`, not rewritten from memory. Run all commands from the repository
root of branch `research/cassq-v1`.

## 1. Environment
| item | version used |
|---|---|
| Python | 3.13 |
| torch | 2.15.0 (CPU build; Kaggle used its preinstalled torch) |
| transformers | **5.27.1** (pinned; the Mamba2 capture hooks `transformers.models.mamba2.modeling_mamba2.mamba2_scan_forward`) |
| numpy / scipy / pandas / pyarrow | 2.5.3 / 1.18.1 / 3.0.5 / 26.0.1 |
| cvxpy | 1.9.4 (only `tests/test_precision_allocator.py`, as the KKT cross-check) |
| pytest | 9.1 |

```bash
pip install torch transformers==5.27.1 numpy scipy pandas pyarrow cvxpy pytest
```
The model-scale runs are CPU-only. The fallbacks for `mamba_ssm` and `causal_conv1d` (pure PyTorch) are expected and
correct, but slow.

Threads: `CASSQ_THREADS` (default 2). For pytest use `CASSQ_THREADS=1`: about 70 s versus about 380 s with default
threading.

## 2. Data and models
- WikiText-2 raw test split as parquet. It must have a single `text` column and 4 358 rows. Source:
  `https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet`,
  saved as `$CASSQ_DATA/wt2_test.parquet`. SHA-256 of the file used:
  `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`.
- `export CASSQ_DATA=/path/to/dir`. Without it, `run_model_eval.py` falls back to a session-specific path that will not
  exist.
- Models are pulled from the HF hub: `AntonV/mamba2-{130m,370m,780m,1.3b}-hf` (`cassq/model/mamba2_adapter.py`).
- Windows: `tokens_from_parquet` joins the `text` rows with `"\n\n"`, tokenizes once, and takes the first
  `--windows` consecutive non-overlapping windows of `--seqlen` tokens from token 0 (`cassq/eval/quality.py`).
  `scripts/col_axis_diag.py` differs: it joins with `"\n"` and uses tokens 10 000…10 000 + T.

## 3. Memory rules (each was learned from an OOM kill)
- Run **one model job at a time** on a 15 GB host.
- At 2048 tokens the lean capture (our own fp64 SSD scan) is automatic above 2048 × 24 heads. Peak is 4–7 GB.
- At 32K tokens: use `--layers` (cert now honours it and the capture stores only those layers). The capture runs the
  backbone only. Computing fp64 logits over 32K tokens is about 13 GB, and that is what OOM-killed the first 32K
  attempts (D9).

## 4. Tests
```bash
CASSQ_THREADS=1 python -m pytest -q
```
Expected: 776 passed (765 + 11 `package_v2` reference tests).

## 5. Wave 1: synthetic sweeps (`runs/wave1/`)
`run_synthetic.py OUT.jsonl` runs the full grid: 8 scalar families, matrix families, 6 topologies, quantizers,
seeds. That is 864 configurations and 274 672 checks per run. Environment switches: `CASSQ_SR ∈ {v2, v3, v3b}` (SR
certificate, default v3) and `CASSQ_DEFECT ∈ {bound, realized}`.

| file | command |
|---|---|
| `synthetic_run1.jsonl` (T7 v1, worst-case caps; label "T7 prob") | `python scripts/run_synthetic.py research/cassq/runs/wave1/synthetic_run1.jsonl` with the pre-commit v1 code. `local_defect.sr_caps` was later rewritten in place to v2, so **v1 cannot be re-run with current code**. The file is historical (CE-02) |
| `synthetic_run2.jsonl` (T7 v2) | `CASSQ_SR=v2 python scripts/run_synthetic.py …/synthetic_run2.jsonl` |
| `synthetic_run3_t7v3.jsonl` | `CASSQ_SR=v3 python scripts/run_synthetic.py …/synthetic_run3_t7v3.jsonl` |
| `synthetic_run4_t7v3b.jsonl` | `CASSQ_SR=v3b python scripts/run_synthetic.py …/synthetic_run4_t7v3b.jsonl` |
| `synthetic_run5_realized.jsonl` | `CASSQ_SR=v3b CASSQ_DEFECT=realized python scripts/run_synthetic.py …/synthetic_run5_realized.jsonl` |

(The certificate label stored in each record says which SR version actually ran. Use it to check.)

## 6. Wave 2–3: Mamba2 130m / 370m (`runs/wave2/`, `runs/wave3/`), `R = python scripts/run_model_eval.py`
| file | command |
|---|---|
| `wave2/cert_130m_2048_main.jsonl` (first MAIN, T7 v2; superseded) | `$R cert research/cassq/runs/wave2 --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --tag _main` (older code) |
| `wave2/cert_130m_2048_main_v3.jsonl` (current MAIN) | `$R cert research/cassq/runs/wave2 --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --tag _main_v3` |
| `wave2/cert_130m_2048_topo.jsonl` | `$R cert research/cassq/runs/wave2 --seqlen 2048 --windows 2 --chunks 64 --quants int8_rn,int8_sr,bf16 --tag _topo` |
| `wave2/cert_130m_2048_groups.jsonl` | `$R cert research/cassq/runs/wave2 --seqlen 2048 --windows 4 --chunks 256 --topologies sequential --quants int8_rn_g64,int8_rn_g32,int8_rn_g16,int6_rn_g16,int8_sr_g32 --tag _groups` |
| `wave2/decode_130m_2048.jsonl` | `$R decode research/cassq/runs/wave2 --seqlen 2048 --windows 2 --chunk 256 --quants bf16,fp16,int8_rn,int8_sr` |
| `wave2/alloc_130m_2048.jsonl` | `$R alloc research/cassq/runs/wave2 --seqlen 2048 --windows 2 --chunk 64` |
| `wave2/ppl_130m_2048.jsonl` | `$R ppl research/cassq/runs/wave2 --seqlen 2048 --windows 16 --ppl_cfgs framework_fp32,exact_fp64,int8_rn,int6_rn,int4_rn,int8_sr,int4_sr,bf16,fp16` |
| `wave3/cert_370m_2048_main.jsonl` | `$R cert research/cassq/runs/wave3 --size 370m --seqlen 2048 --windows 2 --chunks 256 --topologies sequential --tag _main` |
| `wave3/cert_130m_8192_8k.jsonl` | `$R cert research/cassq/runs/wave3 --seqlen 8192 --windows 1 --chunks 256 --topologies sequential --quants int8_rn,int8_sr,bf16 --tag _8k` |
| `wave3/analytic_memory.json` | analytic; formulas in `reports/WAVE3_4_STATUS.md` |

Defaults: `--quants int8_rn,int6_rn,int4_rn,int8_sr,int4_sr,bf16,fp16`, `--topologies` = all prefix networks,
`--chunks 256,64`, `--scope all`, `--defect bound`. The cert SR certificate is T7 v3b.

## 7. Kaggle batch (`runs/kaggle/<job>/`)
The exact commands are in `kaggle/make_cassq_kernels.py` (dict `JOBS`). Build and push with
```bash
python research/cassq/kaggle/make_cassq_kernels.py OUTDIR KAGGLE_USER cassq-setups cassq-big cassq-ppl cassq-long cassq-r1ppl
```
then run `kaggle kernels push -p OUTDIR/<job>` for each job. Accounts and tokens are supplied by the user and never
stored in the repo. Each kernel embeds the code and data, pins transformers 5.27.1, runs its commands in sequence,
and writes `/kaggle/working/out` plus `progress.log` (exit code per command).

| job | outputs | note |
|---|---|---|
| cassq-big | `big/cert_{780m,1.3b}_2048_{main,outreal}.jsonl` | |
| cassq-setups | `setups/cert_130m_2048_{main,topo}_{outreal,outbound,allreal}.jsonl`, `setups/decode_130m_2048_real.jsonl` | |
| cassq-ppl | `ppl/ppl_370m_2048.jsonl`, `ppl/ppl_130m_2048_extra.jsonl` | |
| cassq-long | `long/decode_130m_8192_8k{,_real}.jsonl` | both 32K cert commands were OOM-killed (exit 137); the 32K files `long/cert_130m_32768_32k_l4*.jsonl` come from the local rerun (§8), host memory in use peaked at ≈ 9.1 GB (`free -m`) |
| cassq-gpubench (T4) | `gpu_cache_bench.jsonl` | `python scripts/gpu_cache_bench.py OUT.jsonl` |
| cassq-r1ppl | `r1ppl/ppl_{370m,780m}_2048_r1.jsonl` | |

## 8. Local runs after the Kaggle batch (`runs/kaggle/col_diag/`, `runs/kaggle/long/`)
```bash
python scripts/col_axis_diag.py 130m 2048 research/cassq/runs/kaggle/col_diag/col_axis_130m.jsonl
```
```bash
python scripts/run_model_eval.py ppl research/cassq/runs/kaggle/col_diag --seqlen 2048 --windows 16 --ppl_cfgs int8_rn_r1,int4_rn_r1,int4_rn_r1_g32 --tag _r1
```
```bash
python scripts/run_model_eval.py cert research/cassq/runs/kaggle/col_diag --seqlen 2048 --windows 1 --topologies sequential,kogge_stone --quants int8_rn_r1,int4_rn_r1,int4_rn_r1_g32,int4_rn,int4_rn_g32 --scope outputs --defect realized --tag _r1
```
The last command was originally typed with `--layers 0,6,12,18`. Before D9, cert ignored that flag, so the file
covers **all 24 layers**, 1 window, chunks 256 and 64. The command above is the faithful equivalent.

32K (P2), after the D9 fixes:
```bash
python scripts/run_model_eval.py cert research/cassq/runs/kaggle/long --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,int8_sr,bf16 --layers 0,6,12,18 --tag _32k_l4
```
```bash
python scripts/run_model_eval.py cert research/cassq/runs/kaggle/long --seqlen 32768 --windows 1 --chunks 256 --topologies sequential --quants int8_rn,int8_rn_g32,bf16 --scope outputs --defect realized --layers 0,6,12,18 --tag _32k_l4_outreal
```

## 8b. Wave 5 (`runs/kaggle/w5/<job>/`, `runs/wave5/`)
Kaggle jobs: every `cassq-w5-*` and `cassq-w5b-*` entry of `JOBS` in `kaggle/make_cassq_kernels.py`. The exact commands
are there; the output directory is the job name without the `cassq-w5-` / `cassq-` prefix. These jobs use the
parallel runner: `par` processes, each with `CASSQ_THREADS = cpu_count // par`. Push the GPU job with
`--accelerator NvidiaTeslaT4`. The kernels were spread over the 4 accounts as 3 + 3 + 3 + 2 (Wave 5) and 1 + 1 (5b).

| job | outputs |
|---|---|
| cassq-w5-r2main | `r2main/cert_130m_2048_{r2f_a,r2f_b,r2c_all}.jsonl` |
| cassq-w5-r2dec-{a,b,c} | `r2dec-{a,b,c}/decode_130m_8192_8k_r1_{a,b,c}.jsonl` |
| cassq-w5-r1ppl13 | `r1ppl13/ppl_1.3b_2048_r1_{a,b}.jsonl` |
| cassq-w5-ppl130 | `ppl130/ppl_130m_2048_w5_{a,b,stateonly}.jsonl` (Δppl against `wave2/ppl_130m_2048.jsonl` exact_fp64, same 16 windows) |
| cassq-w5-r3 | `r3/cert_130m_2048_{r3a,r3c}.jsonl`, `r3/ppl_130m_2048_r3a.jsonl` |
| cassq-w5-b6 | `b6/cert_130m_2048_{main_v3_w4to7,main_outreal_w4to7}.jsonl` (`--win_start 4`: windows 4–7 only) |
| cassq-w5-32k{0,1} | `32k{0,1}/cert_130m_32768_32k_L<layers>{,_outreal}.jsonl` (20 layers, in groups of 4) |
| cassq-w5-gpubench (T4) | `gpubench/gpu_cache_bench_w5.jsonl` (`--wave5`) |
| cassq-w5b-r3v{1,2} | `w5b-r3v{1,2}/ppl_130m_2048_r3v_*.jsonl`, `w5b-r3v2/cert_130m_2048_r3v.jsonl` (Δppl against `r3/ppl_130m_2048_r3a.jsonl` exact_fp64) |

Local (this host, at the same time as the Kaggle jobs):
```bash
CASSQ_SR=v3b python scripts/run_synthetic.py research/cassq/runs/wave5/synthetic_a4_hbest.jsonl --a4
```
```bash
python scripts/run_model_eval.py alloc research/cassq/runs/wave5 --seqlen 2048 --windows 2 --chunk 64 --targets 5e-2,2e-2
```
`runs/wave5/synthetic_a4_hbest_nonnormal_fp32.jsonl` holds the A4 variations for the nonnormal family: fp32 at T = 64,
then fp32 and bf16 at T = 8 and 16, seeds 0–2, all prefix topologies. They were produced by calling
`run_synthetic.one("matrix", "nonnormal", top, q, T, seed)` in a loop, with errors recorded as rows.

New quantizer names (`qpolicy` in `scripts/run_model_eval.py`):

| name | quantizer |
|---|---|
| `int{b}_sr_r1[_gG]` | rank-1 scales with stochastic rounding |
| `int{b}_rn_r1p2[_gG]` | power-of-two c_n |
| `int{b}_rn_r1lag[_gG]` | c_n from the previous call |
| `fp8_e4m3` / `fp8_e5m2` | plain FP8 cast with a range check |
| `fp8s_e4m3_gG` / `fp8s_e5m2_gG` | power-of-two scale per G entries (the MXFP8 layout) |

## 9. Checking the numbers
```bash
python scripts/count_checks.py
```
```bash
python scripts/verify_claims.py
```
```bash
python scripts/summarize_cassq.py > research/cassq/reports/RESULTS_SUMMARY.md
```
`count_checks.py` totals the checks and violations over every `runs/**/*.jsonl`. `verify_claims.py` recomputes each
number quoted in HANDOFF and the reports from the raw files; exit code 1 on any mismatch. Add a claim there whenever
you write a new number into a document.

## 10. Known non-determinism
- SR quantizers use a fixed seed per (window, layer): `manual_seed(1000·w + l)` in cert, `7 + 100·w + l` in decode,
  `l` in ppl, `seed` in synthetic. On the same torch build a re-run should be identical. Not verified across builds.
- Kaggle vs local BLAS differences were **not measured** (no run was done on both). They should only perturb
  observed errors at the round-off level.
- Before D9 the integer RN bound lacked a u‖x‖ term (≤ 3e-14 relative; Lemma Q-RN). Re-runs with current code give
  bounds larger by at most that amount.

## 11. API notes for transformers 5.27.1 (learned while running)
- A Mamba2 forward with `use_cache=True` returns a `DynamicCache`. The SSM state is read with
  `cache.get_recurrent_state(layer_idx)`, shape (batch, heads, headdim P, d_state N). The older
  `cache.ssm_states[layer]` attribute does not exist (AttributeError in the first `col_axis_diag.py` attempt).
- `mamba_ssm` and `causal_conv1d` are absent on CPU and on our Kaggle images. transformers falls back to its PyTorch
  reference (correct but slow), and the chunked SSD path then casts to fp32 internally. That is why the lean capture
  uses our own fp64 scan (`cassq/eval/fp64_reference.py`).
