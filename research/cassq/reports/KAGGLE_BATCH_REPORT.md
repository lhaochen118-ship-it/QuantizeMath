# Kaggle batch report (16/12/2026)

Kernels: all DONE: `cassq-big`, `cassq-setups`, `cassq-ppl`, `cassq-long`, `cassq-r1ppl` (CPU), `cassq-gpubench` (T4). Both 32K cert
commands of `cassq-long` were OOM-killed (exit 137) and re-run locally on 4 layers after fixing the capture (D9). Raw outputs are in `runs/kaggle/<job>/` (JSON lines, `progress.log`,
command stdout tails). The predictions P1–P7 were written before the results (DECISION_LOG D6). Grades use the D6 scale and
rules 13–15: mild misses were reviewed for bugs and given variations.

## Checks
All runs: 0 violations. Per-file counts are in `CHECK_COUNTS.txt`. Grand total: 593 540 432, with 0 violations (D9).

## Grades
| prediction | result | grade |
|---|---|---|
| P1 0 violations | 0 in every file | PASS |
| P2 32K = 2K/8K | int8_rn 3.48, int8_sr 8.99, bf16 4.66; realized 1.0 (layers 0/6/12/18) | PASS (4 layers) |
| P3 780m/1.3b within 10 % of 130m/370m | int8_rn 3.48/3.48 (130m 3.48); int8_sr 8.77/8.56 (9.05); bf16 4.72/4.71 (4.74) | PASS |
| P4 decode realized flat, 2–4× tighter, not ≈ 1 | 2K: int8_rn 5.95 → 3.01; bf16 7.84 → 3.31; fp16 7.84 → 3.32. 8K: int8 6.13 → 2.70, bf16 8.09 → 3.25; flat | PASS |
| P5 INT8 g32 frac(1e-2) ≥ 0.7 on MAIN (state-only, realized); col no better than g32 | 0.59 (130m), 0.52 (780m), 0.66 (1.3b); col 0.08 | MISS (mild) / PASS |
| P6 ppl | 370m int8 −0.005 %, int4 +2.57 %; 130m int8_g32 +0.003 %, int4_g32 +1.02 % < 3.2 %; misses: int8_col +0.15 %, int5 +0.94 % | MOSTLY PASS |
| P7 GPU | INT8 step 3.15× (b1) / 2.68× (b32) fp32; cert +55 % / +39 %; replay 41 / 45 fp32 steps | MIXED (cert overhead missed) |

## Tables
### 780m / 1.3b MAIN (chunk 256, 2 windows, sequential)
| quant | 780m cert/obs | 1.3b cert/obs | 780m rel cert | 1.3b rel cert |
|---|---|---|---|---|
| int8_rn | 3.48 | 3.48 | 0.046 | 0.041 |
| int8_rn_g32 | 3.52 | 3.52 | 0.031 | 0.029 |
| int8_sr (T7 v3b) | 8.77 | 8.56 | 0.165 | 0.147 |
| bf16 | 4.72 | 4.71 | 0.0078 | 0.0078 |

With state-only + realized, cert/obs = 1.0. frac(1e-2): int8 0.05/0.06, int8_g32 0.52/0.66, bf16 1.0/1.0.

### 130m alternative setups (MAIN chunk 256 × 4 windows; TOPO chunk 64 × 2 windows × 5 networks)
| setup | int8_rn cert/obs | bf16 cert/obs | int8_g32 frac(1e-2) |
|---|---|---|---|
| all nodes, worst-case (wave 2) | 3.48 | 4.74 | 0 |
| state-only, worst-case | 1.75 | 2.42 | 0 |
| state-only, realized | 1.0 | 1.0 | 0.59 |
| all nodes, realized | 1.0 | 1.0 | 0.52 |
| TOPO state-only worst-case (5 networks) | 1.74–1.77 | 2.37–2.49 | — |
| TOPO state-only realized | 1.0 | 1.0 | — |
| TOPO int8_sr v3b | 8.98–9.21 | — | — |

Topology spread ≤ 1.05× (was 2.4–3× with all-node worst-case quantization). The chunk-level realized certificate is
near-trivial: it equals the last defect. It is informative on chains, as the decode rows show.

### Decode 2K (48 window × layer pairs, median of per-head medians)
| cache | bound (wave 2) | realized (Kaggle) |
|---|---|---|
| int8_rn | 5.95 | 3.01 (final r 2.64) |
| bf16 | 7.84 | 3.31 |
| fp16 | 7.84 | 3.32 |
| int8_rn_col | — | 3.22 |

T3 bound/disc (median over 48; min–max): int8_rn 8.13 (5.1–79) → 4.92 (2.7–63) with realized defects; bf16 5.45 (3.7–24) →
4.09 (3.5–7.8); fp16 3.79 → 3.64; int8_rn_col 4.14. 0 violations. (A first draft of this line used window 0 / layer 0 only; corrected.)

### ppl
See DECISION_LOG D7 and HANDOFF §4.4b. The headline result is R2 (rank-1 scales): int4 +0.58 % vs +3.23 % per-row. The
scheme is prior art (Q-Mamba DSQ); the certificate is ours.

### GPU (T4, PyTorch-level)
See HANDOFF §4.4. bf16 is slower than fp32 on T4 (no native bf16). The certificate adds 39–55 % unfused; a fused kernel
is needed before any systems claim.

### R2a ppl (rank-1 scales on larger models)
| model | int4_rn | int4_rn_g32 | int4_rn_r1 | int4_rn_r1_g32 | int8_rn_r1 |
|---|---|---|---|---|---|
| 130m | +3.23 % | +1.02 % | +0.73 % | +0.58 % | +0.007 % |
| 370m | +2.57 % | +1.02 % | +0.93 % | +0.26 % | −0.002 % |
| 780m | +1.92 % | +1.12 % | — | +0.29 % | +0.01 % |

## Follow-ups
R2b–g, R3 (certified replay / low-precision checkpoint, ReplaySSM regime). See `NEXT_RUNS.md`.
