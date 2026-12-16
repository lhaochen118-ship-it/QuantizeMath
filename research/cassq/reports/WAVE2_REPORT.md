# CASS-Q — Wave 2 report: real model (Mamba2-130m; 370m replication)

Setting (pre-registered in DECISION_LOG D4; changes disclosed in D5):
- Model and data: HF `AntonV/mamba2-130m-hf` in fp64 on CPU; WikiText-2 raw test; windows of 2048 tokens.
- Per layer (24) and head (24), the exact scan inputs (x, B, C, dt) are captured. Every certificate is checked
  against an fp64 reference recurrence on those inputs.
- Quantized objects:
  - chunk summaries and inter-chunk states (b-coefficients), with scales per row of N = 128 unless stated;
  - decays in fp32;
  - for decode, the token-level state cache.

Mechanical tables: `reports/RESULTS_SUMMARY.md`. Raw summaries: `runs/wave2/*.jsonl`, `runs/wave3/*.jsonl`.

## 1. Counts

| run | what | checks | violations |
|---|---|---|---|
| cert MAIN (`_main_v3`) | chunk 256, sequential, 4 windows, 7 quantizers: state certificates at every chunk boundary | 7 × 20 736 = 145 152 | **0** |
| cert MAIN, readout | T5 bound on every token output y_t | 7 × 4 718 592 = 33 030 144 | **0** |
| cert TOPO (`_topo`) | chunk 64 (33 leaves), 5 prefix topologies × 3 quantizers, 2 windows: states | 15 × 38 016 = 570 240 | **0** |
| cert TOPO, readout | | 15 × 2 359 296 = 35 389 440 | **0** |
| decode | token-level chain, 2048 steps, 24 layers × 2 windows × 4 quantizers | 4 × 2 359 296 = 9 437 184 | **0** |
| decode T3 | prefill (INT8 chunks) vs decode (4 cache formats) final-state discrepancy | 4 × 1 152 = 4 608 | **0** |
| alloc | bits over scan nodes for the final-state certificate, 2 targets | 96 (window, layer, target) | — |
| ppl | 9 configurations × 16 windows × 2048 | — | — |
| first MAIN (`_main`, superseded) | as MAIN, SR rows with T7 v2 | 145 152 + 33 030 144 | 0 |

Together with 370m (§7) these are the "test cases" counted in FINAL_REPORT.

## 2. Chunk-level prefill (MAIN: chunk 256, sequential)

| quant | certificate | cert/obs median | r (per layer/head/window) median, p90 | certified rel. state error, median / max | observed rel. error, median | y-bound / y-error, median | fraction of (layer, head, window) with all boundaries ≤ 1e-2 |
|---|---|---|---|---|---|---|---|
| int8_rn | T1 | 3.48 | 3.48, 4.83 | 0.043 / 0.24 | 0.0123 | 45.9 | 0 |
| int6_rn | T1 | 3.49 | 3.50, 4.78 | 0.18 / 0.97 | 0.050 | 47.1 | 0 |
| int4_rn | T1 | 3.57 | 3.65, 6.06 | 0.78 / 4.3 | 0.21 | 52.2 | 0 |
| int8_sr | T7 v3b, δ = 1e-6 | 9.05 | 9.15, 10.2 | 0.16 / 0.50 | 0.0175 | 111 | 0 |
| int4_sr | T7 v3b | 9.18 | 9.31, 10.4 | 2.8 / 6.2 | 0.30 | 115 | 0 |
| bf16 | T1 | 4.74 | 4.67, 6.63 | 0.0078 / 0.032 | 0.0017 | 59.7 | 0.79 |
| fp16 | T1 | 4.74 | 4.66, 6.68 | 0.00098 / 0.0049 | 0.00021 | 59.0 | 1.00 |

- **Positive.** State certificates are tight: within 3.5–4.7× of the observed error for deterministic rounding,
  and ~9× for SR. With T7 v2 the SR ratios had been 24.7 (INT8) and 157 (INT4, p90 1.1e8).
- **Negative.** The output (y) bound is 46–115× the observed output error. The T5 readout bound
  ‖C_t‖ · e^{cum} · cert multiplies norms, so it ignores the alignment between C_t and the state error
  (NEXT_RUNS C4).
- **Negative.** INT8 with one scale per 128-element row has a *real* relative boundary-state error of ~1.2 %.
  No certificate can then meet 1e-2 (§5, criterion 3). Despite that, ppl changes by only +0.026 % (§4). For
  language-modelling quality the relative state error is a poor proxy.

## 3. Topology (TOPO: chunk 64, 33 leaves)

| quant | sequential | Blelloch | Brent–Kung | Sklansky | Kogge–Stone | max/min of certified rel. error | observed rel. error (all topologies) |
|---|---|---|---|---|---|---|---|
| int8_rn: rel cert median | 0.045 | 0.045 | 0.061 | 0.077 | 0.109 | **2.4×** | 0.0130–0.0132 |
| bf16: rel cert median | 0.0078 | 0.0078 | 0.0117 | 0.0156 | 0.0234 | **3.0×** | 0.00179 |
| int8_sr (T7 v3, Azuma; started before v3b): rel cert median | 0.94 | 0.93 | 0.99 | 1.05 | 1.18 | 1.3× | 0.0185–0.0188 |

The observed errors are the same on every topology to 3 digits, but the certificates differ by up to 3×. Log-depth
prefix networks (Kogge–Stone, Sklansky) quantize at more nodes per output (one per level). Each such node
contributes a worst-case term, while the actual rounding errors partly cancel. Pre-registered criterion 4 (< 2×)
therefore **fails**. The deterministic certificate is topology-*sensitive* even though the error is not. This is
a limitation of worst-case summation, and a further argument for T7-style concentration. Note that the SR
certificate varies by only 1.3× across topologies.

## 4. Quality (ppl, 16 × 2048 tokens, boundary states quantized at chunk 256)

| config | ppl | Δ vs exact fp64 scan |
|---|---|---|
| framework (fp32 scan) | 21.2436 | +0.000 % |
| exact fp64 scan | 21.2436 | — |
| int8_rn | 21.2493 | **+0.026 %** |
| int6_rn | 21.2818 | +0.18 % |
| int4_rn | 21.9298 | +3.2 % |
| int8_sr | 21.2520 | +0.039 % |
| int4_sr | 23.0963 | +8.7 % |
| bf16 | 21.2438 | +0.001 % |
| fp16 | 21.2436 | −0.000 % |

Side finding: the framework's chunked scan hard-casts to fp32 even in an fp64 model. Its captured inputs differ
from a pure fp64 forward by 1.2e-6 relative, yet the ppl difference is < 1e-6 relative.

## 5. Token-level decode chain (2048 steps)

| cache format | certificate | cert/obs median | r(t) median at t = 256 / 512 / 1024 / 2048 | r p90 / max at 2048 | certified rel. final error, median | observed | T3 bound / discrepancy |
|---|---|---|---|---|---|---|---|
| bf16 | T1-chain | 7.84 | 7.9 / 8.0 / 7.4 / 7.7 | 22.6 / 99.5 | 0.022 | 0.0028 | 5.5 |
| fp16 | T1-chain | 7.84 | 7.7 / 7.6 / 7.3 / 7.7 | — | 0.0027 | 0.00036 | 3.8 |
| int8_rn (per row of 128) | T1-chain | 5.95 | 5.7 / 5.8 / 5.8 / 5.9 | 18.3 / 195 | 0.10 | 0.019 | 8.1 |
| int8_sr | T7 v3b | 8.16 | 8.1 / 8.1 / 7.9 / 8.2 | **9.4 / 12.1** | 0.23 | 0.028 | 8.8 |

- **Positive, and against the pre-registered prediction.** r does *not* grow with t. In Mamba2-130m most heads
  decay fast enough that only a bounded window of rounding errors matters, so the worst-case sum does not
  accumulate like √T.
- **Positive for T7.** The SR certificate has by far the lightest tail: p90 9.4 and max 12.1, against 18–195 for
  the deterministic chains.
- **T3.** Prefill/decode consistency is certified with 0 violations, at 4–9× the actual discrepancy.

## 6. Allocation over scan nodes (final-state certificate, chunk 64, 65 nodes)

Integer bit widths in {4, 5, 6, 8, 10, 12, 16} are chosen by exact branch-and-bound, per head, over 8 groups of
nodes sorted by κ_v·‖b_v‖. Each allocation is then realised, and its certificate recomputed.

| target (rel.) | allocation meets target | avg bits, allocated | uniform: per layer (pre-registered) | per head | per head, all integers (strictest) | saving vs strictest: median (p10, min) | ≥ 30 % |
|---|---|---|---|---|---|---|---|
| 1e-2 | 48/48 | 6.38 | 14.2 | 12.2 | 11.3 | **50 %** (31 %, 20 %) | 44/48 |
| 1e-3 | 25/48 feasible (both methods infeasible on the same 23) | 5.89 | 16 | — | 13.9 | **59 %** (54 %, 45 %) | 25/25 |

Where the saving comes from: early chunks are attenuated by many decays before the final state, so their suffix
gain κ_v is tiny and they can take 4 bits. **Caveat, scope:** this objective covers the *final state only*, which
is what is handed from prefill to the decode cache. Inside prefill every boundary state also feeds outputs, and
there an early chunk is not cheap. At 1e-3 the fp32 decay-rounding terms make 23/48 cases infeasible for every
method, so the target is too strict for fp32 decays.

## 7. Replication and scale (370m, 8K tokens, scale groups)

Summary (details in FINAL_REPORT §7):
- 370m reproduces criteria 1–3 to two digits.
- 8K tokens: ratios unchanged.
- Scale groups down to 16 elements do **not** bring INT8 to the 1e-2 certified target (0.024 at g = 16).

Files: `runs/wave3/cert_370m_2048_main.jsonl`, `runs/wave3/cert_130m_8192_8k.jsonl`,
`runs/wave2/cert_130m_2048_groups.jsonl`.
