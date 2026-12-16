# CASS-Q — Wave 3/4 status: hardware gates not attempted; analytic memory only

The specification's Wave 4 gates need a low-bit scan kernel and GPU timing:
- ≥ 20 % prefill-memory saving at matched certified error;
- latency no worse than replay;
- "certified consistency at < 50 % of replay cost".

This project has **no low-bit scan kernel**, and every experiment ran on a 4-core CPU without a GPU. As
pre-registered (DECISION_LOG D4, last paragraph), **no speed claim is made**. Below is an analytic byte count only.
It is a *necessary* condition for a systems claim, not evidence for one.

Source: `research/cassq/runs/wave3/analytic_memory.json` (`cassq/eval/hardware.py`). Per sequence, all layers.
"Exact replay" follows vLLM RFC #55524: an fp32 boundary state plus the scan inputs (x, B, C, dt) of the
partial chunk, stored in 16-bit, worst case chunk − 1 tokens.

| model | layers × H × P × N | fp32 state | bf16 state | INT8 state, 1 fp32 scale per row of 128 | INT8, scale per 32 | exact replay (fp32 state + ≤ 255 tokens of inputs) |
|---|---|---|---|---|---|---|
| Mamba2-130m | 24 × 24 × 64 × 128 | 18.0 MiB | 9.0 MiB | 4.64 MiB | 5.06 MiB | 39.2 MiB |
| Mamba2-370m | 48 × 32 × 64 × 128 | 48.0 MiB | 24.0 MiB | 12.4 MiB | 13.5 MiB | 102.5 MiB |

How to read this:
- For bitwise consistency, exact replay costs ~2.2× the fp32 state per sequence. The RFC also reports roughly 2×
  per-layer decode latency on GPU.
- An INT8 boundary cache plus a CASS-Q certificate (a few scalars per head) costs ~12 % of the replay bytes.
  But it gives **bounded**, not bitwise, consistency. Whether the bound is small enough is a Wave 2 question (see
  WAVE2_REPORT: at INT8 per-row the certified relative state error is ~4e-2 median, and ppl changes by +0.026 %).
- No latency is claimed. INT8 state requires dequantization in the decode kernel; its cost is unknown here.

Next step (queued as NEXT_RUNS A3): measure vLLM Mamba2 decode with and without exact replay on a Kaggle T4.


## Addendum (16/12/2026): a GPU micro-benchmark now exists
The "no GPU" statement above was true for waves 1–3. Since then, a PyTorch-level benchmark ran on a Kaggle T4
(`scripts/gpu_cache_bench.py`, `runs/kaggle/gpu_cache_bench.jsonl`; HANDOFF §4.4, KAGGLE_BATCH_REPORT P7). Batch 1:
fp32 step 0.067 ms, int8 step 0.211 ms, int8 + certificate 0.328 ms, 255-token replay 2.75 ms. This is still not a
fused low-bit kernel and not a vLLM comparison, so the Wave 4 gates remain **not met**.
