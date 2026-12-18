# V6–V8.3 · Execution and reproduction contract

[Evidence](ANGULAR_RESULTS.md) · [Numbers generated from stored data](../experiments/results/angular/summary.md) · [A1–A6](ANGULAR_THEORY.md) · [Pairs](ROTATION_BITS.md) · [Arbitrary blocks](PIVOT_THEOREM.md)

Run from the repository root. The default audit needs only Python and NumPy. It never launches a model benchmark. Leave assertions enabled.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/angular_audit.py | diff -u experiments/results/angular/summary.md -
python experiments/plane_audit.py | diff -u experiments/results/angular/plane.md -
python experiments/frame_audit.py | diff -u experiments/results/angular/transfer.md -
python experiments/ideas_check.py
```

## Hardware and inputs for exact independent replication

Linux CPU with fork, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, tokenizers 0.21.4, pyarrow 19.0.1. FP64 computations, original BF16 weights exactly expanded, FP16 scale rounding at encoding. Use a separate scratch directory if replicating. Avoid overwriting tracked measurements. Neither dataset nor checkpoint nor weight payloads are redistributed. Exact files are checked against [V6 checksums](../experiments/results/angular/inputs.sha256) and [V6.1 checksums](../experiments/results/angular/g32.sha256).

Place these files under a single input root.

| Subpath | Source |
|---|---|
| smol/config.json, tokenizer.json, model.safetensors | [SmolLM2-135M pinned revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) |
| qwen/config.json, tokenizer.json, model.safetensors | [Qwen2.5-0.5B pinned revision](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) |
| new/1342.txt, new/11.txt, new/84.txt | Project Gutenberg copies as in [V4](BUDGET_RESULTS.md) |
| input.txt | [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) |
| wt2_test.parquet | [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1), same bytes as V3 |

The tiny and wiki inputs retain their original V3 filenames. The text loader joins WikiText rows with two newlines. Each checkpoint uses its own tokenizer with no additional special tokens. Stored token hashes are SHA-256 of the contiguous int64 arrays. The two WikiText windows in the audit belong to different protocols.

## Commands in dependency order

Use these in a fresh copy only when independent regeneration is needed. Each command is deterministic for the pinned setup. The statistical checks record seeds and sufficient summaries in JSON. The real runs retain per-sequence mean NLL with equal target counts, aggregate payload hashes, byte counts and input fingerprints. The cache holds the individual encoded layers and teacher activations on disk. Do not share a cache between concurrent writes to the same cell.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
INPUT=../inputs
CACHE=../angular-cache
python experiments/angular_real.py "$INPUT" "$CACHE"
python experiments/angular_checks.py "$INPUT"
python experiments/angular_reference.py
python experiments/angular_g32.py "$INPUT" "$CACHE" smol
python experiments/angular_g32.py "$INPUT" "$CACHE" qwen
python experiments/angular_ablation.py "$INPUT" "$CACHE" smol
python experiments/angular_ablation.py "$INPUT" "$CACHE" qwen
python experiments/rotation_bits.py
python experiments/pivot_checks.py
python experiments/pivot_control.py
python experiments/pivot_grid.py "$INPUT" "$CACHE"
python experiments/pivot_grid.py "$INPUT" "$CACHE" --tight
python experiments/plane_study.py "$INPUT" "$CACHE"
python experiments/finite_search.py "$INPUT" "$CACHE"
python experiments/joint_search.py "$INPUT" "$CACHE"
python experiments/frame_checks.py
python experiments/frame_transfer.py "$INPUT" "$CACHE"
python experiments/frame_audit.py > experiments/results/angular/transfer.md
python experiments/plane_audit.py > experiments/results/angular/plane.md
python experiments/angular_audit.py "$CACHE" > experiments/results/angular/summary.md
```

The ablation consumes completed G32 cache directories. It hard-links baseline files on the same filesystem and verifies aggregate SHA before use. Extra runs only score new method/corpus combinations. For clean reproduction use the exact source revision for the cache, including imported modules. The extra cache key includes the G32 result manifest, ablation script, protocol and WikiText token bytes. If dependencies change, create a new cache. For memory-limited machines, serialize checkpoint runs. A smaller worker pool does not change a cell's math.

V7.3–V8.2 reuse the SmolLM2 G32 teacher cache. The finite rotation payloads are serialized in memory and checked by hash. The repository retains measurements, not encoded weights. V8 reuses the V7.2 synthetic inputs and stored comparisons. V8.1–8.2 share the later WikiText window starting at token 73728 and six additional layers. These tests report linear reconstruction, with no end-to-end PPL. Use the frozen protocols below for the exact comparisons.

V8.3 requires the Qwen G32 calibration cache. The new forward uses the pinned Qwen checkpoint and WikiText token interval [98304, 99328). Teacher activations are written to a temporary directory and discarded after scoring. The script uses a single process to keep peak memory bounded. Smoke checks compare frame distances with explicit projection matrices and test both seven-index generators. The default audit only needs NumPy.

## Acceptance tests for implementation

| Part | Contract and failure action |
|---|---|
| A1–A3 | Check the tilted prior, matrix information and normalization separately. Use the convex pilot in the proof. The numerical interior solver checks the residual of the moment equation by a second quadrature order. Report all fallbacks. Compare each observed coefficient with its pointwise prediction, never the supremum |
| A4–A5 | Check triangular equivariance, Cauchy formulas and shell bounds. Failure to observe divergence in a finite Monte Carlo run has no bearing on an infinite expectation |
| A6 | Match direct per-column GPTQ after decode, including the last partial group. Compare full and sample-space feedback. Check activation rescaling, prefix causality and synthetic token-by-token attention with separate complex RoPE and key/value cache |
| V6 | Follow [primary protocol](ANGULAR_FREEZE.md) and [theory checks](ANGULAR_EDGE_FREEZE.md). Raw10 denotes a relative ridge of 0.1. Evaluate every stored cell including the spike stress. No claim about arbitrary real-valued rescaling at FP64 ties |
| V6.1–6.2 | Follow [G32](ANGULAR_G32_FREEZE.md) and [ablation](ANGULAR_ABLATION_FREEZE.md). Verify scale/zero layout, fixed checkpoint, bytes and corpus offsets. Flag hash or size mismatches as implementation errors |
| V7 | Follow [paired plan](ROTATION_BITS_FREEZE.md). Check projected covariance, independent comparisons against direct feedback, index width, slope on the designated interval and the composition inequality |
| V7.1–7.2 | Follow [arbitrary blocks](PIVOT_FREEZE.md) and [control](PIVOT_CONTROL_FREEZE.md). Each stored index is decoded without target access. Then optimize continuous feedback on the available proxy. Count the entire address including arc overhead, distinguish logical bits from rounded bytes |
| V7.3–7.4 | Check [grid safety](PIVOT_GRID_FREEZE.md) and [tightening](PIVOT_TIGHT_FREEZE.md) against [F](FINITE_GUARD.md). Track scale changes, overload and decoded bytes |
| V8 | Check [plane addresses](../ideas/01-minimax-rotation/plane-code/FREEZE.md), analytic roots, decoder round trips and the known versus fitted covariance gap |
| V8.1 | [Match finite evaluations](../ideas/01-minimax-rotation/finite-search/FREEZE.md) and record duplicate IDs per baseline |
| V8.2 | [Match distinct indices](../ideas/01-minimax-rotation/joint-search/FREEZE.md). Check objective monotonicity separately from held-out MSE |
| V8.3 | [Transfer and frame selection](../ideas/01-minimax-rotation/frame-diversity/FREEZE.md). Audit candidate hashes across W3/W4, actual buffer sizes and paired MSE endpoints independently |

An algebra, decoding, fingerprint or shape failure blocks the affected numerical claim. A weak model result stays in its original cell. Keep the primary and follow-up endpoints separate. PPL at different tokenizers is never averaged.

## Pseudocode for a new checkpoint

```text
pin config, tokenizer, weights, text bytes and offsets
check rotary layout, qkv biases, normalization epsilon and tied output head
obtain teacher inputs once per layer
for each set of projections sharing an input:
    compute static scales and zero points once from the original weight rows
    for each predeclared metric:
        build Gram or direction-only proxy and add the declared ridge
        compute full cross-tile feedback and check against the direct solver
        quantize in ascending order and encode only integer weights and grid metadata
verify byte counts and hash payloads in layer order
decode all projections in every block and run the autoregressive forward
store sequence losses before aggregating paired NLL and PPL
```

Group-128 uses a symmetric signed grid, a single scale per row per consecutive group and a 15-byte header per packed projection set. Group-32 uses the same header and an asymmetric grid, with one FP16 scale and a one-byte integer zero per group. The packed sets are concatenated q/k/v, o, concatenated gate/up, and down. Header, scales, zero points and weight codes are counted. Biases, norms, tied embedding and output head are held fixed and omitted from byte totals. No token-dependent inference metadata is used by Tyler2.
