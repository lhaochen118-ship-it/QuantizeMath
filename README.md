# QuantizeMath

Mathematics-first research on the foundations of LLM quantization.

- [`docs/RESEARCH.md`](docs/RESEARCH.md): full research document (Vietnamese, with English terminology), covering
  the landscape, six independent directions, and the selected direction *"How Much Can a Rotation Buy?"*.
  The selected direction includes theorems with full proofs, counterexamples, a stress test, a validation plan and a paper blueprint.
- [`experiments/rotation_limits.py`](experiments/rotation_limits.py): numerical sanity checks (CPU, about 2 min).
  Saved output: [`experiments/rotation_limits_output.txt`](experiments/rotation_limits_output.txt).

Main results, in short (Gaussian model, symmetric absmax quantizer with dither):

| Statement | Formula |
|---|---|
| Haar rotation is spectrum-blind (any distribution) | E‖Ux‖∞² = tr(Σ)·γ_d / d |
| Every rotation (Brascamp–Lieb) | E‖Ux‖∞² ≥ max_k k·λ_k·γ_k / d |
| Rotation-gain law (flat rank r, attained) | gain = γ_d / γ_r ≈ ln d / ln r |

Here γ_k = E max_{j≤k} g_j² ≈ 2 ln k. The law caps the improvement of any rotation over a random one.
Example: 0.54 bit at d = 4096 and effective rank 64.

Requirements: `numpy`, `scipy`.
