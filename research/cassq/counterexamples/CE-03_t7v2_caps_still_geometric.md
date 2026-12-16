# CE-03 — T7 v2 probabilistic caps still grow geometrically (INT4 SR)

Found: 16/12/2026, synthetic sweep run 2 (`runs/wave1/synthetic_run2.jsonl`).

**Symptom.** No certificate violation; the bound is just useless.
- INT4-SR cert/obs: median of per-configuration medians 3.6e5, maximum 8.4e138.
- 11/162 INT4-SR configurations (`reduce_left` / `reduce_right`, T = 256) overflowed and are recorded with an
  `error` field.
- INT8-SR median: 26.6 under v2 vs 21.4 under v1. v2 is *worse* than v1.

**Cause.** The v2 cap of an SR node is |exact| + Ddet + z·sqrt(V), with z = sqrt(2 ln(2·#nodes·#rows/δ_caps))
≈ 6–7. The SR noise is proportional to the cap: ‖noise_row‖ ≤ sqrt(g)·cap/q_max. So sqrt(V) is multiplied by
about (1 + z·sqrt(g)/q_max) per node. For INT4 (q_max = 7) with g = 16 that factor is ≈ 4.4. Union-bound padding
makes the self-reference worse than v1's worst case (factor 1 + sqrt(g)/q_max).

**Lesson.** A cap that is a function of *bounds* on earlier errors compounds through the scale. Only the
*realised* scale is free of this.

**Fix.** T7 v3 (PROOF_LEDGER): use the actual scale, which is predictable (known before the draw), and a
realised-variance supermartingale bound. This needs no caps and no exact values. Run 3
(`synthetic_run3_t7v3.jsonl`) tests it.
