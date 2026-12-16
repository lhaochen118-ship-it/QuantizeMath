# CE-01 — the max leaf decay is not a valid suffix-gain envelope

Found: 16/12/2026, first run of `tests/test_balanced_tree_bound.py::test_M05_balanced_depth_bound[63]`.

Setup: scalar-decay recurrence, a_t = 0.9 for all t, H = 2, d = 16, T = 63, balanced reduction tree,
b quantized INT6 (rows of 8), leaf A in bf16, node A in bf16.

The test checked the T2 uniform-contraction corollary eps_bar (D+1)/(1-rho) with
rho := max over leaves of the implemented decay (0.8984375 = bf16(0.9)). The T2 bound itself was
32.80, the "corollary" gave 32.71, smaller than the bound it should dominate.

Cause (no theorem is violated): the corollary requires a *certified envelope on the suffix gains*,
kappa_bar_{r,T} <= rho^(T-r). The suffix gains use implemented composite decays of internal nodes,
which are rounded to bf16 *after* composition; bf16 rounding can round a product up, so
prod of implemented siblings can exceed rho_leaf^(T-r). The leaf maximum is therefore not an
envelope. The test was wrong, not T2.

Fix: the test now computes rho_env = max_r kappa_bar_r^(1/(T-r)) from the certified gains.
Lesson kept in PROOF_LEDGER (T2, assumption list): the envelope must be derived from implemented
(rounded) composite transitions, e.g. rho_env = rho_leaf (1+u_A)^(depth) in the worst case.
