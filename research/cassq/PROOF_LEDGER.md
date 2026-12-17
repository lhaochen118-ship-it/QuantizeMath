# CASS-Q — Proof ledger

Status values: `unstarted` · `in progress` · `proved` · `counterexample` · `not applicable`.
Novelty: `classical` (known, background), `known tool / new application`, `candidate new`.

| ID | Statement (short) | Status | Novelty | Code test |
|---|---|---|---|---|
| T0 | affine composition is associative, not commutative | proved | classical | M01, M02 |
| D1 | each output's dependency structure in a scan DAG is a tree over a partition of [0, t] | proved | elementary | `check_tree_property`, M03/M11 |
| T1 | exact node-local defect decomposition | proved | known tool / new application (telescoping identity for tree-evaluated products; Mathias 1995 for prefix products — full text not read) | M03, M04, M11 |
| T1-c | deterministic certificate (corollary of T1) | proved | as T1 | M03, M09, M11 |
| T1-chain | O(1)-per-step recursion for the decode chain equals the T1 sum | proved | as T1 | T7 decode test, M10 |
| T2 | depth-bounded suffix bound; uniform-contraction corollary | proved (with corrected assumption, CE-01) | classical-style | M05, M06 |
| T3 | prefill/decode/chunking discrepancy ≤ E_P + E_D | proved | trivial (triangle inequality); the content is the computable E_P, E_D | M10 |
| T4 | convexity and global optimality of the continuous allocation; KKT closed form | proved | classical convex analysis | M12 |
| T5 | readout certificate | proved | elementary | Wave 2 `y_violations` |
| T6 | depth-constrained tree DP; interval-only node cost for final-state reductions | proved (DP); cost lemma proved for exact transitions, upper-bound version for rounded ones | DP classical; cost lemma elementary | `test_tree_dp.py` |
| T7 (v2) | SR concentration certificate with stopped-martingale caps | proved, but **superseded**: caps grow geometrically (CE-02 for v1, CE-03 for v2) | — | `test_T7_sr_concentration_frequency` |
| T7 (v3b) | Bernstein form of v3: each SR *entry* is a martingale step, with predictable variance p(1−p)s² and range s·max(p, 1−p) | proved, same conditions as v3 (O4) | incremental but defensible after a full-text check (PRIOR_ART_AUDIT §6): 2411.13601 uses Azuma with deterministic bounds on scalar FP errors, and 2404.12556 uses Bernstein for i.i.d. FP errors; neither has predictable realised variance with data-dependent integer scales, Hilbert-space increments, or run-time computability | `test_T7v3b_*`, Wave 1 run 4, Wave 2 (all SR rows after D5) |
| T7 (v3) | SR concentration certificate with **realized variance**: no caps, run-time computable | proved, conditional on the step inequality of Pinelis (1994) (checked against the published statement of Thm 3.2 from memory; page-level check pending, item O4) | candidate new in this setting (SR probabilistic error analysis is known: Connolly–Higham–Mary 2021; realized-variance / "self-normalized" martingale bounds are known in general) | `test_T7v3_*`, `test_realized_dev_*`, Wave 1 run3, Wave 2 `*_srv3` |

---

## Notation

- Leaves 0..L−1 are affine maps F_k(h) = A_k h + b_k. Leaf 0 may be an *init leaf* (A = 0, b = h_0).
- Exact states: h_k = F_k(h_{k−1}), with h_{−1} = 0.
- A node v covers [l_v, r_v]. A compose node has children L = [l, m] and R = [m+1, r].
- Implemented maps: F̂_v = F̂_R ∘ F̂_L + R_v (compose node); F̂_v = F_v + R_v (leaf).
  Here R_v(h) = E_v h + e_v is the *coefficient* difference: everything node v adds on top of the exact composition
  of its computed children. That covers fp64 rounding of the composition, quantization, clipping (if allowed),
  and scale storage.
- Composition is temporal: (A_R, b_R) ∘ (A_L, b_L) = (A_R A_L, A_R b_L + b_R).

## T0 — monoid identity (classical)
Expanding (S_3∘S_2)∘S_1 and S_3∘(S_2∘S_1) gives (A_3A_2A_1, A_3A_2b_1 + A_3b_2 + b_3) in both cases.
Noncommutativity: take (a, 0) and (1, c) with a ≠ 1; the two orders give b = c and b = a c respectively.

## D1 — output unfolding is a tree
Every compose node has children whose intervals are adjacent and disjoint, and whose union is the parent's
interval. By induction on the interval length, the unfolding from an output node o visits each node of the
unfolding once, and its leaves are exactly the positions of [l_o, r_o], each once. A node visited twice would
need two disjoint sub-intervals of [l_o, r_o] to be equal, which is impossible.

Nodes *shared between outputs* are allowed: Blelloch, Brent–Kung, Kogge–Stone, Sklansky and chunked scans all
share nodes. T1 is applied to each output's tree separately.

## T1 — exact decomposition
**Assumptions.** Exact affine leaf maps; implemented coefficients are finite; R_v is defined as the coefficient
difference above. No contraction, normality or norm assumption is needed.

**Statement.** For any output node o with l_o = 0, applied to the zero initial state:

  ĥ_o − h_{r_o} = Σ_{v ∈ tree(o)} S_v (E_v h_{l_v−1} + e_v),

where S_v = Â_{s_k} ⋯ Â_{s_1} is the product of the implemented transition matrices of the right siblings on
the path from v to o (s_1 closest to v), and S_v = I when there are none.

**Proof.** Let Δ_v(h) := F̂_v(h) − F_v(h). For a compose node,

  Δ_v(h) = F̂_R(F̂_L(h)) − F_R(F_L(h)) + R_v(h)
         = Â_R (F̂_L(h) − F_L(h)) + (F̂_R − F_R)(F_L(h)) + R_v(h)
         = Â_R Δ_L(h) + Δ_R(F_L(h)) + R_v(h).

The middle step uses that F̂_R is affine with linear part Â_R.

Evaluate at h = h_{l_v−1}, the exact state entering v. Then F_L(h_{l_v−1}) = h_{m}, which is the exact state
entering R.

Induction hypothesis: Δ_u(h_{l_u−1}) = Σ_{w ∈ sub(u)} S_w^{(u)} (E_w h_{l_w−1} + e_w), with suffixes relative to
u. It holds for leaves, where Δ = R. Substituting it into the identity above:
- every left-subtree term gains the factor Â_R on the left, so S_w^{(v)} = Â_R S_w^{(L)};
- right-subtree terms keep their suffix;
- node v contributes E_v h_{l_v−1} + e_v with S = I.

This is exactly the right-sibling rule. At the output, ĥ_o − h_{r_o} = Δ_o(h_{−1}). ∎

The exact prefix state appears because each Δ_R is evaluated at F_L(h), and F_L is the *exact* left map. No
approximate state enters the statement.

**Corollary T1-c (certificate).** ‖ĥ_o − h_{r_o}‖ ≤ Σ_v κ_v (‖E_v‖ H_v + ‖e_v‖). The ingredients:
- κ_v is a certified bound on ‖S_v‖₂. It is computed from the implemented transitions in fp64, inflated by
  (1 + γ_{k+1}) for the k multiplications (scalar case). For matrices, the rounding term γ_{nk+1} ∏‖Â‖_F is added.
- H_v ≥ ‖h_{l_v−1}‖ comes from one of two sources:
  - a priori: H_k = ‖A_k‖₂ H_{k−1} + ‖b_k‖, inflated by (1 + 8u);
  - a posteriori, for all-prefix DAGs: H_{l−1} ≤ ‖ĥ_{l−1}‖ + cert_{l−1}, processing outputs in increasing order;
    the minimum of the two is used.
- ‖E_v‖, ‖e_v‖ bounds are the quantizer bound plus the composition-rounding bound:
  - quantizer, integer RN: half step × realised scale; SR: one step;
  - quantizer, float formats: u‖x‖ + η√n;
  - composition rounding: γ_2 or γ_{n+1} formulas in `affine_summary.py`.

The final sum is inflated by 1 + 1e-9. This covers the fp64 rounding of the certificate arithmetic itself for
fewer than 10⁶ terms (asserted).

**Corollary T1-chain (decode).** For P_t = P_{t−1} ∘ leaf_t, the suffix gain of step k for output t is
∏_{j=k+1}^{t} |â_j|. Unrolling the T1 sum gives
Det_t = |â_t| Det_{t−1} + |â_t − a_t| H_{t−1} + fp_t + q_t, which is what `runtime/decode.py` computes.

## T2 — depth bound
**Assumptions.** A tree of depth D. κ̄_r ≥ κ_v for every node v of the output tree with r_v = r.

**Statement.** ‖ĥ − h‖ ≤ ε̄ (D+1) Σ_r κ̄_r.

**Proof.** The nodes ending at r are ancestors-or-self of leaf r, so they lie on one root path; there are at most
D+1 of them. Group the T1-c sum by r. ∎

Uniform-contraction corollary ε̄ (D+1)/(1−ρ): it requires a certified envelope κ̄_r ≤ ρ^{T−r} with ρ < 1. The
code refuses ρ ≥ 1.

**Correction (CE-01).** The envelope must be derived from the *implemented, rounded* composite transitions. The
maximum leaf decay is not an envelope when composite decays are rounded after composition, because bf16 can round
a product up.

## T3 — discrepancy
‖ĥ^P − ĥ^D‖ ≤ ‖ĥ^P − h‖ + ‖h − ĥ^D‖ ≤ E_P + E_D, for any two implementations of the same exact recurrence. The
content of the result lies in the computable E_P and E_D (T1-c, T1-chain). It gives bounded consistency, never
bitwise equality.

## T4 — convex allocation
**Statement.**
- Convexity: 2^{−b} = e^{−b ln 2} is convex. E_τ(b) = Σ_v w_{τ,v} c_v 2^{−b_{g(v)}} is a nonnegative combination,
  hence convex. max_τ E_τ is convex. The objective is linear and the box is convex. So the problem is convex.
- Existence: the feasible set is closed and bounded (box), so if it is nonempty a minimiser exists.
- Optimality: for convex problems with Slater's condition (some b with E_τ(b) < ε, e.g. b = b_max when the
  target is strictly attainable), KKT is necessary and sufficient.

**Single constraint.** Stationarity n_g − λ ln2 a_g 2^{−b_g} = 0 gives b_g = log₂(λ ln2 a_g / n_g). Clipping to the
box follows from the normal-cone conditions. E(λ) is nonincreasing in λ, so bisection finds the active λ.

**Scope.** The coefficients must not depend on b. In the experiments they are calibration-conditioned (exact node
absmax, suffix gains with fp32 decays). The realised certificate is always recomputed after quantization (Wave 2
`alloc`).

## T5 — readout
y = C h + d with ‖C‖₂ ≤ c gives ‖Δy‖ ≤ c ‖Δh‖ + ε_readout.

For Mamba2: y_t = H_t C_t per head, so ‖Δy‖ ≤ ‖ΔH‖_F ‖C_t‖, times the intra-chunk decay exp(Σ dt A) ≤ 1 for a
boundary-state error. ε_readout must include the fp64 rounding of *both* evaluations being compared,
γ_K (Σ|terms_q| + Σ|terms_exact|) with K = chunk + N + 8.

Without this term, 70 of 294 912 checks in the first trial "violated" the bound at the 1e-16 level (dy ≈ 4e-16
for |y| ≈ 17). These were fp64 cancellation, not a bound failure; recorded in the Wave 2 report.

## T6 — tree DP
**DP.** Every ordered binary tree over [i, j] has a unique root split k, and its subtrees are independent
instances with depth budget d−1. Induction on (j−i, d) proves the recurrence. Base: DP[i,i,d] = c(i,i);
DP[i,j,0] = ∞ for i < j.

**Cost lemma (final-state reduction).** Walking from node [i, j] to the root, each step where the current node is
a left child adds its sibling, which covers the interval immediately to the right. The union of all added
intervals is (j, T]. Hence, with *exact* transitions, S_v = A_{(j,T]} for every tree, and the node cost
κ (‖E‖ H_{i−1} + ‖e‖) depends only on [i, j].

With rounded transitions S_v depends on the tree. The DP then minimises a tree-independent upper bound, e.g. with
κ̄ = ∏ |â_leaf| (1+u_A)^{depth}.

The DP does not cover all-prefix networks.

## T7 — stochastic-rounding concentration certificate (candidate new; offline caps)
**Assumptions.**
- (a) A-coefficients are rounded deterministically (RN or a float format). Hence every implemented Â, and every
  S_v, is deterministic.
- (b) b-quantization of SR nodes uses fresh independent uniforms and dynamic absmax scales (no clipping), so
  E[e_v^SR | everything computed before v] = 0.
- (c) Nodes are processed in a topological order.
- (d) Caps c_v are deterministic on a "good event" G (below).

**Statement.** For each output o and head,

  P(‖ĥ_o − h_o‖ > Det_o + sqrt(2 ln(2/δ)) B_o) ≤ δ + δ_caps,  with B_o² = Σ_{v SR} κ_v² c_v²,

where Det_o is the T1-c sum over all deterministic parts (E-terms, fp64 rounding, RN/float quantizers).

**Proof.**
1. T1 splits the error into a deterministic-bounded part and M = Σ_{v SR} S_v e_v^SR. The fp64 rounding parts are
   bounded pointwise by realised quantities, so they are valid on every realisation.
2. Order the SR nodes topologically. By (a)–(c), d_v = S_v e_v^SR is a martingale difference sequence in a
   Hilbert space.
3. Caps. Let G be the event that every node's row error is at most Ddet + z sqrt(V) (recursion in
   `local_defect.sr_caps` v2). Define the stopped differences d'_v = 1{G_{<v}} d_v, where G_{<v} concerns nodes
   processed before v. The indicator is predictable, so d' is still a martingale difference sequence. On
   G_{<v}, the scale of v is at most its cap, so ‖d'_v‖ ≤ κ_v c_v deterministically.
4. Pinelis (Ann. Probab. 22(4), 1994, Thm 3.5; Hilbert space, so D = 1):
   P(‖Σ d'‖ ≥ r) ≤ 2 exp(−r²/(2 Σ κ_v² c_v²)).
5. The same argument per node and row, with z chosen for d'' = δ_caps/(#nodes·#rows) and a union bound, gives
   P(G^c) ≤ δ_caps.
6. On G, Σ d' = M. Hence P(‖M‖ > r) ≤ δ + δ_caps. ∎

**Scope.** The caps use exact fp64 node values (row absmax of exact summaries). So this is a *shadow-mode*
certificate, valid for the given input and over the SR randomness, not a run-time one.

**Open item O3.** A run-time version would replace exact absmax by a certified upper bound computable from run-time
data. Candidates: absmax of the computed value plus the deterministic certificate, or a peeling argument with
predictable caps.

**Why it matters.** The deterministic T1-c bound sums |terms|, so with many nodes it overestimates random-sign
rounding by about √(#nodes). T7 replaces the sum by a root-sum-square. This is tested on long decode chains in
Wave 2. Counterexample CE-02 records that the v1 caps (worst-case children) grew geometrically and were useless.

## T7 v3 — realized-variance SR certificate (replaces v2; run-time computable)

**Why v2 failed (CE-03).** Any cap built from a bound on the children's error inflates each SR node's scale by
(1 + z·√g/q_max) at least, where z ≈ 6 comes from the union bound. With INT4 (q_max = 7) and g = 16–32 the factor is
4–5 per node, so the caps grow geometrically along a chain. Synthetic run2 shows this: INT4-SR cert/obs has a median
of 3.6e5 and a maximum of 8e138, and 11 configurations overflowed. v1, which used worst-case children, had factor
1 + √g/q_max (CE-02). The cure is to drop caps altogether: the scale an SR node actually uses is known *before* its
random draw.

**Assumptions.** (a)–(c) of T7, plus:
- (d') the increment bound c_v := eb_sr_v = sqrt(Σ_rows g·s_row²) is computed from the scale s actually used by
  node v. It is a function of the quantizer input, so it is fixed before the SR draw of v (it is *predictable*).

**Statement.** Let K = 2200 and λ_k = 2^k for k = −1100..1099. For each output o and head, put
w_v = κ_v c_v (κ_v the certified suffix gain), V_o = Σ_{v SR} w_v² and M_o = max_v w_v. Then

  P( ‖ĥ_o − h_o‖ > Det_o + min_k (λ_k² V_o e^{λ_k M_o}/2 + ln(2K/δ)) / λ_k ) ≤ δ.

Here Det_o is the T1-c deterministic part. It now also contains the SR bias ‖E[q(x)] − x‖ ≤ u‖x‖, which comes
from fl(x/s).

**Proof.**
1. T1 and D1 give ĥ_o − h_o = (deterministic-bounded part) + f, with f = Σ_{v SR} S_v ε_v, where ε_v is the
   centred SR defect. Each DAG node occurs at most once in the dependency tree of o (D1: the tree's nodes cover
   disjoint intervals), and S_v is deterministic by (a). Order the SR nodes topologically; F_j is the σ-field of
   all draws up to the j-th SR node. Then E[S_v ε_v | F_{j−1}] = 0, and ‖S_v ε_v‖ ≤ κ_v c_v = w_v, with w_v
   F_{j−1}-measurable by (d').
2. Step inequality (Pinelis 1994, proof of Thm 3.2, for a (2, D)-smooth space with D = 1, i.e. a Hilbert space):
   for x ∈ H and a centred d with ‖d‖ ≤ w,
   E cosh(λ‖x + d‖) ≤ (1 + E ψ(λ‖d‖)) cosh(λ‖x‖) ≤ e^{ψ(λw)} cosh(λ‖x‖), with ψ(y) = e^y − 1 − y.
   Applied conditionally, G_n = cosh(λ‖f_n‖) exp(−Σ_{j≤n} ψ(λ w_j)) is a positive supermartingale with G_0 = 1.
   This uses only that w_j is F_{j−1}-measurable.
3. Ville's inequality: P(sup_n G_n ≥ K/δ) ≤ δ/K. Off this event, e^{λ‖f_n‖}/2 ≤ cosh(λ‖f_n‖) < (K/δ) e^{Σψ}.
   Hence ‖f_n‖ < (Σ_j ψ(λ w_j) + ln(2K/δ))/λ.
4. ψ(y) ≤ y² e^y / 2 for y ≥ 0 (termwise comparison of the series), so Σ_j ψ(λ w_j) ≤ λ² V e^{λM}/2.
5. A union bound over the K deterministic grid values gives total failure probability ≤ δ. Evaluating only some
   grid points (the code evaluates the 13 points nearest the Gaussian optimum) can only weaken the bound. ∎

**Cost relative to ideal Azuma–Pinelis.** In the many-small-increments regime the bound is at most
sqrt(ln(2K/δ)/ln(2/δ)) · (grid loss ≤ 1.06) ≈ 1.3× the ideal sqrt(2 ln(2/δ) V) at δ = 1e-6
(`test_realized_dev_matches_gaussian_regime` checks ≤ 1.6×).

**Scope.** Unlike v2, every quantity is available at run time: the scales used, the computed decays (for κ), and
the realised magnitudes (for fp64 rounding). This **closes O3**, conditional on O4.

### T7 v3b — Bernstein form (used for all Wave 2 SR results after D5)
Split each SR node into its entries, processed in a fixed order. The SR draws of one node are independent given
the past. For entry i of node v the defect is s_i(q_i − y_i), where y_i = fl(x_i/s_i) and p_i = y_i − ⌊y_i⌋, both
fixed before the draw. The defect is centred, has range |d| ≤ m_i = s_i max(p_i, 1 − p_i) and conditional variance
σ_i² = p_i(1 − p_i)s_i². ψ(y)/y² is nondecreasing on y ≥ 0, so (Bennett)
E ψ(λ|κ d|) ≤ κ²σ_i² ψ(λκm_i)/(κm_i)² ≤ λ² κ²σ_i² e^{λκm_i}/2.
The proof of v3 then goes through unchanged, with step 2's E ψ kept, now with
V = Σ_v κ_v² Σ_i σ_i² and M = max_{v,i} κ_v m_i. Since σ_i² ≤ s_i²/4 and m_i ≤ s_i, V_b ≤ V_azuma/4 and
M_b ≤ M_azuma, so v3b is never looser than v3 (asserted in `test_T7v3b_bernstein_valid_and_tighter`). This uses
only that S_v = κ-weighted scalar·identity acts on each entry separately. That holds for the scalar-decay algebra.
For matrix algebras ‖S_v e_i‖ ≤ ‖S_v‖, which gives the same bound with κ_v ≥ ‖S_v‖.

**Decode chain.** With deterministic decays the weight of step j at output t is ∏_{i=j+1..t} â_i. Hence
V_t = â_t² V_{t−1} + c_t² and M_t = max(|â_t| M_{t−1}, c_t), which is O(1) per step (`runtime/decode.py`).

## Open proof items
- O1: a run-time incoming-state bound tighter than the triangle recursion for non-normal / non-contractive
  matrices. The Wave 1 sweep shows certificate/observed up to 1e15 for random and non-normal matrix families,
  driven by H and by κ products of ‖·‖₂.
- O2: a topology-aware lower bound, to show that the T1-c certificate is within a constant of the worst case over
  rounding patterns (tightness).
- O3: a run-time T7. **Resolved by T7 v3** (conditional on O4).
- O4: check the step inequality E cosh(λ‖x+d‖) ≤ (1 + Eψ(λ‖d‖)) cosh(λ‖x‖) at page level in Pinelis (1994), Ann. Probab. 22(4):1679–1706. It is stated there for (2, D)-smooth spaces; a Hilbert space is (2, 1)-smooth. If the published constant differs, replace ψ by D²ψ.
- O5: the SR bias term u‖x‖ assumes exact products q·s. This holds: q is an integer with |q| ≤ 127 and s is fp32, so the fp64 product is exact.
- O6 (found in audit D8): the RN integer bound omitted the u‖x‖ round-off of fl(x/s). **Resolved**: Lemma Q-RN (below),
  implemented. Earlier runs used a bound smaller by ≤ 3·10⁻¹⁴ relative; no verdict changes.
- O7: Lemma R2 (rank-1 scales) proved; the SR variant (R2c: sr_var = Σ p(1−p)s²c_n²) is not yet implemented or proved.
- O8 (open): a certified readout bound better than 46× (C4). (Tightness of T1-c is O2 = NEXT_RUNS C2.)
Status summary (D10): open = O1 (matrix families), O2 (lower-bound family), O4 (Pinelis page check), O7-SR, O8;
resolved = O3, O5, O6, Lemma R2.
Status update (D12 / Wave 5): O7-SR **closed** (Lemma R2c). O1 **resolved for deterministic certificates**: H_mode = best
(a posteriori incoming bound) brings the matrix-family median cert/obs from 3.1e7 to 108 (WAVE5_REPORT §3); the SR
version is open (W6-2). New: Lemma SR-grain (a tiny rigor gap closed) and Lemma FP8. Open: O2, O4, O8, A4-SR.

## Lemma Q-RN (fp64 round-off in the integer quantizer; audit D8 item 6)
Let s ≥ absmax(row)/qmax be an fp32 number (rounded up), t = fl(x/s) = (x/s)(1+δ) with |δ| ≤ u = 2⁻⁵³, and q = round(t).
Then |t| ≤ qmax(1+u) < qmax + 1/2, so clamping never acts and |q − t| ≤ 1/2. Since |q| ≤ 2⁷ and s has a 24-bit
significand, q·s is exact in fp64. Hence q s − x = (q − t)s + (x/s)δ s, so |q s − x| ≤ s/2 + u|x|, and
‖q(x) − x‖ ≤ ‖(s/2)·1‖ + u‖x‖. A factor (1 + γ_{n+4}) covers the floating-point evaluation of both norms and of the sum
(Higham Lemma 3.1 / §3.1). Implemented in `IntQuantizer` (RN). Before D8 the u‖x‖ term was missing; its relative size
is ≤ 2u·qmax ≤ 3·10⁻¹⁴.

## Lemma R2 (certified bound for rank-1 two-sided scales; `Rank1IntQuantizer`)
State h ∈ ℝ^{P×N} per head. Computed c_n > 0 (any fp64 values; the bound does not need c to be exact), ŷ = fl(h/c)
= (h/c)(1+δ₁), row-group scales s ≥ absmax(ŷ)/qmax rounded up to fp32, t = fl(ŷ/s) = (ŷ/s)(1+δ₂), q = round(t) with
|q − t| ≤ 1/2 (as in Q-RN), val = fl(fl(q s) c) = q s c (1+δ₃)(1+δ₄). Then
  val − h = (q − t) s c + h[(1+δ₁)(1+δ₂) − 1] + q s c[(1+δ₃)(1+δ₄) − 1].
With |q s c| ≤ |t| s c + s c/2 ≤ |h|(1+2.01u) + s c/2:
  |val − h| ≤ (s c/2)(1 + 2.01u) + |h|(2.01u + 2.01u(1 + 2.01u)) ≤ (s c/2)(1 + 2.01u) + 5u|h|  entrywise.
Taking norms: ‖val − h‖ ≤ ‖s c/2‖(1 + 2.01u) + 5u‖h‖. The implementation multiplies (‖ent‖ + 5u‖h‖) by
(1 + γ_{d+8}) ≥ 1 + 2.01u, which also covers the floating-point evaluation of ent = (s/2)c, of both norms and of the
sum. Tested in `tests/test_realized_defect.py::test_rank1_quantizer_bound_valid`, and on real states
(23.8 M checks, 0 violations, `runs/kaggle/col_diag`). Status: **PROVED** (elementary). Novelty: none as a
quantizer (Q-Mamba DSQ). The certified bound is ours.

## Lemma SR-grain (Wave 5, audit D12): granularity of the SR uniform draw
`torch.rand` in fp64 returns k·2^-53. Hence the SR rounding up-probability is p' = P(u < p) = ⌈p·2^53⌉/2^53 ∈ [p, p + 2^-53),
not p. Consequences, all now in the code:
- the conditional mean offset (p' − p)·s is deterministic: it is added to the SR bias, so
  ‖E[q(x)|past] − x‖ ≤ u‖x‖ + 2^-53‖s‖_F (IntQuantizer SR, `sr_bias`);
- the predictable variance must bound p'(1 − p'): we use p(1 − p) + 2^-53 ≥ p'(1 − p') (|p'(1−p') − p(1−p)| ≤ |p' − p|);
- the increment range uses max(p, 1 − p) + 2^-53.
Before D12 the bias used only u‖x‖, and variance/range used p. The effect is ≤ 2^-53 relative to one quantization step
(≈ 1e-16), far below every margin reported, but the T7 v3b statement was not formally covered without it. Status: fixed.

## Lemma R2c (rank-1 scales with stochastic rounding; `Rank1IntQuantizer(mode="sr")`)
Setting: h ∈ R^{P×N}, column scales c_n > 0 (any positive value), y = fl(h/c), row-group scales s (absmax of y over a
group, divided by q_max, fp32 rounded up), t = fl(y/s), q = ⌊t⌋ + 1[u < t − ⌊t⌋], value v = fl(fl(q·s)·c).
Claim: v − h = Z + β with
- Z = (q − E[q|past])·s·c, which is conditionally mean-zero; its conditional variance is ≤ Σ (p(1−p) + 2^-53)(s c)², and
  |Z_pn| ≤ s c (max(p, 1−p) + 2^-53);
- β deterministic given the past, with ‖β‖ ≤ (5u‖h‖ + 4u‖s c‖)(1 + γ_{d+8}).
Proof: t·s·c = h(1+δ1)(1+δ2), with δ1, δ2 the two divisions. E[q] = t + (p' − p). q·s is exact (|q| ≤ 2^7, s fp32), and
the multiplication by c adds (1+δ4). Then |q| ≤ |t| + 1, so |q s c| ≤ |h|(1 + 2.01u) + s c. Summing:
|β_pn| ≤ u s c + 2.01u|h| + 1.01u(|h|(1+2.01u) + s c) ≤ 5u|h| + 4u s c. No clamping occurs, because t ≤ q_max (the scale is
rounded up and fl is monotone). The fp evaluation of the norms is covered by (1 + γ_{d+8}).
The deterministic cap is ‖v − h‖ ≤ ‖s c‖(1 + 5u) + 5u‖h‖, times (1 + γ_{d+8}).
With power-of-two c (`cmode="pow2"`), δ1 = δ4 = 0 and the same bound remains valid. The lagged c (`cmode="lag"`) is a
positive vector fixed before the call, so the lemma applies unchanged.
Status: proved. Empirical checks: `tests/test_realized_defect.py::test_sr_quantizers_model` (Monte-Carlo variance,
range, cap) and `test_rank1_sr_certificates_hold`. This closes O7-SR.

## Lemma FP8 (Wave 5)
For fp8 e4m3 (u = 2^-4, η = 2^-10, max 448) and e5m2 (u = 2^-3, η = 2^-17, max 57344), the FloatQuantizer bound
u‖x‖ + η√d holds for |x| ≤ max (standard RN model, including subnormals). torch saturates e4m3fn casts, so overflow
produces no inf. The quantizer therefore fails closed whenever |x| > max (checked before the cast). Empirical check: worst
err/bound 0.54 (e4m3) and 0.43 (e5m2) over 4 magnitude decades; `test_fp8_fails_closed_beyond_range`.
