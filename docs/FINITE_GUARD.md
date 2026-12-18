# V7.3–7.4 · When does the infinite-grid trace law hold with finite codes?

[Original protocol](PIVOT_GRID_FREEZE.md) · [Tighter bound](PIVOT_TIGHT_FREEZE.md) · [Code](../experiments/pivot_grid.py) · [Results](../experiments/results/angular/summary.md)

## Proposition F

Fix a weight row $w$, rotation $R$, lower unit triangular feedback $C$, and step $\Delta>0$. Treat them as fixed before dither. Process coordinates in descending order. With $a=wR^\top$, let

$$
v_j=a_j+\sum_{i>j}e_i C_{ij},\qquad
z_j=\operatorname{round}(v_j/\Delta+u_j),\qquad
e_j=\Delta(z_j-u_j)-v_j ,
$$

where $u_j$ are independent uniforms on $[-1/2,1/2]$. Available integer codes are $-k,\ldots,k$, $k=2^{b-1}-1$. For $m_j=k-\frac12\sum_{i>j}|C_{ij}|>0$, no out-of-range integer is generated almost surely **if and only if**

$$
\Delta\ge \max_j |a_j|/m_j.
$$

**Proof.** First use the uncapped recursion. Conditional on the past each $e_i$ is uniform on $[-\Delta/2,\Delta/2]$, because adding independent unit-width dither makes the centered fractional part uniform. The conditional distribution does not depend on the past. The suffix errors are therefore independent, and the support of the input to rounding at $j$ is the interval centered at $a_j/\Delta$ with radius $\frac12(1+\sum_{i>j}|C_{ij}|)$. Every open interval meeting its interior has positive probability. This support stays inside $[-k-1/2,k+1/2]$ exactly under the displayed inequalities. Ties have probability zero. If an inequality is violated, the uncapped recursion has positive probability of an out-of-range code. Its first such code is reached identically by the capped recursion, so capping is active with positive probability. ∎

For a block of width $m$, if $\|C\|_{\rm op}\le\sqrt K$, its unit diagonal and Cauchy–Schwarz give $\sum_{i>j}|C_{ij}|\le\sqrt{(m-1)(K-1)}$. Thus a common choice, independent of $R,C$, is

$$
\Delta_{\rm common}=\frac{\|w\|_2}{k-\sqrt{(m-1)(K-1)}/2}
$$

when $w\ne0$ and the denominator is positive. For a zero row take any positive step. For $C$ profiled on a proxy of condition at most $K$, this norm bound follows from $CHC^\top=\operatorname{diag}(p)$ with $p_j\le\lambda_{\max}(H)$ and $H=RQR^\top$. The implementation rounds the required positive lower bound upward to a representable FP16 value and checks for overflow.

## Consequence for the index theorem

If the entire problem has dimension $d$, use $m=d$ and one common step per weight row with $k>\sqrt{(d-1)(K-1)}/2$. Restrict encoder feedback to $\|C\|_{\rm op}\le\sqrt K$. For exact synchronized independent dither, the normalized finite-code problem obeys [Theorem P](PIVOT_THEOREM.md) with the same rates. Every admissible rule then has the infinite-grid trace law, so its lower bound still holds. The construction in P3–P4 profiles its feedback on a proxy of condition at most $K$, so it is admissible. The oracle also is. Row-dependent fixed steps cancel after normalization by the corresponding oracle. This is a restricted finite-code theorem. For large $d$ or $K$ the denominator can be nonpositive, and an arbitrary saturating quantizer is not in the decision class.

The tighter coordinate bound depends on the chosen action. For several independent groups and different steps, the exact conditional expected squared error on a held-out second moment $G$ is

$$
\sum_{\text{rows }l}\sum_{\text{groups }a}
\frac{\Delta_{la}^2}{12}\operatorname{tr}(F_a G_{aa}F_a^\top),\qquad F_a=C_aR_a .
$$

Cross terms vanish by independence and centering even for correlated inputs. When $\Delta_{la}$ changes with $R_a$ the unweighted comparison in Theorem P no longer follows. This is precisely why the two step rules are reported separately.

## Measured test

V7.3 and V7.4 use four-coordinate groups, $K=4$, W3/W4 and no feedback across groups. The reference serializes a 23-byte header including the seed, one 32-bit rotation index per group shared across output rows, FP16 scales per row per group, and packed weight codes. Independent decoder input is the buffer alone, given the public format and PRNG. A deterministic pseudorandom generator approximates independent continuous uniforms. The proof does not assert that one finite seed realizes an exact independent continuous law.

The test uses all output rows of six SmolLM2-135M up projections on a fresh Tiny Shakespeare window. The normalized denominator is teacher output energy. Let $Y_l$ and $\mu_l$ denote measured and predicted contributions of a row after division by this common denominator. The reported standard error estimate is $\sqrt{\sum_l(Y_l-\mu_l)^2}$. Its square is unbiased for the variance of the total under the ideal independent-row model and the stated expectation. This is a simulation diagnostic, not a confidence bound under arbitrary dependence.

The common guard matched the trace tolerance for 24/24 cells but incurred a median MSE ratio of 5.384 against deterministic absmax. The coordinate guard retained 24/24 agreements and reduced MSE in every cell relative to the common guard. Median reduction was 71.455%. Its median MSE ratio to absmax remained 1.3271. Accordingly we retain the mathematical result and do not recommend the guarded grid as a default replacement for deterministic rounding. Byte totals here include far more scale information than the G32 study. This experiment cannot be used as evidence for a model-wide perplexity gain.
