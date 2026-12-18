# V7.1 · The rotation-index exponent for arbitrary ordered blocks

[Paired case with explicit spectral dependence](ROTATION_BITS.md) · [Rate without a fourth moment](ANGULAR_THEORY.md) · [Reference encoder](../qcalib/pivot_code.py) · [Numerical checks](../experiments/results/angular/pivot.json)

## Statement

Fix $d\ge2$ and $K_0>1$. Let $1\le K\le K_0$. Allow every SPD target $\Sigma$ with condition at most $K$, including arbitrary correlations across blocks. A fixed partition $\mathcal P$ of $d$ has $k$ nonempty ordered contiguous blocks. Under the same subtractive-dither decision problem as [A1](ANGULAR_THEORY.md), restrict the block-diagonal orthogonal rotation to a public list of at most $2^B$ entries fixed before observing data. Scalar unit lower triangular feedback remains unrestricted and can be chosen after calibration. The encoder chooses one index per target matrix. The loss divides by the unrestricted known-target oracle **with this partition**. Write $s=d-k$ and $\eta=K-1$.

**Theorem P.** For $n\ge1$, integers $B\ge0$, either Gaussian calibration or a supremum over the entire family of unknown strictly positive radial laws in A1 (including the Gaussian radial law), and $s>0$,

$$
V_{\mathcal P,B}(n,K)-1
\asymp_{d,K_0}
\min\{\eta^2,1/n\}+\eta^2\,2^{-2B/s}.
$$

The statistical converse need not hold for each known radial distribution. For example, a known constant radius $\sqrt d$ gives the linear equations $x_i^\top\Sigma^{-1}x_i=d$. Almost surely $d(d+1)/2$ rows determine the symmetric inverse exactly, as detailed in the [separate AI review](../ideas/01-minimax-rotation/AI_REVIEW.md).

For $s=0$ omit the second term. The constants can depend badly on dimension and the condition cap. For a full block the relevant exponent uses $s=d-1$, even though the orthogonal group has $d(d-1)/2$ continuous degrees of freedom. The construction only needs to approximate one scalar pivot per dimension removed. The theorem concerns the number of possible rotation choices, not a rate for quantizing arbitrary weight tensors. For the restricted model of pairs, V7 has stronger dimension and condition dependence.

## P1 · Profiling out all feedback

For a fixed block rotation $R$, set $H=R\Sigma R^\top=LL^\top$ with lower Cholesky $L$. For any scalar unit lower triangular $C$, the diagonal of $CL$ equals that of $L$, so $\operatorname{tr}(CHC^\top)\ge\sum_i L_{ii}^2$. Equality holds for $C=\operatorname{diag}(L_{ii}) L^{-1}$. The pivots $p_i=L_{ii}^2$ for a block $J$ multiply to $g_J(\Sigma)^b$, where $b=|J|$ and $g_J$ is the determinant power of the block Schur complement after the preceding blocks. Their values depend only on the rotation of that block and on its original Schur complement $S_J$ since eliminating an entire preceding subspace is invariant under a basis change there. Every Schur complement of a matrix in $[I,KI]$ has spectrum in $[1,K]$, by taking principal submatrices of its inverse. These identities also apply to estimated targets.

## P2 · Lower bound via random rank-one spikes

Assume $K>1$. Choose independent uniform directions $u_J$ on each block sphere and a block diagonal target with
$$
S_J=K^{-1/b}(I+\eta u_J u_J^\top).
$$
This choice has determinant one in each block, but across **unequal** block widths its global condition may exceed $K$. To enforce the stated class, multiply each block by $K^{1/b}$, so the actual target is $I+\eta u_J u_J^\top$. The following pivots are normalized by $g_J=K^{1/b}$, equivalently computed on the determinant-one version. The weights $g_J$ are uniformly bounded above and below. Singleton blocks are harmless.

For a fixed codeword the rotated direction $v$ is still uniform. The normalized pivots $z_i=p_i/g_J$ have product 1 in their block. The determinant lemma gives the exact prefix equations

$$
\prod_{i=1}^j z_i=K^{-j/b}\left(1+\eta\sum_{i=1}^j v_i^2\right),\qquad 1\le j<b.
$$

If total excess is at most $x$, then each $|z_i-1|\le C\sqrt x$ by P1 and the identity $\sum_i(z_i-1)=\sum_i(z_i-1-\log z_i)$ within a block. Each $z_i$ is in $[1/K_0,K_0]$. The scalar remainder dominates a positive constant times the squared deviation on this interval. The prefix products therefore differ from 1 by at most $C'\sqrt x$. Taking consecutive differences yields

$$
\left|v_i^2-\frac{K^{i/b}-K^{(i-1)/b}}{K-1}\right|
\le C''\sqrt x/\eta.
$$

The displayed targets are positive and sum to one. They stay uniformly in the simplex interior, since their continuous extensions at 1 are $1/b$. The squared coordinates have Dirichlet law with all parameters $1/2$. Its density in the first $b-1$ coordinates is bounded on a fixed neighborhood of these targets. Thus for small $\sqrt x/\eta$ the probability for this block is at most $C_b(\sqrt x/\eta)^{b-1}$. By independence across blocks a given codeword succeeds with probability at most $C(\sqrt x/\eta)^s$. A union bound at $x=c\eta^2 2^{-2B/s}$ with sufficiently small $c$ leaves probability at least one half that **no codeword** qualifies. This holds even for an oracle encoder, and averaging covers a public random codebook independent of the target. The statistical part follows from B2 since the Gaussian experiment is a subfamily and an unrestricted decision set can only lower risk. Take half the sum of the two bounds. ∎

## P3 · Public scalar codes for equalizing pivots

It is enough to treat the Schur complement of one block. Scale the whole proxy so that its eigenvalues lie in $[1,K]$. At an intermediate stage, let $A$ be the remaining $m$-dimensional Schur complement, $m\ge2$. Its determinant mean $g=\det(A)^{1/m}$ lies between its extreme eigenvalues $l,u$ with
$$
g-l\ge (u-l)/(mK_0),\qquad u-g\ge (u-l)/m .
$$
The first inequality follows from $\log(g/l)\ge\log(u/l)/m$ and $\log(u/l)\ge(u-l)/u$. The second follows from AM–GM.

Take a fixed net of unit lines with squared sine error at most $1/(2mK_0)$. An explicit construction uses all integer points on the boundary of the cube of radius $N=\lceil\sqrt{m(m-1)K_0/2}\rceil$, one per antipodal pair, normalized. For every unit direction, scale its largest absolute coordinate to $N$ then round the others. The perpendicular component of the rounding error is at most $\sqrt{m-1}/2$ while the rounded norm is at least $N$. This proves the net property. Evaluating the Rayleigh quotient near the two extreme eigenlines brackets $g$, strictly when $u>l$. If $A$ is scalar any direction works.

Order the net once. Some two consecutive entries bracket $g$. Change one representative's sign to ensure a nonnegative dot product, then normalize their linear interpolation for $t\in[0,1]$. Its denominator is at least $1/\sqrt2$. The Rayleigh quotient is Lipschitz in $t$ with constant at most $4(u-l)$, by subtracting $lI$ and differentiating. Bisect the bracket $h$ times and use the midpoint of the remaining dyadic cell. Monotonicity is unnecessary. Transmit the arc index and $h$ binary choices. The resulting pivot satisfies $|p-g|\le4\eta 2^{-h}$. Complete the selected axis by a public deterministic Householder reflection, eliminate it, and continue recursively in the orthogonal subspace. The last dimension needs no index.

The remaining log determinant mean equals $\log g+(\log g-\log p)/(m-1)$. Induction over at most $d$ stages thus gives $|\log(p_i/g_J)|\le C_d\eta 2^{-h}$ including the final pivot. The product constraint cancels the linear terms, so the excess on the fitted shape is at most $C_{d,K_0}\eta^2 2^{-2h}$. There are $s$ scalar steps. With $A_0$ the sum of the fixed arc address widths, use $h=\lfloor(B-A_0)/s\rfloor$ when $B\ge A_0$. Otherwise use identity rotation and optimize feedback, whose cost is bounded by RTN excess $O(\eta^2)$. Since $A_0$ is fixed for fixed $d,K_0$, both cases give the claimed order. For singleton partitions all pivots are already balanced within their blocks. ∎

## P4 · Statistical transfer without a first-order penalty

Use the determinant-one normalization for the true target and proxy $Q$. For both experiments, A2 provides $Q$ of condition at most $K$ with
$\mathbb E\|Q-\Sigma\|_F^2\le C_{d,K_0}\min(\eta^2,1/n)$.
Indeed the moment estimator has the $1/n$ bound and every such normalized spectrum lies in $[1/K,K]$. P3 is scale invariant, so apply it to $Q$. Let $F=CR$ be the resulting action profiled at $Q$ and $p_i$ its pivots. For the low-budget case take identity rotation, with $|\log(p_i/g_J)|\le C_{d,K_0}\eta 2^{-B/s}$ by the same constant adjustment.

Scale each row by $\sqrt{g_J(Q)/p_i}$ to obtain $F_*$. This scaling preserves each absolute determinant on diagonal blocks. It gives $F_*QF_*^\top=\operatorname{diag}_J(g_J(Q) I_b)$. Hence $F_*^\top F_*$ equals the unrestricted oracle metric at $Q$ by the block-triangular characterization. Indeed for Cholesky $Q=TT^\top$ and $D^2=\operatorname{diag}_J(g_J(Q)I_b)$ with $D$ positive, $U=D^{-1}F_*T$ is orthogonal and block lower triangular. Its transpose is its block lower triangular inverse. Hence $U$ is block diagonal and commutes with $D$, giving $F_*^\top F_*=T^{-\top}D^2T^{-1}$. The scaled action is a comparison device and need not use the transmitted rotation. The unscaled action has bounded operator norm because $FQF^\top$ is diagonal with bounded pivots. Therefore
$$
\|F^\top F-F_*^\top F_*\|_F\le C_{d,K_0}\eta\,2^{-B/s}.
$$
Write the true unnormalized regret as the sum of the fitted regret, the unrestricted oracle's transfer regret at $\Sigma$, and
$\langle F^\top F-F_*^\top F_*,\Sigma-Q\rangle$.
The first two are bounded by P3 and B2's log-det inequality. The cross term is bounded by Cauchy–Schwarz and $2xy\le x^2+y^2$. Divide by $O(\Sigma)\ge d$ and take expectations. This proves P. ∎

## Practical limits and positioning

The reference uses normalized chord midpoints, fixed-width addresses with padding only at final byte serialization, and a deterministic sign convention. The codebook is implicit. Its arc overhead can dominate all useful precisions. The small-dimensional reference stops before enumerating very large cube shells. V7's uniform-circle encoder avoids the overhead for pairs. No claim of optimal constants, high-dimensional uniformity or fast learned rotations is made. The check at $K=10^8$ in the separate V7 pair experiment is far outside the fixed cap used here.

Contrast the classical geometric mean decomposition at full precision and the known-target rotation optimum in [Keung et al.](https://arxiv.org/abs/2610.18139). The candidate contribution is a worst-case rotation-index lower bound with a matching public construction under calibration uncertainty. Existing angle codecs and finite-rate feedback should be examined for equivalent statements before a priority claim. The separate AI review above covers P1–P4. External expert review remains open.
