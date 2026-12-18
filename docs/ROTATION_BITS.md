# V7 · How many bits must identify the rotation?

[Angular model](ANGULAR_THEORY.md) · [Protocol](ROTATION_BITS_FREEZE.md) · [Code](../qcalib/rotation_bits.py) · [Raw checks](../experiments/results/angular/bits.json)

**Claim for review.** Even with unlimited calibration, a finite rotation codebook creates a nonzero worst-case error floor. The floor has an explicit spectral dependence. At fixed nontrivial condition bound, keeping the floor at the statistical scale takes about half a bit per pair for each doubling of the number of calibration rows. This concerns **rotation indices**, not weight codes. All feedback entries are continuous offline choices. No inference kernel or end-to-end bit saving follows from the theorem alone.

## Model and result

Let $d=2p$. Fix the contiguous pair partition. Use the same row convention and dither loss as A1 with block diagonal $\Sigma=\operatorname{diag}(\Sigma_1,\ldots,\Sigma_p)$, $\det\Sigma_j=1$, $\operatorname{cond}(\Sigma_j)\le K$. Hence $O(\Sigma)=2p$. The ordered product of pair rotations must be chosen from a publicly fixed list of at most $2^B$ entries. An entry can couple the angles arbitrarily across pairs. The designer chooses the list before the adversary chooses the covariance, and the encoder observes the sample before selecting the entry. Feedback is a lower triangular unit-diagonal matrix and may cross pair boundaries. No other data-dependent change of basis, permutation or decoder side channel is allowed. The codebook itself is not charged against the index budget. The upper construction needs only uniform grids.

Take either Gaussian calibration or a supremum over the full unknown positive-radius family in A1, which contains the Gaussian model. The statistical lower bound need not hold for each fixed known law. The latter need not have independent pairs within a row. For integer $B\ge0$, finite $K\ge1$, $n\ge3$, put $r=\sqrt K$, $\rho=(r-1)^2/r$ and $\delta=(r-1)/(r+1)$. The minimax excess satisfies, with universal positive comparison constants,

$$
V_{p,B}(n,K)-1 \asymp
\min\{\delta^2,1/n\}+\rho\,2^{-2B/p}.
$$

For $K=1$ both sides vanish. Neither $B$ nor $n$ is a per-coordinate weight precision. The result is uniform in $p$. We prove the lower bound even for a joint codebook and achieve the rate by independent uniform scalar grids with almost equal bit counts.

## 1. Exact distortion for a fixed first axis

For one rotated pair write $H=R\Sigma_j R^\top$ and $q=H_{11}$. Minimizing over the one free feedback entry gives $c=-H_{21}/q$. The minimized trace is $q+1/q$ by the determinant constraint. All cross-pair feedback adds nonnegative squared norms because the target is block diagonal. Thus the conditional excess for a fixed first axis is at least
$$
D(q)=(q-1)^2/(2q).
$$
This formula accounts for reflections too. The axis lives on a circle of length $\pi$ with antipodes identified. For eigenvalues $1/r,r$ and distance $t\in[0,\pi/2]$ to the small eigenaxis,
$$
q=r^{-1}\cos^2 t+r\sin^2 t,\qquad
t_*=\arcsin(1/\sqrt{r+1}).
$$
The zero-loss directions are at signed offsets $\pm t_*$. For $r>1$,
$$
\frac{\sqrt{D(q)}}{\sqrt\rho}
=\frac{1+1/r}{\sqrt 2}
\frac{\sin t+\sin t_*}{\sqrt{\sin^2 t+\cos^2 t/r^2}}
\,|\sin t-\sin t_*|.
$$
The fraction is at least $1/\sqrt2$ since $1/r\le\sqrt2\sin t_*$. Furthermore $|\sin t-\sin t_*|\ge(2/\pi)\cos(3\pi/8)|t-t_*|$ by the sine difference formula. Hence $D(q)\ge c\rho|t-t_*|^2$ for a numerical $c>0$. For $t\ge t_*$ the fraction is at most 2, giving $D(q)\le8\rho |t-t_*|^2$. The one-sided qualification is important near a very thin eigenaxis.

## 2. A storage converse against arbitrary joint codebooks

Take each small eigenaxis independently uniform on the projective circle, fixing the endpoint spectrum in every pair. For a fixed codeword, $t_j$ are iid uniform on $[0,\pi/2]$. Let $w_j=|t_j-t_*|$. For every $s>0$,
$\mathbb E e^{-s w_j^2}\le 2/\sqrt{\pi s}$ by extending the integral to the real line. Markov's inequality at $s=\epsilon^{-2}$ gives
$$
\Pr\{\textstyle\sum_j w_j^2\le p\epsilon^2\}
\le (2e\epsilon/\sqrt\pi)^p.
$$
Take $\epsilon=\sqrt\pi\,2^{-B/p}/(4e)$ and union bound over the list. With probability at least $1-2^{-p}$ every entry costs at least $c\rho\epsilon^2$ on average. There exists such a target even if the encoder knows $\Sigma$ exactly. Integrating over public randomness independent of the target gives the same lower bound in expectation for a randomized list.

## 3. Statistical converse

Use independent Rademacher slopes $\pm h$ in lower unit triangular factors of the pairs, $h=\min(\delta,1/\sqrt n)/4$. Singular values of each factor lie in $[1-h,1+h]$, so this prior is feasible. Use Gaussian rows. Flipping one sign has joint KL $2nh^2$ by the conditional regression representation. Total variation is at most $1/4$. Estimating a sign incorrectly costs at least $h^2$ in slope squared error, so posterior slope variance averaged over the data is at least $3h^2/8$ per pair by binary testing. This uses the posterior mean as estimator and includes information from all columns.

Conditionally, the mean of each covariance block has determinant $1+v_j$ with $v_j$ the posterior variance. Even allowing arbitrary rotations, the Bayes excess per pair is at least $\sqrt{1+v_j}-1\ge v_j/3$ since $v_j\le h^2$. This follows by minimizing the posterior trace with unrestricted pair rotations, using the constant denominator. Average over pairs. Combining the two lower bounds via $\max(x,y)\ge(x+y)/2$ proves the converse.

## 4. Uniform estimator with $O(1/n)$ relative shape loss

Each projected pair has iid Cauchy slopes $\mu+s C_i$ by the ratio of two centered correlated Gaussians. This remains true with arbitrary positive radial law. The target is
$$
\Sigma_j=s^{-1}\begin{pmatrix}1&\mu\\\mu&s^2+\mu^2\end{pmatrix}.
$$

Use the same form for the estimated proxy $Q$ with $\hat\mu,\hat s$. Its full-oracle loss at the true pair is $\operatorname{tr}(Q^{-1}\Sigma_j)/2$, equal to the expression in A4. For $3\le n<27$ use the first-three construction of A4. Finite uniform risk suffices on this finite range after enlarging the universal constant. For larger $n$ let $m$ be the largest odd integer at most $n/3$. Take the first $m$ slopes' median as $\hat\mu$. From the next $2m$ observations use the median of $m$ absolute disjoint differences divided by two as $\hat s$. The two errors are independent. By Cauchy stability the second sample before taking the median is half-Cauchy times $s$.

Work at $\mu=0,s=1$ by equivariance. Both medians are quantiles of independent $U\sim\mathrm{Beta}(a,a)$, $a=(m+1)/2$, for their respective laws. The location quantile is $\tan(\pi(U-1/2))$. Its square is at most $C(U-1/2)^2/[U(1-U)]^2$. For the half-Cauchy quantile $z=\tan(\pi U/2)$, $(z-1)^2/z\le C(U-1/2)^2/[U(1-U)]$. These inequalities follow by continuity after cancelling the quadratic zero and checking the endpoints. For $k=1,2$ the expectations on the right are bounded by a constant times
$$
\frac{\mathrm B(a-k,a-k)}{\mathrm B(a,a)}\,\frac{1}{4(2a-2k+1)}=O(1/m).
$$
Here $a\ge5$. In particular $\mathbb E(1/\hat s)\le2+O(1/m)$. Independence and the formula in A4 imply expected excess $O(1/n)$.

Clip the large eigenvalue of $Q$ to $r$ and set the other to its reciprocal. This cannot increase $\operatorname{tr}(Q^{-1}\Sigma_j)$: in the eigenbasis the cost has form $a/x+bx$ with $a/b\le r^2$, increasing for $x\ge r$. For $K\le4$ and $\delta^2\le1/n$ use identity instead, which costs at most $\rho/2=O(\delta^2)$. For $K>4$ the $1/n$ bound already suffices within a universal factor since $\delta^2>1/9$.

## 5. Rounding the angle and composing the losses

Split $B$ bits among the pairs as evenly as possible. Given $b$ bits, let $M=2^b$. For $M\ge4$ choose a uniform grid point within $\pi/M$ on the increasing side of the fitted zero-loss direction. Such a point exists since $t_*\le\pi/4$. With the fitted spectrum in place of $r$, the one-sided bound in §1 gives fitted excess at most $8\pi^2\rho/M^2$. For $M<4$ the worst loss of any direction with its best fitted feedback is bounded by $\rho/2$. Minimizing over all grid points can only improve this bound. Monotonicity between the two roots and the eigenaxes means checking the immediate neighbors of the two roots suffices.

Let $F$ be the resulting pair action, $a=\operatorname{tr}(Q^{-1}\Sigma_j)/2-1$ and $b'=\operatorname{tr}(FQF^\top)/2-1$. The true excess is bounded by
$$
\operatorname{tr}(F\Sigma_j F^\top)/2-1\le2(a+b'+ab').
$$
To see this, insert $Q^{1/2}Q^{-1/2}$ between $F$ and $\Sigma_j^{1/2}$. Each factor has absolute determinant 1, so its squared singular values are $e^{x},e^{-x}$ with $x\ge0$. Submultiplicativity bounds the product's log by the sum. Apply the hyperbolic cosine addition formula and $\sqrt{a(a+2)b'(b'+2)}\le a+b'+ab'$. The latter follows by squaring, leaving $(a-b')^2$.

Take expectations using the deterministic bound on $b'$ and the bounded expected $a$. Since $M^{-2}\le4\,2^{-2B/p}$, averaging proves the upper bound. ∎

## Consequences and nonclaims

- For fixed $K>1$ and large $n$, $\frac{B}{p}\ge\frac12\log_2(n\rho)-O(1)$ is necessary and sufficient up to an additive constant to keep excess of order $1/n$. For increasing $K$ the extra price is about $\tfrac14\log_2 K$ bits per pair when $K$ is large.
- At fixed finite $B$ no uniform finite worst-case bound survives as $K\to\infty$, even if calibration were unlimited. This complements the unrestricted rotation result A4.
- These are risk bounds for a specific block family with offline continuous feedback. No lower bound on storage of arbitrary compressed weight tensors follows. Sharing a codebook across multiple independently chosen weight rows, charging feedback bytes, introducing cross-pair covariance, or clipping the grid changes the problem.
- Pair rotations already occur in [ParoQuant](https://arxiv.org/abs/2511.10645) and learned rotations in [SpinQuant](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e5b1c0d4866f72393c522c8a00eed4eb-Abstract-Conference.html). Geometric distortion rates also have precedent in [finite-rate beamforming](https://www.math.ucdavis.edu/~strohmer/papers/2003/grassbeam.html). The proposed distinction is the exact feedback-optimized scalar loss, one-sided spectral dependence, and matching joint index/sample rate under unknown radial laws. Novelty still needs independent verification.
