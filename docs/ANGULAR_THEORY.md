# V6 · When do calibration magnitudes matter for minimax quantization?

Direction 1 · 17 December 2026 · [Numerical evidence and specification](ANGULAR_RESULTS.md) · [Gaussian baseline](BOUNDED_THEORY.md)

## Claims and scope

The spike-at-zero example in B1 makes calibration useless in the worst case without uniform fourth moments. What if the radii vary arbitrarily but are strictly positive? We give an exact reduction of the experiment, a sharp asymptotic constant for every ordered partition, and two finite-sample phase boundaries. These are proposed proofs for review. None of A1–A5 identifies perplexity with a quadratic risk. A6 specifies what survives for finite-grid GPTQ.

Use column observations $X_i=R_i L v_i$, where $v_i$ are iid uniform on the unit sphere, $L$ is lower triangular with positive diagonal, $LL^\top=\Sigma$, and iid $R_i>0$ are independent of the directions with $\mathbb E R_i^2=d$. The radial law is unknown and may vary with the sample size in a supremum. Thus the second moment is $\Sigma$. Shape is identified up to scale, also sufficient for our loss. The angular experiment observes only $u_i=X_i/\|X_i\|$. Write $K$ for the condition bound. $K=\infty$ denotes no bound.

Follow [B1–B6](BOUNDED_THEORY.md). For $J=a+1{:}a+b$ in a fixed ordered partition $\mathcal P$, let $g_J(\Sigma)=\det(L_{JJ})^{2/b}$, $O(\Sigma)=\sum_J b g_J(\Sigma)$. With independent subtractive dither, fixed step and an infinite grid, the normalized risk of an action is

$$
\ell_\Sigma(B)=\operatorname{tr}(B\Sigma B^\top)/O(\Sigma).
$$

Actions are block lower triangular with $|\det B_{JJ}|=1$. They correspond in metric to within-block rotations with across-block feedback by GMD. $B_Q=D_Q\operatorname{chol}(Q)^{-1}$ is optimal for $Q$, with diagonal blocks of $D_Q$ equal to $\sqrt{g_J(Q)}I$. The minimax value is the infimum over all measurable rules, including randomized ones, of worst-case expected loss. In all formulas $d\ge2$.

## A1 · Exact reduction at every sample size

For $1\le K<\infty$ and every $n$, the minimax value with unknown strictly positive radial law equals the angular minimax value $V_{\rm ang}(n,\mathcal P,K)$. In particular the upper bound holds for *arbitrary* positive rescalings of the observed rows, even dependent ones, if the target shape and angular experiment are held fixed.

**Proof.** Ignoring magnitudes gives the upper bound. For the reverse, restrict to $\lambda_{\min}(\Sigma)=1$. This represents the whole angular experiment by scale invariance. Replace any action with $\|B\|_F^2>dK$ by identity, which only improves the risk there. Now $0\le\ell\le K^2$. Choose $R=c_M e^Z$, $Z$ uniform on $[-M,M]$ and $c_M$ fixed by the second moment constraint. Conditional on $u$, the observed log length minus $\log c_M$ is uniform shifted by $-\log\|L^{-1}u\|\in[0,\frac12\log K]$. Simulate an unshifted independent uniform for each row instead. Joint total variation is at most $n\log(K)/(4M)$ by coupling intervals. Any clipped rule in the original experiment induces an angular rule this way whose expected loss differs by at most $K^2 n\log(K)/(4M)$. Send $M$ to infinity for this fixed $n$. ∎

This is minimax equivalence of the values for the stated decision problem. It does not say that the discarded lengths are uninformative in a known radial family. In particular, a point mass at zero destroys the reduction. There is no uniform-in-$K$ TV step here.

## A2 · A finite-sample rate without a fourth moment

Let $\delta=(\sqrt K-1)/(\sqrt K+1)$ and let $R_d(K)$ be the exact no-data excess in B1. For $n\ge1$,

$$
\frac{1}{4096}\min(\delta^2,d/n)
\ \le\ V_{\rm ang}-1\
\le\ \min\{R_d(K),\,8K^{10}d/n\}.
$$

The dependence on $K$ in the second term is deliberately loose. For $K$ in a fixed compact interval these give matching rates uniformly in $n,d$ and partition. Gaussian calibration is a subfamily, giving the lower bound by B2. Here is a constructive upper bound.

Normalize $\det\Sigma=1$. Use the compact convex set $\mathcal D_K$ of symmetric trace-zero matrices with eigenvalue spread at most $\log K$. Define

$$
f(A)=d\,\mathbb E_v\log(v^\top e^A v),\qquad
M=\frac dn\sum_i u_i u_i^\top.
$$

For diagonal $A$ with entries $x_i$, write $p_i=e^{x_i}v_i^2/\sum_j e^{x_j}v_j^2$. By orthogonal invariance and sign symmetry, $\nabla f(A)$ is the mean of $M$ at shape $e^A$. The diagonal Hessian on a trace-zero vector $h$ has quadratic form

$$
d\,\mathbb E\sum_{i<j}p_i p_j(h_i-h_j)^2
\ge \frac{d}{(d+2)K^2}\|h\|^2.
$$

Indeed $p_i\ge v_i^2/K$, $\mathbb E v_i^2v_j^2=1/[d(d+2)]$ for distinct indices, and $\sum_{i<j}(h_i-h_j)^2=d\|h\|^2$. For off-diagonal directions, the spectral Hessian coefficient in a Frobenius orthonormal basis is $(\partial_i f-\partial_j f)/(x_i-x_j)$. This follows by differentiating a two-dimensional eigenvector rotation, or by second-order perturbation of the two eigenvalues. Apply the diagonal strong monotonicity inequality to $x$ and its transposition of $i,j$ to obtain the same lower bound. At ties take limits. Mixed diagonal/off-diagonal terms vanish by sign symmetry. Denote this lower bound by $m$.

Minimize $f(A)-\operatorname{tr}(MA)$ on $\mathcal D_K$. The variational inequality and strong monotonicity imply $\|\hat A-A_0\|_F\le m^{-1}\|M-\mathbb EM\|_F$ at $A_0=\log\Sigma$. The second moment of the last norm is at most $d^2/n$. The integral derivative of the exponential gives $\|e^{\hat A}-\Sigma\|_F\le K\|\hat A-A_0\|_F$. Both matrices have spectra in $[1/K,K]$. By the log-det bound of B2 and Taylor's formula, the excess at $B_{e^{\hat A}}$ is at most $K^4\|e^{\hat A}-\Sigma\|_F^2/(2d)$, using $O(\Sigma)\ge d$ and even allowing $d/K$ in its place. Since $m^{-1}\le2K^2$, the stated looser bound follows. Take the better theoretical bound with identity. ∎

## A3 · Sharp cost of discarding radii

For fixed $d,\mathcal P$ and $1<K<\infty$,

$$
\lim_{n\to\infty} n(V_{\rm ang}-1)=
\frac{d+2}{d}\max_{1\le t_J\le K}
\frac{\sum_J b t_J\alpha_J}{\sum_J b t_J},
\qquad
\alpha_J=a+(b+1)/2-1/b.
$$

The maximum on the right before inflation is the sharp Gaussian constant B3. This result is not uniform as $K\downarrow1$. At $K=1$ identity has zero excess. The factor multiplying B3 comes from classical angular information. The loss, allowed actions and block weights determine how it enters here.

### Loss geometry

At $\Sigma_0=LL^\top$, perturb by $L(I+F)L^\top$ for small symmetric $F$. Set $\operatorname{dev}_b H=H-\operatorname{tr}(H)I_b/b$. The negative second-order term in the Taylor expansion of $O$ is

$$
q(F)=\sum_J g_J(\Sigma_0)
\left(\|F_{J,1:a}\|_F^2+\tfrac12\|\operatorname{dev}_b F_{JJ}\|_F^2\right).
$$

Indeed the Schur complement in the whitened prefix is $I+F_{JJ}-F_{J,1:a}F_{1:a,J}+O(\|F\|^3)$ and $\det(I+H)^{1/b}$ follows by expanding log-det. Block triangular congruence multiplies that determinant power by $g_J(\Sigma_0)$. The oracle is an infimum of linear trace costs. Its derivative at $Q$ is $B_Q^\top B_Q$ by the tangent inequality and differentiability. Consequently the regret for **using** the perturbed oracle at $\Sigma_0$ is also $q(F)/O(\Sigma_0)+O(\|F\|^3)$ by reversing the Bregman expansion. All bounds are uniform on compact, scale-normalized spectra.

The null space of $q$ comprises block scalar matrices. On its orthogonal complement $\mathcal H$, all tangents are traceless and $q$ is positive definite. Its trace as a quadratic form for the Frobenius inner product is $\sum_J g_J(\Sigma_0)[ab+b(b+1)/2-1]/2=\sum_J b g_J(\Sigma_0)\alpha_J/2$. Every symmetric cross-block basis vector contributes $g_J/2$, as does each traceless symmetric intra-block basis vector.

### Lower bound for every decision rule

In Frobenius orthonormal coordinates on $\mathcal H$, take the local chart $\Sigma_\theta=L(I+F_\theta)L^\top$ around an interior point. Conditioning on direction under a Gaussian gives density relative to uniform proportional to $\det(\Sigma)^{-1/2}(u^\top\Sigma^{-1}u)^{-d/2}$ by integrating the radius. At zero the score in direction $H$ is $d\,v^\top H v/2$, where $v=L^{-1}u/\|L^{-1}u\|$. Spherical fourth moments give Fisher information $i_d I$ with $i_d=d/[2(d+2)]$.

Choose a smooth base prior $\pi$ on a sufficiently small coordinate cube of radius $\eta$, vanishing at its boundary with finite Fisher information, e.g. a product of scaled squared cosines. Tilt it by $O(\Sigma_\theta)$ as in B3. The Bayes **excess** under the tilted prior is exactly

$$
\frac{\mathbb E_\pi O(\Sigma_{\mathbb E_\pi[\theta\mid u]})-
\mathbb E_\pi O(\Sigma_\theta)}{\mathbb E_\pi O(\Sigma_\theta)}.
$$

This uses the affine chart, posterior expectation under the base prior, and exact minimization over the entire feasible action class. It never assumes the submitted rule estimates a covariance. By continuity and positive definiteness on $\mathcal H$, the numerator is bounded below by $(1-o_\eta(1))\,\mathbb E_\pi q(F_{\theta-\hat\theta})$ with $\hat\theta$ the posterior mean. Integration by parts against the joint density gives $\mathbb E[(\hat\theta-\theta)s^\top]=I$ for the joint parameter score $s$. Matrix Cauchy–Schwarz gives an error second moment at least $(n\mathbb E_\pi I_\theta+I_\pi)^{-1}$, with $I_\theta$ the single-observation Fisher matrix. All likelihood derivatives are bounded on this cube for fixed $d$. Take $n\to\infty$ first, then $\eta\downarrow0$. The lower bound at $\Sigma_0$ is $\operatorname{tr}(q)/(i_d O(\Sigma_0))$. Supremize over interior points, then approach the boundary. Every block weight in the box is feasible up to common scaling by choosing block scalar covariance. ∎

### Matching upper bound

Take the pilot $P=e^{\hat A}$ from A2, then one correction

$$
T_n(P)=\frac dn\sum_i\frac{u_i u_i^\top}{u_i^\top P^{-1}u_i},
\qquad Q=(1+2/d)T_n(P)-(2/d)P.
$$

Use $B_Q$ if $Q$ is positive definite with condition at most $2K$, otherwise identity. A pilot with spread bound $\log(2K)$ also works. In whitened coordinates $P=L(I+D)L^\top$. By A2 and bounded iid moments, $\mathbb E\|D\|^r=O_{d,K,r}(n^{-r/2})$ for any fixed even $r$, by expansion of centered sums. At $D=0$ the whitened map is $I+Z_n=(d/n)\sum_i v_iv_i^\top$. Its mean derivative on $D$ is $(2D+\operatorname{tr}D\,I)/(d+2)$ from fourth moments. Empirical derivative fluctuations have fourth moment $O(n^{-2})$ in fixed dimension. Second derivatives are uniformly bounded on the compact whitened pilot range. Taylor expansion and Cauchy–Schwarz, without sample splitting, yield

$$
L^{-1} Q L^{-\top}-I=(1+2/d) Z_n+\operatorname{tr}(D)I/d+O_{L^2}(n^{-1}).
$$

The full left side has fourth moment $O(n^{-2})$ by Lipschitz continuity. Failure of the guard implies a fixed-size deviation, hence has probability $O(n^{-2})$. The fallback has bounded loss. Outside a small Taylor neighborhood but inside the guard the loss is also bounded because $Q$ has bounded condition. The pure trace term is killed by $q$. On traceless coordinates $\sqrt n Z_n$ has covariance $2d I/(d+2)$, so the corrected covariance is $i_d^{-1}I$. Applying the loss expansion gives the lower-bound coefficient uniformly. ∎

**Numerical pilot.** In the eigenbasis of $M$ the interior moment equation has eigenvalues
$$
F_i(\lambda)=\frac{d\lambda_i}{2}\int_0^1
\frac{v^{d/2-1}}{v+(1-v)\lambda_i}
\prod_j[v+(1-v)\lambda_j]^{-1/2}\,dv .
$$
Use $1/z=\int_0^\infty e^{-tz}dt$ in the Gaussian ratio representation and substitute $v=(1+2t)^{-1}$. The reference solves by multiplicative updates and verifies the residual with higher-order Jacobi quadrature. It is a numerical check, not a global convergence proof for the iteration. The theorem uses the exact convex pilot. The regularized deployment rule Tyler2 below uses neither an exact pilot nor the extrapolation.

## A4 · Full rotations preserve the exact finite-risk threshold

For unbounded condition and a single full block, the minimax risk with unknown positive radial law is finite **if and only if $n>d$**. The same holds for directions alone. Necessity follows by the Gaussian subfamily and [T2](QuantizeMath_Research.md). For sufficiency we do not need an asymptotic approximation or the existence of an angular MLE.

### Dimension at least three

Use the chart $z_i=X_i/X_{i1}$ and output $B_{\sum z_i z_i^\top}$. The first coordinate is nonzero almost surely. The rule is insensitive to row scaling. It transforms by lower triangular congruence up to a common scalar because $(Lx)_1=L_{11}x_1$. Full-block loss for the plug-in scatter $Q$ is $\det(Q\Sigma^{-1})^{1/d}\operatorname{tr}(Q^{-1}\Sigma)/d$, invariant under this transformation. Work at identity using iid Gaussian directions before normalization.

Write the thin QR of the standard normal design as $G=UR$ with $R$ upper triangular and positive diagonal. $U$ is Haar on the Stiefel manifold, independent of $R$ by orthogonal invariance. With $h=U_{:,1}$ the chart scatter is proportional to $R^\top M R$ where $M=U^\top\operatorname{diag}(h_i^{-2})U\succeq I$. The loss is at most $\det(M)^{1/d}$ times the ordinary Gaussian full-block plug-in loss at $G^\top G=R^\top R$, which has finite mean by T1. These two factors are independent. Cauchy–Binet, subadditivity of the $1/d$ power and $|\det U_I|\le1$ give

$$
\mathbb E\det(M)^{1/d}\le
\sum_{|I|=d}\mathbb E\prod_{i\in I}|h_i|^{-2/d}
=\binom nd\frac{\Gamma(n/2)}{\Gamma(n/2-1)}
\left[\frac{\Gamma(1/2-1/d)}{\Gamma(1/2)}\right]^d.
$$

The squared coordinates of $h$ are Dirichlet with all parameters $1/2$. The bound is finite exactly in the dimension range used here. It is intentionally not a tight risk bound. The chart can be numerically ill-conditioned and is not the proposed deployment algorithm. ∎

### Dimension two

The slopes $Y_i=X_{i2}/X_{i1}$ have law $\mu+s\,C_i$ where $C_i$ are standard Cauchy, $\mu=L_{21}/L_{11}$ and $s=L_{22}/L_{11}$. Use the first three observations. With order statistics $l<m<r$ take $\hat\mu=m$ and $\hat s=\sqrt{(m-l)(r-m)}$. The scatter proxy comes from a lower factor with first row $(1,0)$ and second row $(\hat\mu,\hat s)$. Loss is

$$
\frac{\hat s^2+s^2+(\hat\mu-\mu)^2}{2s\hat s}.
$$

Location and positive-scale equivariance reduce to $\mu=0,s=1$. For Cauchy density $f$ write $I_\pm(m)=\int_0^\infty t^{\pm1/2} f(m+t)\,dt$. The two required integrals, up to constant factors, are
$\int f(m) I_+(m)I_+(-m)\,dm$ and
$\int (1+m^2) f(m) I_-(m)I_-(-m)\,dm$ by the joint order statistic density. For $m\ge1$, substituting $t=mu$ gives $I_+(m)=O(m^{-1/2})$, $I_-(m)=O(m^{-3/2})$. On the opposite side $I_+(-m)=O(\sqrt m)$ by the finite half moment of Cauchy, and $I_-(-m)=O(m^{-1/2})$ by splitting at $m/2$. Both integrands decay as $O(m^{-2})$, with bounded integrals on compact sets. This closes the missing dimension. ∎

## A5 · A case where the rotation changes sample complexity

In $d=2$ with the singleton partition, unknown positive radial law and unbounded condition, finite minimax risk holds **if and only if $n\ge4$**. At $n=3$ full rotation has finite risk by A4 while unrotated feedback has infinite minimax risk. In the Gaussian baseline both are finite there. The oracle denominators differ between partitions, so no pointwise MSE comparison is implied.

Every singleton metric here corresponds to a slope estimate $\hat\mu$. Direct multiplication gives excess $(\hat\mu-\mu)^2/(1+s^2)$. Restrict to $s=1$, $|\mu|\le L_0$. This is a compact shape family up to scale. The log-uniform simulation of A1 applies for every fixed $L_0$, including to this restricted family. Direction is slope plus an independent fair sign of the first coordinate. Thus it suffices to lower-bound squared error for three iid standard-scale Cauchy location observations. Randomization cannot help under squared loss.

Put a uniform prior on $[-L_0,L_0]$. For dyadic $4\le t\le L_0/8$ consider labeled triples with
$|y_1|\le L_0/2$, $y_2-y_1\in[t,5t/4]$ and $y_3-y_1\in[2t,9t/4]$. The shells are disjoint. For any estimate one of the intervals $[y_j-1,y_j+1]$, $j=1,2$, consists entirely of locations with error at least $t/4$. Throughout that interval likelihood is at least $(2\pi)^{-1}[\pi(1+9t^2)]^{-2}$. Integrate the squared error over this interval and then over the triple set of volume $L_0(t/4)^2$. After prior normalization each shell contributes at least a positive constant independent of $t,L_0$. Summing gives logarithmic divergence as $L_0\to\infty$. The same lower bound applies with fewer observations.

For sufficiency choose the midpoint of the closest pair among the first four slopes. At location zero and unit scale, if the midpoint exceeds $t$ in absolute value, either three observations exceed $t/4$ in absolute value, or at least two are in $[-t/4,t/4]$. The first event has probability $O(t^{-3})$. In the second event a candidate central pair has distance $D\le t/2$. Both members of the selected pair must have absolute value at least $3t/4$ and be within $D$ of each other. They are disjoint from the central pair. Conditional on the two designated central observations, independence bounds this probability for the other pair by $C D/t^3$, using one Cauchy tail and one density bound on the tail. Union bound over choices, and integrate the truncated central distance using $\int_{|x|\le t/4}|x|f(x)\,dx=O(\log t)$. The resulting $O((1+\log t)/t^3)$ tail gives finite second moment. Equivariance multiplies risk by at most $s^2/(1+s^2)\le1$. ∎

## A6 · What carries over to the finite grid

For fixed teacher activations, scale each nonzero input row by an arbitrary positive number. Normalize rows to form $U$. The following practical iteration is a regularized heuristic, distinct from the efficient one-step estimator in A3. Write $N(A)=dA/\operatorname{tr}A$.

$$
P_0=N(U^\top U),\qquad
P_{j+1}=N\left(\sum_i\frac{u_i u_i^\top}{u_i^\top(P_j+0.1 I)^{-1}u_i}\right).
$$

Use $P_2+0.1I$ for GPTQ in V6. Every operation depends only on directions, hence the entire deterministic sequence of scales, codes, payload and predictions is unchanged **in exact arithmetic** under such calibration rescalings. This is true at any bit width even if $n<d$. The all-zero fallback and the treatment of zero rows are engineering conventions. This guarantee says nothing about which payload wins on natural held-out data. Norms may carry predictive information in nonelliptical activations. Power-of-two rescaling is used for the exact FP64 identity test. General rescalings can perturb ties.

**Fast implementation.** For $A=Z^\top Z+\lambda I$ with $Z$ a row-rescaled version of $U$, diagonal leverages follow from $ZA^{-1}Z^\top=(ZZ^\top+\lambda I)^{-1}ZZ^\top$. For a tile $B$ followed by $F$, put $M=(\lambda I+Z_F Z_F^\top)^{-1}$. The metric after eliminating $F$ is $\lambda(I+Z_B^\top M Z_B)$ by Woodbury. Compute its unit upper feedback $C_{BB}$, then set $C_{BF}=-C_{BB} Z_B^\top M Z_F$. This satisfies the zero cross-term condition with future coordinates. Update $M$ by Woodbury while traversing tiles from right to left. Quantization itself proceeds left to right. No off-tile interaction is dropped. The implementation still stores the final dense feedback, so this is not a claim of subquadratic peak memory.

## Attribution and challenges

- Tyler's [distribution-free scatter estimator](https://doi.org/10.1214/aos/1176350263), [Franks and Moitra](https://proceedings.mlr.press/v125/franks20a.html) and [Optimal Bounds for Tyler’s Estimator](https://cs.uwaterloo.ca/~lapchi/papers/Tyler.pdf) are prior art for shape estimation. No priority claim for angular invariance, the Tyler map, its efficiency factor, or covariance rates in isolation.
- A1, A3 and A4–A5 are the proposed contribution **for partition-normalized quantization**. The Cauchy subproblem has older location-estimation literature. The argument here proves precisely the needed statements and does not claim discovery of Cauchy estimation. Check this distinction before submission.
- [DRQ](https://arxiv.org/abs/2610.11226), §3, Theorems 3.1–3.2, studies PSD additive perturbations with a weighted trace budget and worst directional reconstruction. A1 uses an unknown radial law at fixed shape. A6 addresses row rescaling of the calibration design. No direct head-to-head comparison with DRQ is implied.
- [NeurIPS 2025 calibration data curation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html) and [Qronos, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8d22a09f18d9fc85dcbe6f482e13e1d7-Abstract-Conference.html) are relevant accepted work. Our tests isolate the metric inside GPTQ. We have not demonstrated superiority over those approaches.
