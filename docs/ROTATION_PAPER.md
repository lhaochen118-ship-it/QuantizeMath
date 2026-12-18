# How many bits does a calibrated rotation need?

*Research draft · statistical theory of model quantization · 18 December 2026*

## Abstract

A rotation can make every conditional variance in a block equal to their geometric mean. An implementation must infer that rotation from calibration data and tell the decoder which rotation it used. We study the joint cost of these two constraints under oracle-normalized squared error with subtractive dither. For $k$ fixed ordered blocks in dimension $d$, a bounded condition number and a public codebook of $2^B$ rotations, we obtain a minimax excess of order $1/n+2^{-2B/(d-k)}$ at fixed nonspherical condition cap and $k<d$. We match a rank-one lower bound by encoding one scalar pivot choice at each step of Schur elimination. In a product of two-coordinate blocks we also obtain dimension-uniform and spectrum-dependent bounds. Unknown positive radial distributions preserve the rate without a fourth-moment condition. At unlimited precision they inflate the sharp fixed-dimensional Gaussian constant by $(d+2)/d$. A sufficient spectral condition lets the encoder replace a spherical search by coordinate planes, cutting fixed addressing from 23 to 5 bits for a four-dimensional example. Synthetic comparisons quantify when the gain over a Givens baseline is masked by sampling noise. A separate finite-grid study tests whether the angular invariance suggested by the analysis can improve GPTQ calibration.

## 1. Question

Feedback quantization adjusts weights still free to move after each rounding operation. When the input second moment is known, the best triangular feedback for a fixed basis is a sequence of regressions. Allowing a rotation changes the regressors and the attainable distortion. The full-precision geometric mean decomposition solves the known-moment rotation problem [1]. If the decoder has a limited number of rotation choices, approximating an entire dense orthogonal matrix may be unnecessarily expensive. Which aspects of the matrix must actually be transmitted?

We count only the index of a block rotation from a fixed public list. Calibration data are visible to the encoder. The continuous feedback coefficients are used during quantization and are not needed to decode the weights. Matrix precision, codebook design and finite clipping can all matter in an implementation. The abstraction isolates a single resource before introducing these additional costs.

## 2. Decision problem

Let $\Sigma$ denote the positive definite evaluation second moment with $\operatorname{cond}(\Sigma)\le K$. Observe $n$ iid calibration rows, either Gaussian or elliptically distributed with the same shape, independent uniform directions before the linear map, and an arbitrary strictly positive radial law with a finite second moment. In the elliptical experiment the supremum ranges over the full unknown radial family, including Gaussian radii. The statistical converse can fail for a fixed known radius. A block-diagonal orthogonal matrix $R$ is selected from a list of size at most $2^B$. Let $C$ be unit lower triangular. With independent subtractive dither on a fixed infinite grid, instantaneous errors have common variance and zero conditional mean. The resulting trace cost, divided by the oracle with free rotation within the same blocks, is

$$
\ell_\Sigma(CR)=
\frac{\operatorname{tr}(CR\Sigma R^\top C^\top)}
{\sum_{J\in\mathcal P}|J|\det(\Sigma_{J\mid <J})^{1/|J|}}.
$$

The denominator is fixed across codebooks. The minimax value $V$ optimizes the list and the calibration rule before taking the worst-case expected loss over the distribution class. This definition avoids comparing ratios with different denominators. See the [loss derivation](QuantizeMath_Research.md) for the error recursion and the decision-space equivalence.

## 3. Results

**Theorem 1.** Fix $d$ and a finite cap $K_0$. Write $s=d-|\mathcal P|$ and $\eta=K-1$ for $1\le K\le K_0$. For every $n\ge1$ and $B\ge0$,

$$
V-1\asymp_{d,K_0}\min\{\eta^2,n^{-1}\}+\eta^2\,2^{-2B/s}.
$$

The last term is absent for $s=0$. In dimension four with one block, three pivot addresses suffice for the exponent, even though specifying an arbitrary rotation locally requires six real coordinates. This comparison of exponents does not account for constant codebook overhead.

**Proof strategy.** Profiling out feedback leaves the sum of scalar Schur pivots. Their product in each block is fixed, so the cost gap is quadratic in deviations of the log pivots from their mean. For a rank-one spike, each normalized prefix determinant is an affine function of the squared mass of the spike direction in the prefix. All pivots can be near optimal only inside a small neighborhood in a simplex of dimension one less than the block width. Independent spikes multiply the small-ball probabilities. A union bound controls every public list.

For achievability, a public path through a fixed net of lines brackets the required Rayleigh quotient of each successive Schur complement. Transmit the address of the bracketing arc and a dyadic coordinate along it. A deterministic completion of the selected line fixes all remaining axes for that step. After $s$ such choices the last pivot of every block follows from the product constraint. A quadratic comparison of the fitted and population costs controls calibration noise without a first-order loss. [Proof and constructions](PIVOT_THEOREM.md).

**Theorem 2.** On $p$ uncorrelated pairs with determinant one in each pair, let $r=\sqrt K$, $\delta=(r-1)/(r+1)$ and $\rho=(r-1)^2/r$. For $n\ge3$,

$$
V-1\asymp\min\{\delta^2,1/n\}+\rho\,2^{-2B/p}
$$

with universal constants. The converse allows dependence between all encoded angles. The upper bound uses individual uniform grids. The projection direction with first variance $q$ incurs optimized excess $(q-1)^2/(2q)$. Near an optimal axis the error on the higher-variance side is uniformly controlled at the required spectral scale. The low-variance side can be much less forgiving. [Proof](ROTATION_BITS.md).

**Theorem 3.** For unlimited rotation indices, a supremum over the unknown strictly positive radial family gives the same finite-sample minimax value as observing directions alone at every finite $K$. With $K>1$ and $d$ fixed, the sharp asymptotic constant is

$$
\lim_{n\to\infty}n(V-1)=
\frac{d+2}{d}\max_{1\le t_J\le K}
\frac{\sum_J b_Jt_J(a_J+(b_J+1)/2-1/b_J)}{\sum_J b_Jt_J},
$$

where $a_J$ is the number of earlier coordinates and $b_J$ the width. The prefactor is the angular information penalty. The remaining ratio is the [Gaussian constant](BOUNDED_THEORY.md). A diffuse log-radius distribution gives the finite-experiment reduction. An oracle-tilted local prior converts the lower bound for arbitrary actions to an information inequality for the shape coordinates that matter for loss. A one-step angular correction attains the constant. For unbounded condition and two dimensions, full rotation permits finite minimax risk with three observations. Singleton feedback requires four. [Proof](ANGULAR_THEORY.md).

**Coordinate-plane lemma.** Let $A$ be any nonscalar remaining Schur complement of size $m$ and condition at most $K>1$. If
$$
\frac{\sqrt m}{2}\left(\frac{K\log K}{K-1}-1\right)<1,
$$
a principal two-dimensional compression of $A-gI$, $g=\det(A)^{1/m}$, is indefinite. Indeed the log eigenvalues of $A/g$ have mean zero and range at most $\log K$. For $H=A/g-I$, the [trace inequality and proof](../ideas/01-minimax-rotation/plane-code/README.md) give $0\le\operatorname{tr}H<\|H\|_F$. The sum of second principal minors is negative. Choose a negative minor and encode an angle in that plane. Schur elimination preserves the spectral interval. For $d=4,K\le4$ the pair addresses cost $3+2+0=5$ bits in total, versus 23 in our public arc construction. The scalar case allows any axis. At $K=64$ there is already a four-dimensional counterexample to universal bracketing.

## 4. What the experiments distinguish

**Rotation coding.** At fixed dimension four, full rotation and condition four, we compare an explicit public pivot code with a GMD rotation quantized in six Givens angles, including a two-sweep local refinement. Both methods solve feedback again after decoding. The number of logical bits and padded bytes is identical. With true covariance available, the pivot construction beats refined Givens on 13 of 128 targets at 32 bits and 127 of 128 at 68 bits. The reversal reflects fixed addressing overhead. At 68 bits with only 256 calibration observations, the count is 64 of 128. These are conditional checks at a chosen spectrum, not estimates of the worst-case constant. The [tables](../experiments/results/angular/summary.md) also include multiple partitions and spectral ranges.

**Addressing and finite codes.** Replacing the arc addresses by plane addresses on the same 32-bit targets raises the win count against refined Givens to 126/128 with known covariance and 66/128 with 256 samples. For finite signed grids, [Proposition F](FINITE_GUARD.md) characterizes the step needed to avoid overflow under continuous subtractive dither. This step depends on both rotation and feedback. Ordinary deterministic GPTQ does not satisfy this dither assumption.

On six additional SmolLM2 layers at two weight precisions, comparing seven finite candidate evaluations gives 7/12 wins over Givens and 12/12 over Haar. Some Givens indices repeat. Requiring seven distinct indices on both sides gives 8/12 against Givens with a median held-out MSE reduction of 0.354%, below the declared 0.5% criterion. Further optimizing the full calibration Gram reverses the median to −0.387%. These are paired layer measurements sharing a checkpoint and test window. They cannot establish a population win rate or a perplexity benefit. [Complete finite controls](../experiments/results/angular/plane.md).

**Transfer.** On six Qwen2.5-0.5B up projections, with a separate WikiText window and the same seven-index protocol, the original plane proposals win 8/12 with median MSE reduction 0.254%. Applying farthest-first selection in the space of unordered frames to both proposal pools changes this to 5/12 and −0.230%. A [counterexample](../ideas/01-minimax-rotation/frame-diversity/README.md) shows that two bases at zero frame distance may give different losses because triangular feedback depends on order. The [Qwen controls](../experiments/results/angular/transfer.md) do not support a robust advantage on the finite grid.

**Finite quantization.** To test the radial assumption separately, we change the input metric in GPTQ while keeping the weight grid fixed. We compare the raw Gram, spatial signs, partial norm compensation, and two regularized Tyler updates. The direction-only methods are exactly invariant to positive calibration-row scaling in real arithmetic. Under finite rounding they need not minimize generalization error. We evaluate all seven dense projections of each transformer block in SmolLM2-135M and Qwen2.5-0.5B. This experiment uses ordinary GPTQ with identity rotation. It tests the statistical motivation for direction-only calibration, not the index theorem. [Protocols, ablations, all unfavorable results](ANGULAR_RESULTS.md).

## 5. Limitations and prior work

Calibration tokens in language models are dependent and need not be elliptical. The finite-grid study uses small checkpoints and short text windows. It neither measures decoding throughput nor compares with the strongest learned-rotation methods. The general upper bound has dimension-dependent codebook overhead and the sharp sample constant is fixed-dimensional. The paired theorem controls the dimension dependence only for a restricted covariance family. Comparing the mathematical loss across different blockings requires care because their oracle denominators change.

The angle budget problem differs from finding one unrestricted joint optimum [1], analyzing regularization at a fixed orientation [2], or learning rotations to support finite quantizers [3,4]. Our statistical construction uses classical angular shape estimation [5,6]. Finite codebooks for subspace feedback have a long history [7]. The proposed contribution concerns the number of scalar constraints required after optimizing continuous triangular feedback, with simultaneous uncertainty from calibration. A separate AI review clarified the scope of the radial converse. External expert review and a full novelty audit remain open.

## References

1. Keung et al. [Revisiting Error Feedback for Model Quantization](https://arxiv.org/abs/2610.18139).
2. George and Saab. [Generalization Behavior of OPTQ and the Role of Regularization](https://arxiv.org/abs/2609.31560).
3. [SpinQuant](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e5b1c0d4866f72393c522c8a00eed4eb-Abstract-Conference.html).
4. [ParoQuant](https://arxiv.org/abs/2511.10645).
5. Tyler. [A Distribution-Free M-Estimator of Multivariate Scatter](https://doi.org/10.1214/aos/1176350263).
6. Franks and Moitra. [Rigorous Guarantees for Tyler’s M-Estimator via Quantum Expansion](https://proceedings.mlr.press/v125/franks20a.html).
7. Love, Heath and Strohmer. [Grassmannian Beamforming for Multiple-Input Multiple-Output Wireless Systems](https://www.math.ucdavis.edu/~strohmer/papers/2003/grassbeam.html).
