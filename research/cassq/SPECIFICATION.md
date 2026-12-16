# QuantizeMath — CASS-Q Research Execution Specification V2.0

**Project:** QuantizeMath  
**Research direction:** CASS-Q — Certified Associative-Scan Quantization  
**Version:** 2.0  
**Date:** 15 December 2026  
**Repository audited:** https://github.com/lhaochen118-ship-it/QuantizeMath  
**Audited default branch:** `main`  
**Audited tree SHA:** `838af7e86e333d17ede41f5676bdf1f14cac0617`

---

## 0. Executive decision

### Primary research question

Can we construct a **tree-topology-aware, mathematically certified quantization method for affine recurrent scans** that bounds the discrepancy between prefill, chunked prefill, and decode implementations, while allocating precision only where scan-rounding errors have the greatest downstream effect?

### Proposed contribution

CASS-Q studies the finite-precision evaluation of recurrent computations of the form

\[
h_t=A_t h_{t-1}+b_t.
\]

The exact affine composition is associative, but quantized/floating-point implementations introduce local defects at leaves and internal scan nodes. These defects are propagated through different suffix operators depending on the scan topology.

CASS-Q will:

1. derive an exact decomposition of the final state error into node-local affine defects;
2. derive a suffix-amplification certificate for each node;
3. bound error across supported scan trees and chunk partitions;
4. certify prefill/decode discrepancy without requiring exact replay;
5. allocate bit-widths using a convex optimization problem;
6. optionally select a scan topology using a depth-constrained dynamic program.

**Important:** affine scan associativity, recurrent quantization, low-precision prefill, and exact-replay techniques are not new. The candidate novelty is the *tree-topology-aware local-defect certificate + robust precision allocation + bounded prefill/decode discrepancy objective*. This novelty remains a hypothesis until a full prior-art audit is completed.

### Scientific honesty

- Do not promise a 90% acceptance probability. No one can establish such a probability from a proposal.
- Do not call the work NeurIPS-ready until the theorem proofs, novelty audit, and experiments pass.
- A theorem that is true but yields a uselessly loose certificate is not a successful research result.
- If the core novelty is already established by prior work, pivot rather than rename it.

---

## 1. Repository audit

The current GitHub `main` snapshot was fetched directly.

| Item | Observed state |
|---|---|
| Repository | `lhaochen118-ship-it/QuantizeMath` |
| Default branch | `main` |
| Tree SHA | `838af7e86e333d17ede41f5676bdf1f14cac0617` |
| Recursive tree | `README.md` only |
| README content | `# QuantizeMath` |
| Source implementation | Not present in the audited snapshot |
| Test suite | Not present in the audited snapshot |
| Benchmarks | Not present in the audited snapshot |

GitHub metadata reported a repository size of approximately 306 MB, while the fetched default-branch tree contained only the 14-byte README. Do not infer that the metadata size corresponds to an active implementation. Other branches/history were not established by the audited tree.

**Execution implication:** create a clean research branch and build the CASS-Q prototype from a reproducible reference implementation. Do not silently assume that prior code exists. This specification does not modify or commit to the repository.

---

## 2. Prior-art boundary

The following works materially constrain the novelty claim.

| Work | Established scope | CASS-Q must not claim |
|---|---|---|
| Quamba, ICLR 2025 | Selective-SSM PTQ, activation outlier handling, Hadamard transform | First quantization method for Mamba |
| Quamba2, ICML 2025 | W8A8/W4A8/W4A16, state-group quantization, input sorting/clustering | First mixed-precision SSM quantizer |
| Q-Mamba, Findings ACL 2025 | State-cache quantization, decoupled scales, efficient selectivity reconstruction | First low-bit state-cache method |
| A Control-Theoretic View of Mamba, ICML 2026 | BIBO stability, LPV robustness, CQLF certificates | First Lyapunov analysis of selective SSMs |
| LoReS, arXiv 2026 | Recurrent-state quantization, value-axis grouping, decay-aware precision, stochastic rounding | First decay-aware recurrent-state quantizer |
| LinQuant, ICLR 2027 submission | Functional invariances for low-precision recurrent prefill | First low-precision recurrent prefill method or first recurrence invariance |
| Preserving Updates in Low-Bit Recurrent State Quantization, arXiv 2026 | Low-Rank Bypass and Bounded Directional Rounding | First method preserving small recurrent updates |
| DAMP, arXiv 2026 | Decay-aware mixed-precision recurrent-state quantization | First decay-aware bit allocation |
| vLLM Mamba2 exact-replay RFC | FP32 boundary state plus partial-chunk buffers to reproduce prefill/decode arithmetic | First attempt at bitwise prefill/decode consistency |
| ScanWeaver, arXiv 2026 | Compiler lowering of affine recurrences to associative scans | First compiler abstraction for recurrent scans |

### Candidate novelty boundary

CASS-Q is only potentially novel if it establishes all of the following:

- a node-local affine rounding-defect decomposition for a general ordered scan computation DAG;
- an explicit suffix-amplification weight for each defect;
- a certified bound over a declared family of scan topologies/chunkings;
- a robust prefill/decode discrepancy guarantee;
- a globally solvable continuous precision-allocation problem using these topology-dependent weights;
- a useful certificate on actual low-precision recurrent inference, with lower memory/runtime overhead than exact replay.

Do not claim that each mathematical ingredient is new in isolation. The exact affine monoid identity is classical.

### Required prior-art audit questions

1. Does any paper already derive a local-node error decomposition for quantized affine scans?
2. Does any work bound all scan parenthesizations using suffix-gain weights?
3. Does any recurrent PTQ method optimize precision across internal scan nodes, not only weights, activations, or stored states?
4. Does the vLLM exact-replay approach already have a compact certified alternative in a paper, implementation, or technical report?
5. Does LinQuant or SSDi8 already report a topology-robust numerical certificate?
6. Is the proposed certificate materially tighter than a naïve sum-of-errors bound?
7. Can it certify at least one nontrivial low-precision configuration on an actual model?

If a close prior result answers questions 1–5 positively, stop and redesign the novelty claim.

---

## 3. Research formulation

### 3.1 Recurrence and affine segment maps

For a fixed input sequence, consider

\[
h_t=A_t h_{t-1}+b_t,\qquad t=1,\ldots,T,
\]

where \(h_t\in\mathbb R^n\), \(A_t\in\mathbb R^{n\times n}\), and \(b_t\in\mathbb R^n\).

Define the token map

\[
F_t(h)=A_t h+b_t.
\]

For a contiguous interval \(I=[l,r]\), its exact segment map is

\[
F_I=F_r\circ F_{r-1}\circ\cdots\circ F_l
\]

and can be represented by a pair \(S_I=(A_I,b_I)\).

For adjacent intervals \(L=[l,m]\) and \(R=[m+1,r]\),

\[
(A_R,b_R)\circ(A_L,b_L)
=
(A_RA_L,\ A_Rb_L+b_R).
\]

The order is fixed. The operation is associative but not commutative.

### 3.2 Quantized scan computation

A scan topology is an ordered binary tree or a scan DAG whose leaves are token/chunk maps and whose internal nodes compose adjacent segments.

For each node \(v\), define its local affine defect by

\[
R_v(h)=E_v h+e_v.
\]

For a leaf, this includes token/chunk coefficient quantization. For an internal node, it includes quantization or finite-precision rounding after composing its two child summaries.

The implemented map is defined recursively:

- leaf: \(\widehat F_v=F_v+R_v\);
- internal node with left child \(L\), right child \(R\):

\[
\widehat F_v=\widehat F_R\circ\widehat F_L+R_v.
\]

Here “+” means componentwise addition of the matrix and vector coefficients of the affine map.

The residual must include all effects introduced at that node: low-bit rounding, clipping, scale quantization, saturation, and accumulator conversion. Do not omit an error source merely because it is inconvenient to model.

### 3.3 Suffix amplification

For a node \(v\), move from that node toward the root. Whenever the path goes through a left child, the right sibling's transition matrix multiplies the perturbation produced by \(v\). Let

\[
S_v=\prod_{\text{right siblings on the path }v\to root}\widehat A_{\text{sibling}},
\]

with multiplication in the correct temporal order. If there are no right siblings, \(S_v=I\).

Define the suffix amplification factor

\[
\kappa_v=\|S_v\|_2
\]

or a tighter induced norm supported by a certified positive-definite metric.

Let \(h_{l_v-1}\) be the exact full-precision state entering the interval of node \(v\), and let \(H_v\) be a certified upper bound on its norm.

Define the local scalar defect budget

\[
\epsilon_v=\|E_v\|_2 H_v+\|e_v\|_2.
\]

Then the node's contribution is bounded by \(\kappa_v\epsilon_v\).

---

## 4. Theorem obligations

The statements below are the required research targets. T0 is a classical identity and must not be claimed as novel. T1–T5 are the main proof obligations. T6 is an optional topology-optimization result.

### T0 — Affine scan monoid identity (known foundation)

**Statement.** For affine maps \(F_i(h)=A_i h+b_i\), define

\[
(A_R,b_R)\star(A_L,b_L)
=(A_RA_L,\ A_Rb_L+b_R).
\]

Then \(\star\) is associative.

**Proof.** Expand both \((S_3\star S_2)\star S_1\) and \(S_3\star(S_2\star S_1)\). Both yield

\[
(A_3A_2A_1,\ A_3A_2b_1+A_3b_2+b_3).
\]

**Implementation test.** Random FP64 matrices/vectors; compare both parenthesizations. Also test noncommutativity by verifying that swapping operands changes the result for a non-degenerate example.

**Novelty status:** classical; background only.

### T1 — Exact node-local defect decomposition (primary theorem)

**Statement.** Let \(\mathcal T\) be any ordered binary tree over the token maps. At each node \(v\), let the implemented affine map satisfy

\[
\widehat F_v=\widehat F_{v_R}\circ\widehat F_{v_L}+R_v
\]

for internal nodes, with \(\widehat F_v=F_v+R_v\) at leaves. Let \(R_v(h)=E_vh+e_v\), and let \(S_v\) be the product of approximate right-sibling transition matrices on the path from \(v\) to the root. Then

\[
\boxed{
\widehat h_T-h_T
=
\sum_{v\in\mathcal T}
S_v\left(E_vh_{l_v-1}+e_v\right).
}
\]

Here \(h_{l_v-1}\) is the exact full-precision state immediately before the interval covered by node \(v\).

**Proof obligation.**

Use induction on the tree. For a parent with left child \(L\) and right child \(R\), write

\[
\widehat F_R(\widehat F_L(h))-F_R(F_L(h))
=
\widehat A_R\big(\widehat F_L(h)-F_L(h)\big)
+
(\widehat F_R-F_R)(F_L(h)).
\]

Add the parent residual \(R_v(h)\), then recursively expand the left and right child differences. This produces exactly one term per node, with every left-subtree term multiplied by the approximate right-sibling transition. Do not replace the exact prefix state \(h_{l_v-1}\) with an approximate state in the theorem statement.

**Corollary.** If \(\|h_{l_v-1}\|_2\le H_v\), then

\[
\boxed{
\|\widehat h_T-h_T\|_2
\le
\sum_{v\in\mathcal T}
\kappa_v
\left(\|E_v\|_2H_v+\|e_v\|_2\right).
}
\]

**Critical implementation rule:** the bound must include leaf defects and internal-node defects. A test that includes only internal-node rounding is incomplete.

### T2 — Depth-bounded suffix-gain theorem

**Statement.** Consider a prefix computation tree of maximum depth \(D\). For each possible right endpoint \(r\), let \(\bar\kappa_{r,T}\) upper-bound the suffix amplification for every node ending at \(r\). Then at most \(D+1\) nodes in the tree can end at a given \(r\). If every node's local scalar defect is at most \(\bar\epsilon\),

\[
\boxed{
\|\widehat h_T-h_T\|_2
\le
\bar\epsilon(D+1)
\sum_{r=0}^{T-1}\bar\kappa_{r,T}.
}
\]

**Proof obligation.**

Nodes ending at the same position \(r\) are nested along the ancestor path of leaf \(r\). A tree of depth \(D\) has at most \(D+1\) such nodes. Sum the T1 bound by right endpoint.

**Uniform contraction corollary.** If a certified envelope gives

\[
\bar\kappa_{r,T}\le\rho^{T-r},\quad 0\le\rho<1,
\]

then

\[
\|\widehat h_T-h_T\|_2
\le
\bar\epsilon\frac{D+1}{1-\rho}.
\]

For a balanced tree, \(D=O(\log T)\).

**Non-negotiable limitation.** If only \(\|A_t\|\le1\) is known and no cumulative contraction is established, use \(\bar\kappa=1\). The bound then grows as \(O(TD\bar\epsilon)\). The Agent must not claim a context-independent bound in this case. For selective SSMs, \(\Delta_t\) can be arbitrarily small unless the operating domain gives a positive lower bound, so uniform \(\rho<1\) must never be assumed without proof.

### T3 — Prefill/decode/chunking discrepancy theorem

**Statement.** Let implementations \(P\) and \(D\) evaluate the same exact token maps and initial state using two supported scan topologies, chunk partitions, or arithmetic schedules. If their certified errors relative to the exact recurrence are \(E_P\) and \(E_D\), then

\[
\boxed{
\|\widehat h_T^{P}-\widehat h_T^{D}\|_2
\le E_P+E_D.
}
\]

For a common readout \(y=C h+d\),

\[
\|\widehat y_T^P-\widehat y_T^D\|_2
\le \|C\|_2(E_P+E_D).
\]

If readout quantization differs, add the two readout defect bounds.

**Proof.** Triangle inequality around the same exact state.

**Research requirement.** Instantiate \(E_P,E_D\) using T1/T2 for each actual scan DAG. A generic triangle-inequality statement without computable topology-specific bounds is not sufficient as a paper contribution.

**Scope.** This theorem gives bounded consistency, not bitwise equality. Exact replay remains a baseline.

### T4 — Convex robust precision allocation

Suppose each quantization group \(g\) has bit-width \(b_g\), storage cost \(n_g\), and a certified local defect model

\[
\epsilon_v(b_{g(v)})\le c_v2^{-b_{g(v)}}.
\]

For topology \(\tau\), define

\[
E_\tau(b)=
\sum_{v\in\mathcal T_\tau}
w_{\tau,v}c_v2^{-b_{g(v)}},
\]

where \(w_{\tau,v}\) includes the suffix amplification and state-bound factors from T1.

For a declared topology family \(\mathfrak T\), define

\[
E_{\max}(b)=\max_{\tau\in\mathfrak T}E_\tau(b).
\]

**Theorem.** The continuous minimum-memory allocation

\[
\min_b \sum_g n_gb_g
\]

subject to

\[
E_\tau(b)\le\varepsilon
\quad\forall\tau\in\mathfrak T,
\qquad
b_g^{min}\le b_g\le b_g^{max}
\]

is a convex optimization problem. If the feasible set is nonempty and compact, a global optimum exists. Any point satisfying the convex KKT/normal-cone optimality conditions is globally optimal.

**Proof obligation.** Each \(2^{-b_g}\) is convex. Each \(E_\tau\) is a nonnegative sum of convex exponentials. The maximum of convex functions is convex. The objective is linear and the box constraints are convex.

**Single-constraint KKT solution.** If there is one topology constraint and groups have aggregate coefficient \(a_g\), the optimal continuous bit-width is

\[
b_g^*=
\operatorname{clip}_{[b_g^{min},b_g^{max}]}
\left[
\log_2\left(
\frac{\lambda\ln2\,a_g}{n_g}
\right)
\right],
\]

where \(\lambda\ge0\) is chosen so the error constraint is active when needed.

**Important.** This theorem applies only when \(c_v,w_{\tau,v}\) are fixed certified bounds independent of the decision variables. If changing bit-width changes clipping ranges, suffix gains, or model dynamics, either include those dependencies in a new proof or use a conservative outer bound. Do not claim convexity by ignoring variable-dependent terms.

### T5 — Output certificate

For \(y_t=C_th_t+d_t\), if \(\|C_t\|_2\le c_t\), and readout quantization contributes at most \(\epsilon_{y,t}^{readout}\), then

\[
\|\widehat y_t-y_t\|_2
\le
c_tE_t+\epsilon_{y,t}^{readout}.
\]

For stacked outputs, report both the maximum per-token bound and the sequence-level norm bound. Do not confuse a state bound with a logit or log-probability bound.

### T6 — Depth-constrained scan-tree dynamic program (optional contribution)

For a final-state reduction over interval \([i,j]\), suppose every possible internal interval has a known additive error cost \(c_{i,j}\). Let \(DP[i,j,d]\) be the minimum total node cost among ordered binary trees over \([i,j]\) with maximum depth at most \(d\). Then

\[
DP[i,j,d]
=
c_{i,j}
+
\min_{k=i}^{j-1}
\left\{
DP[i,k,d-1]+DP[k+1,j,d-1]
\right\}
\]

with appropriate leaf/base cases.

**Proof.** Every ordered binary tree has a unique root split \(k\); its left and right subtrees are independent subproblems. Induction on interval length/depth proves optimality.

**Scope limitation.** This recurrence solves an additive-cost final-state reduction tree. It does not automatically solve a work-efficient all-prefix scan network. Treat all-prefix topology optimization as a separate extension and do not claim T6 covers it.

---

## 5. Algorithm specification

### 5.1 Required inputs

- Full-precision recurrence adapter for the target architecture.
- Exact input-conditioned token/chunk coefficients.
- Candidate scan topology or supported topology family.
- Quantization groups for transition summaries and write summaries.
- Hardware-supported bit choices.
- Certified state bounds \(H_v\).
- Certified suffix-gain bounds \(\kappa_v\) or segment bounds from which they can be computed.
- Target discrepancy \(\varepsilon\).
- Hardware cost model: memory, latency, throughput, and workspace.

### 5.2 Required outputs

- Quantized recurrence/scan implementation.
- Per-node/per-group bit assignment.
- Per-node local defect budget.
- Per-output suffix amplification values.
- Certificate report for every supported topology.
- Measured prefill/decode/chunked-prefill discrepancy.
- Quality and hardware report.
- Reproducible configs, seeds, logs, and checkpoint hashes.

### 5.3 Pseudocode

```text
INPUT:
    recurrence_adapter
    input_sequence
    supported_topologies T_set
    quantization_groups G
    hardware_bit_choices B_g
    target_discrepancy epsilon

1. EXTRACT EXACT RECURRENCE
    token_maps = recurrence_adapter.to_affine_maps(input_sequence)
    verify token_maps reproduce the full-precision reference

2. BUILD SCAN DAGS
    for topology in T_set:
        dag[topology] = build_ordered_scan_dag(token_maps, topology)
        verify every internal node composes adjacent intervals only

3. CALIBRATE LOCAL QUANTIZATION
    for group in G:
        collect representative summary ranges
        determine clipping and quantization scales
        derive a valid local defect upper bound c[group, bits]
        fail if clipping/overflow is not bounded

4. COMPUTE NODE DEFECT BOUNDS
    for topology in T_set:
        for node in dag[topology]:
            derive matrix defect bound
            derive vector/write defect bound
            derive or certify incoming-state bound H[node]

5. COMPUTE SUFFIX GAINS
    for topology in T_set:
        for node in dag[topology]:
            suffix[node] = product of right-sibling
                           transition upper bounds
            store norm and certificate provenance

6. OPTIMIZE PRECISION
    solve continuous convex relaxation
    solve discrete hardware bit choices
    verify all topology constraints

7. RUN QUANTIZED SCAN
    execute each supported topology
    record actual local defects in shadow/reference mode
    record final states and all output rows

8. CERTIFY
    compute T1/T2 bound for each topology and output
    compute prefill/decode discrepancy bound using T3
    fail closed if any observed error exceeds its certificate

9. EVALUATE
    compare quality, latency, throughput, memory, and workspace
    compare against exact replay and established PTQ baselines

10. EXPORT
    model artifact + certificate + configs + logs + report
```

### 5.4 Pseudocode for quantized composition

```python
def compose(left, right):
    # Temporal order: left segment happens before right segment.
    A = right.A @ left.A
    b = right.A @ left.b + right.b
    return AffineSummary(A=A, b=b)

def quantized_compose(left, right, policy, node_id):
    A_acc, b_acc = compose(left, right)

    A_q, A_error_bound = policy.quantize_A(
        A_acc, node_id=node_id
    )
    b_q, b_error_bound = policy.quantize_b(
        b_acc, node_id=node_id
    )

    return AffineSummary(
        A=A_q,
        b=b_q,
        local_A_error_bound=A_error_bound,
        local_b_error_bound=b_error_bound,
    )
```

**Forbidden implementation shortcuts:**

- Do not reverse the left/right composition order.
- Do not infer the local defect from empirical average error.
- Do not use calibration maximum as a universal bound without a distribution/domain assumption.
- Do not ignore saturation or clipping.
- Do not assume \(\|A_t\|<1\) uniformly just because each diagonal entry is at most one.
- Do not use a single CQLF result as proof for all scan arithmetic schedules.
- Do not claim bitwise equality from a norm bound.

---

## 6. Required repository structure

Create a dedicated research branch, e.g. `research/cassq-v1`. Do not commit to `main` during the initial research phase.

```text
QuantizeMath/
├── README.md
├── research/
│   └── cassq/
│       ├── SPECIFICATION.md
│       ├── PRIOR_ART_AUDIT.md
│       ├── PROOF_LEDGER.md
│       └── DECISION_LOG.md
├── cassq/
│   ├── model/
│   │   ├── recurrence_spec.py
│   │   ├── affine_summary.py
│   │   └── mamba2_adapter.py
│   ├── scan/
│   │   ├── compose.py
│   │   ├── topology.py
│   │   ├── scan_dag.py
│   │   ├── prefix_dependencies.py
│   │   └── tree_dp.py
│   ├── bounds/
│   │   ├── local_defect.py
│   │   ├── suffix_gain.py
│   │   ├── state_bounds.py
│   │   ├── certificate.py
│   │   └── output_bounds.py
│   ├── quant/
│   │   ├── scales.py
│   │   ├── summary_quantizer.py
│   │   ├── bit_allocator.py
│   │   └── integer_allocator.py
│   ├── runtime/
│   │   ├── prefill.py
│   │   ├── decode.py
│   │   └── chunked_prefill.py
│   ├── eval/
│   │   ├── fp64_reference.py
│   │   ├── discrepancy.py
│   │   ├── quality.py
│   │   └── hardware.py
│   └── reports/
├── tests/
│   ├── test_affine_monoid.py
│   ├── test_node_decomposition.py
│   ├── test_suffix_gain.py
│   ├── test_balanced_tree_bound.py
│   ├── test_topology_robustness.py
│   ├── test_precision_allocator.py
│   ├── test_integer_allocator.py
│   └── test_mamba2_parity.py
├── configs/
│   ├── synthetic_smoke.yaml
│   ├── mamba2_small.yaml
│   └── mamba2_long_context.yaml
└── scripts/
    ├── run_math_smoke.py
    ├── run_synthetic.py
    ├── run_model_eval.py
    └── export_certificate.py
```

Every module must have a single responsibility. Do not place all theory, quantization, model adapters, and evaluation logic in one script.

---

## 7. Mathematical smoke-test suite

All tests must first run on CPU/FP64. GPU tests come later.

| ID | Test | Construction | PASS condition | FAIL meaning |
|---|---|---|---|---|
| M01 | Affine associativity | Random FP64 affine maps | Both parenthesizations agree within 1e-10 relative tolerance | Composition order/implementation is wrong |
| M02 | Noncommutativity | Random non-degenerate maps | Swapping operands changes output | Test is degenerate or order bug is hidden |
| M03 | T1 exact decomposition | Inject independent matrix/vector residuals at every tree node | Sum of node contributions equals actual root-state error within 1e-9 | Theorem implementation is wrong |
| M04 | Suffix gain | Compare path-product calculation to direct perturbation propagation | Agreement within 1e-9 | Wrong right-sibling order |
| M05 | Balanced depth bound | Complete binary tree, uniform contraction | Observed error never exceeds T2 bound | Bound or node counting is wrong |
| M06 | Near-unit decay | Set \(\rho=0.9999\), then \(\rho=1\) | Bound becomes more conservative as contraction weakens | False uniform-stability assumption |
| M07 | Local quantizer defect | Exhaustive scalar/vector grid points | Every error is within declared half-step/norm bound | Scale, rounding, or norm conversion is wrong |
| M08 | Clipping/overflow | Deliberately exceed calibration range | Certificate fails closed or includes verified clipping term | Unsound clipping assumption |
| M09 | Topology stress | Left, right, balanced, Blelloch, Brent–Kung | Every observed output error is below its own topology certificate | Missing node or topology dependency |
| M10 | Prefill/decode mismatch | Same tokens, different evaluation schedules | Difference is below \(E_P+E_D\) | Discrepancy theorem/implementation is wrong |
| M11 | Prefix outputs | Compare every prefix to FP64 reference | Every prefix satisfies its certificate | Final-state-only test was insufficient |
| M12 | Bit allocator | Synthetic convex problem | Constraint met and KKT residual below tolerance | Optimizer or formula is wrong |
| M13 | Integer allocator | Up to 8 groups, exhaustive enumeration | DP/branch-and-bound matches exhaustive optimum | Integer solver is wrong |
| M14 | Model adapter parity | Mamba2 recurrence extracted from real implementation | FP64 adapter matches framework reference within 1e-8 relative error | Model semantics were extracted incorrectly |

### Required adversarial cases

- Zero and near-zero decay.
- Strong decay.
- Alternating strong/weak decay.
- Large input write with small decay.
- Small input write with near-unit decay.
- Nonzero initial state.
- Negative and positive writes.
- Highly non-normal transition matrices in the generic adapter.
- Clipping and saturation at both ends.
- Odd sequence lengths and partial chunks.
- Every supported chunk boundary alignment.

A smoke test is not passed because the program runs. It passes only when its mathematical assertion is checked.

---

## 8. Reference implementation and certificate semantics

The package includes a small NumPy reference implementation for:

- exact affine composition;
- balanced tree construction;
- local affine residual injection;
- exact node-defect decomposition;
- suffix amplification;
- continuous bit allocation.

It is a verification scaffold, not a production GPU kernel.

For production code, every certificate field must include:

```text
node_id
interval_start
interval_end
topology_id
quantization_group
bit_width
A_defect_bound
b_defect_bound
incoming_state_bound
suffix_gain_bound
combined_local_error_bound
certificate_version
```

The report must retain both:
- predicted certified upper bound; and
- observed error against an FP64/FP32 reference.

Observed error must never be substituted for the certified bound.

---

## 9. Experimental protocol

### Wave 0 — Prior-art and theorem audit (CPU only)

Tasks:
1. Read the full text and appendices of Quamba, Quamba2, Q-Mamba, LoReS, LinQuant, Preserving Updates, DAMP, and the ICML 2026 Mamba stability paper.
2. Inspect the vLLM exact-replay RFC and the BF16 state-cache drift report.
3. Search papers, technical reports, code, and open-source issues for topology-dependent scan error bounds.
4. Write a claim-by-claim novelty matrix.
5. Complete T1 proof independently and test it symbolically/numerically.

PASS:
- No direct prior work establishes the same CASS-Q contribution.
- T1 proof is complete.
- All assumptions are explicit.
- A nontrivial target model and implementation path are identified.

FAIL:
- A close prior result already establishes the core contribution.
- The theorem requires assumptions violated by the target architecture.
- The bound is vacuous for realistic sequences.

### Wave 1 — Synthetic falsification (CPU)

Run M01–M14. Add random tree shapes and adversarial recurrence families.

PASS:
- All mathematical tests pass.
- The certificate never underestimates observed error.
- Near-unit-decay cases correctly produce weaker guarantees.
- The allocator agrees with exhaustive search on small instances.

FAIL:
- Any counterexample violates the claimed bound.
- The code silently assumes strict contraction.
- The optimizer reports feasible when a topology constraint fails.

### Wave 2 — Small recurrent model

Start with a small Mamba2 model and a controlled affine recurrence.

Evaluate:
- FP32 reference;
- BF16 cache;
- FP32 cache;
- low-precision segment summaries;
- LinQuant-compatible low-precision prefill where available;
- CASS-Q with fixed balanced scan;
- CASS-Q with topology-aware precision;
- exact-replay baseline.

Use sequence lengths 512, 2K, 8K, and 32K where feasible.

PASS:
- Certificate holds for every tested prefix.
- At least one nontrivial low-precision configuration meets the pre-registered discrepancy target.
- Certificate is useful: target bound/observed worst-case ratio <= 10 on the main validation set. Report the full ratio distribution, not only its mean.

FAIL:
- Certificate is technically valid but too loose to permit low precision.
- No configuration meets the discrepancy target.
- Gains disappear when the same arithmetic path and hardware are compared.

### Wave 3 — Model and baseline evaluation

Evaluate at least two model sizes and two sequence-mixer settings where supported.

Baselines:
1. FP32 SSM state and FP32 reference.
2. BF16/FP16 state cache.
3. Quamba/Quamba2 or Q-Mamba where the architecture and implementation are compatible.
4. LoReS and DAMP for recurrent-state quantization.
5. LinQuant/SSDi8 for low-precision prefill.
6. Preserving Updates (LRB/BDR) where supported.
7. Exact replay as the numerical-consistency baseline.

Do not compare incompatible methods as though they optimize the same target. Report separate tables for prefill arithmetic, recurrent-state storage, and end-to-end inference.

PASS:
- CASS-Q improves the discrepancy/latency/memory Pareto frontier over a relevant baseline.
- At least two model sizes reproduce the effect.
- Quality degradation remains within a pre-registered tolerance.
- No hidden FP32 fallback invalidates the claimed low-bit speedup.

### Wave 4 — Hardware validation

Measure:
- prefill latency and throughput;
- decode TPOT;
- TTFT;
- peak allocated memory;
- persistent state memory;
- temporary scan workspace;
- extra buffers;
- kernel launch count;
- achieved low-bit instruction path;
- certificate runtime.

Target engineering gates (provisional, to be pre-registered before final experiments):
- at least 1.10x prefill speedup **or** at least 20% reduction in relevant temporary memory;
- no more than 10% throughput regression against the matched low-precision baseline;
- at least 50% lower additional memory than the exact-replay configuration, if claiming a compact alternative;
- discrepancy within the certified threshold at every tested chunk partition.

If these targets are not met, report the negative result. Do not redefine the metric after seeing the results.

---

## 10. PASS/FAIL gates and kill criteria

### Mathematical PASS

- T0–T5 proofs are complete under explicit assumptions.
- M01–M14 pass.
- No measured violation of a deterministic certificate.
- The no-contraction regime is correctly handled.

### Research PASS

- Novelty audit finds no direct equivalent.
- The topology-dependent bound is tighter or more informative than the naïve worst-case sum.
- The continuous precision allocator is globally optimal for its stated relaxation.
- Integer hardware choices are verified against exhaustive enumeration on small cases.

### Engineering PASS

- Actual low-bit kernels execute on target hardware.
- No hidden FP32 path is responsible for the measured speed.
- Prefill/decode discrepancy stays inside the certificate for every supported schedule.
- Quality, memory, and throughput are reported separately.

### Immediate kill criteria

Stop the current direction if any occurs:

1. The central node-defect theorem is already established in prior work.
2. T1 is false for a valid affine scan DAG.
3. The only way to pass is to store all raw chunk inputs and replay them.
4. The certificate is so loose that no useful low-bit configuration passes.
5. The method provides no measurable benefit over exact replay or existing low-precision prefill.
6. The claimed guarantee depends on a false uniform-contraction assumption.
7. A speedup is claimed without confirming the actual hardware arithmetic path.

A failed gate triggers a written reassessment, not silent weakening of the theorem.

---

## 11. Paper positioning

**Working title**

*Certified Quantization of Associative Recurrent Scans: Topology-Aware Error Bounds and Precision Allocation*

### Candidate contributions

- **C1:** Exact node-local defect decomposition for quantized affine scan DAGs.
- **C2:** Suffix-amplification bounds that expose how scan topology and recurrence decay interact.
- **C3:** A bounded discrepancy certificate for prefill, decode, and chunked-prefill implementations.
- **C4:** Convex robust precision allocation over a declared topology family.
- **C5:** An implementation showing a useful accuracy–consistency–latency–memory trade-off.

### Required ablations

- no suffix weighting vs suffix weighting;
- fixed precision vs topology-aware precision;
- left/right/balanced/Blelloch/Brent–Kung;
- FP32 vs BF16/INT8/INT4 where supported;
- no clipping vs calibrated clipping;
- no state bound vs certified state bound;
- with/without exact replay;
- different sequence lengths and decay regimes.

### What would make the paper weak

- Only a new implementation of an affine scan.
- Only a norm inequality with no practical precision assignment.
- Only synthetic tests.
- Only Mamba2, without explaining why the result is not a one-model artifact.
- Only bitwise mismatch measurements without a useful certificate.
- No speed or memory benefit.
- A claimed theorem whose assumptions are never verified on the model.

---

## 12. Agent execution rules

The implementing Agent must follow these rules:

1. Do not modify `main`. Work on `research/cassq-v1`.
2. Start with Wave 0; do not launch large GPU sweeps first.
3. Keep `PROOF_LEDGER.md` with theorem status: `unstarted`, `in progress`, `proved`, `counterexample`, or `not applicable`.
4. Every theorem must list assumptions, statement, proof, code test, and implementation dependency.
5. Every experiment must have a config, seed, software versions, hardware description, and raw log.
6. Never overwrite failed runs. Add a new run ID.
7. Never present an empirical maximum as a deterministic upper bound.
8. Never claim uniform contraction unless a valid lower bound on cumulative decay has been established.
9. Do not silently replace the target discrepancy with perplexity or vice versa.
10. If a test fails, preserve the counterexample and explain which assumption or implementation is wrong.
11. If prior art overlaps, stop and write a pivot memo.
12. Do not claim NeurIPS acceptance probability. Optimize for the strongest verifiable scientific contribution.

### Required deliverables per wave

| Wave | Required deliverables |
|---|---|
| 0 | Prior-art matrix, proof ledger, theorem proofs, novelty decision |
| 1 | CPU reference code, M01–M14 report, counterexample archive |
| 2 | Small-model configs, certificates, numerical comparison |
| 3 | Baseline table, ablations, quality report |
| 4 | Kernel profiling, memory/latency report, reproducible artifacts |
| Final | Paper draft, theorem appendix, code, test suite, model configs, limitations |

---

## 13. References and evidence

1. Quamba, ICLR 2025: https://proceedings.iclr.cc/paper_files/paper/2025/hash/fb4b2fb2434f7cce5cb5ab50271296ee-Abstract-Conference.html
2. Quamba2, ICML 2025: https://proceedings.mlr.press/v267/chiang25a.html
3. Q-Mamba, Findings ACL 2025: https://aclanthology.org/2025.findings-acl.551/
4. A Control-Theoretic View of Mamba on Stability and Robustness, ICML 2026: https://proceedings.mlr.press/v306/cao26l.html
5. Quantizing Recurrent Language Models Is Easier Than You Think (LoReS), arXiv 2026: https://arxiv.org/abs/2611.01864
6. LinQuant: Functional Invariances for Low-Precision Linear Recurrences, arXiv 2026 / ICLR 2027 submission: https://arxiv.org/abs/2610.39418
7. Preserving Updates in Low-Bit Recurrent State Quantization, arXiv 2026: https://arxiv.org/abs/2610.15709
8. DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization, arXiv 2026: https://arxiv.org/abs/2608.27513
9. vLLM Mamba2 exact-replay RFC #55524: https://github.com/vllm-project/vllm/issues/55524
10. vLLM BF16 SSM state-cache drift report #68338: https://github.com/vllm-project/vllm/issues/68338
11. ScanWeaver: Compiler-Driven Parallelization of Affine Recurrences via Associative Scan Lowering: https://arxiv.org/abs/2606.00601

---

## 14. Final recommendation

Retire the previous SCOPE-Q emphasis on another generic Lyapunov radius or decay-aware state-bit allocation. Those ideas are too close to established 2025–2026 work.

Prioritize CASS-Q because it targets a different layer of the computation: **the finite-precision composition of recurrent segment summaries and the numerical discrepancy induced by scan topology**.

The first decision point is not GPU performance. It is whether T1 is both correct and genuinely differentiated from prior work. Only after that should the Agent implement the topology-aware certificate and precision allocator.

CASS-Q is a research hypothesis with a concrete proof and falsification plan—not a completed algorithm and not a guaranteed NeurIPS acceptance.
