# Reference Test Status — CASS-Q V2.0

The included NumPy reference scaffold was executed on CPU.

```text
python -m pytest -q tests/test_reference.py
11 passed
```

The 11 passing tests cover:
- affine associativity and noncommutativity;
- exact node-defect decomposition;
- suffix-gain propagation;
- balanced-tree error bound on a synthetic contractive recurrence;
- near-unit decay behavior;
- quantizer half-step and clipping behavior;
- left/right/balanced topology decomposition;
- prefill/decode triangle-bound check;
- continuous allocation feasibility;
- exhaustive integer allocation oracle feasibility.

This is **reference-scaffold validation only**. It is not evidence that CASS-Q is novel, that a Mamba2 adapter is correct, or that a GPU kernel is faster.

Still pending:
- all-prefix scan-DAG integration test;
- Mamba2 model-adapter parity test;
- a discrete DP/branch-and-bound allocator compared against exhaustive search;
- actual model experiments and hardware profiling;
- full prior-art audit and proof review by an independent researcher.
