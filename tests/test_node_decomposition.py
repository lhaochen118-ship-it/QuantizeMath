"""M03 exact node-defect decomposition (T1) with independent matrix and
vector residuals injected at every node (leaves included), on every
topology and adversarial family; M11 all-prefix outputs."""
import pytest
import torch
from cassq.bounds.certificate import certify_outputs, decomposition_terms, observed_errors
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.model.affine_summary import MatrixAlgebra, ScalarDecayAlgebra
from cassq.model.recurrence_spec import MATRIX_FAMILIES, SCALAR_FAMILIES, matrix_family, scalar_family
from cassq.quant.summary_quantizer import NodePolicy
from cassq.runtime.prefill import evaluate
from cassq.scan import topology as tp
from helpers import Inject

TOPS = [("prefix", k) for k in tp.PREFIX] + [("reduce", k) for k in ("left", "right", "balanced", "random")] + [("chunked", 5)]


def _dag(kind, k, L):
    if kind == "prefix":
        return tp.prefix_scan(L, k)
    if kind == "reduce":
        return tp.reduction(L, k, seed=3)
    return tp.chunked(L, k, inner="balanced", outer="brent_kung", all_positions=True, first_leaf_alone=True)


def _policy(dag, leaves, scale, seed, matrix):
    g = torch.Generator().manual_seed(seed)
    H = leaves.b.shape[1]
    resA, resb = {}, {}
    for nd in dag.nodes:
        shapeA = leaves.A.shape[1:]
        resA[nd.id] = scale * torch.randn(*shapeA, generator=g, dtype=torch.float64)
        if nd.l == 0:                 # nodes containing the init leaf: exact A is 0
            resA[nd.id] = torch.zeros_like(resA[nd.id])
        resb[nd.id] = scale * torch.randn(*leaves.b.shape[1:], generator=g, dtype=torch.float64)
    qa = lambda nd: Inject(resA[nd.id]); qb = lambda nd: Inject(resb[nd.id])
    return NodePolicy(leaf_A=qa, leaf_b=qb, node_A=qa, node_b=qb)


CASES = [("scalar", f) for f in SCALAR_FAMILIES] + [("matrix", f) for f in MATRIX_FAMILIES]


@pytest.mark.parametrize("alg_name,fam", CASES)
@pytest.mark.parametrize("kind,k", TOPS)
def test_M03_M11_decomposition_and_certificate(alg_name, fam, kind, k):
    T = 13  # odd length, partial chunks
    if alg_name == "scalar":
        alg, leaves = ScalarDecayAlgebra(), scalar_family(fam, T, 2, 6, seed=5)
    else:
        alg, leaves = MatrixAlgebra(), matrix_family(fam, T, 2, 3, seed=5)
    L = leaves.A.shape[0]
    dag = _dag(kind, k, L)
    res = evaluate(dag, alg, leaves, _policy(dag, leaves, 1e-4, 11, alg_name == "matrix"))
    st = exact_states(alg, leaves)
    obs = observed_errors(dag, alg, res, st)
    certs = certify_outputs(dag, alg, res, exact_state_bounds(alg, leaves))
    for t, out in dag.outputs.items():
        actual = res.vals[out].b - st[t]
        pred = decomposition_terms(dag, alg, res, st, out)
        scale = max(float(actual.norm()), float(st[t].norm()) * 1e-12, 1e-300)
        assert float((pred - actual).norm()) / scale < 1e-9, (t, float((pred - actual).norm()) / scale)
        assert bool((obs[t] <= certs[t].det).all()), (t, obs[t], certs[t].det)
