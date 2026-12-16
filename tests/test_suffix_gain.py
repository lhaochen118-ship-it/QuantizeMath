"""M04: suffix operator from the right-sibling path product equals direct
perturbation propagation (perturb one node, re-evaluate, difference)."""
import torch
from cassq.bounds.suffix_gain import suffix_operator
from cassq.model.affine_summary import MatrixAlgebra
from cassq.model.recurrence_spec import matrix_family
from cassq.quant.summary_quantizer import NodePolicy
from cassq.runtime.prefill import evaluate
from cassq.scan import topology as tp
from helpers import Inject


def test_M04_suffix_gain_direct_propagation():
    alg = MatrixAlgebra()
    leaves = matrix_family("nonnormal", 11, 2, 3, seed=2)
    L = leaves.A.shape[0]
    for top in ("blelloch", "sklansky", "brent_kung", "kogge_stone", "sequential"):
        dag = tp.prefix_scan(L, top)
        base = evaluate(dag, alg, leaves)
        for t, out in list(dag.outputs.items())[::3]:
            for v, sibs in dag.unfold(out):
                e = torch.zeros_like(leaves.b[0]); e[:, 1] = 1e-3
                pol = NodePolicy(leaf_b=lambda nd, v=v: Inject(e) if nd.id == v else None,
                                 node_b=lambda nd, v=v: Inject(e) if nd.id == v else None)
                pert = evaluate(dag, alg, leaves, pol)
                direct = pert.vals[out].b - base.vals[out].b
                S = suffix_operator(alg, base.vals, sibs, None)
                pred = e if S is None else alg.a_apply(S, e)
                # tolerance: 1e-9 relative to the perturbation plus fp64 cancellation in pert - base
                tol = 1e-9 * float(pred.norm()) + 1e-13 * float(base.vals[out].b.norm())
                assert float((direct - pred).norm()) <= tol, (top, t, v)
