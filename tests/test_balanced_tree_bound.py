"""M05 balanced-tree depth bound (T2) and M06 near-unit decay."""
import math
import pytest
import torch
from cassq.bounds.certificate import certify_outputs, observed_errors, t2_bound, t2_uniform
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.model.affine_summary import ScalarDecayAlgebra
from cassq.model.recurrence_spec import scalar_family
from cassq.quant.summary_quantizer import FloatQuantizer, IntQuantizer, NodePolicy
from cassq.runtime.prefill import evaluate
from cassq.scan import topology as tp

alg = ScalarDecayAlgebra()


def _run(rho, T, bits=6, kind="balanced"):
    lv = scalar_family("near_unit", T, 2, 16, seed=1, rho=rho)
    dag = tp.reduction(lv.A.shape[0], kind)
    pol = NodePolicy(leaf_b=IntQuantizer(bits, 8), node_b=IntQuantizer(bits, 8),
                     node_A=FloatQuantizer("bf16"), leaf_A=FloatQuantizer("bf16"))
    res = evaluate(dag, alg, lv, pol)
    st = exact_states(alg, lv); Hs = exact_state_bounds(alg, lv)
    out = dag.outputs[T]
    c = certify_outputs(dag, alg, res, Hs)[T].det
    o = observed_errors(dag, alg, res, st)[T]
    b2, D = t2_bound(dag, alg, res, Hs, out)
    return o, c, b2, D, res, Hs, dag


@pytest.mark.parametrize("T", [16, 63, 64, 100])
def test_M05_balanced_depth_bound(T):
    o, c, b2, D, res, Hs, dag = _run(0.9, T)
    assert bool((o <= c).all()) and bool((c <= b2 * (1 + 1e-12)).all())
    assert D == math.ceil(math.log2(T + 1))
    # uniform-contraction corollary. The envelope must bound the *certified
    # suffix gains*; the max leaf decay is NOT a valid envelope because rounded
    # composite decays can exceed the product of leaf decays (preserved as
    # counterexample CE-01 in research/cassq/counterexamples/).
    from cassq.bounds.state_bounds import incoming_bound
    from cassq.bounds.suffix_gain import suffix_gain
    out = dag.outputs[T]
    rho_env = 0.0
    for v, sibs in dag.unfold(out):
        r = dag.nodes[v].r
        if r < T:
            k = float(suffix_gain(alg, res.vals, sibs, 2).max())
            rho_env = max(rho_env, k ** (1.0 / (T - r)))
    eps_bar = max(float((res.recs[v].EA_bound * incoming_bound(Hs, dag.nodes[v].l) + res.recs[v].eb_det).max()) for v in range(len(dag.nodes)))
    if rho_env < 1:
        assert float(b2.max()) <= t2_uniform(eps_bar, D, rho_env) * (1 + 1e-9)


def test_M06_near_unit_decay():
    certs = []
    for rho in (0.9, 0.99, 0.9999, 1.0):
        o, c, *_ = _run(rho, 64)
        assert bool((o <= c).all())
        certs.append(float(c.max()))
    assert certs == sorted(certs), certs           # weaker contraction -> weaker guarantee
    with pytest.raises(ValueError):
        t2_uniform(1e-3, 6, 1.0)                    # no context-independent bound at rho = 1
    # at rho = 1 the certificate grows with the horizon (no false uniform bound)
    _, c64, *_ = _run(1.0, 64, kind="left")
    _, c256, *_ = _run(1.0, 256, kind="left")
    assert float(c256.max()) > 2.0 * float(c64.max())
