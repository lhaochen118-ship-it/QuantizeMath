"""Realized-defect certificates (local defect = certified ||q(x) - x||,
computed at run time) and state-only quantization scopes: valid on every
topology / family, never looser than worst-case defects."""
import pytest
import torch
from cassq.bounds.certificate import certify_outputs, observed_errors
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.model.affine_summary import ScalarDecayAlgebra
from cassq.model.recurrence_spec import SCALAR_FAMILIES, scalar_family
from cassq.quant.summary_quantizer import ColIntQuantizer, FloatQuantizer, IntQuantizer, NodePolicy, Rank1IntQuantizer
from cassq.runtime.decode import run_decode
from cassq.runtime.prefill import evaluate
from cassq.scan import topology as tp

ALG = ScalarDecayAlgebra()
QS = {"int8": lambda: IntQuantizer(8, 16), "int4": lambda: IntQuantizer(4, 16), "bf16": lambda: FloatQuantizer("bf16"),
      "int6col": lambda: ColIntQuantizer(6, 16), "int4r1": lambda: Rank1IntQuantizer(4, 16),
      "int8r1g8": lambda: Rank1IntQuantizer(8, 16, 8)}


@pytest.mark.parametrize("fam", SCALAR_FAMILIES)
@pytest.mark.parametrize("top", tp.PREFIX)
@pytest.mark.parametrize("qn", list(QS))
@pytest.mark.parametrize("scope", ["all", "outputs"])
def test_realized_valid_and_tighter(fam, top, qn, scope):
    lv = scalar_family(fam, 24, 3, 64, seed=4)
    L = lv.A.shape[0]
    dag = tp.prefix_scan(L, top)
    st = exact_states(ALG, lv); Hs = exact_state_bounds(ALG, lv)
    q, f32 = QS[qn](), FloatQuantizer("fp32")
    outs = set(dag.outputs.values())
    if scope == "all":
        pol = NodePolicy(leaf_b=q, node_b=q, leaf_A=f32, node_A=f32)
    else:
        sel = lambda nd: q if nd.id in outs else f32
        pol = NodePolicy(leaf_b=sel, node_b=sel, leaf_A=f32, node_A=f32)
    rb = evaluate(dag, ALG, lv, pol, shadow=False)
    rr = evaluate(dag, ALG, lv, pol, shadow=False, defect="realized")
    cb = certify_outputs(dag, ALG, rb, Hs); cr = certify_outputs(dag, ALG, rr, Hs)
    obs = observed_errors(dag, ALG, rr, st)
    for t in obs:
        assert bool((obs[t] <= cr[t].det).all()), (t, obs[t], cr[t].det)
        assert bool((cr[t].det <= cb[t].det * (1 + 1e-12)).all())


def test_realized_decode_chain():
    lv = scalar_family("near_unit", 400, 3, 64, seed=8, rho=0.9995)
    for q in (IntQuantizer(8, 16), FloatQuantizer("bf16"), ColIntQuantizer(8, 16), Rank1IntQuantizer(4, 16)):
        out = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), 400, lv.b[0], q, FloatQuantizer("fp32"), g=16, defect="realized")
        ob = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), 400, lv.b[0], q, FloatQuantizer("fp32"), g=16)
        assert bool((out["obs"] <= out["det"]).all())
        assert bool((out["det"] <= ob["det"] * (1 + 1e-12)).all())


def test_col_quantizer_roundtrip_bound():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 8 * 16, dtype=torch.float64, generator=g)
    r = ColIntQuantizer(8, 16)(x)
    assert bool((torch.linalg.vector_norm(r.value - x, dim=-1) <= r.bound).all())
    assert bool((r.realized <= r.bound).all())


def test_rank1_quantizer_bound_valid():
    import torch
    from cassq.quant.summary_quantizer import Rank1IntQuantizer, IntQuantizer
    g = torch.Generator().manual_seed(3)
    H, P, N = 6, 16, 32
    for bits in (8, 4):
        for grp in (None, 8):
            # value channels with outliers (rank-1-ish structure)
            x = (torch.randn(H, P, N, dtype=torch.float64, generator=g)
                 * torch.logspace(0, 2, P, dtype=torch.float64)[None, :, None]).reshape(H, -1)
            x[0] = 0
            r = Rank1IntQuantizer(bits, N, grp)(x)
            err = (r.value - x).norm(dim=-1)
            assert bool((err <= r.bound).all()) and bool((r.realized <= r.bound).all())
            assert bool((err <= r.realized * (1 + 1e-12) + 1e-300).all())
            if bits == 4 and grp is None:
                assert err.sum() < (IntQuantizer(4, N)(x).value - x).norm(dim=-1).sum()
