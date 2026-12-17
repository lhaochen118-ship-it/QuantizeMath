"""Realized-defect certificates (local defect = certified ||q(x) - x||,
computed at run time) and state-only quantization scopes: valid on every
topology / family, never looser than worst-case defects."""
import pytest
import torch
from cassq.bounds.certificate import certify_outputs, observed_errors
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.model.affine_summary import ScalarDecayAlgebra
from cassq.model.recurrence_spec import SCALAR_FAMILIES, scalar_family
from cassq.quant.summary_quantizer import ColIntQuantizer, FloatQuantizer, IntQuantizer, NodePolicy, Rank1IntQuantizer, ScaledFloatQuantizer
from cassq.runtime.decode import run_decode
from cassq.runtime.prefill import evaluate
from cassq.scan import topology as tp

ALG = ScalarDecayAlgebra()
QS = {"int8": lambda: IntQuantizer(8, 16), "int4": lambda: IntQuantizer(4, 16), "bf16": lambda: FloatQuantizer("bf16"),
      "int6col": lambda: ColIntQuantizer(6, 16), "int4r1": lambda: Rank1IntQuantizer(4, 16),
      "int8r1g8": lambda: Rank1IntQuantizer(8, 16, 8),
      "int4r1p2g8": lambda: Rank1IntQuantizer(4, 16, 8, cmode="pow2"),
      "int4r1lag": lambda: Rank1IntQuantizer(4, 16, cmode="lag"),
      "fp8e4m3": lambda: FloatQuantizer("fp8_e4m3"), "fp8s": lambda: ScaledFloatQuantizer("fp8_e4m3", 16), "fp8e5m2": lambda: FloatQuantizer("fp8_e5m2")}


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


# ---------------------------------------------------------------- Wave 5
def _sr_mc(qfac, x, n=4000):
    """Monte-Carlo check of the SR model: mean offset <= sr_bias, variance <= sr_var, range <= sr_max."""
    vals = []
    for i in range(n):
        r = qfac(torch.Generator().manual_seed(i))(x)
        vals.append(r.value)
    V = torch.stack(vals)                       # (n,H,d)
    d = V - x
    r = qfac(torch.Generator().manual_seed(0))(x)
    return d, r


@pytest.mark.parametrize("qf", [lambda g: IntQuantizer(4, 16, "sr", generator=g),
                                lambda g: Rank1IntQuantizer(4, 16, 8, mode="sr", generator=g),
                                lambda g: Rank1IntQuantizer(4, 16, None, mode="sr", cmode="pow2", generator=g)])
def test_sr_quantizers_model(qf):
    x = torch.randn(2, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(3)) * torch.logspace(-2, 1, 64)
    d, r = _sr_mc(qf, x)
    assert r.stochastic and r.sr_bias is not None
    # deterministic cap and range hold for every draw
    assert bool((torch.linalg.vector_norm(d, dim=-1) <= r.bound).all())
    assert bool((d.abs().amax(-1) <= r.sr_max + r.sr_bias).all())
    # empirical variance of the norm-squared vs predictable variance (generous MC tolerance)
    ms = (torch.linalg.vector_norm(d, dim=-1) ** 2).mean(0)
    assert bool((ms <= 1.15 * r.sr_var + 1e-30).all())
    # empirical mean offset small compared with the step (unbiased up to sr_bias + MC noise)
    mean = d.mean(0)
    assert bool((torch.linalg.vector_norm(mean, dim=-1) <= 4 * torch.sqrt(r.sr_var / d.shape[0]) + r.sr_bias).all())


def test_rank1_sr_certificates_hold():
    from cassq.runtime.decode import prob_cert
    for fam in SCALAR_FAMILIES:
        lv = scalar_family(fam, 24, 3, 64, seed=5)
        L = lv.A.shape[0]
        dag = tp.prefix_scan(L, "sequential")
        st = exact_states(ALG, lv); Hs = exact_state_bounds(ALG, lv)
        q = Rank1IntQuantizer(4, 16, 8, mode="sr", generator=torch.Generator().manual_seed(1))
        pol = NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"))
        res = evaluate(dag, ALG, lv, pol, shadow=False)
        certs = certify_outputs(dag, ALG, res, Hs, sr_mode="v3b")
        obs = observed_errors(dag, ALG, res, st)
        for t in obs:
            assert bool((obs[t] <= certs[t].prob(1e-6)).all()), (fam, t)


def test_fp8_fails_closed_beyond_range():
    from cassq.quant.summary_quantizer import CertificateFailure
    with pytest.raises(CertificateFailure):
        FloatQuantizer("fp8_e4m3")(torch.tensor([[1.0, 500.0]], dtype=torch.float64))


def test_rank1_lag_uses_previous_scales():
    q = Rank1IntQuantizer(4, 16, cmode="lag")
    a = torch.randn(2, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    q(a)
    b = a * 1000
    r = q(b)
    assert bool((torch.linalg.vector_norm(r.value - b, dim=-1) <= r.bound).all())


def test_window_offset_seeds_unchanged_for_start0():
    import inspect, importlib.util, os
    p = os.path.join(os.path.dirname(__file__), "..", "scripts", "run_model_eval.py")
    src = open(p).read()
    assert "manual_seed(1000 * (a.win_start + wi) + li)" in src


def test_scaled_fp8_bound_and_no_range_failure():
    g = torch.Generator().manual_seed(2)
    for fmt in ("fp8_e4m3", "fp8_e5m2"):
        q = ScaledFloatQuantizer(fmt, 32)
        for sc in (1e-8, 1.0, 1e6):
            x = torch.randn(3, 128, dtype=torch.float64, generator=g) * sc
            r = q(x)
            assert bool((torch.linalg.vector_norm(r.value - x, dim=-1) <= r.bound).all())
