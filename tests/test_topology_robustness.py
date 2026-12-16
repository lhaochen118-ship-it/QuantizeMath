"""M09 topology stress, M10 prefill/decode/chunked discrepancy (T3),
chunk alignments, SR concentration certificate (T7)."""
import pytest
import torch
from cassq.bounds.certificate import certify_outputs, discrepancy_bound, observed_errors
from cassq.bounds.local_defect import sr_caps
from cassq.bounds.state_bounds import exact_state_bounds, exact_states
from cassq.model.affine_summary import MatrixAlgebra, ScalarDecayAlgebra, Summary
from cassq.model.recurrence_spec import matrix_family, scalar_family
from cassq.quant.summary_quantizer import FloatQuantizer, IntQuantizer, NodePolicy
from cassq.runtime.decode import run_decode, prob_cert
from cassq.runtime.prefill import evaluate, exact_values
from cassq.scan import topology as tp

ALL = [("prefix", k) for k in tp.PREFIX] + [("reduce", k) for k in ("left", "right", "balanced", "random")]


@pytest.mark.parametrize("kind,k", ALL)
@pytest.mark.parametrize("fam", ["random", "alternating", "zero", "unit", "large_write_small_decay"])
def test_M09_scalar(kind, k, fam):
    alg = ScalarDecayAlgebra()
    lv = scalar_family(fam, 37, 3, 16, seed=4)
    L = lv.A.shape[0]
    dag = tp.prefix_scan(L, k) if kind == "prefix" else tp.reduction(L, k, seed=1)
    for bits in (3, 8):
        pol = NodePolicy(leaf_b=IntQuantizer(bits, 8), node_b=IntQuantizer(bits, 8),
                         leaf_A=FloatQuantizer("bf16"), node_A=FloatQuantizer("fp16"))
        res = evaluate(dag, alg, lv, pol)
        obs = observed_errors(dag, alg, res, exact_states(alg, lv))
        cert = certify_outputs(dag, alg, res, exact_state_bounds(alg, lv))
        assert all(bool((obs[t] <= cert[t].det).all()) for t in obs)


@pytest.mark.parametrize("k", tp.PREFIX)
@pytest.mark.parametrize("fam", ["nonnormal", "random", "contractive"])
def test_M09_matrix(k, fam):
    alg = MatrixAlgebra()
    lv = matrix_family(fam, 17, 2, 4, seed=2)
    dag = tp.prefix_scan(lv.A.shape[0], k)
    pol = NodePolicy(leaf_b=FloatQuantizer("bf16"), node_b=FloatQuantizer("bf16"),
                     leaf_A=FloatQuantizer("bf16"), node_A=FloatQuantizer("bf16"))
    res = evaluate(dag, alg, lv, pol)
    obs = observed_errors(dag, alg, res, exact_states(alg, lv))
    cert = certify_outputs(dag, alg, res, exact_state_bounds(alg, lv))
    assert all(bool((obs[t] <= cert[t].det).all()) for t in obs)


def _chunk_leaves(lv, chunk):
    """Exact fp64 chunk summaries (init leaf kept alone)."""
    alg = ScalarDecayAlgebra()
    As, bs = [lv.A[0]], [lv.b[0]]
    T = lv.A.shape[0] - 1
    for s in range(1, T + 1, chunk):
        acc = Summary(lv.A[s], lv.b[s])
        for i in range(s + 1, min(T + 1, s + chunk)):
            acc = alg.compose(acc, Summary(lv.A[i], lv.b[i]))
        As.append(acc.A); bs.append(acc.b)
    return Summary(torch.stack(As), torch.stack(bs))


@pytest.mark.parametrize("chunk", [4, 5, 8])
@pytest.mark.parametrize("outer", ["sequential", "blelloch", "brent_kung"])
def test_M10_prefill_decode(chunk, outer):
    alg = ScalarDecayAlgebra()
    T = 41
    lv = scalar_family("random", T, 3, 16, seed=7)
    cl = _chunk_leaves(lv, chunk)
    dag = tp.prefix_scan(cl.A.shape[0], outer)
    pol = NodePolicy(leaf_b=IntQuantizer(8, 8), node_b=IntQuantizer(8, 8), node_A=FloatQuantizer("fp32"), leaf_A=FloatQuantizer("fp32"))
    res = evaluate(dag, alg, cl, pol)
    certP = certify_outputs(dag, alg, res, exact_state_bounds(alg, cl))
    dec = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), T, lv.b[0], FloatQuantizer("bf16"), FloatQuantizer("fp32"))
    for c in range(1, cl.A.shape[0]):
        t_tok = min(c * chunk, T) - 1
        hP = res.vals[dag.outputs[c]].b
        hD_err_cert = dec["det"][t_tok]
        # decode state at that token: rerun to that point
        d2 = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), t_tok + 1, lv.b[0], FloatQuantizer("bf16"), FloatQuantizer("fp32"))
        hD = d2["final_state"]
        disc = torch.linalg.vector_norm(hP - hD, dim=-1)
        assert bool((disc <= discrepancy_bound(certP[c].det, hD_err_cert)).all())


def test_M10_chunk_alignments():
    """Two chunked prefills with different chunk boundaries (every alignment)."""
    alg = ScalarDecayAlgebra()
    T = 30
    lv = scalar_family("alternating", T, 2, 16, seed=3)
    pol = NodePolicy(leaf_b=IntQuantizer(6, 8), node_b=IntQuantizer(6, 8))
    finals = {}
    for chunk in range(1, 9):
        cl = _chunk_leaves(lv, chunk)
        dag = tp.prefix_scan(cl.A.shape[0], "sequential")
        res = evaluate(dag, alg, cl, pol)
        last = max(dag.outputs)
        c = certify_outputs(dag, alg, res, exact_state_bounds(alg, cl), outputs=[last])[last].det
        finals[chunk] = (res.vals[dag.outputs[last]].b, c)
    for a in finals:
        for b in finals:
            disc = torch.linalg.vector_norm(finals[a][0] - finals[b][0], dim=-1)
            assert bool((disc <= finals[a][1] + finals[b][1]).all())


def test_T7_sr_concentration_frequency():
    """With delta = 0.05 the SR certificate may fail with prob <= 0.05 per
    output; check the empirical failure rate over many independent runs."""
    alg = ScalarDecayAlgebra()
    lv = scalar_family("near_unit", 40, 4, 64, seed=9, rho=0.999)
    L = lv.A.shape[0]
    dag = tp.prefix_scan(L, "sequential")
    st = exact_states(alg, lv); Hs = exact_state_bounds(alg, lv)
    ex = exact_values(dag, alg, lv)
    fails = tot = 0
    for seed in range(60):
        gen = torch.Generator().manual_seed(seed)
        q = IntQuantizer(4, 16, "sr", generator=gen)
        pol = NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"))
        res = evaluate(dag, alg, lv, pol)
        caps, _ = sr_caps(dag, alg, res, ex, pol, 16)
        cert = certify_outputs(dag, alg, res, Hs, sr_caps=caps, outputs=[L - 1])
        obs = observed_errors(dag, alg, res, st)
        fails += int((obs[L - 1] > cert[L - 1].prob(0.05)).sum()); tot += 4
    assert fails / tot <= 0.05


def test_T7_decode_sr():
    lv = scalar_family("near_unit", 300, 3, 64, seed=2, rho=0.9995)
    gen = torch.Generator().manual_seed(0)
    out = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), 300, lv.b[0], IntQuantizer(6, 16, "sr", generator=gen), FloatQuantizer("fp32"), g=16)
    assert bool((out["obs"] <= prob_cert(out, 1e-6)).all())
    out2 = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), 300, lv.b[0], IntQuantizer(6, 16, "rn"), FloatQuantizer("fp32"), g=16)
    assert bool((out2["obs"] <= out2["det"]).all())


def test_T7v3_frequency_all_topologies():
    """T7 v3 (realized variance, no caps, no exact values): empirical failure
    rate at delta = 0.05 over independent SR draws, every prefix topology."""
    alg = ScalarDecayAlgebra()
    lv = scalar_family("near_unit", 48, 4, 64, seed=11, rho=0.999)
    L = lv.A.shape[0]
    st = exact_states(alg, lv); Hs = exact_state_bounds(alg, lv)
    for top in tp.PREFIX:
        dag = tp.prefix_scan(L, top)
        fails = tot = 0
        for seed in range(25):
            gen = torch.Generator().manual_seed(seed)
            q = IntQuantizer(4, 16, "sr", generator=gen)
            pol = NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"))
            res = evaluate(dag, alg, lv, pol, shadow=False)
            cert = certify_outputs(dag, alg, res, Hs, sr_mode="v3")
            obs = observed_errors(dag, alg, res, st)
            for t in obs:
                fails += int((obs[t] > cert[t].prob(0.05)).sum()); tot += 4
        assert fails / tot <= 0.05, (top, fails, tot)


def test_T7v3_long_chain_int4_not_geometric():
    """CE-02/CE-03 regression: v1/v2 caps blew up geometrically for INT4 SR on
    long chains; v3 must stay valid (delta = 1e-6) and within 100x of observed."""
    lv = scalar_family("near_unit", 1024, 3, 64, seed=5, rho=0.9995)
    gen = torch.Generator().manual_seed(1)
    out = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), 1024, lv.b[0], IntQuantizer(4, 32, "sr", generator=gen),
                     FloatQuantizer("fp32"), g=32)
    c = prob_cert(out, 1e-6)
    assert bool((out["obs"] <= c).all())
    assert bool(torch.isfinite(c).all())
    r = (c[-1] / out["obs"][-1]).max()
    assert float(r) < 100, float(r)


def test_realized_dev_matches_gaussian_regime():
    """For many tiny increments the v3 bound is within 1.6x of the ideal
    Azuma-Pinelis sqrt(2 ln(2/delta) V) (price of the lambda grid)."""
    import math
    from cassq.bounds.certificate import realized_dev
    V = torch.tensor([1.0, 1e-20, 1e10], dtype=torch.float64)
    M = V.sqrt() * 1e-3
    r = realized_dev(V, M, 1e-6)
    ideal = torch.sqrt(2 * math.log(2 / 1e-6) * V)
    assert bool((r >= ideal).all()) and bool((r <= 1.6 * ideal).all())


def test_T7v3b_bernstein_valid_and_tighter():
    """Bernstein form (per-entry predictable variance): empirical failure rate
    at delta = 0.05 on every topology, and never looser than the Azuma form."""
    alg = ScalarDecayAlgebra()
    lv = scalar_family("near_unit", 48, 4, 64, seed=13, rho=0.999)
    L = lv.A.shape[0]
    st = exact_states(alg, lv); Hs = exact_state_bounds(alg, lv)
    for top in tp.PREFIX:
        dag = tp.prefix_scan(L, top)
        fails = tot = 0
        for seed in range(25):
            gen = torch.Generator().manual_seed(100 + seed)
            q = IntQuantizer(4, 16, "sr", generator=gen)
            pol = NodePolicy(leaf_b=q, node_b=q, leaf_A=FloatQuantizer("fp32"), node_A=FloatQuantizer("fp32"))
            res = evaluate(dag, alg, lv, pol, shadow=False)
            cb = certify_outputs(dag, alg, res, Hs, sr_mode="v3b")
            ca = certify_outputs(dag, alg, res, Hs, sr_mode="v3")
            obs = observed_errors(dag, alg, res, st)
            for t in obs:
                fails += int((obs[t] > cb[t].prob(0.05)).sum()); tot += 4
                assert bool((cb[t].prob(1e-6) <= ca[t].prob(1e-6) * (1 + 1e-12)).all())
        assert fails / tot <= 0.05, (top, fails, tot)


def test_T7v3b_decode_long_chain():
    lv = scalar_family("near_unit", 1024, 3, 64, seed=6, rho=0.9995)
    gen = torch.Generator().manual_seed(2)
    out = run_decode(lambda t: (lv.A[t + 1], lv.b[t + 1]), 1024, lv.b[0], IntQuantizer(4, 32, "sr", generator=gen),
                     FloatQuantizer("fp32"), g=32, sr_form="bernstein")
    c = prob_cert(out, 1e-6)
    assert bool((out["obs"] <= c).all()) and bool(torch.isfinite(c).all())
