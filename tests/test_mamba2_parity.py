"""M14: the fp64 adapter recurrence matches the framework's own chunked SSD
(transformers mamba2_chunk_scan evaluated in fp64) within 1e-8 relative."""
import pytest
import torch

ma = pytest.importorskip("cassq.model.mamba2_adapter")


@pytest.fixture(scope="module")
def captured():
    try:
        m = ma.load_model("130m")
    except Exception as e:  # network / hub problems are reported, not hidden
        pytest.fail(f"could not load Mamba2-130m: {e}")
    torch.manual_seed(0)
    ids = torch.randint(0, m.config.vocab_size, (1, 300))
    st = {}
    with ma.capture_scans(st), torch.no_grad():
        m(ids)
    return st


@pytest.mark.parametrize("layer", [0, 5, 11, 17, 23])
def test_M14_parity(captured, layer):
    c = captured[layer]; mod = c["module"]
    xs, Bs, Cs, dt, A, D = ma.ssm_inputs(mod, c["x"], c["B"], c["C"], c["dt_raw"])
    y_ref, fs_ref = ma.framework_reference(mod, c["x"], c["B"], c["C"], c["dt_raw"])
    T, H, P = xs.shape
    y_ref = y_ref.reshape(T, H, P)
    y_seq, h = ma.exact_recurrence(xs, Bs, Cs, dt, A, D)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(y_seq, y_ref) < 1e-8 and rel(h, fs_ref) < 1e-8
    for chunk in (37, 64, 256):          # our SSD with exact boundaries, odd chunk sizes
        y_ssd, _ = ma.ssd_forward(xs, Bs, Cs, dt, A, D, chunk)
        assert rel(y_ssd, y_ref) < 1e-8
    # affine leaves (scalar-decay algebra) reproduce the final state
    from cassq.model.affine_summary import ScalarDecayAlgebra
    from cassq.bounds.state_bounds import exact_states
    lv = ma.chunk_leaves(xs, Bs, dt, A, 64)
    st = exact_states(ScalarDecayAlgebra(), lv)
    assert rel(st[-1].reshape(H, P, -1), fs_ref) < 1e-8
