"""M07 local quantizer defects (exhaustive grids) and M08 clipping/overflow."""
import numpy as np
import pytest
import torch
from cassq.quant.summary_quantizer import CertificateFailure, FloatQuantizer, IntQuantizer
from cassq.quant.scales import qmax


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("mode", ["rn", "sr"])
def test_M07_int_grid(bits, mode):
    qm = qmax(bits)
    s = 0.37
    # every grid point, every half point and random points, scale fixed by an absmax entry
    pts = np.concatenate([np.arange(-qm, qm + 1) * s, (np.arange(-qm, qm) + 0.5) * s,
                          np.random.default_rng(0).uniform(-qm * s, qm * s, 500)])
    x = torch.tensor(np.concatenate([[qm * s], pts]), dtype=torch.float64)
    n = (len(x) // 8) * 8
    x = x[:n].reshape(1, n)
    q = IntQuantizer(bits, 8, mode, generator=torch.Generator().manual_seed(1))
    for _ in range(5):
        r = q(x)
        rows = x.reshape(1, -1, 8)
        sc = rows.abs().amax(-1) / qm
        step = (0.5 if mode == "rn" else 1.0) * sc * (1 + 2 ** -23) * (1 + 1e-12)
        err = (r.value - x).reshape(1, -1, 8).abs()
        assert bool((err <= step[..., None]).all())
        assert float((r.value - x).norm()) <= float(r.bound[0]) * (1 + 1e-12)


def test_M07_sr_unbiased():
    x = torch.full((1, 8), 0.3, dtype=torch.float64); x[0, 0] = 1.0
    q = IntQuantizer(2, 8, "sr", generator=torch.Generator().manual_seed(0))
    m = torch.stack([q(x).value for _ in range(20000)]).mean(0)
    assert float((m - x).abs().max()) < 0.02


@pytest.mark.parametrize("fmt", ["fp32", "bf16", "fp16"])
def test_M07_float(fmt):
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(1, 2000, generator=g, dtype=torch.float64) * 10.0 ** torch.randint(-8, 4, (1, 2000), generator=g),
                   torch.tensor([[1e-30, -3e-8, 6e-6, 1e-40]], dtype=torch.float64)], 1)
    if fmt == "fp16":
        x = x.clamp(-6e4, 6e4)
    r = FloatQuantizer(fmt)(x)
    assert float((r.value - x).norm()) <= float(r.bound[0])


def test_M08_clipping_fail_closed():
    x = torch.tensor([[0.1, 0.2, 5.0, -0.3]], dtype=torch.float64)
    q = IntQuantizer(4, 4, "rn", static_scale=torch.tensor(0.05))
    with pytest.raises(CertificateFailure):
        q(x)
    q2 = IntQuantizer(4, 4, "rn", static_scale=torch.tensor(0.05), include_clipping=True)
    r = q2(x)
    assert float((r.value - x).norm()) <= float(r.bound[0])
    with pytest.raises(CertificateFailure):
        FloatQuantizer("fp16")(torch.tensor([[7e4, 1.0]], dtype=torch.float64))
    # both ends saturate
    y = torch.tensor([[9.0, -9.0, 0.0, 0.01]], dtype=torch.float64)
    r = IntQuantizer(3, 4, "rn", static_scale=torch.tensor(1.0), include_clipping=True)(y)
    assert float((r.value - y).norm()) <= float(r.bound[0])
