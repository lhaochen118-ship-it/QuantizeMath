"""M01 associativity, M02 noncommutativity (T0, classical)."""
import torch
from cassq.model.affine_summary import MatrixAlgebra, ScalarDecayAlgebra, Summary
from helpers import rel


def _maps(seed, n=4, H=3):
    g = torch.Generator().manual_seed(seed)
    return [Summary(torch.randn(H, n, n, generator=g, dtype=torch.float64),
                    torch.randn(H, n, generator=g, dtype=torch.float64)) for _ in range(3)]


def test_M01_associativity():
    alg = MatrixAlgebra()
    for seed in range(20):
        S1, S2, S3 = _maps(seed)
        L = alg.compose(alg.compose(S1, S2), S3)
        R = alg.compose(S1, alg.compose(S2, S3))
        assert rel(L.A, R.A) < 1e-10 and rel(L.b, R.b) < 1e-10
    alg = ScalarDecayAlgebra()
    g = torch.Generator().manual_seed(1)
    S = [Summary(torch.rand(5, generator=g, dtype=torch.float64), torch.randn(5, 7, generator=g, dtype=torch.float64)) for _ in range(3)]
    L = alg.compose(alg.compose(S[0], S[1]), S[2]); R = alg.compose(S[0], alg.compose(S[1], S[2]))
    assert rel(L.A, R.A) < 1e-12 and rel(L.b, R.b) < 1e-12


def test_M02_noncommutativity():
    alg = MatrixAlgebra()
    S1, S2, _ = _maps(3)
    a, b = alg.compose(S1, S2), alg.compose(S2, S1)
    assert rel(a.b, b.b) > 1e-3 and rel(a.A, b.A) > 1e-3
    # temporal order: compose(L, R) applies L first
    h = torch.randn(3, 4, dtype=torch.float64)
    assert rel(alg.apply(a, h), alg.apply(S2, alg.apply(S1, h))) < 1e-12
    # scalar algebra: A commutes but the affine maps do not
    s = ScalarDecayAlgebra()
    P = Summary(torch.tensor([0.5]), torch.tensor([[1.0]])); Q = Summary(torch.tensor([0.2]), torch.tensor([[3.0]]))
    assert float((s.compose(P, Q).b - s.compose(Q, P).b).abs()) > 0.1
