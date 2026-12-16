"""M12 continuous allocator (T4): KKT closed form vs trusted convex solver."""
import numpy as np
import pytest
from cassq.quant.bit_allocator import allocate_multi_cvxpy, allocate_multi_scipy, allocate_single, kkt_residual


@pytest.mark.parametrize("seed", range(10))
def test_M12_single_constraint(seed):
    g = np.random.default_rng(seed)
    G = g.integers(2, 12)
    a = 10 ** g.uniform(-3, 2, G); n = g.uniform(0.5, 4, G)
    eps = float(np.sum(a * 2.0 ** -8) * g.uniform(0.05, 3))
    b, lam = allocate_single(a, n, eps, 2, 16)
    assert np.sum(a * 2.0 ** -b) <= eps * (1 + 1e-9)
    assert kkt_residual(b, a, n, eps, lam, 2, 16) < 1e-6
    bc, vc = allocate_multi_cvxpy(a[None], n, eps, 2, 16)
    assert abs(n @ b - vc) <= 1e-5 * max(1, abs(vc))


@pytest.mark.parametrize("seed", range(6))
def test_M12_multi_topology(seed):
    g = np.random.default_rng(100 + seed)
    K, G = 4, 7
    A = 10 ** g.uniform(-2, 1, (K, G)); n = g.uniform(0.5, 3, G)
    eps = float(np.max(A @ np.full(G, 2.0 ** -6)))
    bc, vc = allocate_multi_cvxpy(A, n, eps)
    assert np.all(A @ np.exp2(-bc) <= eps * (1 + 1e-6))
    bs, vs = allocate_multi_scipy(A, n, eps, x0=bc + 0.3)
    assert np.all(A @ np.exp2(-bs) <= eps * (1 + 1e-6))
    assert abs(vs - vc) <= 1e-4 * max(1, vc)
    # max constraint >= each single constraint optimum (relaxation check)
    for k in range(K):
        b1, _ = allocate_single(A[k], n, eps)
        assert n @ b1 <= vc + 1e-6


def test_M12_infeasible():
    with pytest.raises(ValueError):
        allocate_single(np.array([1.0, 1.0]), np.ones(2), 1e-9, 2, 16)
