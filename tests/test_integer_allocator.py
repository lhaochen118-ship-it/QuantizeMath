"""M13 integer allocator: branch-and-bound equals exhaustive enumeration."""
import numpy as np
import pytest
from cassq.quant.integer_allocator import branch_and_bound, exhaustive


@pytest.mark.parametrize("seed", range(25))
def test_M13_bnb_vs_exhaustive(seed):
    g = np.random.default_rng(seed)
    G = int(g.integers(2, 9)); K = int(g.integers(1, 4))
    A = 10 ** g.uniform(-2, 1, (K, G)); n = g.integers(1, 6, G).astype(float)
    choices = (2, 3, 4, 6, 8)
    eps = float(np.max(A @ np.full(G, 2.0 ** -g.uniform(3, 7))))
    ex = exhaustive(A, n, eps, choices)
    bb = branch_and_bound(A, n, eps, choices)
    if ex is None:
        assert bb is None
    else:
        assert bb is not None and abs(bb[0] - ex[0]) < 1e-9
        b = np.array(bb[1], float)
        assert np.all(A @ np.exp2(-b) <= eps * (1 + 1e-12))


def test_M13_infeasible():
    A = np.ones((1, 3)); n = np.ones(3)
    assert exhaustive(A, n, 1e-6, (2, 4)) is None and branch_and_bound(A, n, 1e-6, (2, 4)) is None
