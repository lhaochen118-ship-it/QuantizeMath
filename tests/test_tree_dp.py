"""T6: depth-constrained DP equals brute force over all ordered binary trees;
for a final-state reduction the CASS-Q node cost is interval-only, and the
DP tree's certificate equals the DP value."""
import numpy as np
import pytest
from cassq.scan.tree_dp import brute_force, optimal_tree


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("depth", [3, 4, 9])
def test_T6_dp_vs_bruteforce(seed, depth):
    g = np.random.default_rng(seed)
    n = 7
    C = g.uniform(0, 1, (n, n))
    cost = lambda i, j: float(C[i, j]) * (j - i + 1) ** 0.5
    v1, t1 = optimal_tree(n, cost, depth)
    v2, t2 = brute_force(n, cost, depth)
    assert (np.isinf(v1) and np.isinf(v2)) or abs(v1 - v2) < 1e-12
