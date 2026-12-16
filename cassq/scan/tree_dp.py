"""T6: depth-constrained optimal ordered binary tree for an additive node cost.

DP[i,j,d] = c(i,j) + min_{i<=k<j} DP[i,k,d-1] + DP[k+1,j,d-1],
DP[i,i,d] = c(i,i) for d >= 0, DP[i,j,0] = inf for i < j.

For a *final-state reduction* the CASS-Q node cost depends only on the node
interval: the right siblings of [i,j] always cover (j, T], so
c(i,j) = kappa_{(j,T]} (eps_A(i,j) H_{i-1} + eps_b(i,j)) (Prop. T6-cost in the
proof ledger). This DP does NOT cover all-prefix scan networks.
"""
import functools
import math


def optimal_tree(n, cost, max_depth):
    @functools.lru_cache(maxsize=None)
    def dp(i, j, d):
        if i == j:
            return cost(i, i), None
        if d == 0:
            return math.inf, None
        best, arg = math.inf, None
        for k in range(i, j):
            v = dp(i, k, d - 1)[0] + dp(k + 1, j, d - 1)[0]
            if v < best:
                best, arg = v, k
        return best + cost(i, j), arg

    def build(i, j, d):
        if i == j:
            return (i,)
        k = dp(i, j, d)[1]
        return (build(i, k, d - 1), build(k + 1, j, d - 1))

    val = dp(0, n - 1, max_depth)[0]
    if math.isinf(val):
        return math.inf, None
    return val, build(0, n - 1, max_depth)


def all_trees(i, j, max_depth):
    if i == j:
        yield (i,)
        return
    if max_depth == 0:
        return
    for k in range(i, j):
        for L in all_trees(i, k, max_depth - 1):
            for R in all_trees(k + 1, j, max_depth - 1):
                yield (L, R)


def tree_cost(t, cost):
    if len(t) == 1:
        return cost(t[0], t[0]), t[0], t[0]
    cl, il, jl = tree_cost(t[0], cost)
    cr, ir, jr = tree_cost(t[1], cost)
    return cl + cr + cost(il, jr), il, jr


def brute_force(n, cost, max_depth):
    best, arg = math.inf, None
    for t in all_trees(0, n - 1, max_depth):
        c = tree_cost(t, cost)[0]
        if c < best:
            best, arg = c, t
    return best, arg


def tree_to_dag(t, n):
    from .scan_dag import ScanDAG
    dag = ScanDAG(n, "dp_tree")
    leaves = [dag.leaf(i) for i in range(n)]

    def rec(x):
        if len(x) == 1:
            return leaves[x[0]]
        return dag.compose(rec(x[0]), rec(x[1]))

    dag.outputs[n - 1] = rec(t)
    dag.validate()
    return dag
