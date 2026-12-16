import numpy as np
from cassq_reference import (
    AffineSummary, compose, build_balanced_tree, all_nodes,
    verify_node_decomposition, allocate_continuous_bits,
    exhaustive_integer_allocation
)


def test_affine_associativity_and_order():
    rng = np.random.default_rng(7)
    maps = []
    for _ in range(3):
        maps.append(AffineSummary(
            A=rng.normal(size=(3, 3)),
            b=rng.normal(size=3)
        ))
    left = compose(compose(maps[0], maps[1]), maps[2])
    right = compose(maps[0], compose(maps[1], maps[2]))
    assert np.allclose(left.A, right.A, atol=1e-10, rtol=1e-10)
    assert np.allclose(left.b, right.b, atol=1e-10, rtol=1e-10)


def test_node_defect_decomposition():
    rng = np.random.default_rng(11)
    n_tokens, dim = 8, 3
    leaves = [
        AffineSummary(A=0.8*np.eye(dim) + 0.01*rng.normal(size=(dim, dim)),
                      b=0.1*rng.normal(size=dim))
        for _ in range(n_tokens)
    ]
    tree = build_balanced_tree(n_tokens)
    residuals = {}
    for node in all_nodes(tree):
        residuals[id(node)] = (
            1e-4*rng.normal(size=(dim, dim)),
            1e-4*rng.normal(size=dim)
        )
    h0 = rng.normal(size=dim)
    actual, predicted, terms = verify_node_decomposition(
        leaves, h0, tree, residuals
    )
    assert np.allclose(actual, predicted, atol=1e-10, rtol=1e-10)


def test_continuous_allocator_feasibility():
    a = np.array([1.0, 2.0, 0.5, 4.0])
    costs = np.array([1.0, 2.0, 1.0, 3.0])
    bits = allocate_continuous_bits(a, costs, target=0.08)
    assert np.sum(a * 2.0**(-bits)) <= 0.08 * (1 + 1e-7)
    assert np.all(bits >= 2.0) and np.all(bits <= 16.0)


def test_integer_oracle():
    a = np.array([1.0, 2.0, 0.5])
    costs = np.array([1.0, 1.0, 2.0])
    best = exhaustive_integer_allocation(
        a, costs, target=0.12, bit_choices=(2, 4, 8, 16)
    )
    assert best is not None
    assert best[1] <= 0.12


def _build_left_tree(n, start=0):
    from cassq_reference import Node
    if n == 1:
        return Node(start=start, end=start)
    left = _build_left_tree(n-1, start)
    right = Node(start=start+n-1, end=start+n-1)
    return Node(start=start, end=start+n-1, left=left, right=right)


def _build_right_tree(n, start=0):
    from cassq_reference import Node
    if n == 1:
        return Node(start=start, end=start)
    left = Node(start=start, end=start)
    right = _build_right_tree(n-1, start+1)
    return Node(start=start, end=start+n-1, left=left, right=right)


def _zero_residuals(tree, dim):
    return {
        id(node): (np.zeros((dim, dim)), np.zeros(dim))
        for node in all_nodes(tree)
    }


def test_noncommutativity():
    f1 = AffineSummary(A=np.array([[0.5]]), b=np.array([1.0]))
    f2 = AffineSummary(A=np.array([[0.8]]), b=np.array([-0.2]))
    a = compose(f1, f2)
    b = compose(f2, f1)
    assert not np.allclose(a.b, b.b)


def test_suffix_gain_single_leaf():
    from cassq_reference import verify_node_decomposition
    leaves = [
        AffineSummary(A=np.array([[a]]), b=np.array([0.0]))
        for a in [0.5, 0.6, 0.7, 0.8]
    ]
    tree = build_balanced_tree(4)
    residuals = _zero_residuals(tree, 1)
    first_leaf = next(n for n in all_nodes(tree) if n.is_leaf and n.start == 0)
    residuals[id(first_leaf)] = (np.zeros((1, 1)), np.array([1.0]))
    h0 = np.array([0.0])
    actual, predicted, terms = verify_node_decomposition(
        leaves, h0, tree, residuals
    )
    leaf_term = next(term for term in terms if term[0] is first_leaf)
    expected_suffix = 0.6 * 0.7 * 0.8
    assert np.allclose(leaf_term[2], np.array([[expected_suffix]]), atol=1e-12)
    assert np.allclose(actual[0], expected_suffix, atol=1e-12)


def test_balanced_tree_bound():
    from cassq_reference import verify_node_decomposition
    n, rho, eps = 16, 0.8, 1e-5
    leaves = [
        AffineSummary(A=np.array([[rho]]), b=np.array([0.0]))
        for _ in range(n)
    ]
    tree = build_balanced_tree(n)
    residuals = {
        id(node): (np.zeros((1, 1)), np.array([eps]))
        for node in all_nodes(tree)
    }
    actual, predicted, terms = verify_node_decomposition(
        leaves, np.array([0.0]), tree, residuals
    )
    depth = int(np.log2(n))
    bound = eps * (depth + 1) * sum(rho**k for k in range(n))
    assert abs(actual[0]) <= bound * (1 + 1e-10)


def test_near_unit_decay_weakens_bound():
    n, eps, depth = 2048, 1e-6, 11
    def bound(rho):
        return eps * (depth + 1) * sum(rho**k for k in range(n))
    assert bound(1.0) > bound(0.9999)
    assert bound(0.9999) > bound(0.9)


def test_quantizer_half_step_and_clipping():
    delta = 0.1
    xs = np.linspace(-1.0, 1.0, 20001)
    rounded = np.round(xs / delta) * delta
    assert np.max(np.abs(rounded - xs)) <= delta / 2 + 1e-12
    x_outside = 1.2
    clipped = np.clip(x_outside, -1.0, 1.0)
    clipping_error = abs(clipped - x_outside)
    assert clipping_error > delta / 2
    # A half-step-only certificate must reject this out-of-range case.


def test_left_right_balanced_topology_decomposition():
    from cassq_reference import verify_node_decomposition
    rng = np.random.default_rng(19)
    n, dim = 8, 2
    leaves = [
        AffineSummary(A=0.7*np.eye(dim) + 0.01*rng.normal(size=(dim, dim)),
                      b=0.1*rng.normal(size=dim))
        for _ in range(n)
    ]
    h0 = rng.normal(size=dim)
    for tree in (build_balanced_tree(n), _build_left_tree(n), _build_right_tree(n)):
        residuals = {
            id(node): (
                1e-5*rng.normal(size=(dim, dim)),
                1e-5*rng.normal(size=dim)
            )
            for node in all_nodes(tree)
        }
        actual, predicted, terms = verify_node_decomposition(
            leaves, h0, tree, residuals
        )
        assert np.allclose(actual, predicted, atol=1e-9, rtol=1e-9)


def test_prefill_decode_discrepancy_triangle_bound():
    from cassq_reference import (
        verify_node_decomposition, exact_prefix_states,
        certified_error_bound
    )
    rng = np.random.default_rng(23)
    n, dim = 8, 2
    leaves = [
        AffineSummary(A=0.75*np.eye(dim) + 0.005*rng.normal(size=(dim, dim)),
                      b=0.05*rng.normal(size=dim))
        for _ in range(n)
    ]
    h0 = rng.normal(size=dim)
    tree_p = build_balanced_tree(n)
    tree_d = _build_left_tree(n)

    def run(tree, scale):
        residuals = {
            id(node): (
                scale*1e-5*rng.normal(size=(dim, dim)),
                scale*1e-5*rng.normal(size=dim)
            )
            for node in all_nodes(tree)
        }
        actual, predicted, terms = verify_node_decomposition(
            leaves, h0, tree, residuals
        )
        prefix = exact_prefix_states(leaves, h0)
        state_bounds = {id(node): np.linalg.norm(prefix[node.start]) for node in all_nodes(tree)}
        A_bounds = {id(node): np.linalg.norm(residuals[id(node)][0], 2) for node in all_nodes(tree)}
        b_bounds = {id(node): np.linalg.norm(residuals[id(node)][1]) for node in all_nodes(tree)}
        bound = certified_error_bound(terms, state_bounds, A_bounds, b_bounds)
        return actual, bound

    err_p, bound_p = run(tree_p, 1.0)
    err_d, bound_d = run(tree_d, 1.5)
    # Both are measured relative to the same exact full-precision final state.
    discrepancy = np.linalg.norm(err_p - err_d)
    assert discrepancy <= bound_p + bound_d + 1e-10
