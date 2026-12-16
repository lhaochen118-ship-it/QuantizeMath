"""
Small FP64 reference scaffold for CASS-Q.
Not a production kernel. Requires numpy.
"""
from dataclasses import dataclass
from typing import Optional, List
import numpy as np


@dataclass
class AffineSummary:
    A: np.ndarray
    b: np.ndarray


@dataclass
class Node:
    start: int
    end: int
    left: Optional["Node"] = None
    right: Optional["Node"] = None
    EA: Optional[np.ndarray] = None
    eb: Optional[np.ndarray] = None
    approx: Optional[AffineSummary] = None

    @property
    def is_leaf(self):
        return self.left is None and self.right is None


def compose(left: AffineSummary, right: AffineSummary) -> AffineSummary:
    """Apply left interval first, then right interval."""
    return AffineSummary(
        A=right.A @ left.A,
        b=right.A @ left.b + right.b,
    )


def apply(summary: AffineSummary, h: np.ndarray) -> np.ndarray:
    return summary.A @ h + summary.b


def build_balanced_tree(n: int, start: int = 0) -> Node:
    if n <= 0:
        raise ValueError("n must be positive")
    if n == 1:
        return Node(start=start, end=start)
    left_n = n // 2
    right_n = n - left_n
    left = build_balanced_tree(left_n, start)
    right = build_balanced_tree(right_n, start + left_n)
    return Node(start=start, end=start+n-1, left=left, right=right)


def all_nodes(node: Node) -> List[Node]:
    out = [node]
    if not node.is_leaf:
        out.extend(all_nodes(node.left))
        out.extend(all_nodes(node.right))
    return out


def exact_prefix_states(leaves: List[AffineSummary], h0: np.ndarray):
    states = [h0.copy()]
    h = h0.copy()
    for leaf in leaves:
        h = apply(leaf, h)
        states.append(h.copy())
    return states


def evaluate_quantized_tree(node: Node, leaves: List[AffineSummary],
                            residuals: dict) -> AffineSummary:
    """
    residuals[node_id] = (EA, eb); node_id is Python id(node).
    Every node, including leaves, receives a local affine residual.
    """
    if node.is_leaf:
        base = leaves[node.start]
    else:
        left = evaluate_quantized_tree(node.left, leaves, residuals)
        right = evaluate_quantized_tree(node.right, leaves, residuals)
        base = compose(left, right)

    EA, eb = residuals[id(node)]
    node.approx = AffineSummary(A=base.A + EA, b=base.b + eb)
    return node.approx


def node_decomposition(node: Node, suffix: np.ndarray,
                       prefix_states: list, out: list):
    """
    Collect exact node contributions:
       S_v @ (E_v @ h_{start-1} + e_v)
    where suffix S_v is the product of approximate right siblings.
    """
    EA = node.EA
    eb = node.eb
    h_in = prefix_states[node.start]
    contribution = suffix @ (EA @ h_in + eb)
    out.append((node, contribution, suffix.copy()))

    if not node.is_leaf:
        # A defect in the left child is propagated through the
        # approximate transition of the right sibling.
        left_suffix = suffix @ node.right.approx.A
        node_decomposition(node.left, left_suffix, prefix_states, out)
        node_decomposition(node.right, suffix, prefix_states, out)


def verify_node_decomposition(leaves, h0, tree, residuals, atol=1e-10):
    # Store residuals on nodes for the decomposition walk.
    for node in all_nodes(tree):
        EA, eb = residuals[id(node)]
        node.EA, node.eb = EA, eb

    approx_root = evaluate_quantized_tree(tree, leaves, residuals)
    exact_root = leaves[0]
    for leaf in leaves[1:]:
        exact_root = compose(exact_root, leaf)

    actual = apply(approx_root, h0) - apply(exact_root, h0)
    prefix = exact_prefix_states(leaves, h0)
    terms = []
    node_decomposition(tree, np.eye(h0.size), prefix, terms)
    predicted = sum((term[1] for term in terms), np.zeros_like(h0))
    if not np.allclose(actual, predicted, atol=atol, rtol=atol):
        raise AssertionError(
            f"decomposition mismatch: actual={actual}, predicted={predicted}"
        )
    return actual, predicted, terms


def certified_error_bound(terms, state_bounds: dict,
                           matrix_error_bounds: dict,
                           vector_error_bounds: dict):
    """
    state_bounds[id(node)] >= ||exact incoming state||.
    matrix_error_bounds[id(node)] >= ||E_v||_2.
    vector_error_bounds[id(node)] >= ||e_v||_2.
    """
    total = 0.0
    for node, _, suffix in terms:
        sid = id(node)
        kappa = np.linalg.norm(suffix, 2)
        local = (
            matrix_error_bounds[sid] * state_bounds[sid]
            + vector_error_bounds[sid]
        )
        total += kappa * local
    return float(total)


def allocate_continuous_bits(coefficients, costs, target,
                             b_min=2.0, b_max=16.0,
                             tol=1e-10, max_iter=300):
    """
    Minimize sum_i costs[i] * b_i
    subject to sum_i coefficients[i] * 2**(-b_i) <= target.
    coefficients and costs must be strictly positive.
    """
    a = np.asarray(coefficients, dtype=np.float64)
    n = np.asarray(costs, dtype=np.float64)
    if np.any(a <= 0) or np.any(n <= 0):
        raise ValueError("coefficients and costs must be positive")
    if target <= 0:
        raise ValueError("target must be positive")

    def bits(lam):
        raw = np.log2(np.maximum(lam * np.log(2.0) * a / n, 1e-300))
        return np.clip(raw, b_min, b_max)

    def err(lam):
        b = bits(lam)
        return float(np.sum(a * np.exp2(-b)))

    if err(0.0) <= target:
        return np.full_like(a, b_min)
    if err(1e300) > target:
        raise ValueError("target infeasible under b_max")

    lo, hi = 0.0, 1.0
    while err(hi) > target:
        hi *= 2.0
        if hi > 1e300:
            raise ValueError("failed to bracket dual variable")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if err(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, hi):
            break
    result = bits(hi)
    if err(hi) > target * (1 + 1e-8):
        raise AssertionError("allocator returned infeasible point")
    return result


def exhaustive_integer_allocation(coefficients, costs, target,
                                  bit_choices=(2, 4, 8, 16)):
    """Exact brute-force oracle for small group counts only."""
    import itertools
    a = np.asarray(coefficients, dtype=np.float64)
    n = np.asarray(costs, dtype=np.float64)
    best = None
    for bits in itertools.product(bit_choices, repeat=len(a)):
        bits_arr = np.asarray(bits, dtype=np.float64)
        error = float(np.sum(a * np.exp2(-bits_arr)))
        memory = float(np.dot(n, bits_arr))
        if error <= target and (best is None or memory < best[0]):
            best = (memory, error, bits)
    return best
