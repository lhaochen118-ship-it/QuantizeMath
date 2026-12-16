"""Discrete hardware bit allocation: exact branch-and-bound + exhaustive oracle.

min sum_g n_g b_g  s.t. for all k: sum_g A[k,g] 2^{-b_g} <= eps,
b_g in a finite set of hardware choices.

Branch-and-bound (exact):
  * feasibility prune: partial error + sum_{remaining} A[k,g] 2^{-max choice}
    > eps for some k  ->  no completion is feasible;
  * cost prune: partial cost + LB(remaining) >= incumbent, where LB is the
    max over k of the continuous single-constraint optimum on the remaining
    groups with the residual budget, over the box [min choice, max choice]
    (a relaxation of the discrete problem, hence a valid lower bound).
"""
import itertools

import numpy as np

from .bit_allocator import allocate_single


def exhaustive(A, n, eps, choices):
    A = np.atleast_2d(np.asarray(A, float)); n = np.asarray(n, float)
    best = None
    for bits in itertools.product(choices, repeat=A.shape[1]):
        b = np.asarray(bits, float)
        if np.all(A @ np.exp2(-b) <= eps * (1 + 1e-12)):
            c = float(n @ b)
            if best is None or c < best[0] - 1e-12:
                best = (c, bits)
    return best


def _lb(A, n, eps_res, idx, cmin, cmax):
    if not idx:
        return 0.0
    lb = float(np.sum(n[idx]) * cmin)
    for k in range(A.shape[0]):
        a = A[k, idx]
        if eps_res[k] <= 0:
            return np.inf
        try:
            b, _ = allocate_single(a, n[idx], eps_res[k], cmin, cmax)
        except ValueError:
            return np.inf
        lb = max(lb, float(n[idx] @ b))
    return lb


def branch_and_bound(A, n, eps, choices):
    A = np.atleast_2d(np.asarray(A, float)); n = np.asarray(n, float)
    ch = sorted(choices)
    cmin, cmax = float(ch[0]), float(ch[-1])
    G = A.shape[1]
    order = list(np.argsort(-(A.sum(0) / n)))      # most error-sensitive first
    best = [np.inf, None]
    nodes = [0]

    def rec(pos, cost, err, assign):
        nodes[0] += 1
        rem = order[pos:]
        tail = A[:, rem] @ np.full(len(rem), 2.0 ** -cmax) if rem else np.zeros(A.shape[0])
        if np.any(err + tail > eps * (1 + 1e-12)):
            return
        if cost + _lb(A, n, eps - err, rem, cmin, cmax) >= best[0] - 1e-9:
            return
        if pos == G:
            best[0], best[1] = cost, dict(assign)
            return
        g = order[pos]
        for c in ch:                                 # cheap choices first
            assign[g] = c
            rec(pos + 1, cost + n[g] * c, err + A[:, g] * 2.0 ** -c, assign)
            del assign[g]

    rec(0, 0.0, np.zeros(A.shape[0]), {})
    if best[1] is None:
        return None
    return best[0], tuple(best[1][g] for g in range(G)), nodes[0]
