"""Suffix operators S_v and gains kappa_v = ||S_v||_2.

S_v is the product of the *implemented* (approximate) right-sibling
transition matrices on the path from v to the output node, in temporal
order: S_v = A_{s_k} ... A_{s_1}, s_1 the closest sibling.
"""
import torch

from ..model.affine_summary import gamma


def suffix_operator(alg, vals, sibs, like_A):
    S = None
    for s in sibs:
        S = vals[s].A if S is None else alg.a_mul(vals[s].A, S)
    return S


def suffix_gain(alg, vals, sibs, H: int) -> torch.Tensor:
    """Certified upper bound on ||S_v||_2 computed in fp64.

    Scalar algebra: |prod a| computed with k-1 multiplications, inflated by
    (1+gamma_k). Matrix algebra: ||fl(product)||_2 plus the product rounding
    bound gamma_{n k} prod ||A||_F (Higham Lemma 3.6 style), inflated.
    """
    if not sibs:
        return torch.ones(H, dtype=torch.float64)
    S = suffix_operator(alg, vals, sibs, None)
    k = len(sibs)
    if S.dim() == 1:
        return S.abs() * (1 + gamma(k + 1))
    n = S.shape[-1]
    prod_f = torch.ones(H, dtype=torch.float64)
    for s in sibs:
        prod_f = prod_f * torch.linalg.matrix_norm(vals[s].A, ord="fro")
    return (torch.linalg.matrix_norm(S, ord=2) * (1 + 1e-12)
            + gamma(n * k + 1) * prod_f)


def walk(dag, alg, vals, out):
    """DFS over the output tree carrying S_v incrementally.

    Yields (v, S_v or None, k = #siblings, prod_F) where prod_F is the product
    of Frobenius norms of the siblings (matrix algebra rounding term)."""
    stack = [(out, None, 0, None)]
    while stack:
        v, S, k, pf = stack.pop()
        yield v, S, k, pf
        nd = dag.nodes[v]
        if not nd.is_leaf:
            AR = vals[nd.right].A
            S_l = AR if S is None else alg.a_mul(S, AR)
            if AR.dim() == 3:
                f = torch.linalg.matrix_norm(AR, ord="fro")
                pf_l = f if pf is None else pf * f
            else:
                pf_l = None
            stack.append((nd.right, S, k, pf))
            stack.append((nd.left, S_l, k + 1, pf_l))


def gain_from(S, k, pf, H):
    """Certified bound on ||S||_2 from the carried product (see suffix_gain)."""
    if S is None:
        return torch.ones(H, dtype=torch.float64)
    if S.dim() == 1:
        return S.abs() * (1 + gamma(k + 1))
    n = S.shape[-1]
    return torch.linalg.matrix_norm(S, ord=2) * (1 + 1e-12) + gamma(n * k + 1) * pf
