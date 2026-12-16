"""Certified bounds H_k >= ||h_k|| on the exact states.

h_k = A_k h_{k-1} + b_k with h_{-1} = 0 (an initial state is an init leaf
A = 0, b = h_0). Triangle inequality gives H_k = ||A_k||_2 H_{k-1} + ||b_k||;
the recursion is evaluated in fp64 and inflated by (1 + 8u) per step,
which dominates the relative rounding error of two operations.
Only exact (full-precision) leaf maps are used; no exact state is needed.
"""
import torch

from ..model.affine_summary import U64


def exact_state_bounds(alg, leaves) -> torch.Tensor:
    L = leaves.A.shape[0]
    H = leaves.A.shape[1]
    out = torch.zeros(L, H, dtype=torch.float64)
    prev = torch.zeros(H, dtype=torch.float64)
    for k in range(L):
        cur = alg.a_norm(leaves.A[k]) * prev + alg.b_norm(leaves.b[k])
        cur = cur * (1 + 8 * U64) * (1 + 1e-12)  # 1e-12 covers ||A||_2 solver error
        out[k] = cur
        prev = cur
    return out


def incoming_bound(Hs: torch.Tensor, l: int) -> torch.Tensor:
    """Bound on the exact state entering a node starting at leaf l."""
    if l == 0:
        return torch.zeros(Hs.shape[1], dtype=torch.float64)
    return Hs[l - 1]


def exact_states(alg, leaves) -> torch.Tensor:
    """fp64 reference states s_k (shadow mode only, never in a certificate)."""
    L = leaves.A.shape[0]
    h = torch.zeros_like(leaves.b[0])
    out = []
    from ..model.affine_summary import Summary
    for k in range(L):
        h = alg.apply(Summary(leaves.A[k], leaves.b[k]), h)
        out.append(h)
    return torch.stack(out)
