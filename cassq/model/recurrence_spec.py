"""Synthetic affine recurrences, including the adversarial families required
by the specification. Every generator returns leaves (Summary with leading
leaf dimension) whose leaf 0 is an init leaf (A = 0, b = h0)."""
import numpy as np
import torch

from .affine_summary import DT, Summary

SCALAR_FAMILIES = ("random", "zero", "strong", "alternating", "near_unit",
                   "unit", "large_write_small_decay", "small_write_near_unit")
MATRIX_FAMILIES = ("contractive", "nonnormal", "random")


def scalar_family(name, T, H, d, seed=0, h0_scale=1.0, rho=0.9999):
    g = np.random.default_rng(seed)
    if name == "random":
        a = g.uniform(0.3, 0.999, (T, H)); w = 1.0
    elif name == "zero":
        a = np.where(g.random((T, H)) < 0.5, 0.0, 1e-12); w = 1.0
    elif name == "strong":
        a = np.full((T, H), 0.05); w = 1.0
    elif name == "alternating":
        a = np.where(np.arange(T)[:, None] % 2 == 0, 0.999, 0.02) * np.ones((T, H)); w = 1.0
    elif name == "near_unit":
        a = np.full((T, H), rho); w = 1.0
    elif name == "unit":
        a = np.ones((T, H)); w = 1.0
    elif name == "large_write_small_decay":
        a = g.uniform(0.0, 0.1, (T, H)); w = 100.0
    elif name == "small_write_near_unit":
        a = 1 - g.uniform(0, 1e-3, (T, H)); w = 1e-3
    else:
        raise ValueError(name)
    b = w * g.standard_normal((T, H, d))           # signed writes
    A = torch.tensor(a, dtype=DT)
    B = torch.tensor(b, dtype=DT)
    h0 = h0_scale * torch.tensor(g.standard_normal((H, d)), dtype=DT)
    A = torch.cat([torch.zeros(1, H, dtype=DT), A])
    B = torch.cat([h0[None], B])
    return Summary(A, B)


def matrix_family(name, T, H, n, seed=0, rho=0.9):
    g = np.random.default_rng(seed)
    As = np.zeros((T, H, n, n))
    for t in range(T):
        for h in range(H):
            if name == "contractive":
                Q, _ = np.linalg.qr(g.standard_normal((n, n)))
                As[t, h] = rho * Q
            elif name == "nonnormal":
                J = np.diag(np.full(n, rho)) + np.diag(np.full(n - 1, 5.0), 1)
                Q, _ = np.linalg.qr(g.standard_normal((n, n)))
                As[t, h] = Q @ J @ Q.T                   # ||A|| >> spectral radius
            elif name == "random":
                As[t, h] = g.standard_normal((n, n)) / np.sqrt(n)
            else:
                raise ValueError(name)
    b = g.standard_normal((T, H, n))
    h0 = g.standard_normal((H, n))
    A = torch.cat([torch.zeros(1, H, n, n, dtype=DT), torch.tensor(As, dtype=DT)])
    B = torch.cat([torch.tensor(h0, dtype=DT)[None], torch.tensor(b, dtype=DT)])
    return Summary(A, B)
