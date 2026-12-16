"""Shared helpers for the CASS-Q tests."""
import torch

from cassq.quant.summary_quantizer import QResult


class Inject:
    """Quantizer stand-in that adds a fixed residual r (exact, for T1 tests)."""
    name = "inject"

    def __init__(self, r):
        self.r = r

    def __call__(self, x):
        flat = self.r.reshape(self.r.shape[0], -1)
        if self.r.dim() == 3:   # matrix residual: spectral-norm bound
            bound = torch.linalg.matrix_norm(self.r, ord=2) * (1 + 1e-12)
        else:
            bound = torch.linalg.vector_norm(flat, dim=-1) * (1 + 1e-12)
        return QResult(x + self.r, bound)


def rel(a, b):
    return float((a - b).norm() / max(float(b.norm()), 1e-300))
