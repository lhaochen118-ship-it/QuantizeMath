"""T5: output (readout) certificates.

For y_t = C_t h_t + d_t with ||C_t||_2 <= c_t and a readout defect bound
eps_readout: ||y^_t - y_t|| <= c_t E_t + eps_readout.

Mamba2: per head the state is a (P x N) matrix and y_t = h_t C_t (C_t in
R^N), so ||Delta y|| <= ||Delta h||_2 ||C_t|| <= ||Delta h||_F ||C_t||.
Within a chunk, a boundary-state error is additionally multiplied by the
intra-chunk decay exp(sum dt A) <= 1.
"""
import torch


def readout_bound(c_norm: torch.Tensor, state_cert: torch.Tensor,
                  eps_readout=0.0, decay=None) -> torch.Tensor:
    b = c_norm * state_cert
    if decay is not None:
        b = b * decay
    return b + eps_readout


def sequence_norm_bound(per_token: torch.Tensor) -> torch.Tensor:
    """Sequence-level 2-norm bound from per-token bounds (dim 0 = tokens)."""
    return torch.sqrt((per_token ** 2).sum(0))
