"""Quantizers for summary coefficients, each returning a *certified* local
defect bound computed from quantities known at run time.

IntQuantizer: symmetric per-row integer quantization of b (rows of size g).
    * dynamic (absmax) scale: no clipping by construction;
      RN: |err| <= s/2 per entry; SR: |err| < s per entry, E[err | x] = 0.
    * static (calibrated) scale: entries beyond qmax*s are clipped; the
      quantizer fails closed (CertificateFailure) unless include_clipping,
      in which case the realised clipping excess is added to the bound.
FloatQuantizer: round-to-nearest cast to fp32/bf16/fp16 (or fp64 = identity).
    |fl(x) - x| <= u|x| + eta entrywise (eta = half the smallest subnormal
    spacing); overflow to inf fails closed.
"""
from dataclasses import dataclass
from typing import Optional

import torch

from .scales import DT, FORMATS, absmax_scale, qmax


def realized_norm(val, x):
    """Certified upper bound on ||val - x|| (per head) from the fp64 computation:
    fl(a - b) = (a - b)(1 + d), |d| <= u, and the 2-norm of d terms carries
    relative error <= gamma_{d+2}; (1 + gamma_{d+4}) covers both."""
    flat = (val - x).reshape(x.shape[0], -1)
    k = flat.shape[-1] + 4
    u = 2.0 ** -53
    return torch.linalg.vector_norm(flat, dim=-1) * (1 + k * u / (1 - k * u))


class CertificateFailure(RuntimeError):
    """Raised when a certificate cannot be issued (fail closed)."""


@dataclass
class QResult:
    value: torch.Tensor
    bound: torch.Tensor          # (H,) certified ||defect|| bound (2-norm)
    stochastic: bool = False     # True: defect is conditionally mean-zero
    sr_var: Optional[torch.Tensor] = None   # (H,) sum_i p_i(1-p_i) s_i^2: conditional variance of the SR defect
    sr_max: Optional[torch.Tensor] = None   # (H,) max_i s_i max(p_i, 1-p_i): entrywise range of the SR defect
    realized: Optional[torch.Tensor] = None # (H,) certified bound on the ACTUAL ||q(x) - x|| (run-time computable)


class IntQuantizer:
    def __init__(self, bits: int, group: int, mode: str = "rn",
                 static_scale: Optional[torch.Tensor] = None,
                 include_clipping: bool = False, generator=None):
        assert mode in ("rn", "sr")
        self.bits, self.group, self.mode = bits, group, mode
        self.static_scale = static_scale
        self.include_clipping = include_clipping
        self.gen = generator
        self.name = f"int{bits}_{mode}_g{group}" + ("_static" if static_scale is not None else "")

    def _rows(self, x):
        H, d = x.shape
        if d % self.group:
            raise ValueError("group must divide the summary dimension")
        return x.reshape(H, d // self.group, self.group)

    def __call__(self, x: torch.Tensor) -> QResult:
        xr = self._rows(x)
        qm = qmax(self.bits)
        if self.static_scale is None:
            s = absmax_scale(xr, self.bits)
        else:
            s = self.static_scale.to(DT).expand(xr.shape[:-1])
        s_ = s[..., None]
        safe = torch.where(s_ > 0, s_, torch.ones_like(s_))
        y = xr / safe
        clip_excess = torch.zeros(x.shape[0], dtype=DT)
        if self.static_scale is not None:
            over = (y.abs() > qm)
            if bool(over.any()):
                if not self.include_clipping:
                    raise CertificateFailure("value outside calibrated range (clipping)")
            y_c = y.clamp(-qm, qm)
            clip_excess = torch.linalg.vector_norm(((y - y_c) * s_).reshape(x.shape[0], -1), dim=-1)
            y = y_c
        if self.mode == "rn":
            q = torch.round(y)
            step = 0.5
        else:
            fl = torch.floor(y)
            p = y - fl
            u = torch.rand(y.shape, dtype=DT, generator=self.gen)
            q = fl + (u < p).to(DT)
            step = 1.0
            # predictable (fixed before the draw): per-entry variance and range
            sr_var = (p * (1 - p) * s_ ** 2).reshape(x.shape[0], -1).sum(-1)
            sr_max = (s_ * torch.maximum(p, 1 - p)).reshape(x.shape[0], -1).amax(-1)
        q = q.clamp(-qm, qm)
        val = torch.where(s_ > 0, q * s_, torch.zeros_like(xr)).reshape(x.shape)
        # per-row entrywise bound step*s, norm over all entries
        rb = (step * s) ** 2 * self.group
        bound = torch.sqrt(rb.sum(-1)) + clip_excess
        if self.mode == "rn":
            # fp64 round-off of y = fl(x/s) = (x/s)(1+d): |q s - x| <= s/2 + u|x| entrywise (q*s itself
            # is exact: |q| <= 2^7, s fp32). Plus (1+gamma_{n+4}) for the fp computation of the norms.
            # Audit D8: this u||x|| term was missing before (effect <= 2u*qmax ~ 3e-14 relative).
            k = x.shape[-1] + 4
            uu = 2.0 ** -53
            bound = (bound + uu * torch.linalg.vector_norm(x, dim=-1)) * (1 + k * uu / (1 - k * uu))
        if self.mode == "sr":
            return QResult(val, bound, stochastic=True, sr_var=sr_var, sr_max=sr_max)
        return QResult(val, bound, realized=torch.minimum(bound, realized_norm(val, x)))

    def noise_cap(self, row_absmax_cap: torch.Tensor) -> torch.Tensor:
        """Deterministic cap on ||defect|| given caps on per-row absmax
        (shape (H, rows)); used by the SR concentration certificate."""
        step = 0.5 if self.mode == "rn" else 1.0
        s = row_absmax_cap / qmax(self.bits) * (1 + 2.0 ** -23)
        return torch.sqrt(((step * s) ** 2 * self.group).sum(-1))


class FloatQuantizer:
    def __init__(self, fmt: str):
        self.fmt = fmt
        self.spec = FORMATS[fmt]
        self.name = fmt

    def __call__(self, x: torch.Tensor) -> QResult:
        if self.fmt == "fp64":
            return QResult(x, torch.zeros(x.shape[0], dtype=DT))
        y = x.to(self.spec["dtype"]).to(DT)
        if not bool(torch.isfinite(y).all()):
            raise CertificateFailure(f"overflow in {self.fmt} cast")
        u, eta = self.spec["u"], self.spec["eta"]
        flat = x.reshape(x.shape[0], -1)
        bound = u * torch.linalg.vector_norm(flat, dim=-1) + eta * flat.shape[-1] ** 0.5
        return QResult(y, bound, realized=torch.minimum(bound, realized_norm(y, x)))


class ColIntQuantizer:
    """Integer quantizer with one scale per state COLUMN: the (P, N) state of a
    head is grouped along P (value axis) instead of along N. Same certified
    bound (the 2-norm is permutation invariant)."""

    def __init__(self, bits, N, mode="rn", generator=None):
        self.N, self.mode = N, mode
        self.inner = None
        self.bits, self.gen = bits, generator
        self.name = f"int{bits}_{mode}_col"

    def __call__(self, x):
        H, d = x.shape
        P = d // self.N
        if self.inner is None:
            self.inner = IntQuantizer(self.bits, P, self.mode, generator=self.gen)
        xt = x.reshape(H, P, self.N).transpose(1, 2).reshape(H, d)
        r = self.inner(xt)
        val = r.value.reshape(H, self.N, P).transpose(1, 2).reshape(H, d)
        rl = None if r.realized is None else r.realized
        return QResult(val, r.bound, stochastic=r.stochastic, sr_var=r.sr_var, sr_max=r.sr_max, realized=rl)


class Rank1IntQuantizer:
    """Two-sided (rank-1) scaling of the (P, N) state of each head: divide by
    c_n = sqrt(column absmax over P), quantize rows (groups of g along N) with
    dynamic absmax RN, multiply back. Defect e_pn = (q(y) - y)_pn c_n, so
    |e_pn| <= s_{p,g}/2 * c_n entrywise; the fp64 divide/multiply round-off is
    covered by 5u||x|| and a (1+gamma_{d+8}) factor. Realized defect as usual."""

    def __init__(self, bits, N, group=None, mode="rn"):
        assert mode == "rn", "rank-1 scaling implemented for RN only"
        self.N, self.bits, self.mode = N, bits, mode
        self.group = group or N
        self.name = f"int{bits}_rn_r1" + (f"_g{group}" if group else "")

    def __call__(self, x):
        H, d = x.shape
        P, N, g = d // self.N, self.N, self.group
        h = x.reshape(H, P, N)
        c = h.abs().amax(1, keepdim=True).sqrt()
        c = torch.where(c > 0, c, torch.ones_like(c))
        y = (h / c).reshape(H, P, N // g, g)
        s = absmax_scale(y, self.bits)[..., None]
        safe = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.round(y / safe).clamp(-qmax(self.bits), qmax(self.bits))
        val = (torch.where(s > 0, q * s, torch.zeros_like(y)).reshape(H, P, N) * c).reshape(H, d)
        ent = (0.5 * s.expand_as(y)).reshape(H, P, N) * c
        # e = (q - t) s c + h[(1+d1)(1+d2) - 1] + q s c[(1+d3)(1+d4) - 1] with |q - t| <= 1/2
        # (absmax scale rounded up => no clamping), so |e| <= (s c/2)(1+2u+O(u^2)) + 5u|h| entrywise;
        # (1+gamma_{d+8}) also covers the fp evaluation of both norms (PROOF_LEDGER R2).
        u = 2.0 ** -53
        k = d + 8
        bound = (torch.linalg.vector_norm(ent.reshape(H, -1), dim=-1)
                 + 5 * u * torch.linalg.vector_norm(x, dim=-1)) * (1 + k * u / (1 - k * u))
        return QResult(val, bound, realized=torch.minimum(bound, realized_norm(val, x)))


class Identity:
    name = "none"

    def __call__(self, x):
        return QResult(x, torch.zeros(x.shape[0], dtype=DT))


@dataclass
class NodePolicy:
    """Which quantizers apply to leaves and to compose nodes.

    ``node_b`` may be a callable node -> quantizer for per-node policies
    (used by the bit allocator)."""
    leaf_A: object = None
    leaf_b: object = None
    node_A: object = None
    node_b: object = None

    def get(self, which, node):
        q = getattr(self, which)
        if q is None:
            return Identity()
        if callable(q) and not hasattr(q, "name"):
            return q(node) or Identity()
        return q
