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
    sr_bias: Optional[torch.Tensor] = None  # (H,) SR only: bound on ||E[q(x)|past] - x|| (deterministic part)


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
            # predictable (fixed before the draw): per-entry variance and range.
            # Wave 5 audit: torch.rand (fp64) draws multiples of 2^-53, so P(u < p) = p' with
            # p <= p' < p + 2^-53. Hence |p'(1-p') - p(1-p)| <= 2^-53 and max(p',1-p') <= max(p,1-p) + 2^-53;
            # the mean offset (p' - p) s goes into sr_bias.
            u53 = 2.0 ** -53
            sr_var = ((p * (1 - p) + u53) * s_ ** 2).reshape(x.shape[0], -1).sum(-1)
            sr_max = (s_ * (torch.maximum(p, 1 - p) + u53)).reshape(x.shape[0], -1).amax(-1)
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
            # E[q s | past] - x = (p' - p) s + (y - x/s) s with |y - x/s| <= u|x/s| (q s exact: |q| <= 2^7,
            # s fp32): ||bias|| <= u ||x|| + 2^-53 ||s||_F (= u * bound, since bound = ||s||_F for step 1),
            # times (1 + gamma_{n+4}) for the norm evaluation.
            k = x.shape[-1] + 4
            uu = 2.0 ** -53
            bias = (uu * torch.linalg.vector_norm(x, dim=-1) + uu * bound) * (1 + k * uu / (1 - k * uu))
            return QResult(val, bound, stochastic=True, sr_var=sr_var, sr_max=sr_max, sr_bias=bias)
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
        if bool((x.abs() > self.spec["max"]).any()):    # also catches saturating casts (fp8 e4m3fn)
            raise CertificateFailure(f"value beyond the {self.fmt} range")
        y = x.to(self.spec["dtype"]).to(DT)
        if not bool(torch.isfinite(y).all()):
            raise CertificateFailure(f"overflow in {self.fmt} cast")
        u, eta = self.spec["u"], self.spec["eta"]
        flat = x.reshape(x.shape[0], -1)
        bound = u * torch.linalg.vector_norm(flat, dim=-1) + eta * flat.shape[-1] ** 0.5
        return QResult(y, bound, realized=torch.minimum(bound, realized_norm(y, x)))


class ScaledFloatQuantizer:
    """Low-precision float (e.g. FP8) with one power-of-two scale per row of g
    entries (Wave 5, R3a variation): s = 2^ceil(log2(absmax / max_fmt)), so x/s and
    y*s are exact in fp64 (up to fp64 underflow, covered by eta64), |x/s| <= max_fmt
    (no saturation), and the defect is <= u|x| + eta_fmt * s entrywise."""

    def __init__(self, fmt, group):
        self.fmt, self.group = fmt, group
        self.spec = FORMATS[fmt]
        self.name = f"{fmt.replace('fp8_', 'fp8s_')}_g{group}"

    def __call__(self, x):
        H, d = x.shape
        xr = x.reshape(H, d // self.group, self.group)
        am = xr.abs().amax(-1, keepdim=True)
        s = torch.where(am > 0, torch.exp2(torch.ceil(torch.log2(am / self.spec["max"]))), torch.ones_like(am))
        s = torch.where(am / s > self.spec["max"], 2 * s, s)    # log2 may round down at exact powers of two
        y = xr / s
        if bool((y.abs() > self.spec["max"]).any()):          # cannot happen after the fix-up; fail closed anyway
            raise CertificateFailure("scaled value beyond the format range")
        val = (y.to(self.spec["dtype"]).to(DT) * s).reshape(H, d)
        u, eta = self.spec["u"], self.spec["eta"]
        sr = (s ** 2).expand_as(xr).reshape(H, -1).sum(-1).sqrt()          # ||s broadcast||_2
        smax = s.reshape(H, -1).amax(-1)
        bound = (u * torch.linalg.vector_norm(x, dim=-1) + eta * sr + 2.0 ** -1074 * d ** 0.5 * smax) * (1 + 1e-12)
        return QResult(val, bound, realized=torch.minimum(bound, realized_norm(val, x)))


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
        return QResult(val, r.bound, stochastic=r.stochastic, sr_var=r.sr_var, sr_max=r.sr_max, realized=rl,
                       sr_bias=r.sr_bias)


class Rank1IntQuantizer:
    """Two-sided (rank-1) scaling of the (P, N) state of each head: divide by
    c_n = sqrt(column absmax over P), quantize rows (groups of g along N) with
    dynamic absmax scales, multiply back. Defect e_pn = (q(y) - y)_pn s c_n +
    fp64 round-off. Any c_n > 0 gives a valid certificate (the row scales are
    dynamic, so nothing is clipped); the variants only change accuracy/cost:
      cmode="col"  c_n = sqrt(column absmax)                  (R2, default)
      cmode="pow2" c_n = 2^round(log2 sqrt(column absmax))     (R2d: shift-only, exact divide/multiply)
      cmode="lag"  c_n from the PREVIOUS call's input (R2d: static/causal column scales; first call = col)
    mode="rn" (round to nearest) or "sr" (stochastic rounding, R2c)."""

    def __init__(self, bits, N, group=None, mode="rn", cmode="col", generator=None):
        assert mode in ("rn", "sr") and cmode in ("col", "pow2", "lag")
        self.N, self.bits, self.mode, self.cmode, self.gen = N, bits, mode, cmode, generator
        self.group = group or N
        self._prev_c = None
        tag = {"col": "r1", "pow2": "r1p2", "lag": "r1lag"}[cmode]
        self.name = f"int{bits}_{mode}_{tag}" + (f"_g{group}" if group else "")

    def _colscale(self, h):
        c = h.abs().amax(1, keepdim=True).sqrt()
        c = torch.where(c > 0, c, torch.ones_like(c))
        if self.cmode == "pow2":
            c = torch.exp2(torch.round(torch.log2(c))).clamp(2.0 ** -500, 2.0 ** 500)
        return c

    def __call__(self, x):
        H, d = x.shape
        P, N, g = d // self.N, self.N, self.group
        h = x.reshape(H, P, N)
        if self.cmode == "lag" and self._prev_c is not None and self._prev_c.shape[0] == H:
            c = self._prev_c
        else:
            c = self._colscale(h)
        if self.cmode == "lag":
            self._prev_c = self._colscale(h)
        y = (h / c).reshape(H, P, N // g, g)
        s = absmax_scale(y, self.bits)[..., None]
        safe = torch.where(s > 0, s, torch.ones_like(s))
        t = y / safe
        qm = qmax(self.bits)
        if self.mode == "rn":
            q = torch.round(t).clamp(-qm, qm)
        else:
            fl = torch.floor(t)
            p = t - fl
            r = torch.rand(t.shape, dtype=DT, generator=self.gen)
            q = (fl + (r < p).to(DT)).clamp(-qm, qm)
        val = (torch.where(s > 0, q * s, torch.zeros_like(y)).reshape(H, P, N) * c).reshape(H, d)
        sc = (s.expand_as(y)).reshape(H, P, N) * c                     # entrywise step s*c
        u = 2.0 ** -53
        k = d + 8
        gk = (1 + k * u / (1 - k * u))
        xn = torch.linalg.vector_norm(x, dim=-1)
        scn = torch.linalg.vector_norm(sc.reshape(H, -1), dim=-1)
        if self.mode == "rn":
            # e = (q - t) s c + h[(1+d1)(1+d2) - 1] + q s c[(1+d3)(1+d4) - 1] with |q - t| <= 1/2
            # (absmax scale rounded up => no clamping), so |e| <= (s c/2)(1+2u+O(u^2)) + 5u|h| entrywise;
            # (1+gamma_{d+8}) also covers the fp evaluation of both norms (PROOF_LEDGER R2).
            # pow2: d1 = d4 = 0 (exact scaling); the general bound is kept (it is still valid).
            bound = (0.5 * scn + 5 * u * xn) * gk
            return QResult(val, bound, realized=torch.minimum(bound, realized_norm(val, x)))
        # SR (Lemma R2c, PROOF_LEDGER): t = fl(fl(h/c)/s) = (h/(c s))(1+d1)(1+d2); E[q|past] = t + (p'-p),
        # |p'-p| <= 2^-53. val = q s c (1+d3)(1+d4) (q s exact). So
        # val - h = (q - E q) s c + (p'-p) s c + h[(1+d1)(1+d2)-1] + q s c[(1+d3)(1+d4)-1].
        # Mean-zero part: (q - E q) s c, conditional variance p'(1-p') (sc)^2 <= (p(1-p)+u)(sc)^2,
        # range <= sc (max(p,1-p)+u). The rest is deterministic and bounded entrywise by
        # u sc + 2.01u|h| + 2.01u(|h|(1+2.01u) + sc) <= 5u|h| + 4u sc  (|q| <= |t| + 1).
        bound = (scn * (1 + 5 * u) + 5 * u * xn) * gk                     # |e| <= sc(1+u) + 4u sc + 5u|h|: deterministic cap
        sr_var = ((p * (1 - p) + u) * (s ** 2).expand_as(y)).reshape(H, P, N)
        sr_var = (sr_var * c ** 2).reshape(H, -1).sum(-1) * gk
        sr_max = ((torch.maximum(p, 1 - p) + u) * s.expand_as(y)).reshape(H, P, N) * c
        sr_max = sr_max.reshape(H, -1).amax(-1) * (1 + 4 * u)
        bias = (5 * u * xn + 4 * u * scn) * gk
        return QResult(val, bound, stochastic=True, sr_var=sr_var, sr_max=sr_max, sr_bias=bias)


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
