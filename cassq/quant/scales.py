"""Quantization scales and float-format constants."""
import torch

DT = torch.float64

# unit roundoff u and half of the smallest subnormal spacing (eta) per format
FORMATS = {
    "fp64": dict(dtype=torch.float64, u=2.0 ** -53, eta=2.0 ** -1075, max=1.7976931348623157e308),
    "fp32": dict(dtype=torch.float32, u=2.0 ** -24, eta=2.0 ** -150, max=3.4028234663852886e38),
    "bf16": dict(dtype=torch.bfloat16, u=2.0 ** -8, eta=2.0 ** -134, max=3.3895313892515355e38),
    "fp16": dict(dtype=torch.float16, u=2.0 ** -11, eta=2.0 ** -25, max=65504.0),
    # Wave 5 (R3a, FP8 checkpoints). e4m3fn has no inf and torch SATURATES out-of-range casts to +-448,
    # so FloatQuantizer checks |x| <= max explicitly (fail closed) instead of relying on isfinite.
    "fp8_e4m3": dict(dtype=torch.float8_e4m3fn, u=2.0 ** -4, eta=2.0 ** -10, max=448.0),
    "fp8_e5m2": dict(dtype=torch.float8_e5m2, u=2.0 ** -3, eta=2.0 ** -17, max=57344.0),
}


def qmax(bits: int) -> int:
    if bits < 2:
        raise ValueError("symmetric integer quantizer needs bits >= 2")
    return 2 ** (bits - 1) - 1


def round_up_fp32(s: torch.Tensor) -> torch.Tensor:
    """Scale stored in fp32, rounded *up* so that |x|/s <= qmax still holds
    (no clipping can be introduced by storing the scale)."""
    s32 = s.to(torch.float32)
    low = s32.to(DT) < s
    s32 = torch.where(low, torch.nextafter(s32, torch.full_like(s32, float("inf"))), s32)
    return s32.to(DT)


def absmax_scale(x_rows: torch.Tensor, bits: int) -> torch.Tensor:
    """Dynamic per-row scale: absmax / qmax, stored fp32 rounded up."""
    return round_up_fp32(x_rows.abs().amax(dim=-1) / qmax(bits))
