"""The activation roundings of DeepSeek-V4.1-Flash's released inference, as torch ops.

The released model does not compute with full-precision activations. Its inputs to the quantized GEMMs, and the
attention keys it caches, are rounded through low-precision formats with one power-of-two (or e4m3) scale per block of
values along the last dimension, then used in the working precision:

- the input of every FP8 or MXFP4 linear (`linear` of inference/model.py: the attention's wq_a, wq_b, wkv and wo_b, the
  indexer's wq_b, the shared and the routed experts, Engram's wkv) goes through FP8 e4m3 in blocks of 32 with a
  power-of-two scale (`fp8_roundtrip`);
- the window key / value of a layer, after its rotary rotation, goes through the same FP8 round trip over its whole
  head (blocks of 32);
- the compressed latent, after its rotation, goes through FP4 e2m1 in blocks of 16 with an e4m3 scale;
- the indexer's keys and queries, after their rotation, go through FP4 e2m1 in blocks of 32 with a power-of-two scale
  (`fp4_roundtrip`).

The decoder applies them by default (`quantize=True`) and keeps the full-precision form as an option (`quantize=False`).
These functions return the rounded values in the input's dtype; they are plain tensor arithmetic, and the formulas are
the released kernels', written from their definitions: the scale is `amax * (1 / max)` rounded UP to a power of two
(after a floor on `amax`: 1e-4 for FP8, 6 * 2^-126 for FP4 with power-of-two scales, 6 * 2^-9 for the e4m3-scaled FP4),
values are divided by the scale and clamped, rounded to the format (nearest; ties to even), and multiplied by the scale
again."""

from __future__ import annotations

import torch

FP8_MAX = 448.0  # largest e4m3fn value
FP4_MAX = 6.0  # largest e2m1 value
# e2m1 magnitudes by code, and the bounds between neighbours: above a bound rounds up; ON a bound it goes to the even
# code, so the bounds whose upper neighbour is even are inclusive
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_BOUNDS = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))


def pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    """2 ** ceil(log2(v)) for positive normal fp32 `v`, exactly (the exponent from frexp, one less for an exact
    power)."""
    mantissa, exp = torch.frexp(v)
    return torch.ldexp(torch.ones_like(v), exp - (mantissa == 0.5).to(exp.dtype))


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    if x.shape[-1] % block:
        raise ValueError(f"the last dimension {x.shape[-1]} is not a multiple of the block {block}")
    return x.float().unflatten(-1, (-1, block))


def fp8_roundtrip(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """`x` through FP8 e4m3 in blocks of `block` values along the last dimension, scale = the block's absmax / 448
    (floored
    at 1e-4 before the division) rounded up to a power of two."""
    b = _blocks(x, block)
    scale = pow2_ceil(b.abs().amax(-1, keepdim=True).clamp_min(1e-4) * (1.0 / FP8_MAX))
    q = (b / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return (q * scale).flatten(-2).to(x.dtype)


def _e2m1(v: torch.Tensor) -> torch.Tensor:
    """The e2m1 value nearest to `v` (|v| <= 6), ties to the even code."""
    a = v.abs()
    code = torch.zeros(a.shape, dtype=torch.long, device=v.device)
    for bound, inclusive in _BOUNDS:
        code += (a >= bound) if inclusive else (a > bound)
    table = torch.tensor(E2M1, dtype=torch.float32, device=v.device)
    return torch.copysign(table[code], v)


def fp4_roundtrip(x: torch.Tensor, block: int = 32, scale: str = "e8m0") -> torch.Tensor:
    """`x` through FP4 e2m1 in blocks of `block` values along the last dimension. scale "e8m0": absmax / 6 (floored at
    6 * 2^-126) rounded up to a power of two; "e4m3": absmax (floored at 6 * 2^-9) / 6 rounded to float8 e4m3, which is
    not a power of two in general."""
    b = _blocks(x, block)
    amax = b.abs().amax(-1, keepdim=True)
    if scale == "e4m3":
        s = (amax.clamp_min(FP4_MAX * 2.0**-9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    elif scale == "e8m0":
        s = pow2_ceil(amax.clamp_min(FP4_MAX * 2.0**-126) * (1.0 / FP4_MAX))
    else:
        raise ValueError(f"scale {scale!r}: e8m0 or e4m3")
    return (_e2m1((b / s).clamp(-FP4_MAX, FP4_MAX)) * s).flatten(-2).to(x.dtype)
