"""MXFP4 (e2m1 values with e8m0 block scales), as DeepSeek-V4.1-Flash stores its routed experts, and the exact refit of
those values to per-row FP8.

The released checkpoint (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, config.json `expert_dtype: fp4`)
keeps every routed expert in the OCP Microscaling MXFP4 format (OCP MX v1.0): a weight matrix [N, K] is a uint8 matrix
[N, K / 2] holding two e2m1 codes per byte, LOW nibble first, plus one e8m0 byte per 32 values along K. An e2m1 code c
has sign c >> 3, exponent (c >> 1) & 3 and mantissa c & 1: the value is m / 2 at exponent 0, else (1 + m / 2) * 2^(e - 1),
so the magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6}. An e8m0 byte b is 2^(b - 127); 255 is NaN.

Every decoded value is two significant bits times a power of two, so it is exact in bf16 and in fp32 while its exponent
stays in that format's range: the largest e8m0 byte (254) times 6 overflows fp32, and the readers raise on a non-finite
result instead of passing it on.

The refit (`refit_fp8`) re-encodes each output row with ONE power-of-two fp32 scale and e4m3 values, the layout the FP8
expert kernels take. It is exact where the data allows and refuses where it does not, so a lossy conversion is never
silent:

- The row's largest value is 6 * 2^E at most. The scale is the smallest power of two that brings it under the e4m3
  maximum (240 for the variant this engine stores, quant.fit_e4m3_max), which is 2^(E - 5): the largest stored value is
  192, and every e2m1 value times a power of two that is at most 2^5 above it is an e4m3 value (at most two significant
  bits, in range).
- The bottom of the range is e4m3's finest step, 2^-9. The smallest nonzero value of a row is m * 2^(E - span - 1)
  for the block exponent `span` binades below the largest, m in {1, 2, 3, 4, 6, 8, 12}; stored it is m * 2^(4 - span),
  a multiple of 2^-9 exactly when span <= 13. So the refit is exact for a row whose block exponents span at most 13
  binades and whose scale 2^(E - 5) is an fp32 number (a row at the very bottom of the exponent range needs a
  subnormal one), and `refit_fp8` raises when a value falls off the grid. An all-zero row gets any nonzero scale.

Decode and refit are plain tensor code (a gather from a 16-entry and a 256-entry table): no e8m0 or fp4 dtype is
traced, and every byte goes through int32 so a device reading uint8 as int8 cannot index below zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

MX_BLOCK = 32  # e2m1 values per e8m0 scale, along the input dimension
FP8_BLOCK = 32  # DeepSeek's FP8 weights: one e8m0 scale per 32 x 32 block (quantization_config.weight_block_size)
E8M0_ONE = 127  # the e8m0 byte of 1.0
FP8_MAX = 240.0  # largest finite value of the e4m3 variant the engine's FP8 path stores (quant.fit_e4m3_max)

# e2m1 code -> value: bit 3 the sign, bits 2..1 the exponent, bit 0 the mantissa (OCP MX v1.0). Code 8 is -0.0.
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32
)
# e8m0 byte -> 2^(b - 127), 255 NaN. math.ldexp is exact, so the table does not lean on torch's e8m0 conversion.
E8M0 = torch.tensor([math.ldexp(1.0, b - 127) for b in range(255)] + [math.nan], dtype=torch.float32)


def e8m0_values(scale: torch.Tensor) -> torch.Tensor:
    """e8m0 bytes (float8_e8m0fnu or uint8) -> fp32 powers of two; byte 255 -> NaN."""
    return E8M0[scale.view(torch.uint8).to(torch.int32) & 255]


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """[..., K / 2] bytes, two e2m1 codes each, LOW nibble first -> [..., K] fp32 (before any scale)."""
    b = packed.view(torch.uint8).to(torch.int32) & 255
    return torch.stack((E2M1[b & 15], E2M1[b >> 4]), dim=-1).flatten(-2)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor, name: str = "", col0: int = 0) -> torch.Tensor:
    """MXFP4 `packed` [..., N, B] (bytes) with e8m0 `scale` (one byte per 32 values along K) -> fp32 [..., N, 2B].
    `packed` starts at byte column col0 / 2 of the stored weight (col0 even) and `scale` at scale column col0 // 32,
    so a sub-block of a weight decodes alone. Raises on a non-finite result (an e8m0 255 scale)."""
    v = unpack_e2m1(packed)
    k = v.shape[-1]
    cb = (torch.arange(col0, col0 + k) // MX_BLOCK) - col0 // MX_BLOCK
    out = v.mul_(e8m0_values(scale)[..., cb])
    if not bool(torch.isfinite(out).all()):
        raise ValueError(f"{name}: non-finite values after dequantization (an e8m0 255 scale)")
    return out


def quantize_exact(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 [..., N, K] whose values ARE MXFP4 (e2m1 times a power of two per 32 along K) -> (packed uint8
    [..., N, K / 2], scale uint8 [..., N, K / 32]), as stored. Each block takes the smallest power of two that covers
    its largest value at e2m1's 6; any coarser scale of the original is that one times 2^d, and e2m1 doubled stays
    e2m1 below 6, so the codes are exact whenever the values came from MXFP4. Raises otherwise: a wrong value must not
    round silently. The inverse of `unpack_e2m1` and the scales, used to build fixtures from known values."""
    w = w.float()
    K = w.shape[-1]
    if K % MX_BLOCK:
        raise ValueError(f"K={K} is not a multiple of {MX_BLOCK}")
    b = w.unflatten(-1, (K // MX_BLOCK, MX_BLOCK))  # [..., N, K / 32, 32]
    amax = b.abs().amax(-1)
    e = torch.where(amax > 0, torch.ceil(torch.log2(amax / 6.0)), torch.full_like(amax, -127.0)).clamp(-127, 127)
    q = b / torch.exp2(e).unsqueeze(-1)
    mag = E2M1[:8]
    neg = (q < 0) | ((q == 0) & torch.signbit(q))
    code = (q.abs().unsqueeze(-1) == mag).to(torch.int64).argmax(-1) | (neg.to(torch.int64) << 3)
    if not torch.equal(E2M1[code], q):
        raise ValueError("values are not MXFP4 (a block's values are not e2m1 codes of one power-of-two scale)")
    code = code.flatten(-2)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, (e + E8M0_ONE).to(torch.uint8)


def refit_fp8(
    w: torch.Tensor, dim: int = -1, fp8_max: float = FP8_MAX, name: str = ""
) -> tuple[torch.Tensor, torch.Tensor]:
    """`w` -> (float8_e4m3fn values, fp32 power-of-two scale with keepdim over `dim`): one scale per output channel
    (reducing over `dim`), so that |values| <= fp8_max. Raises unless values * scale == w exactly.

    Exact for MXFP4 data whenever a channel's block exponents span at most 13 binades (module docstring). With
    |values| <= 192 for e2m1 data, e4m3fn and the engine's e4m3 encode every value identically."""
    w = w.float()
    amax = w.abs().amax(dim=dim, keepdim=True)
    amax = torch.where(amax > 0, amax, torch.full_like(amax, 2.0**-100))  # an all-zero channel: any scale will do
    scale = torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))
    q = (w / scale).to(torch.float8_e4m3fn)
    bad = q.float() * scale != w
    if bool(bad.any()):
        raise ValueError(
            f"{name}: FP8 per-channel re-encoding is not exact at {int(bad.sum())} values "
            "(a channel spans too many binades); refusing a lossy conversion"
        )
    return q, scale


@dataclass(frozen=True)
class V41Quant:
    """DeepSeek-V4.1's quantization_config, validated: FP8 weights in `fp8_block` x `fp8_block` blocks with e8m0
    scales, routed experts in MXFP4."""

    fp8_block: int
    expert_dtype: str


def quant_from_hf(c: dict) -> V41Quant | None:
    """The quantization of a DeepSeek-V4.1 config.json already read (top level, or its `text_config`).

    None when the config declares no quantization_config (an unquantized export); one that is declared but empty is
    refused like any scheme that is not the released one. Raises NotImplementedError for anything but the released
    scheme: `quant_method` fp8, 32 x 32 blocks, ue8m0 scales, `expert_dtype` fp4. The shared ModelConfig._quant refuses
    this scheme (it reads block-scaled FP8 with fp32 scales and no MXFP4), so the family's config parser calls this
    instead."""
    q = c.get("quantization_config")
    if q is None:
        q = (c.get("text_config") or {}).get("quantization_config")
    if q is None:
        return None
    if q.get("quant_method") != "fp8":
        raise NotImplementedError(f"quantization {q.get('quant_method')!r}: only DeepSeek's fp8 scheme is read")
    if list(q.get("weight_block_size") or ()) != [FP8_BLOCK, FP8_BLOCK]:
        raise NotImplementedError(f"weight_block_size {q.get('weight_block_size')}, expected [{FP8_BLOCK}, {FP8_BLOCK}]")
    if q.get("scale_fmt", "ue8m0") != "ue8m0":
        raise NotImplementedError(f"scale_fmt {q.get('scale_fmt')!r}, expected 'ue8m0'")
    if q.get("expert_dtype") != "fp4":
        raise NotImplementedError(f"expert_dtype {q.get('expert_dtype')!r}, expected 'fp4' (MXFP4)")
    return V41Quant(fp8_block=FP8_BLOCK, expert_dtype="fp4")
