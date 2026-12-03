"""Pure-torch CPU stand-ins for the six GPU kernels that DeepSeek's released `inference/model.py` imports from its
`kernel.py`: act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn and hc_split_sinkhorn.

They are written from what the released kernels compute (the tile programs in `kernel.py` at the pinned revision), not
from their structure: no blocking, no pipelining, every reduction over whole tensors in fp32. The signatures and return
values are the released ones, so `model.py` runs on them unmodified.

Two behaviours are worth knowing:

- The quantisation helpers are used by the model in two ways. With `inplace=False` (the GEMM activation path) they
  return the quantised tensor and its scales. With `inplace=True` (the attention path) they replace `x` by its
  quantise-dequantise round trip: the model is trained with its cached keys and index keys rounded that way. The module
  flag SIMULATE_ACTIVATION_QUANT turns that round trip into a no-op, which is the "exact" mode the numerics tests of
  this repository's decoder compare against (the decoder does not round its caches).
- Rounding: FP8 is torch's float8_e4m3fn cast (nearest, ties to even); FP4 (E2M1) is rounded to the nearest of its eight
  magnitudes, ties to the even code.
"""

from __future__ import annotations

import contextlib

import torch

# False: the in-place quantise-dequantise of act_quant / fp4_act_quant leaves its tensor untouched.
SIMULATE_ACTIVATION_QUANT = True

FP8_MAX = 448.0
FP4_MAX = 6.0
# The eight E2M1 magnitudes by code (the sign is bit 3), and the bounds between neighbours. A value above a bound rounds
# up; exactly on a bound it goes to the even code, so the bounds whose upper neighbour is even are inclusive.
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_BOUNDS = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))


@contextlib.contextmanager
def activation_quant(enabled: bool):
    """Run a block with the in-place activation round trip switched on or off."""
    global SIMULATE_ACTIVATION_QUANT  # noqa: PLW0603
    prev, SIMULATE_ACTIVATION_QUANT = SIMULATE_ACTIVATION_QUANT, enabled
    try:
        yield
    finally:
        SIMULATE_ACTIVATION_QUANT = prev


def _round_scale(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    """The power of two 2 ** ceil(log2(amax * max_inv)), by the exponent bits of the fp32 value (as the kernel does)."""
    bits = (amax * max_inv).float().contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mantissa = bits & ((1 << 23) - 1)
    e = exp - 127 + (mantissa != 0).to(torch.int32)
    return ((e + 127) << 23).view(torch.float32)


def _blocks(x: torch.Tensor, block_size: int) -> torch.Tensor:
    if x.size(-1) % block_size:
        raise ValueError(f"last dimension {x.size(-1)} is not a multiple of the block size {block_size}")
    return x.float().unflatten(-1, (-1, block_size))


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
):
    """Block-wise FP8 (e4m3) quantisation along the last dimension: one scale per `block_size` values, scale = block
    absmax / 448 (floored at 1e-4 before the division), rounded up to a power of two when `scale_fmt` is set.

    inplace=False returns (fp8 values, scales in `scale_dtype`); inplace=True writes the dequantised values back to x
    and returns x."""
    if inplace and not SIMULATE_ACTIVATION_QUANT:
        return x
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1).clamp_min(1e-4)
    scale = _round_scale(amax, 1 / FP8_MAX) if scale_fmt is not None else amax / FP8_MAX
    q = (xb / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * scale.unsqueeze(-1)).flatten(-2).to(x.dtype))
        return x
    return q.flatten(-2), scale.to(scale_dtype)


def fp4_round(v: torch.Tensor) -> torch.Tensor:
    """E2M1 codes (uint8, sign in bit 3) of fp32 values, nearest magnitude, ties to the even code."""
    mag = v.abs()
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for bound, inclusive in _FP4_BOUNDS:
        code += ((mag >= bound) if inclusive else (mag > bound)).to(torch.uint8)
    return code | ((v < 0) & (code > 0)).to(torch.uint8) << 3


def fp4_decode(code: torch.Tensor) -> torch.Tensor:
    """fp32 values of E2M1 codes (the low four bits of each byte of `code`)."""
    table = torch.tensor(FP4_VALUES + tuple(-v for v in FP4_VALUES), dtype=torch.float32)
    return table[(code & 0x0F).long()]


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    inplace: bool = False,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
):
    """Block-wise FP4 (E2M1) quantisation along the last dimension. Scales are powers of two (float8_e8m0fnu) for the
    index keys, or float8_e4m3fn values for the compressed KV (a group of all zeros keeps a nonzero scale).

    inplace=False returns (values packed two per byte as float4_e2m1fn_x2, low nibble first; scales); inplace=True writes
    the dequantised values back to x and returns x."""
    if scale_dtype not in (torch.float8_e8m0fnu, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype {scale_dtype} is not float8_e8m0fnu or float8_e4m3fn")
    if inplace and not SIMULATE_ACTIVATION_QUANT:
        return x
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        scale = (amax.clamp_min(FP4_MAX * 2**-9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        scale = _round_scale(amax.clamp_min(FP4_MAX * 2**-126), 1 / FP4_MAX)
    code = fp4_round((xb / scale.unsqueeze(-1)).clamp(-FP4_MAX, FP4_MAX))
    if inplace:
        x.copy_((fp4_decode(code) * scale.unsqueeze(-1)).flatten(-2).to(x.dtype))
        return x
    flat = code.flatten(-2)
    packed = (flat[..., 0::2] | (flat[..., 1::2] << 4)).contiguous().view(torch.float4_e2m1fn_x2)
    return packed, scale.to(scale_dtype)


def fp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    block_size: int = 128,
) -> torch.Tensor:
    """C[M, N] = A[M, K] @ B[N, K]^T of fp8 operands with scales: A has one per (row, K block) in `a_s`, B one per
    (N block, K block) of block_size x block_size in `b_s`. Returned in torch's default dtype, as the kernel does."""
    K, N = a.size(-1), b.size(0)
    if K % block_size or a_s.numel() != (a.numel() // K) * (K // block_size):
        raise ValueError("activation scales do not match the activations")
    if tuple(b_s.shape) != (-(-N // block_size), K // block_size):
        raise ValueError(f"weight scales {tuple(b_s.shape)} do not match a [{N}, {K}] weight")
    av = a.float().unflatten(-1, (-1, block_size)) * a_s.float().reshape(*a.shape[:-1], -1, 1)
    bs = b_s.float().repeat_interleave(block_size, 0)[:N].repeat_interleave(block_size, 1)
    return (av.flatten(-2) @ (b.float() * bs).t()).to(torch.get_default_dtype())


def fp4_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    act_block_size: int = 128,
) -> torch.Tensor:
    """C[M, N] = A[M, K] @ B[N, K]^T: fp8 activations with one scale per `act_block_size` values, fp4 weights stored as
    [N, K / 2] float4_e2m1fn_x2 (low nibble first) with one scale per 32 values along K in `b_s` [N, K / 32]."""
    K, N = a.size(-1), b.size(0)
    if K % act_block_size or a_s.numel() != (a.numel() // K) * (K // act_block_size):
        raise ValueError("activation scales do not match the activations")
    if tuple(b_s.shape) != (N, K // 32):
        raise ValueError(f"weight scales {tuple(b_s.shape)} do not match a [{N}, {K}] weight")
    codes = b.contiguous().view(torch.uint8)
    w = torch.stack([fp4_decode(codes & 0x0F), fp4_decode(codes >> 4)], dim=-1).flatten(-2)  # [N, K]
    w = w * b_s.float().repeat_interleave(32, 1)
    av = a.float().unflatten(-1, (-1, act_block_size)) * a_s.float().reshape(*a.shape[:-1], -1, 1)
    return (av.flatten(-2) @ w.t()).to(torch.get_default_dtype())


def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    """Attention of every query over the keys its index list names, with a per-head sink. q [b, m, h, d]; kv [b, n, d]
    is both the keys and the values (one shared latent); topk_idxs [b, m, k] int32 positions in kv, -1 for no key;
    attn_sink [h] fp32.

    softmax over the named keys' scores and the head's sink logit (which adds to the denominator only). The running max
    starts at -1e30, so a query that names no key gets the zero vector rather than NaN."""
    b, m, _, d = q.shape
    valid = topk_idxs >= 0  # [b, m, k]
    idx = topk_idxs.clamp_min(0).long().reshape(b, -1)
    keys = torch.gather(kv.float(), 1, idx.unsqueeze(-1).expand(b, idx.size(1), d)).reshape(b, m, -1, d)
    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), keys) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    peak = scores.amax(-1).clamp_min(-1e30)
    p = torch.exp(scores - peak.unsqueeze(-1))
    denom = p.sum(-1) + torch.exp(attn_sink.float() - peak)
    return (torch.einsum("bmhk,bmkd->bmhd", p, keys) / denom.unsqueeze(-1)).to(q.dtype)


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    """Split the hyper-connection projection mixes [b, s, (2 + hc) * hc] into (pre [b, s, hc], post [b, s, hc], comb
    [b, s, hc, hc]), all fp32:

    pre = sigmoid(mixes[:hc] * scale[0] + base[:hc]) + eps; post = 2 * sigmoid(mixes[hc:2hc] * scale[1] + base[hc:2hc]);
    comb starts as the rows of mixes[2hc:] * scale[2] + base[2hc:], goes through a row softmax plus eps, a column
    normalisation, then sinkhorn_iters - 1 rounds of row then column normalisation (each divides by sum + eps)."""
    hc = hc_mult
    mixes, scale, base = mixes.float(), hc_scale.float(), hc_base.float()
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
