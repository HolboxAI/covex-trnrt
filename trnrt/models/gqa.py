"""Gated grouped-query attention of the Qwen3.5 / Qwen3.8 full-attention layers, as a flat layer plus a free function
over the paged KV cache.

What differs from plain GQA, after transformers 5.17.0 models/qwen3_5/modeling_qwen3_5.py (Qwen3_5Attention,
Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb):
- q_proj emits [q | gate] per head, so its rows are [num_heads, 2 * head_dim]; the attention output is multiplied by
  sigmoid(gate) before o_proj;
- q and k are RMS-normalised per head, before RoPE, with a zero-centred weight: x * rsqrt(mean(x^2) + eps) * (1 + w),
  all in fp32;
- RoPE rotates only the first `rope_dim` of the head dimension (partial_rotary_factor 0.25 of 256). The released config
  declares multimodal rotary sections (mrope_section [11, 11, 10], interleaved); the three position streams of a text
  input are equal, and then every section reads the same frequencies, so it is plain rotary over the rotary dims (a
  test checks this against transformers' own rotary module).

Tensor parallelism splits query heads; KV heads are split too when tp <= num_kv_heads, and with more ranks than KV heads
each rank holds the one head its query heads attend to (as models/decoder.py kv_heads_per_rank does). The output
projection's result is a partial sum for the caller to all-reduce.

The batch forms, told apart by the block table: decode table [B, P], bias [B, 1, 1, L], x [B, H] (B sequences, one
token each); chunk table [P], bias [1, 1, C, L], x [C, H] (one sequence). bias is 0 for visible keys and -1e30 for
masked ones.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import AttnSpec


def kv_heads_per_rank(num_kv_heads: int, tp: int) -> int:
    """KV heads on one rank: split across ranks, or one replicated head when there are more ranks than KV heads."""
    return num_kv_heads // tp if tp <= num_kv_heads else 1


def zero_centred_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNorm: normalise in fp32, scale by (1 + w) in fp32, cast back to the input dtype."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + w.float())).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_cos_sin(positions: torch.Tensor, rope_dim: int, theta: float, dtype: torch.dtype):
    """cos, sin [T, rope_dim] of integer positions [T]: angle = position * theta^(-2i / rope_dim) for the first half of
    the dims, repeated for the second half; computed in fp32 and cast to `dtype`."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=positions.device) / rope_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [T, heads, D]: the first cos.shape[-1] dims rotated, the rest passed through."""
    r = cos.shape[-1]
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    xr = x[..., :r]
    return torch.cat([xr * cos + rotate_half(xr) * sin, x[..., r:]], dim=-1)


def init_mixer(layer: nn.Module, spec: AttnSpec, hidden_size: int, tp: int, rank: int, dtype: torch.dtype) -> None:
    """Put the attention's parameters and static attributes directly on `layer`, for rank `rank` of `tp`."""
    if spec.num_heads % tp:
        raise ValueError(f"tp={tp} does not divide {spec.num_heads} attention heads")
    nkv = spec.num_kv_heads
    if (nkv % tp) if tp <= nkv else (tp % nkv):
        raise ValueError(f"tp={tp} does not fit {nkv} KV heads (tp must divide them, or be a multiple of them)")
    layer.nh = spec.num_heads // tp
    layer.nkv = kv_heads_per_rank(nkv, tp)
    # This rank's query heads [r nh, (r + 1) nh) all attend to KV head r * nkv // tp (tp > nkv) or sit in the groups
    # of KV heads [r nkv_local, (r + 1) nkv_local) (tp <= nkv).
    layer.kv_offset = rank * layer.nkv if tp <= nkv else rank * nkv // tp
    hd, vd = spec.head_dim, spec.v_head_dim
    if hd != vd:
        raise NotImplementedError("attention with a value head dimension different from the query / key one")

    def p(*shape):
        return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

    layer.qkv = p(layer.nh * 2 * hd + 2 * layer.nkv * hd, hidden_size)  # q_proj (q | gate per head), k_proj, v_proj
    layer.q_norm = p(hd)
    layer.k_norm = p(hd)
    layer.o = p(hidden_size, layer.nh * hd)


def kv_shape(layer: nn.Module, spec: AttnSpec) -> tuple[tuple[int, int], tuple[int, int]]:
    """This rank's per-token ((nkv, Dk), (nkv, Dv)) K and V cache shapes."""
    return (layer.nkv, spec.head_dim), (layer.nkv, spec.v_head_dim)


def load_mixer(layer: nn.Module, spec: AttnSpec, ck, pre: str, rank: int, tp: int) -> None:
    """Fill the attention from the checkpoint under `pre` (model.layers.{i}.) as rank `rank` of `tp`. Names:
    self_attn.{q_proj, k_proj, v_proj, o_proj, q_norm, k_norm}.weight (Hugging Face Qwen/Qwen3.8-27B)."""
    hd = spec.head_dim
    a = pre + "self_attn."
    q_rows = slice(rank * layer.nh * 2 * hd, (rank + 1) * layer.nh * 2 * hd)
    kv_rows = slice(layer.kv_offset * hd, (layer.kv_offset + layer.nkv) * hd)
    qkv = torch.cat([ck.get(a + "q_proj.weight", q_rows), ck.get(a + "k_proj.weight", kv_rows),
                     ck.get(a + "v_proj.weight", kv_rows)])
    layer.qkv.data.copy_(qkv.to(layer.qkv.dtype))
    layer.q_norm.data.copy_(ck.get(a + "q_norm.weight").to(layer.q_norm.dtype))
    layer.k_norm.data.copy_(ck.get(a + "k_norm.weight").to(layer.k_norm.dtype))
    layer.o.data.copy_(ck.get(a + "o_proj.weight", None, slice(rank * layer.nh * hd, (rank + 1) * layer.nh * hd)).to(
        layer.o.dtype))


def attend(model, layer, x: torch.Tensor, positions: torch.Tensor, slot_mapping: torch.Tensor, table: torch.Tensor,
           bias: torch.Tensor) -> torch.Tensor:
    """The attention on a normalised input x [T, H]: writes K and V of the T rows into the paged cache, attends over the
    block table's keys and returns the output projection before its all-reduce."""
    sp = layer.spec
    T, nh, nkv, hd = x.shape[0], layer.nh, layer.nkv, sp.head_dim
    eps = model.cfg.rms_norm_eps
    qkv = F.linear(x, layer.qkv)
    nq = nh * 2 * hd
    qg = qkv[:, :nq].reshape(T, nh, 2 * hd)  # explicit slices, not torch.split
    gate = qg[..., hd:].reshape(T, nh * hd)
    q = zero_centred_norm(qg[..., :hd], layer.q_norm, eps)
    k = zero_centred_norm(qkv[:, nq : nq + nkv * hd].reshape(T, nkv, hd), layer.k_norm, eps)
    v = qkv[:, nq + nkv * hd :].reshape(T, nkv, hd)
    cos, sin = rope_cos_sin(positions, sp.rope_dim, sp.rope_theta, x.dtype)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    model._store(layer.k_cache, slot_mapping, k)
    model._store(layer.v_cache, slot_mapping, v)
    kc = model._load(layer.k_cache, table)  # [(B,) L, nkv, hd]
    vc = model._load(layer.v_cache, table)
    G = nh // nkv
    scale = sp.scale if sp.scale is not None else hd**-0.5
    if table.dim() == 1:  # chunk: one sequence, C query rows
        s = torch.einsum("chgd,lhd->hgcl", q.view(T, nkv, G, hd), kc).float() * scale + bias
        o = torch.einsum("hgcl,lhd->chgd", torch.softmax(s, dim=-1).to(x.dtype), vc)
    else:  # decode: B sequences, one row each
        s = torch.einsum("bhgd,blhd->bhgl", q.view(T, nkv, G, hd), kc).float() * scale + bias
        o = torch.einsum("bhgl,blhd->bhgd", torch.softmax(s, dim=-1).to(x.dtype), vc)
    o = o.reshape(T, nh * hd) * torch.sigmoid(gate)
    return F.linear(o, layer.o)
