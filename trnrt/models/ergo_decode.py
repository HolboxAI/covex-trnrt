"""Torch-native Ergo decode-block reference — the correctness oracle for the serving loop.

One decode step (S_q=1) over a warm contiguous KV cache, mirroring ergo.ErgoBlock.forward with
incremental attention: attention_norm -> wqkv -> q/k norm -> RoPE -> (store K/V) -> decode attention
-> wo -> post_attention residual gate -> ffn_norm -> dense/MoE FFN -> post_ffn residual gate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .ergo import ErgoConfig, apply_gptj_rope


def decode_attention_output(attn, x_last: torch.Tensor, position: int,
                            k_cache: torch.Tensor, v_cache: torch.Tensor, kv_len: int) -> torch.Tensor:
    """Last-token attention over a warm KV cache. x_last [H]; k_cache/v_cache [S_kv, nkv, d]
    (K pre-normalised + pre-rotated, V raw); kv_len = valid length including the new token.
    Returns wo-applied [H]."""
    cfg = attn.cfg
    qkv = F.linear(x_last.to(torch.bfloat16), attn.wqkv.weight)      # [q_width + 2*kv_width]
    q, k, v = qkv.split((attn.q_width, attn.kv_width, attn.kv_width), dim=-1)
    q = attn.q_norm(q.view(1, cfg.num_attention_heads, cfg.head_dim))
    k = attn.k_norm(k.view(1, cfg.num_key_value_heads, cfg.head_dim))
    v = v.view(1, cfg.num_key_value_heads, cfg.head_dim)
    if attn.is_local:
        cos, sin = attn.rotary.cos_sin(torch.tensor([position]))
        q = apply_gptj_rope(q, cos, sin)
        k = apply_gptj_rope(k, cos, sin)
    # The caller stores the new token's (k, v); here we assume the cache slice [0..kv_len) already holds it.
    rep = cfg.num_attention_heads // cfg.num_key_value_heads
    k_rep = k_cache[:kv_len].repeat_interleave(rep, dim=1)          # [kv_len, 64, d]
    v_rep = v_cache[:kv_len].repeat_interleave(rep, dim=1)
    scale = float(cfg.head_dim) ** -0.5
    scores = torch.einsum("hd,shd->hs", q[0].float(), k_rep.float()) * scale   # [64, kv_len]
    idx = torch.arange(kv_len)
    dist = (kv_len - 1) - idx
    mask = dist >= 0
    if attn.is_local:
        mask = mask & (dist < cfg.local_attention_window)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)                            # [64, kv_len]
    ctx = torch.einsum("hs,shd->hd", probs, v_rep.float())           # [64, d]
    return attn.wo(ctx.reshape(1, attn.q_width).to(torch.bfloat16))[0]


def decode_block_ref(block, x_last: torch.Tensor, position: int,
                     k_cache: torch.Tensor, v_cache: torch.Tensor, kv_len: int) -> torch.Tensor:
    """One decode step through an ErgoBlock; x_last [H] -> [H]."""
    attn_in = block.attention_norm(x_last.to(torch.bfloat16))
    attn_out = decode_attention_output(block.attention, attn_in, position, k_cache, v_cache, kv_len)
    h = block.post_attention_residual(block.post_attention_norm(attn_out), x_last)
    ffn_in = block.ffn_norm(h.to(torch.bfloat16))
    ffn_out = block.feed_forward(ffn_in)
    return block.post_ffn_residual(block.post_ffn_norm(ffn_out), h)
