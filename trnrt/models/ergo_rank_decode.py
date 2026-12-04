"""Per-rank (TP=64) Ergo decode primitives — torch-native references for the serving loop.

One rank holds 1 Q head + 1 replicated KV head for attention and its MoE expert shard; the
residual stream [H] and the norms/residual scales are replicated. These return the per-rank
partials; the serving loop AllReduce's them across the 64 ranks and applies the residual gates.

Layouts match ergo_loader.load_attention_rank / load_moe_rank and ergo.ErgoBlock.forward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .ergo import ErgoConfig, ErgoResidual, route_ergo_topk, apply_gptj_rope, dequant_mxfp4, ErgoRotaryTable
from ..kernels.ergo_gqa import ergo_gqa_decode_torch_ref, ergo_gqa_rank_torch_ref, HEAD_DIM


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps)


def _rope_table(position: int, cfg: ErgoConfig) -> tuple[torch.Tensor, torch.Tensor]:
    ch = torch.arange(0, HEAD_DIM, 2, dtype=torch.float32)
    inv = 1.0 / (cfg.rope_theta ** (ch / HEAD_DIM))
    ang = float(position) * inv.double()
    return torch.cos(ang).float().unsqueeze(0), torch.sin(ang).float().unsqueeze(0)


def rank_decode_attention(attn_shard: dict, attn_in: torch.Tensor, position: int,
                          k_cache: torch.Tensor, v_cache: torch.Tensor, kv_len: int,
                          cfg: ErgoConfig, is_local: bool) -> torch.Tensor:
    """This rank's attention partial [H]: 1 Q head over 1 KV head, wo applied.
    attn_in [H] BF16 (attention-normed). k_cache/v_cache [S, 128] (K normed+rotated, V raw)."""
    qkv = F.linear(attn_in.to(torch.bfloat16), attn_shard["wqkv"])       # [3*d]
    q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM))
    q = _rms(q, attn_shard["q_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    k = _rms(k, attn_shard["k_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if is_local:
        cos, sin = _rope_table(position, cfg)
        q = apply_gptj_rope(q.view(1, 1, HEAD_DIM), cos, sin).view(HEAD_DIM)
        k = apply_gptj_rope(k.view(1, 1, HEAD_DIM), cos, sin).view(HEAD_DIM)
    return ergo_gqa_decode_torch_ref(
        q.unsqueeze(0), k_cache.unsqueeze(0), v_cache.unsqueeze(0),
        torch.tensor([kv_len]), attn_shard["wo"],
        is_local=is_local, window=cfg.local_attention_window,
    )[0]


def rank_decode_moe(moe_shard: dict, ffn_in: torch.Tensor, cfg: ErgoConfig):
    """This rank's MoE partials: routed [top_k, H] (pre-norm, pre-weight) and shared [H], plus
    (weights, idx) for the caller. The caller AllReduce's routed/shared, then applies per-expert
    RMSNorm + weight sum + shared norm."""
    w, idx = route_ergo_topk(ffn_in.unsqueeze(0), moe_shard["gate_kernel"], moe_shard["router_bias"],
                             cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor)
    routed = torch.zeros(cfg.num_experts_per_tok, cfg.hidden_size, dtype=torch.float32)
    for slot in range(cfg.num_experts_per_tok):
        e = int(idx[0, slot].item())
        w_up = dequant_mxfp4(moe_shard["up_proj"][e], moe_shard["up_proj_scale"][e], dtype=torch.bfloat16)
        w_dn = dequant_mxfp4(moe_shard["down_proj"][e], moe_shard["down_proj_scale"][e], dtype=torch.bfloat16)
        act = F.relu(F.linear(ffn_in.to(torch.bfloat16), w_up).float()).square().to(torch.bfloat16)
        routed[slot] = F.linear(act, w_dn).float()
    su = ffn_in.to(torch.bfloat16) @ moe_shard["shared_up_proj"]          # [H] @ [H, Is] = [Is]
    sa = F.relu(su.float()).square().to(torch.bfloat16)
    shared = sa @ moe_shard["shared_down_proj"]                            # [Is] @ [Is, H] = [H]
    return routed, shared, w, idx


def rank_decode_moe_batch(moe_shard: dict, ffn_in: torch.Tensor, cfg: ErgoConfig):
    """Batched MoE: ffn_in [B, H] -> (routed [B, top_k, H] pre-norm, shared [B, H], w [B, top_k], idx [B, top_k])."""
    w, idx = route_ergo_topk(ffn_in, moe_shard["gate_kernel"], moe_shard["router_bias"],
                             cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor)
    B = ffn_in.shape[0]
    routed = torch.zeros(B, cfg.num_experts_per_tok, cfg.hidden_size, dtype=torch.float32)
    for b in range(B):
        for slot in range(cfg.num_experts_per_tok):
            e = int(idx[b, slot].item())
            w_up = dequant_mxfp4(moe_shard["up_proj"][e], moe_shard["up_proj_scale"][e], dtype=torch.bfloat16)
            w_dn = dequant_mxfp4(moe_shard["down_proj"][e], moe_shard["down_proj_scale"][e], dtype=torch.bfloat16)
            act = F.relu(F.linear(ffn_in[b].to(torch.bfloat16), w_up).float()).square().to(torch.bfloat16)
            routed[b, slot] = F.linear(act, w_dn).float()
    su = ffn_in.to(torch.bfloat16) @ moe_shard["shared_up_proj"]          # [B, H] @ [H, Is] = [B, Is]
    sa = F.relu(su.float()).square().to(torch.bfloat16)
    shared = sa @ moe_shard["shared_down_proj"]                            # [B, Is] @ [Is, H] = [B, H]
    return routed, shared, w, idx


def _residual_gate(branch: torch.Tensor, residual: torch.Tensor, norm_w: torch.Tensor,
                   residual_scale: torch.Tensor, cfg: ErgoConfig) -> torch.Tensor:
    """post_*_norm -> ErgoResidual gate (variance-preserving), as in ErgoBlock.forward."""
    b = F.rms_norm(branch.float(), (cfg.hidden_size,), norm_w.float(), cfg.rms_norm_eps)
    r = ErgoResidual(cfg.hidden_size)
    r.scale.data = residual_scale
    return r(b, residual)  # FP32


def decode_combine(attn_partial: torch.Tensor, routed_partial: torch.Tensor, shared_partial: torch.Tensor,
                   x_last: torch.Tensor, w: torch.Tensor, idx: torch.Tensor, moe_shard: dict,
                   norms: dict, cfg: ErgoConfig) -> torch.Tensor:
    """Combine AllReduce'd partials into one decode-step output [H] (FP32).
    attn_partial [H]; routed_partial [top_k, H]; shared_partial [H] (all full, post-reduce).
    x_last [H] is the residual input. moe_shard holds the replicated per-expert + shared norms."""
    h = _residual_gate(attn_partial, x_last, norms["post_attention_norm"],
                       norms["post_attention_residual"], cfg)
    routed_normed = F.rms_norm(routed_partial.float(), (cfg.hidden_size,), None, cfg.rms_norm_eps)
    exp_scales = moe_shard["expert_output_norm_scale"][idx[0]].float()          # [top_k, H]
    routed_out = torch.sum(w[0].unsqueeze(-1) * routed_normed * exp_scales, dim=0)   # [H]
    shared_out = _rms(shared_partial, moe_shard["shared_norm"], cfg.rms_norm_eps)
    ffn_out = (routed_out + shared_out).to(torch.bfloat16)
    return _residual_gate(ffn_out, h, norms["post_ffn_norm"], norms["post_ffn_residual"], cfg)


def rank_decode_kv(attn_shard: dict, attn_in: torch.Tensor, position: int, cfg: ErgoConfig,
                   is_local: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's normed+rotated K and raw V for the new token (for the KV-cache store)."""
    qkv = F.linear(attn_in.to(torch.bfloat16), attn_shard["wqkv"])
    _, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM))
    k = _rms(k, attn_shard["k_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if is_local:
        cos, sin = _rope_table(position, cfg)
        k = apply_gptj_rope(k.view(1, 1, HEAD_DIM), cos, sin).view(HEAD_DIM)
    return k, v


def serving_decode_step(attn_shard: dict, moe_shard: dict | None, dense_shard: dict | None, norms: dict,
                        x_last: torch.Tensor, position: int, k_cache: torch.Tensor, v_cache: torch.Tensor,
                        slot: int, kv_len: int, layer_idx: int, cfg: ErgoConfig,
                        reduce=lambda t: t) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full per-rank decode step WITH the KV-cache store. x_last [H] -> (out [H], k_new [128], v_new [128]).
    `reduce` is the TP AllReduce. The caller writes (k_new, v_new) into the cache at `slot`; here they
    are stored into k_cache/v_cache in-place at `slot` so the attention sees them."""
    is_local = cfg.is_local_layer(layer_idx)
    attn_in = _rms(x_last, norms["attention_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    qkv = F.linear(attn_in, attn_shard["wqkv"])
    q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM))
    q = _rms(q, attn_shard["q_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    k = _rms(k, attn_shard["k_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if is_local:
        cos, sin = _rope_table(position, cfg)
        q = apply_gptj_rope(q.view(1, 1, HEAD_DIM), cos, sin).view(HEAD_DIM)
        k = apply_gptj_rope(k.view(1, 1, HEAD_DIM), cos, sin).view(HEAD_DIM)
    k_cache[slot] = k
    v_cache[slot] = v
    attn_partial = ergo_gqa_decode_torch_ref(
        q.unsqueeze(0), k_cache[:kv_len].unsqueeze(0), v_cache[:kv_len].unsqueeze(0),
        torch.tensor([kv_len]), attn_shard["wo"], is_local=is_local, window=cfg.local_attention_window,
    )[0]
    attn_full = reduce(attn_partial)
    h = _residual_gate(attn_full, x_last, norms["post_attention_norm"], norms["post_attention_residual"], cfg)
    ffn_in = _rms(h, norms["ffn_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if moe_shard is not None:
        routed, shared, w, idx = rank_decode_moe(moe_shard, ffn_in, cfg)
        routed_full = reduce(routed)
        shared_full = reduce(shared)
        routed_normed = F.rms_norm(routed_full.float(), (cfg.hidden_size,), None, cfg.rms_norm_eps)
        exp_scales = moe_shard["expert_output_norm_scale"][idx[0]].float()
        routed_out = torch.sum(w[0].unsqueeze(-1) * routed_normed * exp_scales, dim=0)
        shared_out = _rms(shared_full, moe_shard["shared_norm"], cfg.rms_norm_eps)
        ffn_out = (routed_out + shared_out).to(torch.bfloat16)
    else:
        u = F.relu(F.linear(ffn_in, dense_shard["up"]).float()).square().to(torch.bfloat16)
        ffn_partial = F.linear(u, dense_shard["down"]).float()
        ffn_out = reduce(ffn_partial).to(torch.bfloat16)
    out = _residual_gate(ffn_out, h, norms["post_ffn_norm"], norms["post_ffn_residual"], cfg)
    return out, k, v


def decode_forward(embed: torch.Tensor, layers: list, final_norm: torch.Tensor, head: torch.Tensor,
                   input_ids: torch.Tensor, k_caches: list, v_caches: list, slots: list, kv_len: int,
                   cfg: ErgoConfig, reduce=lambda t: t) -> torch.Tensor:
    """Single-token decode loop: embed -> per-layer serving_decode_step -> final norm -> head -> logits [V].
    layers[i] = {"attn", "moe", "dense", "norms"}. k_caches/v_caches[i] = [S, 128] contiguous per-rank cache."""
    x = F.embedding(input_ids, embed)[0]                 # [H] F32
    for i, layer in enumerate(layers):
        out, k, v = serving_decode_step(layer["attn"], layer["moe"], layer["dense"], layer["norms"],
                                        x, slots[i], k_caches[i], v_caches[i], slots[i], kv_len, i, cfg, reduce)
        x = out.to(torch.bfloat16)
    h = F.rms_norm(x.float(), (cfg.hidden_size,), final_norm.float(), cfg.rms_norm_eps)
    return F.linear(h.to(torch.bfloat16), head)


def prefill_step(attn_shard: dict, moe_shard: dict | None, dense_shard: dict | None, norms: dict,
                 x: torch.Tensor, positions: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                 slot_start: int, layer_idx: int, cfg: ErgoConfig,
                 reduce=lambda t: t) -> torch.Tensor:
    """Per-rank prefill step for S tokens (single chunk). x [S, H] -> out [S, H] (FP32).
    Computes + stores K/V, then multi-token causal/window attention, MoE/dense, residual gates."""
    S = x.shape[0]
    is_local = cfg.is_local_layer(layer_idx)
    attn_in = _rms(x, norms["attention_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    rotary = ErgoRotaryTable(HEAD_DIM, cfg.max_position_embeddings, cfg.rope_theta)
    cos, sin = (rotary.cos_sin(positions) if is_local else (None, None))
    # compute + store K/V (normed + rotated)
    qkv = F.linear(attn_in, attn_shard["wqkv"])                         # [S, 3*d]
    _, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
    k = _rms(k, attn_shard["k_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if is_local:
        k = apply_gptj_rope(k.view(1, S, 1, HEAD_DIM), cos, sin).view(S, HEAD_DIM)
    k_cache[slot_start:slot_start + S] = k
    v_cache[slot_start:slot_start + S] = v
    # attention (multi-token over the S-token sequence) -> rank partial [S, H]
    attn_partial = ergo_gqa_rank_torch_ref(
        attn_in, attn_shard["wqkv"], attn_shard["wo"], attn_shard["q_norm"], attn_shard["k_norm"],
        cos, sin, is_local=is_local, window=cfg.local_attention_window,
    )
    attn_full = reduce(attn_partial)
    h = _residual_gate(attn_full, x, norms["post_attention_norm"], norms["post_attention_residual"], cfg)
    ffn_in = _rms(h, norms["ffn_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if moe_shard is not None:
        out_rows = []
        for t in range(S):
            routed, shared, w, idx = rank_decode_moe(moe_shard, ffn_in[t], cfg)
            routed_full = reduce(routed)
            shared_full = reduce(shared)
            routed_normed = F.rms_norm(routed_full.float(), (cfg.hidden_size,), None, cfg.rms_norm_eps)
            exp_scales = moe_shard["expert_output_norm_scale"][idx[0]].float()
            routed_out = torch.sum(w[0].unsqueeze(-1) * routed_normed * exp_scales, dim=0)
            shared_out = _rms(shared_full, moe_shard["shared_norm"], cfg.rms_norm_eps)
            ffn_out = (routed_out + shared_out).to(torch.bfloat16)
            out_rows.append(_residual_gate(ffn_out, h[t], norms["post_ffn_norm"], norms["post_ffn_residual"], cfg))
        return torch.stack(out_rows)
    u = F.relu(F.linear(ffn_in, dense_shard["up"]).float()).square().to(torch.bfloat16)
    ffn_partial = F.linear(u, dense_shard["down"]).float()
    ffn_out = reduce(ffn_partial).to(torch.bfloat16)
    return _residual_gate(ffn_out, h, norms["post_ffn_norm"], norms["post_ffn_residual"], cfg)


def prefill_forward(embed: torch.Tensor, layers: list, final_norm: torch.Tensor, head: torch.Tensor,
                    input_ids: torch.Tensor, k_caches: list, v_caches: list, slot_start: int,
                    cfg: ErgoConfig, reduce=lambda t: t) -> torch.Tensor:
    """Multi-token prefill loop: embed -> per-layer prefill_step -> final norm -> head -> logits [S, V].
    layers[i] = {"attn", "moe", "dense", "norms"}; k_caches/v_caches[i] = [slots, 128]."""
    S = input_ids.shape[0]
    x = F.embedding(input_ids, embed)                          # [S, H] F32
    positions = torch.arange(slot_start, slot_start + S)
    for i, layer in enumerate(layers):
        x = prefill_step(layer["attn"], layer["moe"], layer["dense"], layer["norms"], x, positions,
                         k_caches[i], v_caches[i], slot_start, i, cfg, reduce)
        x = x.to(torch.bfloat16)
    h = F.rms_norm(x.float(), (cfg.hidden_size,), final_norm.float(), cfg.rms_norm_eps)
    return F.linear(h.to(torch.bfloat16), head)


def gather_kv(cache: torch.Tensor, block_table: torch.Tensor, context_lens: torch.Tensor,
              page_size: int) -> torch.Tensor:
    """Gather a contiguous [B, S, d] slice from a paged cache [slots, d].
    Token i of sequence b lives at slot block_table[b, i//page_size]*page_size + i%page_size."""
    B = block_table.shape[0]
    S = int(context_lens.max().item())
    d = cache.shape[-1]
    i = torch.arange(S, device=cache.device)
    pages = block_table[:, i // page_size]                     # [B, S]
    slots = pages * page_size + (i % page_size)                # [B, S]
    mask = i.unsqueeze(0) < context_lens.unsqueeze(1)          # [B, S]
    slots = torch.where(mask, slots, torch.zeros_like(slots))
    return cache[slots]                                        # [B, S, d]


def decode_step(attn_shard: dict, moe_shard: dict | None, dense_shard: dict | None, norms: dict,
                x_last: torch.Tensor, position: int, k_cache: torch.Tensor, v_cache: torch.Tensor,
                kv_len: int, layer_idx: int, cfg: ErgoConfig, reduce=lambda t: t) -> torch.Tensor:
    """Full per-rank decode step for one token. x_last [H]; returns [H] FP32.
    `reduce` is the TP AllReduce (identity for a single-rank reference)."""
    is_local = cfg.is_local_layer(layer_idx)
    attn_in = _rms(x_last, norms["attention_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    attn_partial = rank_decode_attention(attn_shard, attn_in, position, k_cache, v_cache, kv_len, cfg, is_local)
    attn_full = reduce(attn_partial)
    h = _residual_gate(attn_full, x_last, norms["post_attention_norm"], norms["post_attention_residual"], cfg)
    ffn_in = _rms(h, norms["ffn_norm"], cfg.rms_norm_eps).to(torch.bfloat16)
    if moe_shard is not None:
        routed, shared, w, idx = rank_decode_moe(moe_shard, ffn_in, cfg)
        routed_full = reduce(routed)
        shared_full = reduce(shared)
        routed_normed = F.rms_norm(routed_full.float(), (cfg.hidden_size,), None, cfg.rms_norm_eps)
        exp_scales = moe_shard["expert_output_norm_scale"][idx[0]].float()
        routed_out = torch.sum(w[0].unsqueeze(-1) * routed_normed * exp_scales, dim=0)
        shared_out = _rms(shared_full, moe_shard["shared_norm"], cfg.rms_norm_eps)
        ffn_out = (routed_out + shared_out).to(torch.bfloat16)
    else:
        u = F.relu(F.linear(ffn_in, dense_shard["up"]).float()).square().to(torch.bfloat16)
        ffn_partial = F.linear(u, dense_shard["down"]).float()
        ffn_out = reduce(ffn_partial).to(torch.bfloat16)
    return _residual_gate(ffn_out, h, norms["post_ffn_norm"], norms["post_ffn_residual"], cfg)
