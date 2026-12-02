"""Compiled 64-rank Neuron NKI device runner for Amazon-FMR/Ergo.

Defines 9 stateless compiled graph shells shared across all 64 layers (plus eager CPU parity mode
for bit-accurate unit testing without a Trainium2 host):
  1. ErgoNeuronEmbed (vocab-parallel masked F32 embedding + AllReduce)
  2. ErgoNeuronFinalHead (F32 RMSNorm + vocab-parallel BF16 head + one-hot greedy AllReduce)
  3. ErgoNeuronDensePrefill (Layer 0 full block + NKI flash prefill)
  4. ErgoNeuronDenseDecode (Layer 0 full block + in-place KV cache update + NKI KV decode)
  5. ErgoNeuronMoEPrefillAttn (local W=512 & global MoE prefill attention half -> 2 NEFFs)
  6. ErgoNeuronMoEPrefillFFNChunk (chunked MXFP4 v2 + shared FFN + 1 coalesced AllReduce + norms)
  7. ErgoNeuronMoEDecode (local W=512 & global full MoE layer decode -> 2 NEFFs)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import ergo_gqa, ergo_moe_mxfp4
from ..kernels.ergo_gqa import (
    HEAD_DIM,
    KV_BLOCK,
    build_decode_kv_mask,
    build_prefill_tile_masks,
    ergo_gqa_decode_kernel,
    ergo_gqa_prefill_kernel,
    pack_kv_cache_blocks,
)
from ..kernels.ergo_moe_mxfp4 import (
    V2_GROUP_DEFAULT,
    V2_RING_DEFAULT,
    ergo_moe_mxfp4_v2_kernel,
    ergo_moe_mxfp4_v2_torch_ref,
    from_v2_partials,
)
from ..kernels.shell import kernel_rev
from .ergo import ErgoConfig, ErgoRotaryTable, apply_gptj_rope, route_ergo_topk
from .ergo_loader import ErgoCheckpoint, assert_rank_weight_budget, load_layer_shard, load_top_level_shard

GQA_DECODE_REV = kernel_rev(ergo_gqa.__file__, "    def ergo_gqa_decode_kernel(", "    def ergo_gqa_prefill_kernel(")
GQA_PREFILL_REV = kernel_rev(
    ergo_gqa.__file__, "    def ergo_gqa_prefill_kernel(", "    ergo_gqa_prefill_kernel = None"
)
MOE_V2_REV = kernel_rev(
    ergo_moe_mxfp4.__file__,
    "    def ergo_moe_mxfp4_v2_kernel(",
    "    ergo_moe_mxfp4_v2_kernel = None",
)


def _all_reduce_sum(x: torch.Tensor, group: list[int], reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None):
    if reduce_fn is not None:
        return reduce_fn(x)
    import torch.distributed._functional_collectives as funcol

    return funcol.all_reduce(x, "sum", group)


def _rms_norm(
    x: torch.Tensor,
    w: torch.Tensor | None,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Explicit FP32 RMSNorm using FakeTensor-safe scalar math."""
    xf = x.float()
    y = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    if w is not None:
        y = y * w.float()
    return y if out_dtype is None else y.to(out_dtype)


def _variance_residual(branch: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale.float()
    beta = torch.sigmoid(s)
    small_beta = torch.sigmoid(s.clamp(max=1.0))
    direct = torch.sqrt(1.0 - small_beta * small_beta)
    src_scale = s.clamp(min=1.0, max=80.0)
    src_tail = beta * torch.sqrt(2.0 * torch.exp(-src_scale) + torch.exp(-2.0 * src_scale))
    tail_exp = torch.exp(-0.5 * s.clamp(min=80.0))
    ext_tail = beta * tail_exp * torch.sqrt(2.0 + tail_exp * tail_exp)
    tail = torch.where(s <= torch.full_like(s, 80.0), src_tail, ext_tail)
    alpha = torch.where(s < torch.full_like(s, 1.0), direct, tail)
    return beta * branch.float() + alpha * residual.float()


def _update_kv_blocks_inplace(
    k_blocks: torch.Tensor,  # [B, N_blk, 128_d, 128_k]
    v_blocks: torch.Tensor,  # [B, N_blk, 128_k, 128_d]
    k_new: torch.Tensor,  # [B, 128_d]
    v_new: torch.Tensor,  # [B, 128_d]
    slot_blk: torch.Tensor,  # [B] int64 block index
    slot_off: torch.Tensor,  # [B] int64 offset in [0..127]
) -> None:
    """In-place scatter of one decode step's K/V [B, 128] into blocked NKI KV cache."""
    bsz, n_blk, d_dim, k_blk = k_blocks.shape
    b_idx = torch.arange(bsz, device=k_blocks.device, dtype=torch.long)
    flat_v_slot = (b_idx * n_blk + slot_blk) * k_blk + slot_off
    v_blocks.view(bsz * n_blk * k_blk, d_dim).index_put_((flat_v_slot,), v_new)

    # Scatter K [B, 128_d] into column (b, slot_blk, :, slot_off) of [B, N_blk, 128_d, 128_k].
    d_idx = torch.arange(d_dim, device=k_blocks.device, dtype=torch.long).view(1, d_dim)
    b_col = b_idx.view(bsz, 1).expand(bsz, d_dim)
    blk_col = slot_blk.view(bsz, 1).expand(bsz, d_dim)
    off_col = slot_off.view(bsz, 1).expand(bsz, d_dim)
    k_blocks.index_put_((b_col, blk_col, d_idx, off_col), k_new)


class ErgoNeuronEmbed(nn.Module):
    """Vocab-parallel F32 token embedding with masked AllReduce."""

    def __init__(
        self,
        tp_size: int,
        vocab_rows: int,
        vocab_start: int = 0,
        *,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.tp_size = int(tp_size)
        self.vocab_rows = int(vocab_rows)
        self.group = list(range(self.tp_size))
        self.reduce_fn = reduce_fn
        # Registered buffer read before tok_embeddings so Dynamo orders inputs identically on every rank.
        self.register_buffer("vocab_start_t", torch.tensor(int(vocab_start), dtype=torch.int64), persistent=False)

    def forward(self, input_ids: torch.Tensor, tok_embeddings: torch.Tensor) -> torch.Tensor:
        local = input_ids.to(torch.int64) - self.vocab_start_t
        mine = (local >= 0) & (local < self.vocab_rows)
        e = F.embedding(local.clamp(0, self.vocab_rows - 1), tok_embeddings)
        if self.tp_size == 1:
            return e
        masked = torch.where(mine.unsqueeze(-1), e, torch.zeros_like(e))
        return _all_reduce_sum(masked, self.group, self.reduce_fn)


class ErgoNeuronFinalHead(nn.Module):
    """F32 final RMSNorm + BF16 vocab-parallel LM head + one-hot greedy AllReduce (no all_gather)."""

    def __init__(
        self,
        tp_size: int,
        vocab_size: int,
        vocab_rows: int,
        rms_norm_eps: float,
        vocab_start: int = 0,
        *,
        return_full_logits: bool = False,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.tp_size = int(tp_size)
        self.vocab_size = int(vocab_size)
        self.vocab_rows = int(vocab_rows)
        self.rms_norm_eps = float(rms_norm_eps)
        self.return_full_logits = bool(return_full_logits)
        self.group = list(range(self.tp_size))
        self.reduce_fn = reduce_fn
        self.register_buffer("vocab_start_t", torch.tensor(int(vocab_start), dtype=torch.int64), persistent=False)

    def forward(
        self,
        x_last: torch.Tensor,  # [B, H] F32
        norm_w: torch.Tensor,  # [H] F32
        output_w: torch.Tensor,  # [Vr, H] BF16
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, _ = x_last.shape
        final_h = _rms_norm(x_last, norm_w, self.rms_norm_eps, out_dtype=torch.bfloat16)
        local = F.linear(final_h, output_w).float()  # [B, Vr]
        if self.return_full_logits:
            if self.tp_size == 1:
                return local[:, : self.vocab_size]
            mine = (torch.arange(self.tp_size, device=x_last.device) * self.vocab_rows == self.vocab_start_t).to(
                local.dtype
            )
            full = (local.unsqueeze(1) * mine.view(1, -1, 1)).reshape(bsz, self.tp_size * self.vocab_rows)
            return _all_reduce_sum(full, self.group, self.reduce_fn)[:, : self.vocab_size]

        cols = torch.arange(self.vocab_rows, device=x_last.device, dtype=torch.int64).view(1, -1) + self.vocab_start_t
        local_masked = torch.where(cols < self.vocab_size, local, torch.full_like(local, -1e30))
        l_val, l_idx = local_masked.max(dim=-1, keepdim=True)
        if self.tp_size == 1:
            return l_idx.squeeze(1).to(torch.int64), l_val.squeeze(1)

        pair = torch.cat((l_val, l_idx.to(torch.float32) + self.vocab_start_t.to(torch.float32)), dim=1)  # [B, 2]
        mine = (torch.arange(self.tp_size, device=x_last.device) * self.vocab_rows == self.vocab_start_t).to(
            torch.float32
        )
        full = (pair.unsqueeze(1) * mine.view(1, -1, 1)).reshape(bsz, self.tp_size * 2)
        reduced = _all_reduce_sum(full, self.group, self.reduce_fn).view(bsz, self.tp_size, 2)
        win_val, best_rank = reduced[:, :, 0].max(dim=-1, keepdim=True)
        win_tok = reduced[:, :, 1].gather(1, best_rank).squeeze(1).to(torch.int64)
        return win_tok, win_val.squeeze(1)


class ErgoNeuronDensePrefill(nn.Module):
    """Layer-0 dense prefill block (GQA prefill + norms + residuals + ReLU^2 dense FFN)."""

    def __init__(
        self,
        cfg: ErgoConfig,
        tp_world: int = 64,
        *,
        use_nki: bool = True,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_world = int(tp_world)
        self.group = list(range(self.tp_world))
        self.use_nki = bool(use_nki)
        self.reduce_fn = reduce_fn
        self.window_blks = cfg.local_attention_window // KV_BLOCK
        self.attn_scale = float(cfg.head_dim**-0.5)
        self.q_w = (cfg.num_attention_heads // self.tp_world) * cfg.head_dim
        self.kv_w = (
            1 if self.tp_world >= cfg.num_key_value_heads else cfg.num_key_value_heads // self.tp_world
        ) * cfg.head_dim

    def forward(
        self,
        x_res: torch.Tensor,  # [T, H] F32
        cos: torch.Tensor,  # [T, 64] F32
        sin: torch.Tensor,  # [T, 64] F32
        diag_mask: torch.Tensor,  # [128, 128] F32
        win_mask: torch.Tensor,  # [128, 128] F32
        attention_norm: torch.Tensor,
        wqkv: torch.Tensor,
        wo: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        post_attention_norm: torch.Tensor,
        post_attention_residual_scale: torch.Tensor,
        ffn_norm: torch.Tensor,
        dense_up: torch.Tensor,
        dense_down: torch.Tensor,
        post_ffn_norm: torch.Tensor,
        post_ffn_residual_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq, _ = x_res.shape
        n_blk = seq // KV_BLOCK
        attn_in = _rms_norm(x_res.to(torch.bfloat16), attention_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        qkv = F.linear(attn_in, wqkv)
        q, k, v = qkv.split((self.q_w, self.kv_w, self.kv_w), dim=-1)
        q = _rms_norm(q.view(1, seq, -1, HEAD_DIM), q_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        k = _rms_norm(k.view(1, seq, -1, HEAD_DIM), k_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        v = v.view(1, seq, -1, HEAD_DIM)
        q = apply_gptj_rope(q, cos[None, :, :], sin[None, :, :])
        k = apply_gptj_rope(k, cos[None, :, :], sin[None, :, :])

        if self.use_nki:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from trnrt import platform

            q_blks = q.view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
            k_blks = k.view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
            v_blks = v.view(n_blk, KV_BLOCK, HEAD_DIM).contiguous()
            ctx = wrap_nki(ergo_gqa_prefill_kernel)[platform.nki_grid()](
                q_blocks=q_blks,
                k_blocks=k_blks,
                v_blocks=v_blks,
                diag_mask_f32=diag_mask,
                win_mask_f32=win_mask,
                scale_f32=self.attn_scale,
                is_local=1,
                window_blks=self.window_blks,
                rev=GQA_PREFILL_REV,
            ).view(seq, self.q_w)
        else:
            k_blks = k.view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
            v_blks = v.view(n_blk, KV_BLOCK, HEAD_DIM).contiguous()
            idx = torch.arange(seq, device=x_res.device)
            dist = idx[:, None] - idx[None, :]
            mask = (dist >= 0) & (dist < self.cfg.local_attention_window)
            rep = self.q_w // self.kv_w
            k_r = k.transpose(1, 2).repeat_interleave(rep, dim=1)
            v_r = v.transpose(1, 2).repeat_interleave(rep, dim=1)
            ctx = (
                F.scaled_dot_product_attention(
                    q.transpose(1, 2), k_r, v_r, attn_mask=mask, scale=self.attn_scale, is_causal=False
                )
                .transpose(1, 2)
                .contiguous()
                .view(seq, self.q_w)
            )

        attn_partial = F.linear(ctx, wo)
        attn_sum = _all_reduce_sum(attn_partial, self.group, self.reduce_fn) if self.tp_world > 1 else attn_partial
        post_attn = _rms_norm(attn_sum, post_attention_norm, self.cfg.rms_norm_eps)
        h_mid = _variance_residual(post_attn, x_res, post_attention_residual_scale)

        ffn_in = _rms_norm(h_mid.to(torch.bfloat16), ffn_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        u = F.linear(ffn_in, dense_up)
        act = F.relu(u.float()).square().to(torch.bfloat16)
        ffn_partial = F.linear(act, dense_down)
        ffn_sum = _all_reduce_sum(ffn_partial, self.group, self.reduce_fn) if self.tp_world > 1 else ffn_partial
        post_ffn = _rms_norm(ffn_sum, post_ffn_norm, self.cfg.rms_norm_eps)
        x_out = _variance_residual(post_ffn, h_mid, post_ffn_residual_scale)
        return x_out, k_blks, v_blks


class ErgoNeuronDenseDecode(nn.Module):
    """Layer-0 dense decode block with KV cache update and ReLU^2 dense FFN."""

    def __init__(
        self,
        cfg: ErgoConfig,
        tp_world: int = 64,
        *,
        use_nki: bool = True,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_world = int(tp_world)
        self.group = list(range(self.tp_world))
        self.use_nki = bool(use_nki)
        self.reduce_fn = reduce_fn
        self.attn_scale = float(cfg.head_dim**-0.5)
        self.q_w = (cfg.num_attention_heads // self.tp_world) * cfg.head_dim
        self.kv_w = (
            1 if self.tp_world >= cfg.num_key_value_heads else cfg.num_key_value_heads // self.tp_world
        ) * cfg.head_dim

    def forward(
        self,
        x_res: torch.Tensor,  # [B, H] F32
        cos: torch.Tensor,  # [B, 64] F32
        sin: torch.Tensor,  # [B, 64] F32
        k_blocks: torch.Tensor,  # [B, N_blk, 128, 128] BF16
        v_blocks: torch.Tensor,  # [B, N_blk, 128, 128] BF16
        mask_blocks: torch.Tensor,  # [B, N_blk, 1, 128] F32
        slot_blk: torch.Tensor,  # [B] int64
        slot_off: torch.Tensor,  # [B] int64
        attention_norm: torch.Tensor,
        wqkv: torch.Tensor,
        wo: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        post_attention_norm: torch.Tensor,
        post_attention_residual_scale: torch.Tensor,
        ffn_norm: torch.Tensor,
        dense_up: torch.Tensor,
        dense_down: torch.Tensor,
        post_ffn_norm: torch.Tensor,
        post_ffn_residual_scale: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _ = x_res.shape
        attn_in = _rms_norm(x_res.to(torch.bfloat16), attention_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        qkv = F.linear(attn_in, wqkv)
        q, k, v = qkv.split((self.q_w, self.kv_w, self.kv_w), dim=-1)
        q = _rms_norm(q.view(bsz, 1, -1, HEAD_DIM), q_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        k = _rms_norm(k.view(bsz, 1, -1, HEAD_DIM), k_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        v = v.view(bsz, 1, -1, HEAD_DIM)
        q = apply_gptj_rope(q, cos[:, None, :], sin[:, None, :])
        k = apply_gptj_rope(k, cos[:, None, :], sin[:, None, :])

        k_new = k.view(bsz, self.kv_w)
        v_new = v.view(bsz, self.kv_w)
        _update_kv_blocks_inplace(k_blocks, v_blocks, k_new, v_new, slot_blk, slot_off)

        if self.use_nki:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from trnrt import platform

            ctx = wrap_nki(ergo_gqa_decode_kernel)[platform.nki_grid()](
                q_in=q.view(bsz, HEAD_DIM).t().contiguous(),
                k_blocks=k_blocks,
                v_blocks=v_blocks,
                mask_blocks=mask_blocks,
                scale_f32=self.attn_scale,
                rev=GQA_DECODE_REV,
            )
        else:
            n_blk = k_blocks.shape[1]
            k_seq = k_blocks.permute(0, 1, 3, 2).reshape(bsz, n_blk * KV_BLOCK, HEAD_DIM)
            v_seq = v_blocks.reshape(bsz, n_blk * KV_BLOCK, HEAD_DIM)
            scores = torch.bmm(q.view(bsz, 1, HEAD_DIM).float(), k_seq.float().transpose(1, 2)) * self.attn_scale
            scores = scores + mask_blocks.view(bsz, 1, n_blk * KV_BLOCK)
            probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
            ctx = torch.bmm(probs.float(), v_seq.float()).squeeze(1).to(torch.bfloat16)

        attn_partial = F.linear(ctx, wo)
        attn_sum = _all_reduce_sum(attn_partial, self.group, self.reduce_fn) if self.tp_world > 1 else attn_partial
        post_attn = _rms_norm(attn_sum, post_attention_norm, self.cfg.rms_norm_eps)
        h_mid = _variance_residual(post_attn, x_res, post_attention_residual_scale)

        ffn_in = _rms_norm(h_mid.to(torch.bfloat16), ffn_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        u = F.linear(ffn_in, dense_up)
        act = F.relu(u.float()).square().to(torch.bfloat16)
        ffn_partial = F.linear(act, dense_down)
        ffn_sum = _all_reduce_sum(ffn_partial, self.group, self.reduce_fn) if self.tp_world > 1 else ffn_partial
        post_ffn = _rms_norm(ffn_sum, post_ffn_norm, self.cfg.rms_norm_eps)
        return _variance_residual(post_ffn, h_mid, post_ffn_residual_scale)


class ErgoNeuronMoEPrefillAttn(nn.Module):
    """MoE layer prefill attention half (is_local=True -> W=512+RoPE, is_local=False -> global NoPE)."""

    def __init__(
        self,
        cfg: ErgoConfig,
        tp_world: int = 64,
        *,
        is_local: bool,
        use_nki: bool = True,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_world = int(tp_world)
        self.group = list(range(self.tp_world))
        self.is_local = bool(is_local)
        self.use_nki = bool(use_nki)
        self.reduce_fn = reduce_fn
        self.window_blks = cfg.local_attention_window // KV_BLOCK
        self.attn_scale = float(cfg.head_dim**-0.5)
        if not self.is_local and cfg.global_attention_scale is not None:
            self.attn_scale *= float(cfg.global_attention_scale)
        self.q_w = (cfg.num_attention_heads // self.tp_world) * cfg.head_dim
        self.kv_w = (
            1 if self.tp_world >= cfg.num_key_value_heads else cfg.num_key_value_heads // self.tp_world
        ) * cfg.head_dim

    def forward(
        self,
        x_res: torch.Tensor,  # [T, H] F32
        cos: torch.Tensor,  # [T, 64] F32
        sin: torch.Tensor,  # [T, 64] F32
        diag_mask: torch.Tensor,  # [128, 128] F32
        win_mask: torch.Tensor,  # [128, 128] F32
        attention_norm: torch.Tensor,
        wqkv: torch.Tensor,
        wo: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        post_attention_norm: torch.Tensor,
        post_attention_residual_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq, _ = x_res.shape
        n_blk = seq // KV_BLOCK
        attn_in = _rms_norm(x_res.to(torch.bfloat16), attention_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        qkv = F.linear(attn_in, wqkv)
        q, k, v = qkv.split((self.q_w, self.kv_w, self.kv_w), dim=-1)
        q = _rms_norm(q.view(1, seq, -1, HEAD_DIM), q_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        k = _rms_norm(k.view(1, seq, -1, HEAD_DIM), k_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        v = v.view(1, seq, -1, HEAD_DIM)
        if self.is_local:
            q = apply_gptj_rope(q, cos[None, :, :], sin[None, :, :])
            k = apply_gptj_rope(k, cos[None, :, :], sin[None, :, :])

        if self.use_nki:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from trnrt import platform

            q_blks = q.view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
            k_blks = k.view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
            v_blks = v.view(n_blk, KV_BLOCK, HEAD_DIM).contiguous()
            ctx = wrap_nki(ergo_gqa_prefill_kernel)[platform.nki_grid()](
                q_blocks=q_blks,
                k_blocks=k_blks,
                v_blocks=v_blks,
                diag_mask_f32=diag_mask,
                win_mask_f32=win_mask,
                scale_f32=self.attn_scale,
                is_local=1 if self.is_local else 0,
                window_blks=self.window_blks,
                rev=GQA_PREFILL_REV,
            ).view(seq, self.q_w)
        else:
            k_blks = k.view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
            v_blks = v.view(n_blk, KV_BLOCK, HEAD_DIM).contiguous()
            idx = torch.arange(seq, device=x_res.device)
            dist = idx[:, None] - idx[None, :]
            mask = dist >= 0
            if self.is_local:
                mask = mask & (dist < self.cfg.local_attention_window)
            rep = self.q_w // self.kv_w
            k_r = k.transpose(1, 2).repeat_interleave(rep, dim=1)
            v_r = v.transpose(1, 2).repeat_interleave(rep, dim=1)
            ctx = (
                F.scaled_dot_product_attention(
                    q.transpose(1, 2), k_r, v_r, attn_mask=mask, scale=self.attn_scale, is_causal=False
                )
                .transpose(1, 2)
                .contiguous()
                .view(seq, self.q_w)
            )

        attn_partial = F.linear(ctx, wo)
        attn_sum = _all_reduce_sum(attn_partial, self.group, self.reduce_fn) if self.tp_world > 1 else attn_partial
        post_attn = _rms_norm(attn_sum, post_attention_norm, self.cfg.rms_norm_eps)
        return _variance_residual(post_attn, x_res, post_attention_residual_scale), k_blks, v_blks


def _run_moe_ffn_body(
    cfg: ErgoConfig,
    h_mid: torch.Tensor,  # [B_or_C, H] F32
    ffn_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    blob_u8: torch.Tensor,
    expert_output_norm_scale: torch.Tensor,
    shared_up_proj: torch.Tensor,
    shared_down_proj: torch.Tensor,
    shared_norm: torch.Tensor,
    post_ffn_norm: torch.Tensor,
    post_ffn_residual_scale: torch.Tensor,
    group: list[int],
    *,
    use_nki: bool,
    gather_hw: int = 1,
    reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    bsz, h_dim = h_mid.shape
    top_k = cfg.num_experts_per_tok
    ffn_in = _rms_norm(h_mid.to(torch.bfloat16), ffn_norm, cfg.rms_norm_eps, out_dtype=torch.bfloat16)
    weights, idx = route_ergo_topk(
        ffn_in,
        gate_kernel,
        router_bias,
        top_k,
        cfg.moe_routed_scaling_factor,
    )
    if use_nki:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from trnrt import platform

        c_tiles = h_dim // 128
        x_tc = ffn_in.view(bsz, c_tiles, 128).permute(2, 0, 1).contiguous()
        q_sz = V2_GROUP_DEFAULT if bsz * top_k >= 4 else 1
        out_tc = wrap_nki(ergo_moe_mxfp4_v2_kernel)[platform.nki_grid()](
            x_tc=x_tc,
            idx_i32=idx.to(torch.int32),
            blob_u8=blob_u8,
            group=q_sz,
            ring=V2_RING_DEFAULT,
            gather_hw=int(gather_hw),
            rev=MOE_V2_REV,
        )
        partials = from_v2_partials(out_tc, bsz, top_k)
    else:
        partials = ergo_moe_mxfp4_v2_torch_ref(ffn_in, idx.to(torch.int32), blob_u8)

    su = ffn_in @ shared_up_proj
    sa = F.relu(su.float()).square().to(torch.bfloat16)
    shared_local = (sa @ shared_down_proj).unsqueeze(1)
    comb = torch.cat((partials, shared_local), dim=1)
    ffn_reduced = _all_reduce_sum(comb, group, reduce_fn) if len(group) > 1 else comb

    expert_partial = ffn_reduced[:, :top_k, :]
    shared_partial = ffn_reduced[:, top_k, :]
    flat_normed = _rms_norm(expert_partial, None, cfg.rms_norm_eps)
    exp_scales = expert_output_norm_scale[idx].float()
    routed_out = torch.sum((flat_normed * exp_scales).to(torch.bfloat16).float() * weights.unsqueeze(-1), dim=1)
    shared_out = _rms_norm(shared_partial, shared_norm, cfg.rms_norm_eps)
    ffn_out = (routed_out + shared_out).to(torch.bfloat16)
    post_ffn = _rms_norm(ffn_out, post_ffn_norm, cfg.rms_norm_eps)
    return _variance_residual(post_ffn, h_mid, post_ffn_residual_scale)


class ErgoNeuronMoEPrefillFFNChunk(nn.Module):
    """Chunked prefill MoE + shared FFN with one coalesced AllReduce and ErgoResidual."""

    def __init__(
        self,
        cfg: ErgoConfig,
        tp_world: int = 64,
        *,
        use_nki: bool = True,
        gather_hw: int = 1,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.group = list(range(int(tp_world)))
        self.use_nki = bool(use_nki)
        self.gather_hw = int(gather_hw)
        self.reduce_fn = reduce_fn

    def forward(
        self,
        h_mid: torch.Tensor,
        ffn_norm: torch.Tensor,
        gate_kernel: torch.Tensor,
        router_bias: torch.Tensor,
        blob_u8: torch.Tensor,
        expert_output_norm_scale: torch.Tensor,
        shared_up_proj: torch.Tensor,
        shared_down_proj: torch.Tensor,
        shared_norm: torch.Tensor,
        post_ffn_norm: torch.Tensor,
        post_ffn_residual_scale: torch.Tensor,
    ) -> torch.Tensor:
        return _run_moe_ffn_body(
            self.cfg,
            h_mid,
            ffn_norm,
            gate_kernel,
            router_bias,
            blob_u8,
            expert_output_norm_scale,
            shared_up_proj,
            shared_down_proj,
            shared_norm,
            post_ffn_norm,
            post_ffn_residual_scale,
            self.group,
            use_nki=self.use_nki,
            gather_hw=self.gather_hw,
            reduce_fn=self.reduce_fn,
        )


class ErgoNeuronMoEDecode(nn.Module):
    """Full MoE layer single-token decode (GQA decode + MoE v2 + shared + 2 AllReduces)."""

    def __init__(
        self,
        cfg: ErgoConfig,
        tp_world: int = 64,
        *,
        is_local: bool,
        use_nki: bool = True,
        gather_hw: int = 1,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_world = int(tp_world)
        self.group = list(range(self.tp_world))
        self.is_local = bool(is_local)
        self.use_nki = bool(use_nki)
        self.gather_hw = int(gather_hw)
        self.reduce_fn = reduce_fn
        self.attn_scale = float(cfg.head_dim**-0.5)
        if not self.is_local and cfg.global_attention_scale is not None:
            self.attn_scale *= float(cfg.global_attention_scale)
        self.q_w = (cfg.num_attention_heads // self.tp_world) * cfg.head_dim
        self.kv_w = (
            1 if self.tp_world >= cfg.num_key_value_heads else cfg.num_key_value_heads // self.tp_world
        ) * cfg.head_dim

    def forward(
        self,
        x_res: torch.Tensor,  # [B, H] F32
        cos: torch.Tensor,  # [B, 64] F32
        sin: torch.Tensor,  # [B, 64] F32
        k_blocks: torch.Tensor,  # [B, N_blk, 128, 128] BF16
        v_blocks: torch.Tensor,  # [B, N_blk, 128, 128] BF16
        mask_blocks: torch.Tensor,  # [B, N_blk, 1, 128] F32
        slot_blk: torch.Tensor,  # [B] int64
        slot_off: torch.Tensor,  # [B] int64
        attention_norm: torch.Tensor,
        wqkv: torch.Tensor,
        wo: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        post_attention_norm: torch.Tensor,
        post_attention_residual_scale: torch.Tensor,
        ffn_norm: torch.Tensor,
        gate_kernel: torch.Tensor,
        router_bias: torch.Tensor,
        blob_u8: torch.Tensor,
        expert_output_norm_scale: torch.Tensor,
        shared_up_proj: torch.Tensor,
        shared_down_proj: torch.Tensor,
        shared_norm: torch.Tensor,
        post_ffn_norm: torch.Tensor,
        post_ffn_residual_scale: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _ = x_res.shape
        attn_in = _rms_norm(x_res.to(torch.bfloat16), attention_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        qkv = F.linear(attn_in, wqkv)
        q, k, v = qkv.split((self.q_w, self.kv_w, self.kv_w), dim=-1)
        q = _rms_norm(q.view(bsz, 1, -1, HEAD_DIM), q_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        k = _rms_norm(k.view(bsz, 1, -1, HEAD_DIM), k_norm, self.cfg.rms_norm_eps, out_dtype=torch.bfloat16)
        v = v.view(bsz, 1, -1, HEAD_DIM)
        if self.is_local:
            q = apply_gptj_rope(q, cos[:, None, :], sin[:, None, :])
            k = apply_gptj_rope(k, cos[:, None, :], sin[:, None, :])

        _update_kv_blocks_inplace(
            k_blocks, v_blocks, k.view(bsz, self.kv_w), v.view(bsz, self.kv_w), slot_blk, slot_off
        )

        if self.use_nki:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from trnrt import platform

            ctx = wrap_nki(ergo_gqa_decode_kernel)[platform.nki_grid()](
                q_in=q.view(bsz, HEAD_DIM).t().contiguous(),
                k_blocks=k_blocks,
                v_blocks=v_blocks,
                mask_blocks=mask_blocks,
                scale_f32=self.attn_scale,
                rev=GQA_DECODE_REV,
            )
        else:
            n_blk = k_blocks.shape[1]
            k_seq = k_blocks.permute(0, 1, 3, 2).reshape(bsz, n_blk * KV_BLOCK, HEAD_DIM)
            v_seq = v_blocks.reshape(bsz, n_blk * KV_BLOCK, HEAD_DIM)
            scores = torch.bmm(q.view(bsz, 1, HEAD_DIM).float(), k_seq.float().transpose(1, 2)) * self.attn_scale
            scores = scores + mask_blocks.view(bsz, 1, n_blk * KV_BLOCK)
            probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
            ctx = torch.bmm(probs.float(), v_seq.float()).squeeze(1).to(torch.bfloat16)

        attn_partial = F.linear(ctx, wo)
        attn_sum = _all_reduce_sum(attn_partial, self.group, self.reduce_fn) if self.tp_world > 1 else attn_partial
        post_attn = _rms_norm(attn_sum, post_attention_norm, self.cfg.rms_norm_eps)
        h_mid = _variance_residual(post_attn, x_res, post_attention_residual_scale)

        return _run_moe_ffn_body(
            self.cfg,
            h_mid,
            ffn_norm,
            gate_kernel,
            router_bias,
            blob_u8,
            expert_output_norm_scale,
            shared_up_proj,
            shared_down_proj,
            shared_norm,
            post_ffn_norm,
            post_ffn_residual_scale,
            self.group,
            use_nki=self.use_nki,
            gather_hw=self.gather_hw,
            reduce_fn=self.reduce_fn,
        )


def build_local_ring_mask(
    bsz: int,
    total_len: int,
    *,
    window: int = 512,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build [B, window // 128, 1, 128] FP32 mask for ring-indexed local KV cache."""
    n_blk = window // KV_BLOCK
    if total_len >= window:
        return torch.zeros(bsz, n_blk, 1, KV_BLOCK, dtype=torch.float32, device=device)
    return build_decode_kv_mask(
        bsz, window, torch.full((bsz,), total_len, dtype=torch.long), is_local=True, window=window, device=device
    )


class ErgoNeuronRunner:
    """64-rank Neuron executor sharing 9 compiled stateless graphs across all 64 Ergo layers."""

    def __init__(
        self,
        cfg: ErgoConfig,
        top_level: dict[str, torch.Tensor],
        layer_shards: list[dict[str, torch.Tensor]],
        *,
        tp_world: int = 64,
        prefill_len: int = 2048,
        prefill_ffn_chunk: int = 16,
        decode_kv_global: int = 4096,
        device: torch.device,
        backend_fn=None,
        use_nki: bool = True,
        gather_hw: int = 1,
    ) -> None:
        self.cfg = cfg
        self.tp_world = int(tp_world)
        self.prefill_len = int(prefill_len)
        self.prefill_ffn_chunk = int(prefill_ffn_chunk)
        self.decode_kv_global = int(decode_kv_global)
        self.device = device
        self.active_layers = len(layer_shards)
        assert_rank_weight_budget(top_level, layer_shards, max_gib=18.5)

        def _move_dict(d: dict[str, object]) -> dict[str, object]:
            return {
                k: (v.to(device) if isinstance(v, torch.Tensor) and k != "exact_tiles" else v) for k, v in d.items()
            }

        self.top = _move_dict(top_level)
        self.layers = [_move_dict(sh) for sh in layer_shards]
        vocab_rows = -(-cfg.vocab_size // self.tp_world)
        vocab_start = int(top_level["vocab_start"])

        self.embed_mod = ErgoNeuronEmbed(self.tp_world, vocab_rows, vocab_start).to(device)
        self.head_mod = ErgoNeuronFinalHead(
            self.tp_world, cfg.vocab_size, vocab_rows, cfg.rms_norm_eps, vocab_start
        ).to(device)
        self.dense_prefill_mod = ErgoNeuronDensePrefill(cfg, self.tp_world, use_nki=use_nki).to(device)
        self.dense_decode_mod = ErgoNeuronDenseDecode(cfg, self.tp_world, use_nki=use_nki).to(device)
        self.moe_prefill_attn_local_mod = ErgoNeuronMoEPrefillAttn(
            cfg, self.tp_world, is_local=True, use_nki=use_nki
        ).to(device)
        self.moe_prefill_attn_global_mod = ErgoNeuronMoEPrefillAttn(
            cfg, self.tp_world, is_local=False, use_nki=use_nki
        ).to(device)
        self.moe_prefill_ffn_mod = ErgoNeuronMoEPrefillFFNChunk(
            cfg, self.tp_world, use_nki=use_nki, gather_hw=gather_hw
        ).to(device)
        self.moe_decode_local_mod = ErgoNeuronMoEDecode(
            cfg, self.tp_world, is_local=True, use_nki=use_nki, gather_hw=gather_hw
        ).to(device)
        self.moe_decode_global_mod = ErgoNeuronMoEDecode(
            cfg, self.tp_world, is_local=False, use_nki=use_nki, gather_hw=gather_hw
        ).to(device)

        if backend_fn is not None:
            from trnrt.engine.model_runner import neuronx_cc_args

            opts = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
            for attr in (
                "embed_mod",
                "head_mod",
                "dense_prefill_mod",
                "dense_decode_mod",
                "moe_prefill_attn_local_mod",
                "moe_prefill_attn_global_mod",
                "moe_prefill_ffn_mod",
                "moe_decode_local_mod",
                "moe_decode_global_mod",
            ):
                setattr(
                    self,
                    attr,
                    torch.compile(getattr(self, attr), backend=backend_fn, fullgraph=True, dynamic=False, options=opts),
                )

    @classmethod
    def from_checkpoint(
        cls,
        model_dir: str,
        cfg: ErgoConfig,
        *,
        rank: int,
        tp_world: int = 64,
        prefill_len: int = 2048,
        prefill_ffn_chunk: int = 16,
        decode_kv_global: int = 4096,
        device: torch.device,
        backend_fn=None,
        use_nki: bool = True,
        gather_hw: int = 1,
        max_layers: int = 0,
        load_packed_dir: str | Path | None = None,
        save_packed_dir: str | Path | None = None,
    ) -> ErgoNeuronRunner:
        from .ergo_loader import compute_rank_weight_bytes

        n_layers = cfg.num_hidden_layers if max_layers <= 0 else min(cfg.num_hidden_layers, int(max_layers))
        max_gib = 18.5

        def _move_clean(d: dict[str, object]) -> dict[str, object]:
            out: dict[str, object] = {}
            for k in list(d):
                v = d.pop(k)
                out[k] = v.to(device) if isinstance(v, torch.Tensor) and k != "exact_tiles" else v
            return out

        packed_in = Path(load_packed_dir) / f"rank_{rank:02d}.pt" if load_packed_dir is not None else None
        packed_out = Path(save_packed_dir) / f"rank_{rank:02d}.pt" if save_packed_dir is not None else None

        if packed_in is not None and packed_in.is_file():
            loaded = torch.load(str(packed_in), map_location="cpu", weights_only=True)
            top_cpu = loaded["top"]
            raw_layers = list(loaded["layers"])[:n_layers]
            if len(raw_layers) < n_layers:
                raise ValueError(f"Packed shard {packed_in} has {len(raw_layers)} layers, expected {n_layers}")
            total_bytes = compute_rank_weight_bytes(top_cpu, raw_layers)
            if total_bytes / (1024**3) >= max_gib:
                raise MemoryError(
                    f"Packed rank {rank} weight footprint {total_bytes / (1024**3):.3f} GiB >= {max_gib:.3f}"
                )
            top = _move_clean(top_cpu)
            shards = [_move_clean(sh_cpu) for sh_cpu in raw_layers]
        else:
            ck = ErgoCheckpoint(model_dir)
            top_cpu = load_top_level_shard(ck, cfg, rank=rank, tp=tp_world, vocab_parallel=True)
            total_bytes = compute_rank_weight_bytes(top_cpu, [])
            if total_bytes / (1024**3) >= max_gib:
                raise MemoryError(
                    f"Top-level Ergo weight footprint {total_bytes / (1024**3):.3f} GiB >= {max_gib:.3f} GiB"
                )
            save_layers: list[dict[str, object]] = []
            top_save = dict(top_cpu) if packed_out is not None else None
            top = _move_clean(top_cpu)
            shards = []
            for i in range(n_layers):
                sh_cpu = load_layer_shard(ck, cfg, i, rank=rank, tp=tp_world, pack_v2=True, drop_raw_mxfp4=True)
                total_bytes += compute_rank_weight_bytes({}, [sh_cpu])
                if total_bytes / (1024**3) >= max_gib:
                    raise MemoryError(
                        f"Per-rank Ergo weight footprint {total_bytes / (1024**3):.3f} GiB >= {max_gib:.3f} GiB budget "
                        "(ensure vocab_parallel=True and drop_raw_mxfp4=True)"
                    )
                if packed_out is not None:
                    save_layers.append({k: v for k, v in sh_cpu.items() if k != "exact_tiles"})
                shards.append(_move_clean(sh_cpu))
            if packed_out is not None and top_save is not None:
                packed_out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"top": top_save, "layers": save_layers}, str(packed_out))

        return cls(
            cfg,
            top,
            shards,
            tp_world=tp_world,
            prefill_len=prefill_len,
            prefill_ffn_chunk=prefill_ffn_chunk,
            decode_kv_global=decode_kv_global,
            device=device,
            backend_fn=backend_fn,
            use_nki=use_nki,
            gather_hw=gather_hw,
        )

    @torch.no_grad()
    def prefill_and_generate(
        self,
        prompt_ids: torch.Tensor,  # [1, L_real] on CPU
        *,
        max_new_tokens: int = 16,
        timings: dict[str, float] | None = None,
        dump_hidden_dir: str | Path | None = None,
        dump_rank: int = 0,
        dump_layers: set[int] | list[int] | tuple[int, ...] | None = None,
    ) -> list[int]:
        t0 = time.perf_counter()
        real_len = int(prompt_ids.shape[1])
        if real_len <= 0 or real_len > self.prefill_len:
            raise ValueError(f"Prompt len {real_len} must be in 1..{self.prefill_len}")
        padded_ids = torch.zeros(1, self.prefill_len, dtype=torch.long)
        padded_ids[0, :real_len] = prompt_ids[0]
        padded_ids_d = padded_ids.to(self.device)

        rotary = ErgoRotaryTable(self.cfg.head_dim, self.cfg.max_position_embeddings, self.cfg.rope_theta)
        all_pos = torch.arange(real_len + max_new_tokens + self.prefill_len, dtype=torch.long)
        cos_all, sin_all = rotary.cos_sin(all_pos)
        cos_p = cos_all[: self.prefill_len].to(self.device)
        sin_p = sin_all[: self.prefill_len].to(self.device)
        diag_m, win_m = build_prefill_tile_masks()
        diag_d = diag_m.to(self.device)
        win_d = win_m.to(self.device)

        x = self.embed_mod(padded_ids_d, self.top["tok_embeddings"]).squeeze(0)  # [P, H]
        want_dump = dump_hidden_dir is not None and dump_rank == 0
        dump_layer_set = {0, 1, 2, 3} if dump_layers is None else {int(idx) for idx in dump_layers}
        hidden_dump: dict[str, object] = (
            {"prompt_ids": prompt_ids.cpu().clone(), "embed": x.cpu()[:real_len].clone()} if want_dump else {}
        )
        local_win = self.cfg.local_attention_window
        local_blks = local_win // KV_BLOCK
        global_blks = self.decode_kv_global // KV_BLOCK

        k_caches: list[torch.Tensor] = []
        v_caches: list[torch.Tensor] = []
        is_neuron = self.device.type == "neuron"
        kv_repack_s = 0.0
        host_staging_s = 0.0

        # Build valid-len prefill KV placement indices so prompt tails land at exact modulo positions.
        local_src_pos = torch.arange(max(0, real_len - local_win), real_len, dtype=torch.long)
        local_dst_pos = local_src_pos % local_win

        for i in range(self.active_layers):
            sh = self.layers[i]
            is_local = self.cfg.is_local_layer(i)
            if not self.cfg.is_moe_layer(i):
                x, k_blks, v_blks = self.dense_prefill_mod(
                    x,
                    cos_p,
                    sin_p,
                    diag_d,
                    win_d,
                    sh["attention_norm"],
                    sh["wqkv"],
                    sh["wo"],
                    sh["q_norm"],
                    sh["k_norm"],
                    sh["post_attention_norm"],
                    sh["post_attention_residual_scale"],
                    sh["ffn_norm"],
                    sh["dense_up"],
                    sh["dense_down"],
                    sh["post_ffn_norm"],
                    sh["post_ffn_residual_scale"],
                )
            else:
                attn_mod = self.moe_prefill_attn_local_mod if is_local else self.moe_prefill_attn_global_mod
                h_mid, k_blks, v_blks = attn_mod(
                    x,
                    cos_p,
                    sin_p,
                    diag_d,
                    win_d,
                    sh["attention_norm"],
                    sh["wqkv"],
                    sh["wo"],
                    sh["q_norm"],
                    sh["k_norm"],
                    sh["post_attention_norm"],
                    sh["post_attention_residual_scale"],
                )
                if is_neuron:
                    ts0 = time.perf_counter()
                    h_mid_cpu = h_mid.cpu()
                    host_staging_s += time.perf_counter() - ts0
                    chunks_cpu: list[torch.Tensor] = []
                    for c0 in range(0, self.prefill_len, self.prefill_ffn_chunk):
                        ts_in = time.perf_counter()
                        chunk_dev = h_mid_cpu[c0 : c0 + self.prefill_ffn_chunk].contiguous().to(self.device)
                        host_staging_s += time.perf_counter() - ts_in
                        chunk_out = self.moe_prefill_ffn_mod(
                            chunk_dev,
                            sh["ffn_norm"],
                            sh["gate_kernel"],
                            sh["router_bias"],
                            sh["blob_u8"],
                            sh["expert_output_norm_scale"],
                            sh["shared_up_proj"],
                            sh["shared_down_proj"],
                            sh["shared_norm"],
                            sh["post_ffn_norm"],
                            sh["post_ffn_residual_scale"],
                        )
                        ts_out = time.perf_counter()
                        chunks_cpu.append(chunk_out.cpu())
                        host_staging_s += time.perf_counter() - ts_out
                    ts_cat = time.perf_counter()
                    x = torch.cat(chunks_cpu, dim=0).to(self.device)
                    host_staging_s += time.perf_counter() - ts_cat
                else:
                    chunks = [
                        self.moe_prefill_ffn_mod(
                            h_mid[c0 : c0 + self.prefill_ffn_chunk],
                            sh["ffn_norm"],
                            sh["gate_kernel"],
                            sh["router_bias"],
                            sh["blob_u8"],
                            sh["expert_output_norm_scale"],
                            sh["shared_up_proj"],
                            sh["shared_down_proj"],
                            sh["shared_norm"],
                            sh["post_ffn_norm"],
                            sh["post_ffn_residual_scale"],
                        )
                        for c0 in range(0, self.prefill_len, self.prefill_ffn_chunk)
                    ]
                    x = torch.cat(chunks, dim=0)

            tr0 = time.perf_counter()
            k_seq = k_blks.cpu().permute(0, 2, 1).reshape(self.prefill_len, HEAD_DIM)
            v_seq = v_blks.cpu().reshape(self.prefill_len, HEAD_DIM)
            if is_local:
                k_buf = torch.zeros(1, local_win, HEAD_DIM, dtype=torch.bfloat16)
                v_buf = torch.zeros(1, local_win, HEAD_DIM, dtype=torch.bfloat16)
                k_buf[0, local_dst_pos] = k_seq[local_src_pos]
                v_buf[0, local_dst_pos] = v_seq[local_src_pos]
                kb, vb = pack_kv_cache_blocks(k_buf, v_buf)
            else:
                k_buf = torch.zeros(1, self.decode_kv_global, HEAD_DIM, dtype=torch.bfloat16)
                v_buf = torch.zeros(1, self.decode_kv_global, HEAD_DIM, dtype=torch.bfloat16)
                k_buf[0, :real_len] = k_seq[:real_len]
                v_buf[0, :real_len] = v_seq[:real_len]
                kb, vb = pack_kv_cache_blocks(k_buf, v_buf)
            k_caches.append(kb.to(self.device))
            v_caches.append(vb.to(self.device))
            kv_repack_s += time.perf_counter() - tr0
            if want_dump and i in dump_layer_set:
                hidden_dump[f"layer_{i}"] = x.cpu()[:real_len].clone()

        x_last_cpu = x.cpu()[real_len - 1 : real_len].contiguous()
        x_last = x_last_cpu.to(self.device) if is_neuron else x[real_len - 1 : real_len]
        tok_t, _ = self.head_mod(x_last, self.top["norm"], self.top["output"])
        generated: list[int] = [int(tok_t.cpu().item())]
        if want_dump:
            final_norm_cpu = _rms_norm(
                x_last_cpu, self.top["norm"].cpu(), self.cfg.rms_norm_eps, out_dtype=torch.bfloat16
            )
            local_logits_cpu = F.linear(final_norm_cpu, self.top["output"].cpu()).float()
            hidden_dump["final_hidden_last"] = x_last_cpu.squeeze(0).clone()
            hidden_dump["final_norm_last"] = final_norm_cpu.squeeze(0).clone()
            hidden_dump["head_win_tok"] = generated[0]
            hidden_dump["rank0_local_top_tok"] = int(torch.argmax(local_logits_cpu, dim=-1).item()) + int(
                self.top["vocab_start"]
            )
            dump_out = Path(dump_hidden_dir) / f"hidden_rank{dump_rank:02d}.pt"  # type: ignore[arg-type]
            dump_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(hidden_dump, str(dump_out))
        t_pre = time.perf_counter()

        cpu_dev = torch.device("cpu")
        for step in range(max_new_tokens - 1):
            cur_pos = real_len + step
            dec_in = torch.tensor([[generated[-1]]], dtype=torch.int64, device=self.device)
            xd = self.embed_mod(dec_in, self.top["tok_embeddings"]).squeeze(0)  # [1, H]
            cos_d = cos_all[cur_pos : cur_pos + 1].contiguous().to(self.device)
            sin_d = sin_all[cur_pos : cur_pos + 1].contiguous().to(self.device)

            loc_slot = cur_pos % local_win
            loc_blk_t = torch.tensor([loc_slot // KV_BLOCK], dtype=torch.int64, device=self.device)
            loc_off_t = torch.tensor([loc_slot % KV_BLOCK], dtype=torch.int64, device=self.device)
            loc_mask = build_local_ring_mask(1, cur_pos + 1, window=local_win, device=cpu_dev).to(self.device)
            assert loc_mask.shape[1] == local_blks

            glb_blk_t = torch.tensor([cur_pos // KV_BLOCK], dtype=torch.int64, device=self.device)
            glb_off_t = torch.tensor([cur_pos % KV_BLOCK], dtype=torch.int64, device=self.device)
            glb_mask = build_decode_kv_mask(
                1,
                self.decode_kv_global,
                torch.tensor([cur_pos + 1], dtype=torch.long),
                is_local=False,
                device=cpu_dev,
            ).to(self.device)
            assert glb_mask.shape[1] == global_blks

            for i in range(self.active_layers):
                sh = self.layers[i]
                is_local = self.cfg.is_local_layer(i)
                if not self.cfg.is_moe_layer(i):
                    xd = self.dense_decode_mod(
                        xd,
                        cos_d,
                        sin_d,
                        k_caches[i],
                        v_caches[i],
                        loc_mask,
                        loc_blk_t,
                        loc_off_t,
                        sh["attention_norm"],
                        sh["wqkv"],
                        sh["wo"],
                        sh["q_norm"],
                        sh["k_norm"],
                        sh["post_attention_norm"],
                        sh["post_attention_residual_scale"],
                        sh["ffn_norm"],
                        sh["dense_up"],
                        sh["dense_down"],
                        sh["post_ffn_norm"],
                        sh["post_ffn_residual_scale"],
                    )
                else:
                    dec_mod = self.moe_decode_local_mod if is_local else self.moe_decode_global_mod
                    xd = dec_mod(
                        xd,
                        cos_d,
                        sin_d,
                        k_caches[i],
                        v_caches[i],
                        loc_mask if is_local else glb_mask,
                        loc_blk_t if is_local else glb_blk_t,
                        loc_off_t if is_local else glb_off_t,
                        sh["attention_norm"],
                        sh["wqkv"],
                        sh["wo"],
                        sh["q_norm"],
                        sh["k_norm"],
                        sh["post_attention_norm"],
                        sh["post_attention_residual_scale"],
                        sh["ffn_norm"],
                        sh["gate_kernel"],
                        sh["router_bias"],
                        sh["blob_u8"],
                        sh["expert_output_norm_scale"],
                        sh["shared_up_proj"],
                        sh["shared_down_proj"],
                        sh["shared_norm"],
                        sh["post_ffn_norm"],
                        sh["post_ffn_residual_scale"],
                    )
            tok_t, _ = self.head_mod(xd, self.top["norm"], self.top["output"])
            generated.append(int(tok_t.cpu().item()))

        t_dec = time.perf_counter()
        if timings is not None:
            prefill_ms = (t_pre - t0) * 1000.0
            kv_repack_ms = kv_repack_s * 1000.0
            host_staging_ms = host_staging_s * 1000.0
            decode_steps = max(0, len(generated) - 1)
            decode_ms = (t_dec - t_pre) * 1000.0
            timings["prefill_ms"] = round(prefill_ms, 3)
            timings["kv_repack_ms"] = round(kv_repack_ms, 3)
            timings["host_staging_ms"] = round(host_staging_ms, 3)
            timings["prefill_compute_ms"] = round(max(0.0, prefill_ms - kv_repack_ms - host_staging_ms), 3)
            timings["decode_steps"] = float(decode_steps)
            timings["decode_ms"] = round(decode_ms, 3)
            timings["decode_ms_per_tok"] = round(decode_ms / decode_steps, 3) if decode_steps > 0 else 0.0
            timings["decode_tok_s"] = (
                round(decode_steps * 1000.0 / decode_ms, 3) if (decode_ms > 0 and decode_steps > 0) else 0.0
            )

        return generated
