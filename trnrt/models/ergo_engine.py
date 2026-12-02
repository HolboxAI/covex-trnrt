"""Real-weight TP=N serving engine & CPU reference parity harness for Amazon-FMR/Ergo."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.ergo_moe_mxfp4 import ergo_moe_mxfp4_v2_torch_ref
from .ergo import (
    ErgoBlock,
    ErgoConfig,
    ErgoRMSNorm,
    ErgoRotaryTable,
    apply_gptj_rope,
    dequant_mxfp4,
    route_ergo_topk,
)
from .ergo_loader import (
    ErgoCheckpoint,
    assert_rank_weight_budget,
    compute_rank_weight_bytes,
    load_layer_shard,
    load_top_level_shard,
)


def _ergo_residual_apply(branch: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact variance-preserving residual gate in FP32 matching ErgoResidual."""
    s = scale.float()
    beta = torch.sigmoid(s)
    small_beta = torch.sigmoid(s.clamp(max=1.0))
    direct = torch.sqrt(1.0 - small_beta * small_beta)
    src_scale = s.clamp(min=1.0, max=80.0)
    src_tail = beta * torch.sqrt(2.0 * torch.exp(-src_scale) + torch.exp(-2.0 * src_scale))
    tail_exp = torch.exp(-0.5 * s.clamp(min=80.0))
    ext_tail = beta * tail_exp * torch.sqrt(2.0 + tail_exp * tail_exp)
    tail = torch.where(s <= 80.0, src_tail, ext_tail)
    alpha = torch.where(s < 1.0, direct, tail)
    return beta * branch.float() + alpha * residual.float()


class ErgoReferenceCausalLM(nn.Module):
    """Unsharded CPU reference CausalLM for Amazon-FMR/Ergo parity validation."""

    def __init__(self, cfg: ErgoConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32)
        self.rotary = ErgoRotaryTable(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.layers = nn.ModuleList([ErgoBlock(cfg, i, rotary=self.rotary) for i in range(cfg.num_hidden_layers)])
        self.norm = ErgoRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.output = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=torch.bfloat16)

    @classmethod
    def from_checkpoint(cls, ck: ErgoCheckpoint | str, cfg: ErgoConfig) -> ErgoReferenceCausalLM:
        if isinstance(ck, str):
            ck = ErgoCheckpoint(ck)
        model = cls(cfg)
        with torch.no_grad():
            model.tok_embeddings.weight.copy_(ck.get("tok_embeddings.weight").float())
            model.norm.weight.copy_(ck.get("norm.weight").float())
            model.output.weight.copy_(ck.get("output.weight").to(torch.bfloat16))
            for i, blk in enumerate(model.layers):
                p = f"layers.{i}."
                blk.attention_norm.weight.copy_(ck.get(p + "attention_norm.weight").float())
                blk.post_attention_norm.weight.copy_(ck.get(p + "post_attention_norm.weight").float())
                blk.post_attention_residual.scale.copy_(ck.get(p + "post_attention_residual.scale").float())
                blk.ffn_norm.weight.copy_(ck.get(p + "ffn_norm.weight").float())
                blk.post_ffn_norm.weight.copy_(ck.get(p + "post_ffn_norm.weight").float())
                blk.post_ffn_residual.scale.copy_(ck.get(p + "post_ffn_residual.scale").float())
                blk.attention.wqkv.weight.copy_(ck.get(p + "attention.wqkv.weight").to(torch.bfloat16))
                blk.attention.wo.weight.copy_(ck.get(p + "attention.wo.weight").to(torch.bfloat16))
                blk.attention.q_norm.weight.copy_(ck.get(p + "attention.q_norm.weight").float())
                blk.attention.k_norm.weight.copy_(ck.get(p + "attention.k_norm.weight").float())
                if cfg.is_moe_layer(i):
                    ffn = blk.feed_forward
                    fp = p + "feed_forward."
                    ffn.gate_kernel.copy_(ck.get(fp + "gate_kernel").to(torch.bfloat16))
                    ffn.router_bias.copy_(ck.get(fp + "router_bias").float())
                    ffn.up_proj.copy_(ck.get(fp + "up_proj"))
                    ffn.up_proj_scale.copy_(ck.get(fp + "up_proj_scale"))
                    ffn.down_proj.copy_(ck.get(fp + "down_proj"))
                    ffn.down_proj_scale.copy_(ck.get(fp + "down_proj_scale"))
                    ffn.expert_output_norm_scale.copy_(ck.get(fp + "expert_output_norm.scale").float())
                    ffn.shared_up_proj.copy_(ck.get(fp + "shared_up_proj").to(torch.bfloat16))
                    ffn.shared_down_proj.copy_(ck.get(fp + "shared_down_proj").to(torch.bfloat16))
                    ffn.shared_norm.weight.copy_(ck.get(fp + "shared_expert_output_norm.scale").float())
                else:
                    ffn = blk.feed_forward
                    fp = p + "feed_forward."
                    ffn.up.weight.copy_(ck.get(fp + "up.weight").to(torch.bfloat16))
                    ffn.down.weight.copy_(ck.get(fp + "down.weight").to(torch.bfloat16))
        return model

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        return_layer_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        x = F.embedding(input_ids, self.tok_embeddings.weight)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long)
        layer_outs: list[torch.Tensor] = []
        for layer in self.layers:
            x = layer(x, positions)
            if return_layer_outputs:
                layer_outs.append(x)
        logits = F.linear(self.norm(x).to(torch.bfloat16), self.output.weight).float()
        if return_layer_outputs:
            return logits, layer_outs
        return logits


class ErgoKVCache:
    """Dual local sliding-window (ring) + global KV cache for Ergo TP=N layers."""

    def __init__(
        self,
        cfg: ErgoConfig,
        batch_size: int,
        max_global_len: int,
        *,
        num_ranks: int = 1,
        kv_heads_per_rank: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.max_global_len = int(max_global_len)
        self.num_ranks = int(num_ranks)
        self.kv_heads_per_rank = int(kv_heads_per_rank)
        self.seq_len = 0
        self.capacities = [
            min(self.max_global_len, cfg.local_attention_window) if cfg.is_local_layer(i) else self.max_global_len
            for i in range(cfg.num_hidden_layers)
        ]
        self.k = [
            torch.zeros(num_ranks, batch_size, kv_heads_per_rank, cap, cfg.head_dim, dtype=dtype, device=device)
            for cap in self.capacities
        ]
        self.v = [
            torch.zeros(num_ranks, batch_size, kv_heads_per_rank, cap, cfg.head_dim, dtype=dtype, device=device)
            for cap in self.capacities
        ]

    def write(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_pos: int,
        *,
        rank_slot: int = 0,
    ) -> None:
        """Write [B, kv_h, S, head_dim] into the layer's cache starting at start_pos."""
        s = k_new.shape[2]
        cap = self.capacities[layer_idx]
        if start_pos + s > self.max_global_len:
            raise ValueError(f"KV cache overflow: {start_pos + s} > max_global_len={self.max_global_len}")
        if s > cap:
            # Keep only the final `cap` tokens when a prefill exceeds the sliding window.
            tail_start = start_pos + s - cap
            k_src = k_new[:, :, -cap:, :]
            v_src = v_new[:, :, -cap:, :]
            pos_idx = torch.arange(tail_start, start_pos + s, device=k_new.device) % cap
        else:
            k_src = k_new
            v_src = v_new
            pos_idx = torch.arange(start_pos, start_pos + s, device=k_new.device) % cap
        self.k[layer_idx][rank_slot, :, :, pos_idx, :] = k_src.to(self.k[layer_idx].dtype)
        self.v[layer_idx][rank_slot, :, :, pos_idx, :] = v_src.to(self.v[layer_idx].dtype)

    def read_active(self, layer_idx: int, total_len: int, *, rank_slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return chronological [B, kv_h, valid_len, head_dim] keys and values."""
        cap = self.capacities[layer_idx]
        k_r = self.k[layer_idx][rank_slot]
        v_r = self.v[layer_idx][rank_slot]
        if total_len <= cap:
            return k_r[:, :, :total_len, :], v_r[:, :, :total_len, :]
        # Local ring buffer wrapped: oldest valid token sits at total_len % cap.
        start_mod = total_len % cap
        order = (torch.arange(cap, device=k_r.device) + start_mod) % cap
        return k_r[:, :, order, :], v_r[:, :, order, :]


class ErgoTPModel(nn.Module):
    """64-layer TP=N Ergo engine supporting prefill, cached decode, and v1/v2 MXFP4 MoE."""

    def __init__(
        self,
        cfg: ErgoConfig,
        top_level: dict[str, object],
        layer_shards_by_rank: list[list[dict[str, torch.Tensor]]],
        *,
        tp_size: int | None = None,
        tp_rank: int = 0,
        moe_mode: str = "v2",
        vocab_parallel: bool | None = None,
        top_levels_by_rank: list[dict[str, object]] | None = None,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if moe_mode not in ("v1", "v2"):
            raise ValueError(f"Unsupported moe_mode: {moe_mode!r}")
        self.cfg = cfg
        self.tp_size = int(tp_size) if tp_size is not None else len(layer_shards_by_rank)
        self.tp_rank = int(tp_rank)
        self.moe_mode = moe_mode
        self.all_reduce_fn = all_reduce_fn
        self.layer_shards_by_rank = layer_shards_by_rank
        self.rotary = ErgoRotaryTable(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)

        top_list = top_levels_by_rank if top_levels_by_rank is not None else [top_level]
        self.top_levels_by_rank = top_list
        if vocab_parallel is None:
            vocab_parallel = len(top_list) > 1 or int(top_level.get("vocab_end", cfg.vocab_size)) < cfg.vocab_size
        self.vocab_parallel = bool(vocab_parallel) and self.tp_size > 1
        self.vocab_rows = -(-cfg.vocab_size // self.tp_size) if self.vocab_parallel else cfg.vocab_size
        self.vocab_start = int(top_level.get("vocab_start", 0))
        self.vocab_end = int(top_level.get("vocab_end", cfg.vocab_size))

        self.tok_embeddings = nn.Parameter(top_level["tok_embeddings"].float(), requires_grad=False)
        self.norm_w = nn.Parameter(top_level["norm"].float(), requires_grad=False)
        self.output_w = nn.Parameter(top_level["output"].to(torch.bfloat16), requires_grad=False)

        self.q_heads_per_rank = cfg.num_attention_heads // self.tp_size
        self.kv_heads_per_rank = (
            1 if self.tp_size >= cfg.num_key_value_heads else cfg.num_key_value_heads // self.tp_size
        )

    @classmethod
    def from_checkpoint(
        cls,
        path_or_ck: ErgoCheckpoint | str,
        cfg: ErgoConfig,
        *,
        tp_size: int = 64,
        ranks: list[int] | None = None,
        moe_mode: str = "v2",
        vocab_parallel: bool | None = None,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> ErgoTPModel:
        ck = ErgoCheckpoint(path_or_ck) if isinstance(path_or_ck, str) else path_or_ck
        rank_list = list(range(tp_size)) if ranks is None else list(ranks)
        vp = (tp_size > 1) if vocab_parallel is None else bool(vocab_parallel)
        top_by_rank = [load_top_level_shard(ck, cfg, rank=r, tp=tp_size, vocab_parallel=vp) for r in rank_list]
        pack_v2 = moe_mode == "v2"
        shards_by_rank = [
            [
                load_layer_shard(ck, cfg, i, rank=r, tp=tp_size, pack_v2=pack_v2, drop_raw_mxfp4=pack_v2)
                for i in range(cfg.num_hidden_layers)
            ]
            for r in rank_list
        ]
        return cls(
            cfg,
            top_by_rank[0],
            shards_by_rank,
            tp_size=tp_size,
            tp_rank=rank_list[0],
            moe_mode=moe_mode,
            vocab_parallel=vp,
            top_levels_by_rank=top_by_rank,
            all_reduce_fn=all_reduce_fn,
        )

    def per_rank_weight_bytes(self, rank_slot: int = 0) -> int:
        """Exact byte size of one rank's resident model weights."""
        return compute_rank_weight_bytes(self.top_levels_by_rank[rank_slot], self.layer_shards_by_rank[rank_slot])

    def assert_hbm_budget(self, max_gib: float = 18.5) -> float:
        """Verify each loaded rank shard stays below max_gib before Trn2 device allocation."""
        max_seen = 0.0
        for slot in range(len(self.layer_shards_by_rank)):
            gib = assert_rank_weight_budget(
                self.top_levels_by_rank[slot],
                self.layer_shards_by_rank[slot],
                max_gib=max_gib,
            )
            max_seen = max(max_seen, gib)
        return max_seen

    def make_kv_cache(
        self,
        batch_size: int,
        max_global_len: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> ErgoKVCache:
        return ErgoKVCache(
            self.cfg,
            batch_size,
            max_global_len,
            num_ranks=len(self.layer_shards_by_rank),
            kv_heads_per_rank=self.kv_heads_per_rank,
            dtype=dtype,
            device=device,
        )

    def _attention_scale(self, layer_idx: int) -> float:
        scale = float(self.cfg.head_dim**-0.5)
        if not self.cfg.is_local_layer(layer_idx) and self.cfg.global_attention_scale is not None:
            scale *= float(self.cfg.global_attention_scale)
        return scale

    def _run_attention_rank(
        self,
        sh: dict[str, torch.Tensor],
        layer_idx: int,
        x_norm: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: ErgoKVCache | None,
        start_pos: int,
        *,
        rank_slot: int = 0,
    ) -> torch.Tensor:
        bsz, seq, _ = x_norm.shape
        d = self.cfg.head_dim
        q_w = self.q_heads_per_rank * d
        kv_w = self.kv_heads_per_rank * d
        qkv = F.linear(x_norm.to(torch.bfloat16), sh["wqkv"])
        q, k, v = qkv.split((q_w, kv_w, kv_w), dim=-1)
        q = F.rms_norm(
            q.view(bsz, seq, self.q_heads_per_rank, d),
            (d,),
            sh["q_norm"].float(),
            self.cfg.rms_norm_eps,
        ).to(torch.bfloat16)
        k = F.rms_norm(
            k.view(bsz, seq, self.kv_heads_per_rank, d),
            (d,),
            sh["k_norm"].float(),
            self.cfg.rms_norm_eps,
        ).to(torch.bfloat16)
        v = v.view(bsz, seq, self.kv_heads_per_rank, d)

        is_local = self.cfg.is_local_layer(layer_idx)
        if is_local:
            cos, sin = self.rotary.cos_sin(positions)
            q = apply_gptj_rope(q, cos, sin)
            k = apply_gptj_rope(k, cos, sin)

        q_h = q.transpose(1, 2)  # [B, q_h, S, d]
        k_h = k.transpose(1, 2)  # [B, kv_h, S, d]
        v_h = v.transpose(1, 2)  # [B, kv_h, S, d]

        if kv_cache is not None:
            kv_cache.write(layer_idx, k_h, v_h, start_pos, rank_slot=rank_slot)
            if start_pos == 0 and seq > kv_cache.capacities[layer_idx]:
                # Keep full prompt K/V for current prefill attention before window eviction takes effect.
                k_full, v_full = k_h, v_h
            else:
                k_full, v_full = kv_cache.read_active(layer_idx, start_pos + seq, rank_slot=rank_slot)
        else:
            k_full, v_full = k_h, v_h

        rep = self.q_heads_per_rank // self.kv_heads_per_rank
        k_rep = k_full.repeat_interleave(rep, dim=1) if rep > 1 else k_full
        v_rep = v_full.repeat_interleave(rep, dim=1) if rep > 1 else v_full

        total_kv = k_rep.shape[2]
        q_pos = torch.arange(start_pos, start_pos + seq, device=q_h.device, dtype=torch.long)
        first_kv_pos = (start_pos + seq) - total_kv
        k_pos = torch.arange(first_kv_pos, start_pos + seq, device=q_h.device, dtype=torch.long)
        dist = q_pos.view(-1, 1) - k_pos.view(1, -1)
        mask = dist >= 0
        if is_local:
            mask = mask & (dist < self.cfg.local_attention_window)

        ctx = F.scaled_dot_product_attention(
            q_h,
            k_rep,
            v_rep,
            attn_mask=mask,
            scale=self._attention_scale(layer_idx),
            is_causal=False,
        )
        return F.linear(ctx.transpose(1, 2).contiguous().view(bsz, seq, q_w), sh["wo"])

    def _run_routed_v1_rank(
        self,
        sh: dict[str, torch.Tensor],
        flat_bf16: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        tokens, top_k = idx.shape
        partials = torch.zeros(tokens, top_k, self.cfg.hidden_size, device=flat_bf16.device, dtype=torch.float32)
        for t in range(tokens):
            xt = flat_bf16[t : t + 1]
            for slot in range(top_k):
                e = int(idx[t, slot].item())
                w_up = dequant_mxfp4(sh["up_proj"][e], sh["up_proj_scale"][e], dtype=torch.bfloat16)
                w_dn = dequant_mxfp4(sh["down_proj"][e], sh["down_proj_scale"][e], dtype=torch.bfloat16)
                act = F.relu(F.linear(xt, w_up).float()).square().to(torch.bfloat16)
                partials[t, slot] = F.linear(act, w_dn)[0].float()
        return partials

    def _run_routed_v2_rank(
        self,
        sh: dict[str, torch.Tensor],
        flat_bf16: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        return ergo_moe_mxfp4_v2_torch_ref(flat_bf16, idx.to(torch.int32), sh["blob_u8"]).float()

    def _run_layer(
        self,
        layer_idx: int,
        x_res: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: ErgoKVCache | None,
        start_pos: int,
    ) -> torch.Tensor:
        bsz, seq, h_dim = x_res.shape
        sh0 = self.layer_shards_by_rank[0][layer_idx]
        attn_in = F.rms_norm(
            x_res.to(torch.bfloat16),
            (h_dim,),
            sh0["attention_norm"].float(),
            self.cfg.rms_norm_eps,
        ).to(torch.bfloat16)

        if self.all_reduce_fn is not None:
            attn_sum = self.all_reduce_fn(
                self._run_attention_rank(sh0, layer_idx, attn_in, positions, kv_cache, start_pos, rank_slot=0)
            )
        else:
            partials = [
                self._run_attention_rank(
                    ranks[layer_idx],
                    layer_idx,
                    attn_in,
                    positions,
                    kv_cache,
                    start_pos,
                    rank_slot=r_idx,
                ).float()
                for r_idx, ranks in enumerate(self.layer_shards_by_rank)
            ]
            attn_sum = torch.stack(partials, dim=0).sum(dim=0).to(torch.bfloat16)

        post_attn = F.rms_norm(attn_sum.float(), (h_dim,), sh0["post_attention_norm"].float(), self.cfg.rms_norm_eps)
        h_mid = _ergo_residual_apply(post_attn, x_res, sh0["post_attention_residual_scale"])
        ffn_in = F.rms_norm(h_mid.to(torch.bfloat16), (h_dim,), sh0["ffn_norm"].float(), self.cfg.rms_norm_eps).to(
            torch.bfloat16
        )

        if not self.cfg.is_moe_layer(layer_idx):
            if self.all_reduce_fn is not None:
                u = F.linear(ffn_in, sh0["dense_up"])
                a = F.relu(u.float()).square().to(torch.bfloat16)
                ffn_out = self.all_reduce_fn(F.linear(a, sh0["dense_down"]))
            else:
                dense_parts = []
                for ranks in self.layer_shards_by_rank:
                    sh = ranks[layer_idx]
                    u = F.linear(ffn_in, sh["dense_up"])
                    a = F.relu(u.float()).square().to(torch.bfloat16)
                    dense_parts.append(F.linear(a, sh["dense_down"]).float())
                ffn_out = torch.stack(dense_parts, dim=0).sum(dim=0).to(torch.bfloat16)
        else:
            flat = ffn_in.reshape(-1, h_dim)
            weights, idx = route_ergo_topk(
                flat,
                sh0["gate_kernel"],
                sh0["router_bias"],
                self.cfg.num_experts_per_tok,
                self.cfg.moe_routed_scaling_factor,
            )

            def _rank_moe_and_shared(sh: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
                routed_p = (
                    self._run_routed_v2_rank(sh, flat, idx)
                    if self.moe_mode == "v2"
                    else self._run_routed_v1_rank(sh, flat, idx)
                )
                su = flat @ sh["shared_up_proj"]
                sa = F.relu(su.float()).square().to(torch.bfloat16)
                shared_p = (sa @ sh["shared_down_proj"]).float()
                return routed_p, shared_p

            if self.all_reduce_fn is not None:
                rp, sp = _rank_moe_and_shared(sh0)
                top_k = self.cfg.num_experts_per_tok
                comb = self.all_reduce_fn(torch.cat((rp, sp.unsqueeze(1)), dim=1))
                expert_partials = comb[:, :top_k, :]
                shared_partial = comb[:, top_k, :]
            else:
                acc_expert = torch.zeros(flat.shape[0], self.cfg.num_experts_per_tok, h_dim, dtype=torch.float32)
                acc_shared = torch.zeros(flat.shape[0], h_dim, dtype=torch.float32)
                for ranks in self.layer_shards_by_rank:
                    rp, sp = _rank_moe_and_shared(ranks[layer_idx])
                    acc_expert += rp
                    acc_shared += sp
                expert_partials = acc_expert
                shared_partial = acc_shared

            routed_sum = torch.zeros(flat.shape[0], h_dim, device=flat.device, dtype=torch.float32)
            scale_tbl = sh0["expert_output_norm_scale"].float()
            for t in range(flat.shape[0]):
                for slot in range(self.cfg.num_experts_per_tok):
                    e = int(idx[t, slot].item())
                    vec = expert_partials[t, slot].to(torch.bfloat16)
                    if self.cfg.moe_expert_output_rms_norm:
                        vec = F.rms_norm(vec, (h_dim,), scale_tbl[e], self.cfg.rms_norm_eps).to(torch.bfloat16)
                    routed_sum[t] += weights[t, slot] * vec.float()
            shared_out = F.rms_norm(
                shared_partial.to(torch.bfloat16),
                (h_dim,),
                sh0["shared_norm"].float(),
                self.cfg.rms_norm_eps,
            ).to(torch.bfloat16)
            ffn_out = (routed_sum + shared_out.float()).to(torch.bfloat16).view(bsz, seq, h_dim)

        post_ffn = F.rms_norm(ffn_out.float(), (h_dim,), sh0["post_ffn_norm"].float(), self.cfg.rms_norm_eps)
        return _ergo_residual_apply(post_ffn, h_mid, sh0["post_ffn_residual_scale"])

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.vocab_parallel:
            return F.embedding(input_ids, self.tok_embeddings)
        if self.all_reduce_fn is not None:
            local = input_ids - self.vocab_start
            mine = (local >= 0) & (local < self.vocab_rows)
            e = F.embedding(local.clamp(0, self.vocab_rows - 1), self.tok_embeddings)
            return self.all_reduce_fn(torch.where(mine.unsqueeze(-1), e, torch.zeros_like(e)))
        acc = torch.zeros(*input_ids.shape, self.cfg.hidden_size, device=input_ids.device, dtype=torch.float32)
        for top in self.top_levels_by_rank:
            start = int(top["vocab_start"])
            local = input_ids - start
            mine = (local >= 0) & (local < self.vocab_rows)
            w_emb = top["tok_embeddings"].to(device=input_ids.device, dtype=torch.float32)
            e = F.embedding(local.clamp(0, self.vocab_rows - 1), w_emb)
            acc += torch.where(mine.unsqueeze(-1), e, torch.zeros_like(e))
        return acc

    def _head(self, final_h: torch.Tensor) -> torch.Tensor:
        h_bf = final_h.to(torch.bfloat16)
        if not self.vocab_parallel:
            return F.linear(h_bf, self.output_w).float()
        bsz, seq, _ = h_bf.shape
        if self.all_reduce_fn is not None:
            local = F.linear(h_bf, self.output_w).reshape(bsz * seq, self.vocab_rows)
            mine = (torch.arange(self.tp_size, device=h_bf.device) * self.vocab_rows == self.vocab_start).to(
                local.dtype
            )
            full = (local.unsqueeze(1) * mine.view(1, -1, 1)).reshape(bsz * seq, self.tp_size * self.vocab_rows)
            gathered = self.all_reduce_fn(full)
            return gathered[:, : self.cfg.vocab_size].reshape(bsz, seq, self.cfg.vocab_size).float()
        parts = [
            F.linear(h_bf, top["output"].to(device=h_bf.device, dtype=torch.bfloat16)).float()
            for top in self.top_levels_by_rank
        ]
        return torch.cat(parts, dim=-1)[:, :, : self.cfg.vocab_size]

    def _greedy_step(self, final_last_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Select next greedy token ID [B, 1] without gathering full vocab logits when vocab_parallel."""
        h_bf = final_last_h.to(torch.bfloat16)
        bsz = h_bf.shape[0]
        if not self.vocab_parallel:
            logits = F.linear(h_bf, self.output_w).float()
            vals, idx = logits.max(dim=-1, keepdim=True)
            return idx, vals
        if self.all_reduce_fn is not None:
            local = F.linear(h_bf, self.output_w).float()
            cols = torch.arange(self.vocab_rows, device=h_bf.device, dtype=torch.float32).view(1, -1) + float(
                self.vocab_start
            )
            local = torch.where(cols < float(self.cfg.vocab_size), local, torch.full_like(local, -1e30))
            l_val, l_idx = local.max(dim=-1, keepdim=True)
            pair = torch.cat((l_val, l_idx.float() + float(self.vocab_start)), dim=1)
            mine = (torch.arange(self.tp_size, device=h_bf.device) * self.vocab_rows == self.vocab_start).to(
                torch.float32
            )
            full = self.all_reduce_fn((pair.unsqueeze(1) * mine.view(1, -1, 1)).reshape(bsz, self.tp_size * 2))
            both = full.view(bsz, self.tp_size, 2)
            win_val, best_rank = both[:, :, 0].max(dim=-1, keepdim=True)
            win_tok = both[:, :, 1].gather(1, best_rank).to(torch.long)
            return win_tok, win_val
        cand_vals: list[torch.Tensor] = []
        cand_ids: list[torch.Tensor] = []
        for top in self.top_levels_by_rank:
            start = int(top["vocab_start"])
            local = F.linear(h_bf, top["output"].to(device=h_bf.device, dtype=torch.bfloat16)).float()
            cols = torch.arange(self.vocab_rows, device=h_bf.device) + start
            local = torch.where(cols.view(1, -1) < self.cfg.vocab_size, local, torch.full_like(local, -1e30))
            v_r, i_r = local.max(dim=-1, keepdim=True)
            cand_vals.append(v_r)
            cand_ids.append(i_r + start)
        vals_t = torch.cat(cand_vals, dim=1)
        ids_t = torch.cat(cand_ids, dim=1)
        win_val, best_rank = vals_t.max(dim=-1, keepdim=True)
        return ids_t.gather(1, best_rank), win_val

    def _run_sequence(
        self,
        input_ids: torch.Tensor,
        kv_cache: ErgoKVCache | None,
        start_pos: int,
        *,
        return_layer_outputs: bool = False,
        return_hidden_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        x = self._embed(input_ids)
        positions = torch.arange(start_pos, start_pos + input_ids.shape[1], device=input_ids.device, dtype=torch.long)
        layer_outs: list[torch.Tensor] = []
        for layer_idx in range(self.cfg.num_hidden_layers):
            x = self._run_layer(layer_idx, x, positions, kv_cache, start_pos)
            if return_layer_outputs:
                layer_outs.append(x)
        if kv_cache is not None:
            kv_cache.seq_len = start_pos + input_ids.shape[1]
        final_h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm_w.float(), self.cfg.rms_norm_eps)
        if return_hidden_only:
            return final_h
        logits = self._head(final_h)
        if return_layer_outputs:
            return logits, layer_outs
        return logits

    @torch.no_grad()
    def forward_prefill(
        self,
        input_ids: torch.Tensor,
        kv_cache: ErgoKVCache,
        *,
        return_layer_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Prefill [B, S] prompt tokens starting at position 0 and populate KV cache."""
        if kv_cache.seq_len != 0:
            raise ValueError(f"forward_prefill expects empty kv_cache, got seq_len={kv_cache.seq_len}")
        return self._run_sequence(input_ids, kv_cache, 0, return_layer_outputs=return_layer_outputs)

    @torch.no_grad()
    def forward_decode(
        self,
        token_ids: torch.Tensor,
        kv_cache: ErgoKVCache,
        *,
        return_layer_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Decode [B, 1] token(s) at kv_cache.seq_len using cached KV."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        if token_ids.shape[1] != 1:
            raise ValueError(f"forward_decode expects [B, 1], got {tuple(token_ids.shape)}")
        return self._run_sequence(token_ids, kv_cache, kv_cache.seq_len, return_layer_outputs=return_layer_outputs)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        max_global_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate up to max_new_tokens greedily and return (tokens [B, N], step_top_values [B, N, 1])."""
        bsz, seq_len = prompt_ids.shape
        total_cap = seq_len + max_new_tokens if max_global_len is None else int(max_global_len)
        kv = self.make_kv_cache(bsz, total_cap, device=prompt_ids.device)
        final_h = self._run_sequence(prompt_ids, kv, 0, return_hidden_only=True)
        assert isinstance(final_h, torch.Tensor)
        step_h = final_h[:, -1, :]
        generated: list[torch.Tensor] = []
        top_vals: list[torch.Tensor] = []
        for step in range(max_new_tokens):
            next_tok, top_v = self._greedy_step(step_h)
            generated.append(next_tok)
            top_vals.append(top_v)
            if step + 1 < max_new_tokens:
                dec_h = self._run_sequence(next_tok, kv, kv.seq_len, return_hidden_only=True)
                assert isinstance(dec_h, torch.Tensor)
                step_h = dec_h[:, -1, :]
        return torch.cat(generated, dim=1), torch.stack(top_vals, dim=1)


def compare_layers_against_ref(
    ref_model: ErgoReferenceCausalLM,
    tp_model: ErgoTPModel,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 16,
) -> dict[str, object]:
    """Compare TP engine against unsharded reference layer-by-layer and across greedy token generation."""
    bsz, seq = prompt_ids.shape
    kv = tp_model.make_kv_cache(bsz, seq + max_new_tokens, device=prompt_ids.device)
    with torch.no_grad():
        tp_logits, tp_layers = tp_model.forward_prefill(prompt_ids, kv, return_layer_outputs=True)
        ref_logits, ref_layers = ref_model(prompt_ids, return_layer_outputs=True)

    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        diff = (a.float() - b.float()).norm().item()
        denom = max(b.float().norm().item(), 1e-12)
        return round(float(diff / denom), 6)

    prefill_layer_rel = [_rel_l2(tp_l, ref_l) for tp_l, ref_l in zip(tp_layers, ref_layers)]
    prefill_logit_rel = _rel_l2(tp_logits, ref_logits)

    tp_gen, _ = tp_model.generate_greedy(prompt_ids, max_new_tokens=max_new_tokens)
    ref_ctx = prompt_ids.clone()
    ref_gen_list: list[torch.Tensor] = []
    with torch.no_grad():
        cur_logits = ref_logits[:, -1, :]
        for step in range(max_new_tokens):
            tok = torch.argmax(cur_logits, dim=-1, keepdim=True)
            ref_gen_list.append(tok)
            ref_ctx = torch.cat((ref_ctx, tok), dim=1)
            if step + 1 < max_new_tokens:
                out_step = ref_model(ref_ctx)
                assert isinstance(out_step, torch.Tensor)
                cur_logits = out_step[:, -1, :]
    ref_gen = torch.cat(ref_gen_list, dim=1)

    return {
        "prefill_layer_rel_l2": prefill_layer_rel,
        "prefill_logit_rel_l2": prefill_logit_rel,
        "tp_tokens": tp_gen.tolist(),
        "ref_tokens": ref_gen.tolist(),
        "match_first_token": bool(torch.equal(tp_gen[:, :1], ref_gen[:, :1])),
        "match_second_token": bool(max_new_tokens < 2 or torch.equal(tp_gen[:, :2], ref_gen[:, :2])),
        "match_all_tokens": bool(torch.equal(tp_gen, ref_gen)),
    }
