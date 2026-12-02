#!/usr/bin/env python3
"""Gate 1 harness for Amazon Ergo MXFP4 on Trn2 (TP=64, 1 MoE layer + 1 GQA decode layer)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# LNL keys custom calls by their static arguments. Include the NKI bodies so
# capture and device use a new key after a kernel edit.
from trnrt.kernels import ergo_gqa, ergo_moe_mxfp4
from trnrt.kernels.ergo_gqa import (
    HEAD_DIM,
    KV_BLOCK,
    build_decode_kv_mask,
    build_prefill_tile_masks,
    ergo_gqa_decode_kernel,
    ergo_gqa_decode_torch_ref,
    ergo_gqa_prefill_kernel,
    ergo_gqa_rank_torch_ref,
    pack_kv_cache_blocks,
    run_ergo_gqa_decode,
    run_ergo_gqa_prefill,
)
from trnrt.kernels.ergo_moe_mxfp4 import (
    V2_GROUP_DEFAULT,
    V2_RING_DEFAULT,
    ergo_moe_mxfp4_kernel,
    ergo_moe_mxfp4_torch_ref,
    ergo_moe_mxfp4_v2_kernel,
    ergo_moe_mxfp4_v2_torch_ref,
    from_v2_partials,
    pack_rank_mxfp4_weights,
    pack_rank_mxfp4_weights_v2,
    prepare_nki_tables,
    run_ergo_moe_mxfp4,
    run_ergo_moe_mxfp4_v2,
)
from trnrt.kernels.shell import kernel_rev
from trnrt.models.ergo import (
    MXFP4_BLOCK,
    ErgoConfig,
    estimate_hbm_per_core_gib,
    route_ergo_topk,
)

GQA_REV = kernel_rev(ergo_gqa.__file__, "    def ergo_gqa_decode_kernel(", "    def ergo_gqa_prefill_kernel(")
PREFILL_REV = kernel_rev(ergo_gqa.__file__, "    def ergo_gqa_prefill_kernel(", "    ergo_gqa_prefill_kernel = None")
MOE_REV = kernel_rev(ergo_moe_mxfp4.__file__, "    def ergo_moe_mxfp4_kernel(", "    def ergo_moe_mxfp4_v2_kernel(")
MOE_V2_REV = kernel_rev(
    ergo_moe_mxfp4.__file__,
    "    def ergo_moe_mxfp4_v2_kernel(",
    "    ergo_moe_mxfp4_v2_kernel = None",
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(torch.linalg.vector_norm(af - bf).item() / max(float(torch.linalg.vector_norm(bf).item()), 1e-12))


def _build_synthetic_rank_shard(
    hidden_dim: int,
    num_experts: int,
    *,
    intermediate_per_rank: int = 64,
    shared_per_rank: int = 128,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Allocate a single TP=64 packed rank shard directly without materializing all 64 ranks on host."""
    gen = torch.Generator().manual_seed(seed)
    half_h = hidden_dim // 2
    scale_h = hidden_dim // MXFP4_BLOCK
    # Direct uint8 test weights in packed format avoid full-model dequant/requant RAM for H=8192, E=256.
    up_codes = torch.randint(0, 16, (num_experts, intermediate_per_rank, half_h), generator=gen, dtype=torch.uint8)
    up_u8 = up_codes | ((torch.randint(0, 16, up_codes.shape, generator=gen, dtype=torch.uint8)) << 4)
    up_sc = torch.randint(123, 128, (num_experts, intermediate_per_rank, scale_h), generator=gen, dtype=torch.uint8)

    dn_codes = torch.randint(
        0, 16, (num_experts, hidden_dim, intermediate_per_rank // 2), generator=gen, dtype=torch.uint8
    )
    dn_u8 = dn_codes | ((torch.randint(0, 16, dn_codes.shape, generator=gen, dtype=torch.uint8)) << 4)
    dn_sc = torch.randint(
        123, 128, (num_experts, hidden_dim, intermediate_per_rank // MXFP4_BLOCK), generator=gen, dtype=torch.uint8
    )
    raw = {
        "up_proj": up_u8,
        "up_proj_scale": up_sc,
        "down_proj": dn_u8,
        "down_proj_scale": dn_sc,
    }
    packed = pack_rank_mxfp4_weights(raw)
    packed.update(pack_rank_mxfp4_weights_v2(raw))
    router_gen = torch.Generator().manual_seed(1234)  # TP ranks must select the same experts.
    packed["gate_kernel"] = (torch.randn((hidden_dim, num_experts), generator=router_gen) * 0.02).to(torch.bfloat16)
    packed["router_bias"] = torch.randn((num_experts,), generator=router_gen, dtype=torch.float32) * 0.02
    packed["expert_output_norm_scale"] = torch.ones((num_experts, hidden_dim), dtype=torch.float32)
    packed["shared_up_proj"] = (torch.randn((hidden_dim, shared_per_rank), generator=gen) * 0.02).to(torch.bfloat16)
    packed["shared_down_proj"] = (torch.randn((shared_per_rank, hidden_dim), generator=gen) * 0.02).to(torch.bfloat16)
    packed["shared_norm"] = torch.ones((hidden_dim,), dtype=torch.float32)
    packed["wqkv"] = (torch.randn((3 * HEAD_DIM, hidden_dim), generator=gen) * 0.02).to(torch.bfloat16)
    packed["wo"] = (torch.randn((hidden_dim, HEAD_DIM), generator=gen) * 0.02).to(torch.bfloat16)
    packed["q_norm"] = torch.ones((HEAD_DIM,), dtype=torch.float32)
    packed["k_norm"] = torch.ones((HEAD_DIM,), dtype=torch.float32)
    return packed


def _validate_moe_version(moe_version: str) -> None:
    if moe_version not in ("v1", "v2"):
        raise ValueError(f"Unsupported moe_version {moe_version!r}; expected 'v1' or 'v2'")
    if moe_version == "v1" and ergo_moe_mxfp4_kernel is None:
        raise RuntimeError("nki package is required for Ergo MoE v1")
    if moe_version == "v2" and ergo_moe_mxfp4_v2_kernel is None:
        raise RuntimeError("nki package is required for Ergo MoE v2")


def _register_moe_buffers(
    mod: nn.Module,
    shard: dict[str, torch.Tensor],
    tables: dict[str, torch.Tensor] | None,
    moe_version: str,
) -> None:
    if moe_version == "v2":
        mod.register_buffer("blob_u8", shard["blob_u8"], persistent=False)
        return
    for name in ("up_u8", "up_sc", "dn_u8", "dn_sc"):
        mod.register_buffer(name, shard[name], persistent=False)
    if tables is None:
        raise ValueError("NKI lookup tables are required for MoE v1")
    for name, tensor in tables.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for table {name}, got {type(tensor)}")
        mod.register_buffer(name, tensor, persistent=False)


def _call_routed_moe(
    mod: nn.Module,
    x_bf16: torch.Tensor,
    idx_i32: torch.Tensor,
    top_k: int,
    moe_version: str,
) -> torch.Tensor:
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from trnrt import platform

    tokens, h_dim = x_bf16.shape
    c_tiles = h_dim // 128
    idx_t = idx_i32.to(torch.int32)
    if moe_version == "v2":
        x_tc = x_bf16.view(tokens, c_tiles, 128).permute(2, 0, 1).contiguous()
        q_sz = V2_GROUP_DEFAULT if tokens * top_k >= 4 else 1
        routed_n = wrap_nki(ergo_moe_mxfp4_v2_kernel)[platform.nki_grid()](
            x_tc=x_tc,
            idx_i32=idx_t,
            blob_u8=mod.blob_u8,
            group=q_sz,
            ring=V2_RING_DEFAULT,
            gather_hw=1,
            rev=MOE_V2_REV,
        )
        return from_v2_partials(routed_n, tokens, top_k)

    x_ct = x_bf16.view(tokens, c_tiles, 128).permute(2, 1, 0).reshape(128, c_tiles * tokens).contiguous()
    routed_n = wrap_nki(ergo_moe_mxfp4_kernel)[platform.nki_grid()](
        x_ct=x_ct,
        idx_i32=idx_t,
        up_u8=mod.up_u8,
        up_sc=mod.up_sc,
        dn_u8=mod.dn_u8,
        dn_sc=mod.dn_sc,
        lut_e2m1=mod.lut_e2m1,
        lut_e8m0=mod.lut_e8m0,
        oh4_bf16=mod.oh4_bf16,
        sh32_bf16=mod.sh32_bf16,
        rev=MOE_REV,
    )
    return routed_n.permute(0, 2, 1).contiguous().view(tokens, top_k, h_dim)


def _routing_stats(idx_i32: torch.Tensor, num_experts: int) -> dict[str, int | float]:
    flat = idx_i32.detach().to(torch.int64).reshape(-1)
    counts = torch.bincount(flat, minlength=num_experts)
    total = int(flat.numel())
    distinct = int((counts > 0).sum().item())
    return {
        "total_assignments": total,
        "distinct_experts": distinct,
        "max_tokens_per_expert": int(counts.max().item()) if total else 0,
        "duplicate_assignment_fraction": round(1.0 - (distinct / max(total, 1)), 4),
    }


class ErgoGate1DecodeLayer(nn.Module):
    """Single TP=64 Ergo decode layer wrapping attention + NKI MXFP4 MoE + cross-rank AllReduces."""

    def __init__(
        self,
        cfg: ErgoConfig,
        shard: dict[str, torch.Tensor],
        tables: dict[str, torch.Tensor] | None,
        *,
        is_local: bool = True,
        tp_world: int = 64,
        moe_version: str = "v2",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        self.moe_version = moe_version
        _validate_moe_version(moe_version)
        if ergo_gqa_decode_kernel is None:
            raise RuntimeError("nki package is required for the Ergo gate")
        if tp_world != 64 or not dist.is_initialized() or dist.get_world_size() != 64:
            raise RuntimeError("Gate 1 requires a TP=64 group")
        self.group = dist.group.WORLD
        self.attn_scale = float(HEAD_DIM**-0.5)
        for name in (
            "gate_kernel",
            "router_bias",
            "expert_output_norm_scale",
            "shared_up_proj",
            "shared_down_proj",
            "shared_norm",
            "wqkv",
            "wo",
        ):
            self.register_buffer(name, shard[name], persistent=False)
        _register_moe_buffers(self, shard, tables, moe_version)

    def forward(
        self,
        x_bf16: torch.Tensor,  # [T, H]
        k_blocks: torch.Tensor,  # [T, N_blk, 128, 128]
        v_blocks: torch.Tensor,  # [T, N_blk, 128, 128]
        mask_blocks: torch.Tensor,  # [T, N_blk, 1, 128]
    ) -> torch.Tensor:
        if ergo_gqa_decode_kernel is None:
            raise RuntimeError("NKI kernels unavailable")
        _validate_moe_version(self.moe_version)
        import torch.distributed._functional_collectives as funcol
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from trnrt import platform

        h_dim = x_bf16.shape[1]
        q = F.linear(x_bf16, self.wqkv[:HEAD_DIM])
        ctx = wrap_nki(ergo_gqa_decode_kernel)[platform.nki_grid()](
            q_in=q.t().contiguous(),
            k_blocks=k_blocks,
            v_blocks=v_blocks,
            mask_blocks=mask_blocks,
            scale_f32=self.attn_scale,
            rev=GQA_REV,
        )
        attn_partial = funcol.all_reduce(F.linear(ctx, self.wo), "sum", self.group)

        h_mid = x_bf16 + attn_partial
        weights, idx = route_ergo_topk(
            h_mid,
            self.gate_kernel,
            self.router_bias,
            self.cfg.num_experts_per_tok,
            self.cfg.moe_routed_scaling_factor,
        )
        partials = _call_routed_moe(self, h_mid, idx, self.cfg.num_experts_per_tok, self.moe_version)
        su = h_mid @ self.shared_up_proj
        sa = F.relu(su.float()).square().to(torch.bfloat16)
        shared_local = (sa @ self.shared_down_proj).unsqueeze(1)
        # Coalesce routed + shared expert reductions into one TP=64 collective (2 AllReduces/layer total).
        top_k = self.cfg.num_experts_per_tok
        ffn_reduced = funcol.all_reduce(torch.cat((partials, shared_local), dim=1), "sum", self.group)
        expert_partial = ffn_reduced[:, :top_k, :]
        shared_partial = ffn_reduced[:, top_k, :]

        flat_normed = F.rms_norm(
            expert_partial.float(),
            (h_dim,),
            None,
            self.cfg.rms_norm_eps,
        )
        exp_scales = self.expert_output_norm_scale[idx].float()
        routed_out = torch.sum((flat_normed * exp_scales).to(torch.bfloat16).float() * weights.unsqueeze(-1), dim=1)
        shared_out = F.rms_norm(shared_partial.float(), (h_dim,), self.shared_norm.float(), self.cfg.rms_norm_eps)
        return h_mid + (routed_out + shared_out).to(torch.bfloat16)


class ErgoStandaloneGQALayer(nn.Module):
    """Single TP=64 GQA decode attention NKI kernel wrapper (no projections or collectives)."""

    def __init__(self) -> None:
        super().__init__()
        if ergo_gqa_decode_kernel is None:
            raise RuntimeError("nki package is required for Ergo GQA standalone bench")
        self.attn_scale = float(HEAD_DIM**-0.5)

    def forward(
        self,
        q_bf16: torch.Tensor,  # [T, 128]
        k_blocks: torch.Tensor,
        v_blocks: torch.Tensor,
        mask_blocks: torch.Tensor,
    ) -> torch.Tensor:
        if ergo_gqa_decode_kernel is None:
            raise RuntimeError("NKI kernels unavailable")
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from trnrt import platform

        return wrap_nki(ergo_gqa_decode_kernel)[platform.nki_grid()](
            q_in=q_bf16.t().contiguous(),
            k_blocks=k_blocks,
            v_blocks=v_blocks,
            mask_blocks=mask_blocks,
            scale_f32=self.attn_scale,
            rev=GQA_REV,
        )


class ErgoStandaloneMoELayer(nn.Module):
    """Single TP=64 routed MXFP4 MoE kernel wrapper (no attention, shared expert, or collectives)."""

    def __init__(
        self,
        cfg: ErgoConfig,
        shard: dict[str, torch.Tensor],
        tables: dict[str, torch.Tensor] | None,
        *,
        moe_version: str,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.moe_version = moe_version
        _validate_moe_version(moe_version)
        _register_moe_buffers(self, shard, tables, moe_version)

    def forward(self, x_bf16: torch.Tensor, idx_i32: torch.Tensor) -> torch.Tensor:
        _validate_moe_version(self.moe_version)
        return _call_routed_moe(self, x_bf16, idx_i32, self.cfg.num_experts_per_tok, self.moe_version)


class ErgoPrefillAttnLayer(nn.Module):
    """Single TP=64 GQA prefill attention layer (QKV + RMSNorm + RoPE + NKI prefill + Wo + AllReduce)."""

    def __init__(
        self,
        cfg: ErgoConfig,
        shard: dict[str, torch.Tensor],
        *,
        tp_world: int,
        is_local: bool,
    ) -> None:
        super().__init__()
        if ergo_gqa_prefill_kernel is None:
            raise RuntimeError("nki package is required for Ergo prefill bench")
        self.cfg = cfg
        self.is_local = bool(is_local)
        self.window_blks = cfg.local_attention_window // KV_BLOCK
        self.attn_scale = float(HEAD_DIM**-0.5)
        if not self.is_local and cfg.global_attention_scale is not None:
            self.attn_scale *= float(cfg.global_attention_scale)
        self.group = list(range(tp_world))
        self.register_buffer("wqkv", shard["wqkv"].clone())
        self.register_buffer("wo", shard["wo"].clone())
        self.register_buffer("q_norm", shard["q_norm"].float().clone())
        self.register_buffer("k_norm", shard["k_norm"].float().clone())

    def forward(
        self,
        x_bf16: torch.Tensor,  # [T, H]
        cos: torch.Tensor,  # [T, 64]
        sin: torch.Tensor,  # [T, 64]
        diag_mask: torch.Tensor,  # [128, 128]
        win_mask: torch.Tensor,  # [128, 128]
    ) -> torch.Tensor:
        import torch.distributed._functional_collectives as funcol
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from trnrt import platform
        from trnrt.models.ergo import apply_gptj_rope

        seq = x_bf16.shape[0]
        n_blk = seq // KV_BLOCK
        qkv = F.linear(x_bf16, self.wqkv)
        q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
        q = F.rms_norm(q.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), self.q_norm, self.cfg.rms_norm_eps).to(torch.bfloat16)
        k = F.rms_norm(k.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), self.k_norm, self.cfg.rms_norm_eps).to(torch.bfloat16)
        v = v.view(seq, HEAD_DIM)
        if self.is_local:
            q = apply_gptj_rope(q, cos[None, :, :], sin[None, :, :])
            k = apply_gptj_rope(k, cos[None, :, :], sin[None, :, :])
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
            rev=PREFILL_REV,
        )
        attn_partial = funcol.all_reduce(F.linear(ctx.view(seq, HEAD_DIM), self.wo), "sum", self.group)
        return x_bf16 + attn_partial


class ErgoPrefillFFNChunkLayer(nn.Module):
    """Single TP=64 MoE+shared FFN chunk layer with coalesced AllReduce for chunked prefill."""

    def __init__(
        self,
        cfg: ErgoConfig,
        shard: dict[str, torch.Tensor],
        tables: dict[str, torch.Tensor] | None,
        *,
        tp_world: int,
        moe_version: str = "v2",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.moe_version = moe_version
        _validate_moe_version(moe_version)
        self.group = list(range(tp_world))
        _register_moe_buffers(self, shard, tables, moe_version)
        self.register_buffer("gate_kernel", shard["gate_kernel"].clone())
        self.register_buffer("router_bias", shard["router_bias"].clone())
        self.register_buffer("shared_up_proj", shard["shared_up_proj"].clone())
        self.register_buffer("shared_down_proj", shard["shared_down_proj"].clone())
        self.register_buffer("expert_output_norm_scale", shard["expert_output_norm_scale"].float().clone())
        self.register_buffer("shared_norm", shard["shared_norm"].float().clone())

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        import torch.distributed._functional_collectives as funcol

        h_dim = h_mid.shape[1]
        weights, idx = route_ergo_topk(
            h_mid,
            self.gate_kernel,
            self.router_bias,
            self.cfg.num_experts_per_tok,
            self.cfg.moe_routed_scaling_factor,
        )
        partials = _call_routed_moe(self, h_mid, idx, self.cfg.num_experts_per_tok, self.moe_version)
        su = h_mid @ self.shared_up_proj
        sa = F.relu(su.float()).square().to(torch.bfloat16)
        shared_local = (sa @ self.shared_down_proj).unsqueeze(1)
        top_k = self.cfg.num_experts_per_tok
        ffn_reduced = funcol.all_reduce(torch.cat((partials, shared_local), dim=1), "sum", self.group)
        expert_partial = ffn_reduced[:, :top_k, :]
        shared_partial = ffn_reduced[:, top_k, :]
        flat_normed = F.rms_norm(expert_partial.float(), (h_dim,), None, self.cfg.rms_norm_eps)
        exp_scales = self.expert_output_norm_scale[idx].float()
        routed_out = torch.sum((flat_normed * exp_scales).to(torch.bfloat16).float() * weights.unsqueeze(-1), dim=1)
        shared_out = F.rms_norm(shared_partial.float(), (h_dim,), self.shared_norm.float(), self.cfg.rms_norm_eps)
        return h_mid + (routed_out + shared_out).to(torch.bfloat16)


def run_cpu_check(
    meta_config: Path,
    *,
    hidden_dim: int,
    num_experts: int,
    simulate_nki: bool,
) -> dict:
    """Validate Option B HBM math, real H=8192/E=256 shapes, and NKI-simulated MoE (v1 & v2) + KV-cache decode."""
    if simulate_nki and (
        ergo_moe_mxfp4_kernel is None or ergo_moe_mxfp4_v2_kernel is None or ergo_gqa_decode_kernel is None
    ):
        raise RuntimeError("nki package is required for CPU simulator parity")
    real_cfg = ErgoConfig.from_json(meta_config) if meta_config.is_file() else ErgoConfig()
    hbm_512k = estimate_hbm_per_core_gib(real_cfg, tp=64, seq_tokens_total=524_288)
    hbm_3m = estimate_hbm_per_core_gib(real_cfg, tp=64, seq_tokens_total=3_200_000)

    # Full-shape H=8192, E=256, T=16 packing and KV-block validation (host CPU, zero EC2 needed).
    full_shard = _build_synthetic_rank_shard(real_cfg.hidden_size, real_cfg.num_experts, seed=9)
    expected_f = real_cfg.hidden_size + 4 * (real_cfg.hidden_size // 128)
    if (
        full_shard["up_u8"].shape != (256, 128, 64 * 32)
        or full_shard["dn_u8"].shape != (256, 32, 64 * 128)
        or full_shard["blob_u8"].shape != (256, 128, expected_f)
    ):
        raise ValueError("Unexpected packed shape for full H=8192, E=256 rank shard")
    full_x = torch.randn(16, real_cfg.hidden_size, dtype=torch.bfloat16)
    _, full_idx = route_ergo_topk(
        full_x,
        full_shard["gate_kernel"],
        full_shard["router_bias"],
        real_cfg.num_experts_per_tok,
        real_cfg.moe_routed_scaling_factor,
    )
    if full_idx.shape != (16, 8):
        raise ValueError(f"Unexpected routing shape: {tuple(full_idx.shape)}")
    full_k, full_v = pack_kv_cache_blocks(
        torch.randn(16, 512, HEAD_DIM, dtype=torch.bfloat16),
        torch.randn(16, 512, HEAD_DIM, dtype=torch.bfloat16),
    )
    if full_k.shape != (16, 4, HEAD_DIM, KV_BLOCK) or full_v.shape != (16, 4, KV_BLOCK, HEAD_DIM):
        raise ValueError(f"Unexpected KV block shapes: {tuple(full_k.shape)}, {tuple(full_v.shape)}")

    # NKI simulator parity check on MoE (v1 + v2) + KV-cache GQA decode (local W=512 & global S=8192).
    if not simulate_nki:
        return {
            "mode": "cpu-check",
            "nki_backend": "disabled_by_flag",
            "hbm_estimate_tp64_512k_kv": hbm_512k,
            "hbm_estimate_tp64_3m_kv": hbm_3m,
            "full_shape_check": {
                "hidden": real_cfg.hidden_size,
                "experts": real_cfg.num_experts,
                "batch": 16,
                "v2_blob_shape": list(full_shard["blob_u8"].shape),
                "pass": True,
            },
            "parity_pass": False,
        }

    import nki

    nki_backend = "nki_simulate"
    nki_module = str(getattr(nki, "__file__", "unknown"))

    cfg = ErgoConfig(
        vocab_size=128,
        hidden_size=hidden_dim,
        num_hidden_layers=8,
        num_dense_blocks=1,
        first_dense_intermediate_size=hidden_dim * 2,
        moe_intermediate_size=4096,
        shared_intermediate_size=hidden_dim,
        num_experts=num_experts,
        num_experts_per_tok=8,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=HEAD_DIM,
        local_attention_window=512,
    )
    torch.manual_seed(0)
    shard0 = (
        full_shard
        if (hidden_dim, num_experts) == (real_cfg.hidden_size, real_cfg.num_experts)
        else _build_synthetic_rank_shard(hidden_dim, num_experts, seed=0)
    )
    sim_tables = prepare_nki_tables(simulate=True)
    moe_rels_v1: dict[int, float] = {}
    moe_rels_v2_vs_v2ref: dict[int, float] = {}
    moe_rels_v2_vs_v1ref: dict[int, float] = {}
    moe_rels_v2_vs_v1sim: dict[int, float] = {}
    for tokens in (1, 16):
        x = torch.randn(tokens, hidden_dim, dtype=torch.bfloat16)
        _, idx = route_ergo_topk(x, shard0["gate_kernel"], shard0["router_bias"], 8, cfg.moe_routed_scaling_factor)
        idx_i32 = idx.to(torch.int32)
        ref_v1 = ergo_moe_mxfp4_torch_ref(x, idx_i32, shard0)
        ref_v2 = ergo_moe_mxfp4_v2_torch_ref(x, idx_i32, shard0["blob_u8"])
        sim_v1 = run_ergo_moe_mxfp4(x, idx_i32, shard0, simulate=True, tables=sim_tables)
        sim_v2 = run_ergo_moe_mxfp4_v2(x, idx_i32, shard0, simulate=True)
        moe_rels_v1[tokens] = _rel_l2(sim_v1, ref_v1)
        moe_rels_v2_vs_v2ref[tokens] = _rel_l2(sim_v2, ref_v2)
        moe_rels_v2_vs_v1ref[tokens] = _rel_l2(sim_v2, ref_v1)
        moe_rels_v2_vs_v1sim[tokens] = _rel_l2(sim_v2, sim_v1)

    gqa_rels: dict[str, float] = {}
    for bsz, s_kv in ((1, 512), (1, 8192), (16, 512), (16, 8192)):
        is_local = s_kv == 512
        label = f"{'local' if is_local else 'global'}_b{bsz}_s{s_kv}"
        qd = torch.randn(bsz, HEAD_DIM, dtype=torch.bfloat16)
        kc = torch.randn(bsz, s_kv, HEAD_DIM, dtype=torch.bfloat16)
        vc = torch.randn(bsz, s_kv, HEAD_DIM, dtype=torch.bfloat16)
        lens = torch.tensor([max(64, s_kv - 31 * (i + 1)) for i in range(bsz)], dtype=torch.long)
        ref_a = ergo_gqa_decode_torch_ref(qd, kc, vc, lens, shard0["wo"], is_local=is_local, window=512)
        sim_a = run_ergo_gqa_decode(qd, kc, vc, lens, shard0["wo"], is_local=is_local, window=512, simulate=True)
        gqa_rels[label] = _rel_l2(sim_a, ref_a)

    gqa_prefill_rels: dict[str, float] = {}
    for is_local in (True, False):
        seq_p = 640
        xp = torch.randn(seq_p, hidden_dim, dtype=torch.bfloat16) * 0.1
        cos_p = torch.randn(seq_p, HEAD_DIM // 2, dtype=torch.float32) * 0.5
        sin_p = torch.randn(seq_p, HEAD_DIM // 2, dtype=torch.float32) * 0.5
        label = "local_s640" if is_local else "global_s640"
        ref_p = ergo_gqa_rank_torch_ref(
            xp,
            shard0["wqkv"],
            shard0["wo"],
            shard0["q_norm"],
            shard0["k_norm"],
            cos_p if is_local else None,
            sin_p if is_local else None,
            is_local=is_local,
            window=512,
        )
        sim_p = run_ergo_gqa_prefill(
            xp,
            shard0["wqkv"],
            shard0["wo"],
            shard0["q_norm"],
            shard0["k_norm"],
            cos_p if is_local else None,
            sin_p if is_local else None,
            is_local=is_local,
            window=512,
            simulate=True,
        )
        gqa_prefill_rels[label] = _rel_l2(sim_p, ref_p)

    max_moe_err = max(
        *moe_rels_v1.values(),
        *moe_rels_v2_vs_v2ref.values(),
        *moe_rels_v2_vs_v1ref.values(),
        *moe_rels_v2_vs_v1sim.values(),
    )
    max_gqa_err = max(*gqa_rels.values(), *gqa_prefill_rels.values())
    return {
        "mode": "cpu-check",
        "nki_backend": nki_backend,
        "nki_module": nki_module,
        "nki_version": nki.__version__,
        "logical_nc_config": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "simulator default"),
        "hbm_estimate_tp64_512k_kv": hbm_512k,
        "hbm_estimate_tp64_3m_kv": hbm_3m,
        "full_shape_check": {
            "hidden": real_cfg.hidden_size,
            "experts": real_cfg.num_experts,
            "batch": 16,
            "v2_blob_shape": list(full_shard["blob_u8"].shape),
            "pass": True,
        },
        "sim_hidden": hidden_dim,
        "sim_experts": num_experts,
        "moe_rel_l2_by_batch": moe_rels_v1,
        "moe_v2_rel_l2_vs_v2ref": moe_rels_v2_vs_v2ref,
        "moe_v2_rel_l2_vs_v1ref": moe_rels_v2_vs_v1ref,
        "moe_v2_rel_l2_vs_v1sim": moe_rels_v2_vs_v1sim,
        "moe_max_rel_l2": max_moe_err,
        "gqa_decode_rel_l2": gqa_rels,
        "gqa_prefill_rel_l2": gqa_prefill_rels,
        "parity_pass": max_moe_err < 0.015 and max_gqa_err < 0.015,
    }


def _compile_layer(layer, backend):
    from trnrt.engine.model_runner import neuronx_cc_args

    return torch.compile(
        layer,
        backend=backend,
        fullgraph=True,
        dynamic=False,
        options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
    )


def _parse_cases(batches_str: str, extra_cases_str: str) -> list[tuple[int, int]]:
    batches = tuple(int(x.strip()) for x in batches_str.split(",") if x.strip())
    cases: list[tuple[int, int]] = [(b, length) for b in batches for length in (512, 8192)]
    for raw_item in extra_cases_str.split(","):
        item = raw_item.strip()
        if not item:
            continue
        b_s, kv_s = item.split(":", 1)
        pair = (int(b_s), int(kv_s))
        if pair not in cases:
            cases.append(pair)
    return cases


def _parse_compile_log(log_text: str) -> dict[str, int]:
    sb_spills = sum(int(m) for m in re.findall(r"SB spills\s*=\s*(\d+)\s*tensors", log_text))
    psum_score = sum(int(m) for m in re.findall(r"PSUM score\s*=\s*(\d+)", log_text))
    dram_demotions = sum(int(m) for m in re.findall(r"Number of tensors demoted to DRAM:\s*(\d+)", log_text))
    curbb = [int(m) for m in re.findall(r"number of instrions in the curbb (\d+)", log_text)]
    hlo_insts = [int(m) for m in re.findall(r"Total HLO instructions:\s*(\d+)", log_text)]
    return {
        "sb_spills": sb_spills,
        "psum_score": psum_score,
        "dram_demotions": dram_demotions,
        "curbb_max": max(curbb, default=0),
        "curbb_sum": sum(curbb),
        "hlo_insts": hlo_insts[-1] if hlo_insts else 0,
    }


STANDALONE_GQA_CASES = ((1, 8192), (1, 131072), (16, 8192))


def run_cpu_compile(
    meta_config: Path,
    *,
    cache_dir: Path,
    cases: list[tuple[int, int]],
    world_size: int,
    moe_version: str = "v2",
    include_standalone_moe: bool = False,
    include_standalone_gqa: bool = False,
    include_prefill: bool = False,
    prefill_len: int = 2048,
    prefill_ffn_chunk: int = 16,
) -> tuple[int, dict]:
    from trnrt import platform
    from trnrt.compile import cache
    from trnrt.compile.capture import CAPTURED, backend, configure_env, init_fake_world
    from trnrt.compile.farm import run_compile

    _validate_moe_version(moe_version)
    if world_size != 64:
        raise ValueError("The packed expert layout requires TP=64")
    if not shutil.which("neuronx-cc"):
        return 2, {"mode": "cpu-compile", "status": "missing neuronx-cc"}
    configure_env("trn2", str(cache_dir.resolve()))
    platform.configure_runtime_env()
    init_fake_world(0, world_size)
    import libtorch_neuronx_lite  # noqa: F401

    cfg = ErgoConfig.from_json(meta_config)
    shard = _build_synthetic_rank_shard(cfg.hidden_size, cfg.num_experts)
    dev = torch.device("meta")
    tables_meta = prepare_nki_tables(dev) if (moe_version == "v1" or include_standalone_moe) else None
    layer = ErgoGate1DecodeLayer(
        cfg,
        shard,
        tables_meta if moe_version == "v1" else None,
        tp_world=world_size,
        moe_version=moe_version,
    ).to(dev)
    compiled = _compile_layer(layer, backend())
    CAPTURED.clear()
    key_to_meta: dict[str, dict] = {}
    for bsz, length in cases:
        n = length // KV_BLOCK
        x = torch.empty(bsz, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
        k = torch.empty(bsz, n, HEAD_DIM, KV_BLOCK, dtype=torch.bfloat16, device=dev)
        v = torch.empty_like(k)
        mask = torch.empty(bsz, n, 1, KV_BLOCK, device=dev)
        before = set(CAPTURED)
        with torch.no_grad():
            compiled(x, k, v, mask)
        added = list(set(CAPTURED) - before)
        if len(added) != 1:
            raise RuntimeError(f"Expected one complete graph for B={bsz} KV={length}, got {len(added)}")
        key_to_meta[added[0]] = {
            "kind": "component",
            "moe_version": moe_version,
            "batch": bsz,
            "kv_len": length,
        }

    if include_standalone_moe:
        for ver in ("v1", "v2"):
            moe_mod = ErgoStandaloneMoELayer(
                cfg,
                shard,
                tables_meta if ver == "v1" else None,
                moe_version=ver,
            ).to(dev)
            moe_compiled = _compile_layer(moe_mod, backend())
            for bsz in (1, 16):
                x_s = torch.empty(bsz, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
                idx_s = torch.empty(bsz, cfg.num_experts_per_tok, dtype=torch.int32, device=dev)
                before = set(CAPTURED)
                with torch.no_grad():
                    moe_compiled(x_s, idx_s)
                added = list(set(CAPTURED) - before)
                if len(added) != 1:
                    raise RuntimeError(f"Expected one complete graph for standalone {ver} B={bsz}, got {len(added)}")
                key_to_meta[added[0]] = {
                    "kind": f"standalone_moe_{ver}",
                    "moe_version": ver,
                    "batch": bsz,
                    "kv_len": 0,
                }

    if include_standalone_gqa:
        gqa_mod = ErgoStandaloneGQALayer().to(dev)
        gqa_compiled = _compile_layer(gqa_mod, backend())
        for bsz, length in STANDALONE_GQA_CASES:
            n = length // KV_BLOCK
            q_s = torch.empty(bsz, HEAD_DIM, dtype=torch.bfloat16, device=dev)
            k_s = torch.empty(bsz, n, HEAD_DIM, KV_BLOCK, dtype=torch.bfloat16, device=dev)
            v_s = torch.empty_like(k_s)
            m_s = torch.empty(bsz, n, 1, KV_BLOCK, device=dev)
            before = set(CAPTURED)
            with torch.no_grad():
                gqa_compiled(q_s, k_s, v_s, m_s)
            added = list(set(CAPTURED) - before)
            if len(added) != 1:
                raise RuntimeError(f"Expected one complete graph for standalone gqa B={bsz} KV={length}")
            key_to_meta[added[0]] = {
                "kind": "standalone_gqa",
                "moe_version": "gqa",
                "batch": bsz,
                "kv_len": length,
            }

    if include_prefill:
        for is_local in (True, False):
            attn_mod = ErgoPrefillAttnLayer(cfg, shard, tp_world=world_size, is_local=is_local).to(dev)
            attn_compiled = _compile_layer(attn_mod, backend())
            xp = torch.empty(prefill_len, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
            cos_p = torch.empty(prefill_len, HEAD_DIM // 2, dtype=torch.float32, device=dev)
            sin_p = torch.empty(prefill_len, HEAD_DIM // 2, dtype=torch.float32, device=dev)
            dmask = torch.empty(KV_BLOCK, KV_BLOCK, dtype=torch.float32, device=dev)
            wmask = torch.empty(KV_BLOCK, KV_BLOCK, dtype=torch.float32, device=dev)
            before = set(CAPTURED)
            with torch.no_grad():
                attn_compiled(xp, cos_p, sin_p, dmask, wmask)
            added = list(set(CAPTURED) - before)
            if len(added) != 1:
                raise RuntimeError(f"Expected one graph for prefill attn is_local={is_local}")
            key_to_meta[added[0]] = {
                "kind": "prefill_attn_local" if is_local else "prefill_attn_global",
                "moe_version": moe_version,
                "batch": prefill_len,
                "kv_len": prefill_len,
            }
        ffn_mod = ErgoPrefillFFNChunkLayer(
            cfg,
            shard,
            tables_meta if moe_version == "v1" else None,
            tp_world=world_size,
            moe_version=moe_version,
        ).to(dev)
        ffn_compiled = _compile_layer(ffn_mod, backend())
        xf = torch.empty(prefill_ffn_chunk, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
        before = set(CAPTURED)
        with torch.no_grad():
            ffn_compiled(xf)
        added = list(set(CAPTURED) - before)
        if len(added) != 1:
            raise RuntimeError(f"Expected one graph for prefill ffn chunk={prefill_ffn_chunk}")
        key_to_meta[added[0]] = {
            "kind": "prefill_ffn_chunk",
            "moe_version": moe_version,
            "batch": prefill_ffn_chunk,
            "kv_len": prefill_len,
        }

    keys = list(CAPTURED)
    root = Path(cache.local_root(str(cache_dir.resolve())))

    def _compile_one(key: str) -> tuple[bool, dict]:
        entry = root / key
        meta = key_to_meta[key]
        if cache.is_complete(str(entry)) and Path(cache.neff_path(str(entry))).stat().st_size > 0:
            neff_sz = Path(cache.neff_path(str(entry))).stat().st_size
            log_path = entry / cache.LOG
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            stats = _parse_compile_log(log_text)
            return True, {"key": key, **meta, "status": "cache_hit", "neff_bytes": neff_sz, **stats}
        result = run_compile(str(entry))
        log_path = entry / cache.LOG
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        stats = _parse_compile_log(log_text)
        rec = {**asdict(result), **meta, **stats}
        ok = bool(result.ok and result.neff_bytes > 0 and cache.is_complete(str(entry)))
        return ok, rec

    with ThreadPoolExecutor(max_workers=max(1, min(len(keys), 12))) as pool:
        outcomes = list(pool.map(_compile_one, keys))

    results = [rec for _, rec in outcomes]
    if not all(ok for ok, _ in outcomes):
        return 1, {
            "mode": "cpu-compile",
            "moe_version": moe_version,
            "include_standalone_moe": include_standalone_moe,
            "include_standalone_gqa": include_standalone_gqa,
            "include_prefill": include_prefill,
            "prefill_len": prefill_len,
            "prefill_ffn_chunk": prefill_ffn_chunk,
            "status": "compile_failed",
            "entries": results,
            "cases": cases,
        }

    total_sb_spills = sum(r.get("sb_spills", 0) for r in results)
    total_psum = sum(r.get("psum_score", 0) for r in results)
    total_dram = sum(r.get("dram_demotions", 0) for r in results)
    zero_spills = total_sb_spills == 0 and total_psum == 0 and total_dram == 0
    return (0 if zero_spills else 1), {
        "mode": "cpu-compile",
        "backend": "neuron_neff",
        "moe_version": moe_version,
        "include_standalone_moe": include_standalone_moe,
        "include_standalone_gqa": include_standalone_gqa,
        "include_prefill": include_prefill,
        "prefill_len": prefill_len,
        "prefill_ffn_chunk": prefill_ffn_chunk,
        "entries": results,
        "status": "artifacts_ready",
        "spill_status": "zero_spills" if zero_spills else "spills_detected",
        "totals": {"sb_spills": total_sb_spills, "psum_score": total_psum, "dram_demotions": total_dram},
        "cases": cases,
    }


def _run_chain(
    fn,
    *args: torch.Tensor,
    n_steps: int,
    repeats: int,
    label: str,
    chain_feedback_arg0: bool,
) -> float:
    chain_times: list[float] = []
    for _ in range(repeats):
        dist.all_reduce(torch.zeros(1))
        cur0 = args[0]
        rest = args[1:]
        start = time.perf_counter()
        for _ in range(n_steps):
            out = fn(cur0, *rest)
            if chain_feedback_arg0:
                cur0 = out
        host = out.cpu()
        if not torch.isfinite(host).all():
            raise RuntimeError(f"Nonfinite chained output on {label}")
        elapsed = torch.tensor(((time.perf_counter() - start) * 1e6) / n_steps, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        chain_times.append(elapsed.item())
    return round(statistics.median(chain_times), 1)


def _sync_bench_step(
    fn,
    *args: torch.Tensor,
    warmup: int,
    iters: int,
    chain: int,
    step_chain: int = 0,
    label: str,
    chain_feedback_arg0: bool,
) -> dict[str, float]:
    with torch.no_grad():
        for _ in range(warmup):
            host = fn(*args).cpu()
        if not torch.isfinite(host).all():
            raise RuntimeError(f"Nonfinite warmup output on {label}")

        times: list[float] = []
        for _ in range(iters):
            # Gloo barrier on a CPU tensor avoids PyTorch PrivateUse1HooksInterface lookup.
            dist.all_reduce(torch.zeros(1))
            start = time.perf_counter()
            host = fn(*args).cpu()
            elapsed = torch.tensor((time.perf_counter() - start) * 1e6, dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            times.append(elapsed.item())

        chain_val = _run_chain(
            fn,
            *args,
            n_steps=chain,
            repeats=max(2, iters // 2),
            label=label,
            chain_feedback_arg0=chain_feedback_arg0,
        )
        out = {
            "median_us": round(statistics.median(times), 1),
            "p90_us": round(torch.tensor(times, dtype=torch.float64).quantile(0.9).item(), 1),
            "chained_median_us" if chain_feedback_arg0 else "back_to_back_median_us": chain_val,
        }
        if step_chain > 0 and chain_feedback_arg0:
            out["step_chain_median_us"] = _run_chain(
                fn,
                *args,
                n_steps=step_chain,
                repeats=3,
                label=f"{label}_step{step_chain}",
                chain_feedback_arg0=True,
            )
    return out


def run_device_bench(
    meta_config: Path,
    *,
    cases: list[tuple[int, int]],
    warmup: int,
    iters: int,
    chain: int,
    step_chain: int,
    world_size: int,
    cache_dir: Path,
    moe_version: str = "v2",
    include_standalone_moe: bool = False,
    include_standalone_gqa: bool = False,
    include_prefill: bool = False,
    prefill_len: int = 2048,
    prefill_ffn_chunk: int = 16,
) -> tuple[int, dict]:
    from trnrt import platform
    from trnrt.engine import tp

    _validate_moe_version(moe_version)
    if world_size != 64 or int(os.environ.get("WORLD_SIZE", "0")) != 64:
        return 2, {"mode": "device", "status": "requires single-node torchrun with 64 ranks"}
    if warmup < 1 or iters < 1 or chain < 1 or step_chain < 0:
        raise ValueError("warmup, iters, chain must be positive and step_chain >= 0")
    rank = int(os.environ["RANK"])
    port = int(os.environ["MASTER_PORT"])
    os.environ["NEURON_LIBTORCH_ASSERT_CACHE_HIT"] = "1"
    os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(cache_dir.resolve())
    platform.configure_runtime_env()
    tp.neuron_env(rank, port, 0, world=world_size)
    # torchrun owns the rendezvous port.
    dist.init_process_group("gloo")
    torch.set_num_threads(tp.rank_threads(world_size))
    try:
        import libtorch_neuronx_lite  # noqa: F401

        from trnrt.engine.model_runner import canonical_neuron_backend

        dev = torch.device("neuron:0")  # one visible logical core per process
        cfg = ErgoConfig.from_json(meta_config)
        shard = _build_synthetic_rank_shard(cfg.hidden_size, cfg.num_experts, seed=rank)
        tables_cpu = prepare_nki_tables() if (moe_version == "v1" or include_standalone_moe) else None
        layer = ErgoGate1DecodeLayer(
            cfg,
            shard,
            tables_cpu if moe_version == "v1" else None,
            tp_world=world_size,
            moe_version=moe_version,
        ).to(dev)
        backend_fn = canonical_neuron_backend()
        compiled = _compile_layer(layer, backend_fn)
        results = {}
        for bsz, length in cases:
            rng = torch.Generator().manual_seed(bsz)
            x = torch.randn(bsz, cfg.hidden_size, dtype=torch.bfloat16, generator=rng).to(dev)
            # One KV head is replicated across each group of eight Q heads.
            rng.manual_seed(4321 + rank // 8)
            kv_shape = (bsz, length, HEAD_DIM)
            k, v = pack_kv_cache_blocks(*(torch.randn(kv_shape, dtype=torch.bfloat16, generator=rng) for _ in range(2)))
            mask = build_decode_kv_mask(bsz, length, torch.full((bsz,), length), is_local=length == 512)
            k_d, v_d, m_d = k.to(dev), v.to(dev), mask.to(dev)
            results[f"b{bsz}_kv{length}"] = _sync_bench_step(
                compiled,
                x,
                k_d,
                v_d,
                m_d,
                warmup=warmup,
                iters=iters,
                chain=chain,
                step_chain=step_chain,
                label=f"B={bsz} KV={length}",
                chain_feedback_arg0=True,
            )

        standalone_results: dict[str, dict] = {}
        routing_stats: dict[str, dict] = {}
        if include_standalone_moe:
            standalone_mods = {
                ver: _compile_layer(
                    ErgoStandaloneMoELayer(
                        cfg,
                        shard,
                        tables_cpu if ver == "v1" else None,
                        moe_version=ver,
                    ).to(dev),
                    backend_fn,
                )
                for ver in ("v1", "v2")
            }
            for bsz in (1, 16):
                rng = torch.Generator().manual_seed(bsz)
                x_cpu = torch.randn(bsz, cfg.hidden_size, dtype=torch.bfloat16, generator=rng)
                _, idx_cpu = route_ergo_topk(
                    x_cpu,
                    shard["gate_kernel"],
                    shard["router_bias"],
                    cfg.num_experts_per_tok,
                    cfg.moe_routed_scaling_factor,
                )
                routing_stats[f"b{bsz}"] = _routing_stats(idx_cpu, cfg.num_experts)
                x_d = x_cpu.to(dev)
                idx_d = idx_cpu.to(torch.int32).to(dev)
                b_rec: dict[str, dict | float] = {}
                for ver in ("v1", "v2"):
                    b_rec[ver] = _sync_bench_step(
                        standalone_mods[ver],
                        x_d,
                        idx_d,
                        warmup=warmup,
                        iters=iters,
                        chain=chain,
                        label=f"standalone_{ver}_b{bsz}",
                        chain_feedback_arg0=False,
                    )
                v1_m = b_rec["v1"]["median_us"]
                v2_m = b_rec["v2"]["median_us"]
                v1_b2b = b_rec["v1"]["back_to_back_median_us"]
                v2_b2b = b_rec["v2"]["back_to_back_median_us"]
                b_rec["speedup_v1_over_v2_sync"] = round(v1_m / max(v2_m, 1e-6), 2)
                b_rec["speedup_v1_over_v2_back_to_back"] = round(v1_b2b / max(v2_b2b, 1e-6), 2)
                standalone_results[f"b{bsz}"] = b_rec

        standalone_gqa_results: dict[str, dict] = {}
        if include_standalone_gqa:
            gqa_compiled = _compile_layer(ErgoStandaloneGQALayer().to(dev), backend_fn)
            for bsz, length in STANDALONE_GQA_CASES:
                rng = torch.Generator().manual_seed(bsz + 77)
                q_d = torch.randn(bsz, HEAD_DIM, dtype=torch.bfloat16, generator=rng).to(dev)
                rng.manual_seed(4321 + rank // 8)
                kv_shape = (bsz, length, HEAD_DIM)
                k, v = pack_kv_cache_blocks(
                    *(torch.randn(kv_shape, dtype=torch.bfloat16, generator=rng) for _ in range(2))
                )
                mask = build_decode_kv_mask(bsz, length, torch.full((bsz,), length), is_local=length == 512)
                standalone_gqa_results[f"b{bsz}_kv{length}"] = _sync_bench_step(
                    gqa_compiled,
                    q_d,
                    k.to(dev),
                    v.to(dev),
                    mask.to(dev),
                    warmup=warmup,
                    iters=iters,
                    chain=chain,
                    label=f"standalone_gqa_b{bsz}_kv{length}",
                    chain_feedback_arg0=False,
                )

        prefill_summary: dict[str, object] = {}
        if include_prefill:
            attn_local_compiled = _compile_layer(
                ErgoPrefillAttnLayer(cfg, shard, tp_world=world_size, is_local=True).to(dev), backend_fn
            )
            attn_global_compiled = _compile_layer(
                ErgoPrefillAttnLayer(cfg, shard, tp_world=world_size, is_local=False).to(dev), backend_fn
            )
            ffn_chunk_compiled = _compile_layer(
                ErgoPrefillFFNChunkLayer(
                    cfg,
                    shard,
                    tables_cpu if moe_version == "v1" else None,
                    tp_world=world_size,
                    moe_version=moe_version,
                ).to(dev),
                backend_fn,
            )
            rng_p = torch.Generator().manual_seed(301)
            xp_d = torch.randn(prefill_len, cfg.hidden_size, dtype=torch.bfloat16, generator=rng_p).to(dev)
            cos_p = torch.randn(prefill_len, HEAD_DIM // 2, dtype=torch.float32, generator=rng_p).to(dev)
            sin_p = torch.randn(prefill_len, HEAD_DIM // 2, dtype=torch.float32, generator=rng_p).to(dev)
            diag_m, win_m = build_prefill_tile_masks()
            diag_d = diag_m.to(dev)
            win_d = win_m.to(dev)
            xf_d = torch.randn(prefill_ffn_chunk, cfg.hidden_size, dtype=torch.bfloat16, generator=rng_p).to(dev)
            p_chain = min(chain, 4)
            attn_local_us = _sync_bench_step(
                attn_local_compiled,
                xp_d,
                cos_p,
                sin_p,
                diag_d,
                win_d,
                warmup=warmup,
                iters=iters,
                chain=p_chain,
                label=f"prefill_attn_local_t{prefill_len}",
                chain_feedback_arg0=False,
            )
            attn_global_us = _sync_bench_step(
                attn_global_compiled,
                xp_d,
                cos_p,
                sin_p,
                diag_d,
                win_d,
                warmup=warmup,
                iters=iters,
                chain=p_chain,
                label=f"prefill_attn_global_t{prefill_len}",
                chain_feedback_arg0=False,
            )
            ffn_chunk_us = _sync_bench_step(
                ffn_chunk_compiled,
                xf_d,
                warmup=warmup,
                iters=iters,
                chain=p_chain,
                label=f"prefill_ffn_chunk_{prefill_ffn_chunk}",
                chain_feedback_arg0=False,
            )
            n_chunks = prefill_len // prefill_ffn_chunk
            proj_prefill: dict[str, dict[str, float]] = {}
            for key in ("median_us", "back_to_back_median_us"):
                loc_ms = (attn_local_us[key] + n_chunks * ffn_chunk_us[key]) / 1000.0
                glb_ms = (attn_global_us[key] + n_chunks * ffn_chunk_us[key]) / 1000.0
                tot_ms = 48.0 * loc_ms + 16.0 * glb_ms
                proj_prefill[key] = {
                    "local_layer_ms": round(loc_ms, 3),
                    "global_layer_ms": round(glb_ms, 3),
                    "projected_64layer_ms": round(tot_ms, 2),
                    "ms_per_token": round(tot_ms / prefill_len, 4),
                }
            prefill_summary = {
                "prefill_len": prefill_len,
                "prefill_ffn_chunk": prefill_ffn_chunk,
                "n_ffn_chunks": n_chunks,
                "attn_local_us": attn_local_us,
                "attn_global_us": attn_global_us,
                "ffn_chunk_us": ffn_chunk_us,
                "projection": proj_prefill,
            }

        metrics = (
            ("median_us", "chained_median_us", "step_chain_median_us")
            if step_chain > 0
            else ("median_us", "chained_median_us")
        )
        projected_ms: dict[str, dict[str, float]] = {}
        for metric in metrics:
            proj: dict[str, float] = {}
            for b in (1, 16):
                if f"b{b}_kv512" in results and f"b{b}_kv8192" in results:
                    proj[f"b{b}_8k"] = round(
                        (48 * results[f"b{b}_kv512"][metric] + 16 * results[f"b{b}_kv8192"][metric]) / 1000.0, 2
                    )
            if "b1_kv512" in results and "b1_kv131072" in results:
                proj["b1_128k"] = round(
                    (48 * results["b1_kv512"][metric] + 16 * results["b1_kv131072"][metric]) / 1000.0, 2
                )
            projected_ms[metric] = proj

        sync_proj = projected_ms["median_us"]
        within_budget = sync_proj.get("b1_8k", 999.0) <= 80.0 and sync_proj.get("b16_8k", 999.0) <= 130.0
        payload = {
            "mode": "device",
            "backend": "neuron_neff",
            "moe_version": moe_version,
            "include_standalone_moe": include_standalone_moe,
            "include_standalone_gqa": include_standalone_gqa,
            "rank": rank,
            "world": world_size,
            "cases": cases,
            "chain": chain,
            "step_chain": step_chain,
            "status": "timed",
            "scope": "cached attention read and MoE with two TP reductions",
            "completion": "single-call sync and dependent chain sync",
            "timings": results,
            "component_projection_ms": projected_ms,
            "within_component_budget": within_budget,
        }
        if include_standalone_moe:
            payload["standalone_moe_us"] = standalone_results
            payload["routing_stats"] = routing_stats
        if include_standalone_gqa:
            payload["standalone_gqa_us"] = standalone_gqa_results
        if include_prefill:
            payload["prefill"] = prefill_summary
        return (0 if within_budget else 1), payload
    finally:
        dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--mode", choices=("cpu-check", "cpu-compile", "device"), default="cpu-check")
    ap.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports" / "ergo-meta" / "Ergo" / "config.json",
    )
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "trnrt" / "ergo-gate1")
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--batches", type=str, default="1,16")
    ap.add_argument("--extra-cases", type=str, default="1:131072")
    ap.add_argument("--chain", type=int, default=8)
    ap.add_argument("--step-chain", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--moe-version", choices=("v1", "v2"), default="v2")
    ap.add_argument("--include-standalone-moe", action="store_true")
    ap.add_argument("--include-standalone-gqa", action="store_true")
    ap.add_argument("--include-prefill", action="store_true")
    ap.add_argument("--prefill-len", type=int, default=2048)
    ap.add_argument("--prefill-ffn-chunk", type=int, default=16)
    args = ap.parse_args(argv)
    if args.mode == "cpu-check":
        os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

    t0 = time.perf_counter()
    cases = _parse_cases(args.batches, args.extra_cases)
    if args.mode == "cpu-check":
        res = run_cpu_check(args.config, hidden_dim=args.hidden, num_experts=args.experts, simulate_nki=not args.no_sim)
        rc = 0 if res["parity_pass"] else 1
    elif args.mode == "cpu-compile":
        rc, res = run_cpu_compile(
            args.config,
            cache_dir=args.cache_dir,
            cases=cases,
            world_size=args.world,
            moe_version=args.moe_version,
            include_standalone_moe=args.include_standalone_moe,
            include_standalone_gqa=args.include_standalone_gqa,
            include_prefill=args.include_prefill,
            prefill_len=args.prefill_len,
            prefill_ffn_chunk=args.prefill_ffn_chunk,
        )
    else:
        rc, res = run_device_bench(
            args.config,
            cases=cases,
            warmup=args.warmup,
            iters=args.iters,
            chain=args.chain,
            step_chain=args.step_chain,
            world_size=args.world,
            cache_dir=args.cache_dir,
            moe_version=args.moe_version,
            include_standalone_moe=args.include_standalone_moe,
            include_standalone_gqa=args.include_standalone_gqa,
            include_prefill=args.include_prefill,
            prefill_len=args.prefill_len,
            prefill_ffn_chunk=args.prefill_ffn_chunk,
        )

    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if args.mode != "device" or int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(res, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
