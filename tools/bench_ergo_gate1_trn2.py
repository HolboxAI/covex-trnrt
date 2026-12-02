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
    ergo_gqa_decode_kernel,
    ergo_gqa_decode_torch_ref,
    pack_kv_cache_blocks,
    run_ergo_gqa_decode,
)
from trnrt.kernels.ergo_moe_mxfp4 import (
    ergo_moe_mxfp4_kernel,
    ergo_moe_mxfp4_torch_ref,
    pack_rank_mxfp4_weights,
    prepare_nki_tables,
    run_ergo_moe_mxfp4,
)
from trnrt.kernels.shell import kernel_rev
from trnrt.models.ergo import (
    MXFP4_BLOCK,
    ErgoConfig,
    estimate_hbm_per_core_gib,
    route_ergo_topk,
)

GQA_REV = kernel_rev(ergo_gqa.__file__, "    def ergo_gqa_decode_kernel(", "    ergo_gqa_decode_kernel = None")
MOE_REV = kernel_rev(ergo_moe_mxfp4.__file__, "    def ergo_moe_mxfp4_kernel(", "    ergo_moe_mxfp4_kernel = None")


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
    router_gen = torch.Generator().manual_seed(1234)  # TP ranks must select the same experts.
    packed["gate_kernel"] = (torch.randn((hidden_dim, num_experts), generator=router_gen) * 0.02).to(torch.bfloat16)
    packed["router_bias"] = torch.randn((num_experts,), generator=router_gen, dtype=torch.float32) * 0.02
    packed["expert_output_norm_scale"] = torch.ones((num_experts, hidden_dim), dtype=torch.float32)
    packed["shared_up_proj"] = (torch.randn((hidden_dim, shared_per_rank), generator=gen) * 0.02).to(torch.bfloat16)
    packed["shared_down_proj"] = (torch.randn((shared_per_rank, hidden_dim), generator=gen) * 0.02).to(torch.bfloat16)
    packed["shared_norm"] = torch.ones((hidden_dim,), dtype=torch.float32)
    packed["wqkv"] = (torch.randn((3 * HEAD_DIM, hidden_dim), generator=gen) * 0.02).to(torch.bfloat16)
    packed["wo"] = (torch.randn((hidden_dim, HEAD_DIM), generator=gen) * 0.02).to(torch.bfloat16)
    return packed


class ErgoGate1DecodeLayer(nn.Module):
    """Single TP=64 Ergo decode layer wrapping attention + NKI MXFP4 MoE + cross-rank AllReduces."""

    def __init__(
        self,
        cfg: ErgoConfig,
        shard: dict[str, torch.Tensor],
        tables: dict[str, torch.Tensor],
        *,
        is_local: bool = True,
        tp_world: int = 64,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        if ergo_gqa_decode_kernel is None or ergo_moe_mxfp4_kernel is None:
            raise RuntimeError("nki package is required for the Ergo gate")
        if tp_world != 64 or not dist.is_initialized() or dist.get_world_size() != 64:
            raise RuntimeError("Gate 1 requires a TP=64 group")
        self.group = dist.group.WORLD
        self.attn_scale = float(HEAD_DIM**-0.5)
        for name in (
            "gate_kernel",
            "router_bias",
            "up_u8",
            "up_sc",
            "dn_u8",
            "dn_sc",
            "expert_output_norm_scale",
            "shared_up_proj",
            "shared_down_proj",
            "shared_norm",
            "wqkv",
            "wo",
        ):
            self.register_buffer(name, shard[name], persistent=False)
        for name, tensor in tables.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Expected torch.Tensor for table {name}, got {type(tensor)}")
            self.register_buffer(name, tensor, persistent=False)

    def forward(
        self,
        x_bf16: torch.Tensor,  # [T, H]
        k_blocks: torch.Tensor,  # [T, N_blk, 128, 128]
        v_blocks: torch.Tensor,  # [T, N_blk, 128, 128]
        mask_blocks: torch.Tensor,  # [T, N_blk, 1, 128]
    ) -> torch.Tensor:
        if ergo_gqa_decode_kernel is None or ergo_moe_mxfp4_kernel is None:
            raise RuntimeError("NKI kernels unavailable")
        import torch.distributed._functional_collectives as funcol
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from trnrt import platform

        tokens, h_dim = x_bf16.shape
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
        c_tiles = self.up_u8.shape[2] // 32
        x_ct = h_mid.view(tokens, c_tiles, 128).permute(2, 1, 0).reshape(128, c_tiles * tokens).contiguous()
        routed_n = wrap_nki(ergo_moe_mxfp4_kernel)[platform.nki_grid()](
            x_ct=x_ct,
            idx_i32=idx.to(torch.int32),
            up_u8=self.up_u8,
            up_sc=self.up_sc,
            dn_u8=self.dn_u8,
            dn_sc=self.dn_sc,
            lut_e2m1=self.lut_e2m1,
            lut_e8m0=self.lut_e8m0,
            oh4_bf16=self.oh4_bf16,
            sh32_bf16=self.sh32_bf16,
            rev=MOE_REV,
        )
        partials = routed_n.permute(0, 2, 1).contiguous().view(tokens, self.cfg.num_experts_per_tok, h_dim)
        expert_partial = funcol.all_reduce(partials, "sum", self.group)

        su = h_mid @ self.shared_up_proj
        sa = F.relu(su.float()).square().to(torch.bfloat16)
        shared_partial = funcol.all_reduce(sa @ self.shared_down_proj, "sum", self.group)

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


def run_cpu_check(
    meta_config: Path,
    *,
    hidden_dim: int,
    num_experts: int,
    simulate_nki: bool,
) -> dict:
    """Validate Option B HBM math, real H=8192/E=256 shapes, and NKI-simulated MoE + KV-cache decode."""
    if simulate_nki and (ergo_moe_mxfp4_kernel is None or ergo_gqa_decode_kernel is None):
        raise RuntimeError("nki package is required for CPU simulator parity")
    real_cfg = ErgoConfig.from_json(meta_config) if meta_config.is_file() else ErgoConfig()
    hbm_512k = estimate_hbm_per_core_gib(real_cfg, tp=64, seq_tokens_total=524_288)
    hbm_3m = estimate_hbm_per_core_gib(real_cfg, tp=64, seq_tokens_total=3_200_000)

    # Full-shape H=8192, E=256, T=16 packing and KV-block validation (host CPU, zero EC2 needed).
    full_shard = _build_synthetic_rank_shard(real_cfg.hidden_size, real_cfg.num_experts, seed=9)
    if full_shard["up_u8"].shape != (256, 128, 64 * 32) or full_shard["dn_u8"].shape != (256, 32, 64 * 128):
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

    # NKI simulator parity check on MoE + KV-cache GQA decode (local W=512 & global S=8192).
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
    moe_rels: list[float] = []
    for tokens in (1, 16):
        x = torch.randn(tokens, hidden_dim, dtype=torch.bfloat16)
        _, idx = route_ergo_topk(x, shard0["gate_kernel"], shard0["router_bias"], 8, cfg.moe_routed_scaling_factor)
        ref_m = ergo_moe_mxfp4_torch_ref(x, idx.to(torch.int32), shard0)
        sim_m = run_ergo_moe_mxfp4(x, idx.to(torch.int32), shard0, simulate=True, tables=sim_tables)
        moe_rels.append(_rel_l2(sim_m, ref_m))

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
            "pass": True,
        },
        "sim_hidden": hidden_dim,
        "sim_experts": num_experts,
        "moe_rel_l2_by_batch": dict(zip((1, 16), moe_rels, strict=True)),
        "moe_max_rel_l2": max(moe_rels),
        "gqa_decode_rel_l2": gqa_rels,
        "parity_pass": max(moe_rels) < 0.015 and max(gqa_rels.values()) < 0.015,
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


def run_cpu_compile(
    meta_config: Path, *, cache_dir: Path, cases: list[tuple[int, int]], world_size: int
) -> tuple[int, dict]:
    from trnrt import platform
    from trnrt.compile import cache
    from trnrt.compile.capture import CAPTURED, backend, configure_env, init_fake_world
    from trnrt.compile.farm import run_compile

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
    layer = ErgoGate1DecodeLayer(cfg, shard, prepare_nki_tables(dev), tp_world=world_size).to(dev)
    compiled = _compile_layer(layer, backend())
    CAPTURED.clear()
    key_to_case: dict[str, tuple[int, int]] = {}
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
        key_to_case[added[0]] = (bsz, length)

    keys = list(CAPTURED)
    root = Path(cache.local_root(str(cache_dir.resolve())))

    def _compile_one(key: str) -> tuple[bool, dict]:
        entry = root / key
        bsz, kv = key_to_case[key]
        if cache.is_complete(str(entry)) and Path(cache.neff_path(str(entry))).stat().st_size > 0:
            neff_sz = Path(cache.neff_path(str(entry))).stat().st_size
            log_path = entry / cache.LOG
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            stats = _parse_compile_log(log_text)
            return True, {"key": key, "batch": bsz, "kv_len": kv, "status": "cache_hit", "neff_bytes": neff_sz, **stats}
        result = run_compile(str(entry))
        log_path = entry / cache.LOG
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        stats = _parse_compile_log(log_text)
        rec = {**asdict(result), "batch": bsz, "kv_len": kv, **stats}
        ok = bool(result.ok and result.neff_bytes > 0 and cache.is_complete(str(entry)))
        return ok, rec

    with ThreadPoolExecutor(max_workers=max(1, min(len(keys), 6))) as pool:
        outcomes = list(pool.map(_compile_one, keys))

    results = [rec for _, rec in outcomes]
    if not all(ok for ok, _ in outcomes):
        return 1, {"mode": "cpu-compile", "status": "compile_failed", "entries": results, "cases": cases}

    total_sb_spills = sum(r.get("sb_spills", 0) for r in results)
    total_psum = sum(r.get("psum_score", 0) for r in results)
    total_dram = sum(r.get("dram_demotions", 0) for r in results)
    zero_spills = total_sb_spills == 0 and total_psum == 0 and total_dram == 0
    return (0 if zero_spills else 1), {
        "mode": "cpu-compile",
        "backend": "neuron_neff",
        "entries": results,
        "status": "artifacts_ready",
        "spill_status": "zero_spills" if zero_spills else "spills_detected",
        "totals": {"sb_spills": total_sb_spills, "psum_score": total_psum, "dram_demotions": total_dram},
        "cases": cases,
    }


def run_device_bench(
    meta_config: Path,
    *,
    cases: list[tuple[int, int]],
    warmup: int,
    iters: int,
    chain: int,
    world_size: int,
    cache_dir: Path,
) -> tuple[int, dict]:
    from trnrt import platform
    from trnrt.engine import tp

    if world_size != 64 or int(os.environ.get("WORLD_SIZE", "0")) != 64:
        return 2, {"mode": "device", "status": "requires single-node torchrun with 64 ranks"}
    if warmup < 1 or iters < 1 or chain < 1:
        raise ValueError("warmup, iters, and chain must be positive")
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
        layer = ErgoGate1DecodeLayer(cfg, shard, prepare_nki_tables(), tp_world=world_size).to(dev)
        compiled = _compile_layer(layer, canonical_neuron_backend())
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
            with torch.no_grad():
                for _ in range(warmup):
                    host = compiled(x, k_d, v_d, m_d).cpu()  # blocking copy waits for the NEFF
                if not torch.isfinite(host).all():
                    raise RuntimeError(f"Nonfinite warmup output on B={bsz} KV={length}")
                times = []
                for _ in range(iters):
                    # Gloo barrier on a CPU tensor avoids PyTorch PrivateUse1HooksInterface lookup.
                    dist.all_reduce(torch.zeros(1))
                    start = time.perf_counter()
                    host = compiled(x, k_d, v_d, m_d).cpu()
                    elapsed = torch.tensor((time.perf_counter() - start) * 1e6, dtype=torch.float64)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)  # slowest rank, outside timing
                    times.append(elapsed.item())

                chain_times = []
                for _ in range(max(2, iters // 2)):
                    dist.all_reduce(torch.zeros(1))
                    cur = x
                    start = time.perf_counter()
                    for _ in range(chain):
                        cur = compiled(cur, k_d, v_d, m_d)
                    host = cur.cpu()
                    if not torch.isfinite(host).all():
                        raise RuntimeError(f"Nonfinite chained output on B={bsz} KV={length}")
                    elapsed = torch.tensor(((time.perf_counter() - start) * 1e6) / chain, dtype=torch.float64)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    chain_times.append(elapsed.item())

            results[f"b{bsz}_kv{length}"] = {
                "median_us": round(statistics.median(times), 1),
                "p90_us": round(torch.tensor(times, dtype=torch.float64).quantile(0.9).item(), 1),
                "chained_median_us": round(statistics.median(chain_times), 1),
            }

        projected_ms: dict[str, dict[str, float]] = {}
        for metric in ("median_us", "chained_median_us"):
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
        return (0 if within_budget else 1), {
            "mode": "device",
            "backend": "neuron_neff",
            "rank": rank,
            "world": world_size,
            "cases": cases,
            "chain": chain,
            "status": "timed",
            "scope": "cached attention read and MoE with three TP reductions",
            "completion": "single-call sync and dependent chain sync",
            "timings": results,
            "component_projection_ms": projected_ms,
            "within_component_budget": within_budget,
        }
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
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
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
        rc, res = run_cpu_compile(args.config, cache_dir=args.cache_dir, cases=cases, world_size=args.world)
    else:
        rc, res = run_device_bench(
            args.config,
            cases=cases,
            warmup=args.warmup,
            iters=args.iters,
            chain=args.chain,
            world_size=args.world,
            cache_dir=args.cache_dir,
        )

    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if args.mode != "device" or int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(res, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
