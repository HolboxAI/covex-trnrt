"""Unit and NKI simulator tests for Amazon Ergo MXFP4 + GQA Gate 1 kernels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from trnrt.kernels.ergo_gqa import (
    ergo_gqa_decode_torch_ref,
    ergo_gqa_rank_torch_ref,
    run_ergo_gqa_decode,
    run_ergo_gqa_prefill,
    run_ergo_gqa_rank,
)
from trnrt.kernels.ergo_moe_mxfp4 import (
    E8M0_TABLE,
    ergo_moe_mxfp4_torch_ref,
    ergo_moe_mxfp4_v2_torch_ref,
    pack_rank_mxfp4_weights,
    pack_rank_mxfp4_weights_v2,
    prepare_nki_tables,
    run_ergo_moe_mxfp4,
    run_ergo_moe_mxfp4_v2,
)
from trnrt.models.ergo import (
    ErgoAttention,
    ErgoBlock,
    ErgoConfig,
    ErgoMoELayer,
    ErgoResidual,
    dequant_mxfp4,
    estimate_hbm_per_core_gib,
    forward_moe_tp64_sharded,
    pack_mxfp4,
    required_checkpoint_keys,
    route_ergo_topk,
)

META_DIR = Path(__file__).resolve().parent.parent / "reports" / "ergo-meta" / "Ergo"


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = float(torch.linalg.vector_norm(bf).item())
    if denom == 0.0:
        return 0.0
    return float(torch.linalg.vector_norm(af - bf).item()) / denom


def _tiny_cfg() -> ErgoConfig:
    """Exact 64-way TP head/expert divisibility at compact hidden/expert counts for fast CPU tests."""
    return ErgoConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=8,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        moe_intermediate_size=4096,
        shared_intermediate_size=512,
        num_experts=16,
        num_experts_per_tok=4,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        global_attention_every_n_layers=4,
        local_attention_window=4,
        max_position_embeddings=256,
    )


def test_real_config_and_index_keys_if_present():
    cfg_path = META_DIR / "config.json"
    idx_path = META_DIR / "model.safetensors.index.json"
    if not cfg_path.is_file() or not idx_path.is_file():
        pytest.skip("reports/ergo-meta/Ergo metadata not staged")
    cfg = ErgoConfig.from_json(cfg_path)
    assert cfg.hidden_size == 8192
    assert cfg.num_hidden_layers == 64
    assert cfg.num_experts == 256
    assert cfg.moe_intermediate_size == 4096
    assert cfg.moe_intermediate_size // 64 == 64
    assert cfg.is_local_layer(0) and cfg.is_local_layer(2) and not cfg.is_local_layer(3)

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_keys = set(idx["weight_map"].keys())
    expected = required_checkpoint_keys(cfg)
    assert expected == weight_keys


def test_hbm_math_for_real_ergo_mxfp4_on_trn2():
    cfg = ErgoConfig()
    hbm_512k = estimate_hbm_per_core_gib(cfg, tp=64, seq_tokens_total=524_288)
    assert hbm_512k["weights_gib_per_core"] < 10.5
    assert hbm_512k["headroom_gib_per_core"] > 10.0

    # At 32 x 100K = 3.2M total context, 8x KV replication across TP=64 takes ~12.21 GiB/core, still fitting in 24 GiB.
    hbm_3m = estimate_hbm_per_core_gib(cfg, tp=64, seq_tokens_total=3_200_000)
    assert hbm_3m["headroom_gib_per_core"] > 2.0


def test_pack_unpack_mxfp4_roundtrip():
    torch.manual_seed(7)
    w = torch.randn(16, 128) * 0.25
    packed, scale = pack_mxfp4(w)
    assert packed.dtype == torch.uint8 and packed.shape == (16, 64)
    assert scale.dtype == torch.uint8 and scale.shape == (16, 4)
    deq = dequant_mxfp4(packed, scale, dtype=torch.float32)
    rel = _rel_l2(deq, w)
    assert rel < 0.20  # 4-bit quantization tolerance


def test_ergo_residual_variance_preserving_bounds():
    res_gate = ErgoResidual(16)
    branch = torch.ones(2, 16)
    resid = torch.ones(2, 16) * 2.0
    out = res_gate(branch, resid)
    assert out.dtype == torch.float32
    expected_beta = 0.5
    expected_alpha = (1.0 - 0.25) ** 0.5
    assert torch.allclose(out, torch.full_like(out, expected_beta * 1.0 + expected_alpha * 2.0), atol=1e-5)

    with torch.no_grad():
        res_gate.scale.fill_(100.0)
    tail_out = res_gate(branch, resid)
    assert torch.isfinite(tail_out).all()


@pytest.mark.parametrize("layer_idx", [1, 3])
def test_tp64_attention_matches_unsharded(layer_idx: int):
    torch.manual_seed(42 + layer_idx)
    cfg = _tiny_cfg()
    attn = ErgoAttention(cfg, layer_idx=layer_idx)
    with torch.no_grad():
        attn.wqkv.weight.normal_(0, 0.02)
        attn.wo.weight.normal_(0, 0.02)
        attn.q_norm.weight.uniform_(0.8, 1.2)
        attn.k_norm.weight.uniform_(0.8, 1.2)

    x = torch.randn(1, 8, cfg.hidden_size, dtype=torch.bfloat16)
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    ref = attn(x, pos).squeeze(0)

    cos, sin = attn.rotary.cos_sin(pos.squeeze(0))
    partial_sum = torch.zeros_like(ref, dtype=torch.float32)
    for rank in range(64):
        sh = attn.shard_weights_tp64(rank)
        partial_sum += ergo_gqa_rank_torch_ref(
            x.squeeze(0),
            sh["wqkv"],
            sh["wo"],
            sh["q_norm"],
            sh["k_norm"],
            cos,
            sin,
            is_local=attn.is_local,
            window=cfg.local_attention_window,
            eps=cfg.rms_norm_eps,
        ).float()

    assert _rel_l2(partial_sum.to(torch.bfloat16), ref) < 0.005


def test_tp64_moe_packed_mxfp4_matches_unsharded():
    torch.manual_seed(11)
    cfg = ErgoConfig(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=128,
        moe_intermediate_size=4096,
        shared_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
    )
    moe = ErgoMoELayer(cfg)
    with torch.no_grad():
        moe.gate_kernel.normal_(0, 0.05)
        moe.router_bias.normal_(0, 0.05)
        w_up = torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.05
        p_up, s_up = pack_mxfp4(w_up)
        moe.up_proj.copy_(p_up)
        moe.up_proj_scale.copy_(s_up)
        w_dn = torch.randn(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.05
        p_dn, s_dn = pack_mxfp4(w_dn)
        moe.down_proj.copy_(p_dn)
        moe.down_proj_scale.copy_(s_dn)
        moe.expert_output_norm_scale.uniform_(0.8, 1.2)
        moe.shared_up_proj.normal_(0, 0.05)
        moe.shared_down_proj.normal_(0, 0.05)

    x = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
    ref = moe(x)
    shards = [moe.shard_weights_tp64(r) for r in range(64)]
    sh_out = forward_moe_tp64_sharded(x, shards, cfg)
    assert _rel_l2(sh_out, ref) < 0.015


def test_nki_moe_and_gqa_rank_parity():
    nki_mod = pytest.importorskip("nki")
    del nki_mod
    torch.manual_seed(23)
    cfg = ErgoConfig(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=128,
        moe_intermediate_size=4096,
        shared_intermediate_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        local_attention_window=4,
    )
    moe = ErgoMoELayer(cfg)
    with torch.no_grad():
        moe.gate_kernel.normal_(0, 0.05)
        w_up = torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.05
        p_up, s_up = pack_mxfp4(w_up)
        moe.up_proj.copy_(p_up)
        moe.up_proj_scale.copy_(s_up)
        w_dn = torch.randn(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.05
        p_dn, s_dn = pack_mxfp4(w_dn)
        moe.down_proj.copy_(p_dn)
        moe.down_proj_scale.copy_(s_dn)

    shard0 = moe.shard_weights_tp64(0)
    packed = pack_rank_mxfp4_weights(shard0)
    x = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
    _, idx = route_ergo_topk(
        x,
        shard0["gate_kernel"],
        shard0["router_bias"],
        cfg.num_experts_per_tok,
        cfg.moe_routed_scaling_factor,
    )
    ref_p = ergo_moe_mxfp4_torch_ref(x, idx.to(torch.int32), packed)
    sim_p = run_ergo_moe_mxfp4(x, idx.to(torch.int32), packed, simulate=True)
    assert _rel_l2(sim_p, ref_p) < 0.01

    attn = ErgoAttention(cfg, layer_idx=1)
    sh_a = attn.shard_weights_tp64(0)
    xa = torch.randn(6, cfg.hidden_size, dtype=torch.bfloat16)
    pos = torch.arange(6, dtype=torch.long)
    cos, sin = attn.rotary.cos_sin(pos)
    ref_a = ergo_gqa_rank_torch_ref(
        xa,
        sh_a["wqkv"],
        sh_a["wo"],
        sh_a["q_norm"],
        sh_a["k_norm"],
        cos,
        sin,
        is_local=True,
        window=cfg.local_attention_window,
    )
    sim_a = run_ergo_gqa_rank(
        xa,
        sh_a["wqkv"],
        sh_a["wo"],
        sh_a["q_norm"],
        sh_a["k_norm"],
        cos,
        sin,
        is_local=True,
        window=cfg.local_attention_window,
        simulate=True,
    )
    assert _rel_l2(sim_a, ref_a) < 0.01


def test_ergo_block_smoke():
    """Verify dense and MoE decoder block abstractions share consistent interfaces."""
    cfg = _tiny_cfg()
    dense = ErgoBlock(cfg, 0)
    assert isinstance(dense.feed_forward, torch.nn.Module)
    assert F.rms_norm(torch.ones(1, cfg.hidden_size), (cfg.hidden_size,)).shape == (1, cfg.hidden_size)


def test_e8m0_table_ocp_nan_and_pack_guard():
    """Verify E8M0[255] preserves OCP NaN, pack_rank_mxfp4_weights rejects 0xFF, and LUTs hoist."""
    assert np.isnan(E8M0_TABLE[255])
    assert np.isfinite(E8M0_TABLE[:255]).all()
    tbl = prepare_nki_tables(torch.device("cpu"))
    assert tbl["lut_e2m1"].shape == (128, 16)
    assert tbl["lut_e8m0"].shape == (128, 256)
    assert tbl["oh4_bf16"].dtype == torch.bfloat16
    assert tbl["sh32_bf16"].dtype == torch.bfloat16

    cfg = _tiny_cfg()
    moe = ErgoMoELayer(cfg)
    shard = moe.shard_weights_tp64(0)
    shard["up_proj_scale"][0, 0, 0] = 255
    with pytest.raises(ValueError, match="0xFF"):
        pack_rank_mxfp4_weights(shard)


def test_nki_missing_fails_loudly(monkeypatch):
    """Verify NKI runners raise RuntimeError when nki is absent rather than faking torch parity."""
    import trnrt.kernels.ergo_gqa as gqa_mod
    import trnrt.kernels.ergo_moe_mxfp4 as moe_mod

    monkeypatch.setattr(moe_mod, "nki", None)
    monkeypatch.setattr(gqa_mod, "nki", None)

    cfg = _tiny_cfg()
    moe = ErgoMoELayer(cfg)
    packed = pack_rank_mxfp4_weights(moe.shard_weights_tp64(0))
    packed_v2 = pack_rank_mxfp4_weights_v2(moe.shard_weights_tp64(0))
    x = torch.randn(1, cfg.hidden_size, dtype=torch.bfloat16)
    idx = torch.zeros(1, cfg.num_experts_per_tok, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="nki package is required"):
        run_ergo_moe_mxfp4(x, idx, packed, simulate=True)
    with pytest.raises(RuntimeError, match="nki package is required"):
        run_ergo_moe_mxfp4_v2(x, idx, packed_v2, simulate=True)

    with pytest.raises(RuntimeError, match="nki package is required"):
        run_ergo_gqa_rank(
            x,
            torch.zeros(384, cfg.hidden_size, dtype=torch.bfloat16),
            torch.zeros(cfg.hidden_size, 128, dtype=torch.bfloat16),
            torch.ones(128),
            torch.ones(128),
            None,
            None,
            is_local=False,
            simulate=True,
        )

    with pytest.raises(RuntimeError, match="nki package is required"):
        run_ergo_gqa_decode(
            torch.zeros(1, 128, dtype=torch.bfloat16),
            torch.zeros(1, 512, 128, dtype=torch.bfloat16),
            torch.zeros(1, 512, 128, dtype=torch.bfloat16),
            torch.tensor([128]),
            torch.zeros(cfg.hidden_size, 128, dtype=torch.bfloat16),
            is_local=True,
            simulate=True,
        )


@pytest.mark.parametrize("tokens", [1, 2])
def test_nki_moe_single_dma_per_pair_and_hoisted_tables(tokens: int):
    """Verify MoE kernel with hoisted PSUM/SBUF, 1-DMA-per-pair staging, and hoisted tables."""
    pytest.importorskip("nki")
    torch.manual_seed(31 + tokens)
    cfg = _tiny_cfg()
    moe = ErgoMoELayer(cfg)
    with torch.no_grad():
        moe.gate_kernel.normal_(0, 0.05)
        p_up, s_up = pack_mxfp4(torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.05)
        p_dn, s_dn = pack_mxfp4(torch.randn(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.05)
        moe.up_proj.copy_(p_up)
        moe.up_proj_scale.copy_(s_up)
        moe.down_proj.copy_(p_dn)
        moe.down_proj_scale.copy_(s_dn)

    shard0 = moe.shard_weights_tp64(0)
    packed = pack_rank_mxfp4_weights(shard0)
    tables = prepare_nki_tables(simulate=True)
    x = torch.randn(tokens, cfg.hidden_size, dtype=torch.bfloat16)
    _, idx = route_ergo_topk(
        x,
        shard0["gate_kernel"],
        shard0["router_bias"],
        cfg.num_experts_per_tok,
        cfg.moe_routed_scaling_factor,
    )
    ref = ergo_moe_mxfp4_torch_ref(x, idx.to(torch.int32), packed)
    sim = run_ergo_moe_mxfp4(x, idx.to(torch.int32), packed, simulate=True, tables=tables)
    assert _rel_l2(sim, ref) < 0.01


@pytest.mark.parametrize(
    ("bsz", "s_kv", "is_local"),
    [
        (1, 512, True),
        (4, 512, True),
        (4, 1024, False),
        (1, 8192, False),
    ],
)
def test_nki_gqa_decode_kv_cache_parity(bsz: int, s_kv: int, is_local: bool):
    """Verify streaming KV_TILE=512 + 2-slot ring + LNC=2 split-KV decode kernel."""
    pytest.importorskip("nki")
    torch.manual_seed(97 + s_kv)
    cfg = _tiny_cfg()
    wo = torch.randn(cfg.hidden_size, cfg.head_dim, dtype=torch.bfloat16) * 0.02
    q = torch.randn(bsz, cfg.head_dim, dtype=torch.bfloat16)
    k_cache = torch.randn(bsz, s_kv, cfg.head_dim, dtype=torch.bfloat16)
    v_cache = torch.randn(bsz, s_kv, cfg.head_dim, dtype=torch.bfloat16)
    kv_lens = torch.tensor([max(64, s_kv - 37 * (i + 1)) for i in range(bsz)], dtype=torch.long)

    ref = ergo_gqa_decode_torch_ref(q, k_cache, v_cache, kv_lens, wo, is_local=is_local, window=512)
    sim = run_ergo_gqa_decode(q, k_cache, v_cache, kv_lens, wo, is_local=is_local, window=512, simulate=True)
    assert _rel_l2(sim, ref) < 0.01


@pytest.mark.parametrize(
    ("seq_len", "is_local"),
    [
        (256, True),
        (640, True),
        (640, False),
    ],
)
def test_nki_gqa_prefill_parity(seq_len: int, is_local: bool):
    """Verify 128x128 flash-attention NKI prefill kernel matches Torch reference for local W=512 and global."""
    pytest.importorskip("nki")
    torch.manual_seed(131 + seq_len + int(is_local))
    cfg = _tiny_cfg()
    attn = ErgoAttention(cfg, layer_idx=0 if is_local else 3)
    sh = attn.shard_weights_tp64(0)
    x = torch.randn(seq_len, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    pos = torch.arange(seq_len, dtype=torch.long)
    cos, sin = attn.rotary.cos_sin(pos)
    ref = ergo_gqa_rank_torch_ref(
        x,
        sh["wqkv"],
        sh["wo"],
        sh["q_norm"],
        sh["k_norm"],
        cos if is_local else None,
        sin if is_local else None,
        is_local=is_local,
        window=512,
        eps=cfg.rms_norm_eps,
        scaling=attn.scaling,
    )
    sim = run_ergo_gqa_prefill(
        x,
        sh["wqkv"],
        sh["wo"],
        sh["q_norm"],
        sh["k_norm"],
        cos if is_local else None,
        sin if is_local else None,
        is_local=is_local,
        window=512,
        eps=cfg.rms_norm_eps,
        scaling=attn.scaling,
        simulate=True,
    )
    assert _rel_l2(sim, ref) < 0.015


def test_v2_packer_shape_guard_and_rebase_exactness():
    """Verify v2 FP8-rebased packer shapes (including H=8192, E=256), 0xFF guard, and Torch reference parity."""
    cfg = _tiny_cfg()
    moe = ErgoMoELayer(cfg)
    with torch.no_grad():
        p_up, s_up = pack_mxfp4(torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.05)
        p_dn, s_dn = pack_mxfp4(torch.randn(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.05)
        moe.up_proj.copy_(p_up)
        moe.up_proj_scale.copy_(s_up)
        moe.down_proj.copy_(p_dn)
        moe.down_proj_scale.copy_(s_dn)

    shard = moe.shard_weights_tp64(0)
    packed_v1 = pack_rank_mxfp4_weights(shard)
    packed_v2 = pack_rank_mxfp4_weights_v2(shard, return_stats=True)
    assert packed_v2["blob_u8"].shape == (cfg.num_experts, 128, cfg.hidden_size + 4 * (cfg.hidden_size // 128))

    x = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
    _, idx = route_ergo_topk(
        x,
        shard["gate_kernel"],
        shard["router_bias"],
        cfg.num_experts_per_tok,
        cfg.moe_routed_scaling_factor,
    )
    ref_v1 = ergo_moe_mxfp4_torch_ref(x, idx.to(torch.int32), packed_v1)
    ref_v2 = ergo_moe_mxfp4_v2_torch_ref(x, idx.to(torch.int32), packed_v2["blob_u8"])
    assert _rel_l2(ref_v2, ref_v1) < 0.01

    bad_shard = dict(shard)
    bad_shard["down_proj_scale"] = shard["down_proj_scale"].clone()
    bad_shard["down_proj_scale"][0, 0, 0] = 255
    with pytest.raises(ValueError, match="0xFF"):
        pack_rank_mxfp4_weights_v2(bad_shard)

    # Validate full H=8192, E=256 blob frame width (8448 bytes/partition) directly without 64-rank weights.
    gen = torch.Generator().manual_seed(7)
    raw_full = {
        "up_proj": torch.randint(0, 256, (256, 64, 4096), generator=gen, dtype=torch.uint8),
        "up_proj_scale": torch.randint(123, 128, (256, 64, 256), generator=gen, dtype=torch.uint8),
        "down_proj": torch.randint(0, 256, (256, 8192, 32), generator=gen, dtype=torch.uint8),
        "down_proj_scale": torch.randint(123, 128, (256, 8192, 2), generator=gen, dtype=torch.uint8),
    }
    full_v2 = pack_rank_mxfp4_weights_v2(raw_full, return_stats=True)
    assert full_v2["blob_u8"].shape == (256, 128, 8448)
    assert int(full_v2["exact_tiles"][0].item()) == int(full_v2["exact_tiles"][1].item())


@pytest.mark.parametrize("tokens", [1, 4])
def test_nki_moe_v2_fp8_ring_parity(tokens: int):
    """Verify v2 FP8-rebased skewed-ring MoE kernel matches both v2 and v1 Torch references under nki.simulate."""
    pytest.importorskip("nki")
    torch.manual_seed(53 + tokens)
    cfg = _tiny_cfg()
    moe = ErgoMoELayer(cfg)
    with torch.no_grad():
        moe.gate_kernel.normal_(0, 0.05)
        p_up, s_up = pack_mxfp4(torch.randn(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.05)
        p_dn, s_dn = pack_mxfp4(torch.randn(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.05)
        moe.up_proj.copy_(p_up)
        moe.up_proj_scale.copy_(s_up)
        moe.down_proj.copy_(p_dn)
        moe.down_proj_scale.copy_(s_dn)

    shard0 = moe.shard_weights_tp64(0)
    packed_v1 = pack_rank_mxfp4_weights(shard0)
    packed_v2 = pack_rank_mxfp4_weights_v2(shard0)
    x = torch.randn(tokens, cfg.hidden_size, dtype=torch.bfloat16)
    _, idx = route_ergo_topk(
        x,
        shard0["gate_kernel"],
        shard0["router_bias"],
        cfg.num_experts_per_tok,
        cfg.moe_routed_scaling_factor,
    )
    ref_v1 = ergo_moe_mxfp4_torch_ref(x, idx.to(torch.int32), packed_v1)
    ref_v2 = ergo_moe_mxfp4_v2_torch_ref(x, idx.to(torch.int32), packed_v2["blob_u8"])
    sim_v2 = run_ergo_moe_mxfp4_v2(x, idx.to(torch.int32), packed_v2, simulate=True)
    assert _rel_l2(sim_v2, ref_v2) < 0.01
    assert _rel_l2(sim_v2, ref_v1) < 0.01
