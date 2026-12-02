"""Unit and multi-shard checkpoint parity tests for Ergo loader and 64-layer-style TP engine."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from trnrt.models.config import ModelConfig
from trnrt.models.ergo import ErgoConfig, ErgoMoELayer, pack_mxfp4
from trnrt.models.ergo_engine import ErgoReferenceCausalLM, ErgoTPModel, compare_layers_against_ref
from trnrt.models.ergo_loader import ErgoCheckpoint, load_layer_shard, load_top_level_shard, project_ergo_hbm_gib
from trnrt.models.loader import load_model

META_DIR = Path(__file__).resolve().parent.parent / "reports" / "ergo-meta" / "Ergo"


def _tiny_engine_cfg() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=64,
        hidden_size=256,
        num_hidden_layers=4,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        moe_intermediate_size=256,
        shared_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        global_attention_every_n_layers=4,
        local_attention_window=8,
        max_position_embeddings=256,
    )


def _write_tiny_checkpoint(ckpt_dir: Path, cfg: ErgoConfig, *, seed: int = 7) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    h = cfg.hidden_size
    q_w = cfg.num_attention_heads * cfg.head_dim
    kv_w = cfg.num_key_value_heads * cfg.head_dim

    top = {
        "tok_embeddings.weight": (torch.randn(cfg.vocab_size, h, dtype=torch.float32) * 0.2),
        "norm.weight": (torch.ones(h, dtype=torch.float32) + 0.05 * torch.randn(h, dtype=torch.float32)),
        "output.weight": (torch.randn(cfg.vocab_size, h, dtype=torch.bfloat16) * 0.35),
    }

    layers_shards: list[dict[str, torch.Tensor]] = []
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        d: dict[str, torch.Tensor] = {
            p + "attention_norm.weight": torch.ones(h, dtype=torch.float32),
            p + "attention.wqkv.weight": (torch.randn(q_w + 2 * kv_w, h, dtype=torch.bfloat16) * 0.08),
            p + "attention.wo.weight": (torch.randn(h, q_w, dtype=torch.bfloat16) * 0.08),
            p + "attention.q_norm.weight": torch.ones(cfg.head_dim, dtype=torch.float32),
            p + "attention.k_norm.weight": torch.ones(cfg.head_dim, dtype=torch.float32),
            p + "post_attention_norm.weight": torch.ones(h, dtype=torch.float32),
            p + "post_attention_residual.scale": torch.zeros(h, dtype=torch.float32),
            p + "ffn_norm.weight": torch.ones(h, dtype=torch.float32),
            p + "post_ffn_norm.weight": torch.ones(h, dtype=torch.float32),
            p + "post_ffn_residual.scale": torch.zeros(h, dtype=torch.float32),
        }
        if cfg.is_moe_layer(i):
            fp = p + "feed_forward."
            up_u8, up_sc = pack_mxfp4(torch.randn(cfg.num_experts, cfg.moe_intermediate_size, h) * 0.08)
            dn_u8, dn_sc = pack_mxfp4(torch.randn(cfg.num_experts, h, cfg.moe_intermediate_size) * 0.08)
            d.update(
                {
                    fp + "gate_kernel": (torch.randn(h, cfg.num_experts, dtype=torch.bfloat16) * 0.15),
                    fp + "router_bias": (torch.randn(cfg.num_experts, dtype=torch.float32) * 0.02),
                    fp + "up_proj": up_u8,
                    fp + "up_proj_scale": up_sc,
                    fp + "down_proj": dn_u8,
                    fp + "down_proj_scale": dn_sc,
                    fp + "expert_output_norm.scale": torch.ones(cfg.num_experts, h, dtype=torch.float32),
                    fp + "shared_up_proj": (torch.randn(h, cfg.shared_intermediate_size, dtype=torch.bfloat16) * 0.08),
                    fp + "shared_down_proj": (
                        torch.randn(cfg.shared_intermediate_size, h, dtype=torch.bfloat16) * 0.08
                    ),
                    fp + "shared_expert_output_norm.scale": torch.ones(h, dtype=torch.float32),
                }
            )
        else:
            fp = p + "feed_forward."
            d[fp + "up.weight"] = torch.randn(cfg.first_dense_intermediate_size, h, dtype=torch.bfloat16) * 0.08
            d[fp + "down.weight"] = torch.randn(h, cfg.first_dense_intermediate_size, dtype=torch.bfloat16) * 0.08
        layers_shards.append(d)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_file(top, str(ckpt_dir / "model-00001-of-00003.safetensors"))
    save_file({**layers_shards[0], **layers_shards[1]}, str(ckpt_dir / "model-00002-of-00003.safetensors"))
    save_file({**layers_shards[2], **layers_shards[3]}, str(ckpt_dir / "model-00003-of-00003.safetensors"))

    cfg_json = (
        '{"architectures":["ErgoForCausalLM"],'
        f'"vocab_size":{cfg.vocab_size},"hidden_size":{cfg.hidden_size},'
        f'"num_hidden_layers":{cfg.num_hidden_layers},"num_dense_blocks":{cfg.num_dense_blocks},'
        f'"first_dense_intermediate_size":{cfg.first_dense_intermediate_size},'
        f'"moe_intermediate_size":{cfg.moe_intermediate_size},"shared_intermediate_size":{cfg.shared_intermediate_size},'
        f'"num_experts":{cfg.num_experts},"num_experts_per_tok":{cfg.num_experts_per_tok},'
        f'"num_attention_heads":{cfg.num_attention_heads},"num_key_value_heads":{cfg.num_key_value_heads},'
        f'"head_dim":{cfg.head_dim},"global_attention_every_n_layers":{cfg.global_attention_every_n_layers},'
        f'"local_attention_window":{cfg.local_attention_window},"max_position_embeddings":{cfg.max_position_embeddings},'
        '"quantization_config":{"quant_method":"mxfp4"}}'
    )
    (ckpt_dir / "config.json").write_text(cfg_json, encoding="utf-8")
    return top


def test_real_config_wiring_and_hbm_projection():
    """Verify ModelConfig.from_pretrained('ErgoForCausalLM') and positive 24 GiB/core HBM headroom."""
    hbm = project_ergo_hbm_gib(ErgoConfig(), tp=64, batch_seqs=16, ctx_len=8192, kv_bytes=2, vocab_parallel=True)
    assert hbm["routed_moe_v2_gib"] == pytest.approx(16.242, abs=0.01)
    assert hbm["weights_total_gib"] < 19.0
    assert hbm["kv_total_gib"] < 1.5
    assert hbm["headroom_gib"] > 4.0

    if META_DIR.is_dir():
        mc = ModelConfig.from_pretrained(str(META_DIR))
        assert mc.architecture == "ErgoForCausalLM"
        assert mc.num_layers == 64
        assert mc.moe_layers == tuple(range(1, 64))
        assert mc.attn_layers is not None and len(mc.attn_layers) == 64
        assert mc.attn_layers[0].rope_dim == 128
        assert mc.attn_layers[3].rope_dim == 0


def test_loader_slicing_and_16_token_greedy_parity(tmp_path: Path):
    """Verify multi-shard mmap slicing, prefill/decode sliding-window cache, and 16-token greedy parity."""
    cfg = _tiny_engine_cfg()
    _write_tiny_checkpoint(tmp_path, cfg, seed=19)

    ck = ErgoCheckpoint(str(tmp_path))
    top = load_top_level_shard(ck, cfg, rank=0, tp=4, vocab_parallel=True)
    assert top["tok_embeddings"].dtype == torch.float32
    assert top["output"].dtype == torch.bfloat16
    assert top["tok_embeddings"].shape == (16, 256)

    layer1 = load_layer_shard(ck, cfg, 1, rank=0, tp=4, pack_v2=True)
    assert layer1["blob_u8"].shape == (8, 128, 256 + 4 * (256 // 128))
    assert int(layer1["exact_tiles"][0].item()) == int(layer1["exact_tiles"][1].item())

    ref = ErgoReferenceCausalLM.from_checkpoint(ck, cfg)
    tp_v1 = ErgoTPModel.from_checkpoint(ck, cfg, tp_size=4, moe_mode="v1")
    tp_v2 = ErgoTPModel.from_checkpoint(ck, cfg, tp_size=4, moe_mode="v2")

    # Also confirm load_model('ErgoForCausalLM') entrypoint dispatches cleanly without touching GLM paths.
    mc = ModelConfig.from_pretrained(str(tmp_path))
    via_loader = load_model(
        str(tmp_path), mc, torch.bfloat16, torch.device("cpu"), cfg.max_position_embeddings, tp_size=4
    )
    assert isinstance(via_loader, ErgoTPModel)

    # Prompt len 12 > window 8 exercises both causal + sliding-window eviction during prefill and 16 decode steps.
    prompt = torch.tensor([[3, 11, 27, 42, 7, 19, 55, 2, 14, 33, 60, 8]], dtype=torch.long)

    cmp_v1 = compare_layers_against_ref(ref, tp_v1, prompt, max_new_tokens=16)
    assert max(cmp_v1["prefill_layer_rel_l2"]) < 0.015
    assert cmp_v1["prefill_logit_rel_l2"] < 0.015
    assert cmp_v1["match_first_token"]
    assert cmp_v1["match_second_token"]
    assert cmp_v1["match_all_tokens"]

    cmp_v2 = compare_layers_against_ref(ref, tp_v2, prompt, max_new_tokens=16)
    assert max(cmp_v2["prefill_layer_rel_l2"]) < 0.02
    assert cmp_v2["prefill_logit_rel_l2"] < 0.02
    assert cmp_v2["match_first_token"]
    assert cmp_v2["match_second_token"]
    assert cmp_v2["match_all_tokens"]

    # Unused reference import guard check on ErgoMoELayer compatibility:
    assert ErgoMoELayer(cfg).up_proj.shape == (8, 256, 128)
