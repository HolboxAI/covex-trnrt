"""CPU tests for trnrt.models.ergo_checkpoint: the name map, mmap loading, and TP=64 sharding."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from trnrt.models.ergo import ErgoBlock, ErgoConfig, ErgoForCausalLM, ErgoMoELayer
from trnrt.models.ergo_checkpoint import ErgoCheckpoint, ckpt_name, load_block_shard, module_path


def _tiny_cfg() -> ErgoConfig:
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


def _save_block(block: ErgoBlock, layer_idx: int, path) -> None:
    sd = {f"layers.{layer_idx}.{ckpt_name(k)}": v.contiguous() for k, v in block.state_dict().items()}
    save_file(sd, path)


def test_name_map():
    assert module_path("feed_forward.expert_output_norm.scale") == "feed_forward.expert_output_norm_scale"
    assert module_path("feed_forward.shared_expert_output_norm.scale") == "feed_forward.shared_norm.weight"
    assert ckpt_name("feed_forward.expert_output_norm_scale") == "feed_forward.expert_output_norm.scale"
    assert ckpt_name("feed_forward.shared_norm.weight") == "feed_forward.shared_expert_output_norm.scale"
    # Every other name passes through unchanged (the MoE/shared tensors have no ".weight" suffix).
    assert module_path("feed_forward.up_proj") == "feed_forward.up_proj"
    assert ckpt_name("attention.wqkv.weight") == "attention.wqkv.weight"


@pytest.mark.parametrize("layer_idx", [1, 3])
def test_shard_matches_shard_weights_tp64(layer_idx: int, tmp_path):
    cfg = _tiny_cfg()
    block = ErgoBlock(cfg, layer_idx)
    _save_block(block, layer_idx, tmp_path / "model.safetensors")
    ck = ErgoCheckpoint(str(tmp_path))
    assert isinstance(block.feed_forward, ErgoMoELayer)
    for rank in (0, 1, 7, 63):
        got = load_block_shard(ck, cfg, rank, 64, layer_idx)
        for key, ref in block.feed_forward.shard_weights_tp64(rank).items():
            assert torch.equal(got[f"feed_forward.{key}"], ref), f"rank {rank} {key}"
        for key, ref in block.attention.shard_weights_tp64(rank).items():
            assert torch.equal(got[f"attention.{key}"], ref), f"rank {rank} attention {key}"


def test_dense_ffn_shard_reassembles(tmp_path):
    cfg = _tiny_cfg()
    block = ErgoBlock(cfg, 0)
    _save_block(block, 0, tmp_path / "model.safetensors")
    ck = ErgoCheckpoint(str(tmp_path))
    up = torch.cat([load_block_shard(ck, cfg, r, 64, 0)["feed_forward.up.weight"] for r in range(64)], dim=0)
    down = torch.cat([load_block_shard(ck, cfg, r, 64, 0)["feed_forward.down.weight"] for r in range(64)], dim=1)
    assert torch.equal(up, block.state_dict()["feed_forward.up.weight"])
    assert torch.equal(down, block.state_dict()["feed_forward.down.weight"])


def test_full_model_roundtrip_forward(tmp_path):
    from trnrt.models.ergo_checkpoint import load_unsharded

    cfg = _tiny_cfg()
    model = ErgoForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        ref = model(ids)

    save_file({ckpt_name(k): v.contiguous() for k, v in model.state_dict().items()}, tmp_path / "model.safetensors")
    ck = ErgoCheckpoint(str(tmp_path))
    reloaded = ErgoForCausalLM(cfg).eval()
    reloaded.load_state_dict(load_unsharded(ck))
    with torch.no_grad():
        assert torch.equal(reloaded(ids), ref)
