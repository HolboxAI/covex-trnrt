"""Shared builders of the Ergo family tests: a tiny random Ergo in the released checkpoint's names and layouts (experts
stored as bf16-style [E, in, out] tensors, or as MXFP4 codes with e8m0 scales holding the same values exactly), saved
as a checkpoint directory, and its reference logits (tests/reference/ergo_hf.py, transformers 5.25.1's arithmetic).

TINY: hidden 64, 4 query and 2 KV heads of 16, 6 layers (layer types sliding, sliding, full, sliding, sliding, full:
every 3rd global), a sliding window of 6 keys, a dense first layer of 96, 8 experts of 32 (top 3) and a shared expert of
48, vocab 160. Small enough for the CPU, and every path decides the result: the window is shorter than the test prompts,
so keys fall out of it; top 3 of 8 experts with a selection bias; residual gates far from 0."""

from __future__ import annotations

import json
import os

import torch

from tests.reference import ergo_hf

TINY = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "vocab_size": 160,
    "hidden_size": 64,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "first_dense_intermediate_size": 96,
    "num_dense_blocks": 1,
    "intermediate_size": 32,
    "moe_intermediate_size": 32,
    "shared_intermediate_size": 48,
    "num_experts": 8,
    "num_experts_per_tok": 3,
    "moe_routed_scaling_factor": 8**0.5,
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0,
    "global_attention_every_n_layers": 3,
    "global_attention_scale": None,
    "local_attention_window": 6,
    "max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-12,
    "tie_word_embeddings": False,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "torch_dtype": "bfloat16",
}


def config(**over) -> dict:
    return {**TINY, **over}


def mxfp4_values(shape, gen: torch.Generator) -> torch.Tensor:
    """Random fp32 values that ARE MXFP4 along the last dim: e2m1 codes times a power of two per block of 32, the block
    exponents spread over a few binades as the released experts' are (3 to 9 binades per row)."""
    from trnrt.models.dsv41_mxfp4 import E2M1

    codes = torch.randint(0, 16, shape, generator=gen)
    exps = torch.randint(-9, -4, (*shape[:-1], shape[-1] // 32), generator=gen).float()  # |values| <= 6 * 2^-5
    return E2M1[codes] * torch.exp2(exps).repeat_interleave(32, dim=-1)


def checkpoint(c: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random fp32 tensors in the released names and layouts (experts [E, in, out], as Ergo-bf16 stores them). The
    expert values are exactly MXFP4 along their input dimension, so `to_mxfp4` re-encodes them without loss."""
    g = torch.Generator().manual_seed(seed)
    H, V, nh, nkv = c["hidden_size"], c["vocab_size"], c["num_attention_heads"], c["num_key_value_heads"]
    d = H // nh
    E, Im, Is, Id = (
        c["num_experts"],
        c["moe_intermediate_size"],
        c["shared_intermediate_size"],
        c["first_dense_intermediate_size"],
    )

    def rnd(*shape, scale=0.15):
        return (scale * torch.randn(*shape, generator=g)).contiguous()

    def norm_w(*shape):
        return 1.0 + rnd(*shape, scale=0.2)

    w = {"tok_embeddings.weight": rnd(V, H, scale=1.0), "norm.weight": norm_w(H), "output.weight": rnd(V, H)}
    for i in range(c["num_hidden_layers"]):
        p = f"layers.{i}."
        w |= {
            p + "attention_norm.weight": norm_w(H),
            p + "post_attention_norm.weight": norm_w(H),
            p + "ffn_norm.weight": norm_w(H),
            p + "post_ffn_norm.weight": norm_w(H),
            p + "post_attention_residual.scale": rnd(H, scale=1.5),
            p + "post_ffn_residual.scale": rnd(H, scale=1.5),
            p + "attention.wqkv.weight": rnd((nh + 2 * nkv) * d, H, scale=0.2),
            p + "attention.wo.weight": rnd(H, nh * d, scale=0.2),
            p + "attention.q_norm.weight": norm_w(d),
            p + "attention.k_norm.weight": norm_w(d),
        }
        f = p + "feed_forward."
        if i < c.get("num_dense_blocks", 1):
            w |= {f + "up.weight": rnd(Id, H), f + "down.weight": rnd(H, Id)}
            continue
        # [E, out, in] MXFP4 values along `in`, stored [E, in, out]
        up = mxfp4_values((E, Im, H), g)
        down = mxfp4_values((E, H, Im), g)
        w |= {
            f + "gate_kernel": rnd(H, E, scale=0.3),
            f + "router_bias": rnd(E, scale=0.05),
            f + "up_proj": up.transpose(1, 2).contiguous(),
            f + "down_proj": down.transpose(1, 2).contiguous(),
            f + "expert_output_norm.scale": norm_w(E, H),
            f + "shared_up_proj": rnd(H, Is),
            f + "shared_down_proj": rnd(Is, H),
            f + "shared_expert_output_norm.scale": norm_w(H),
        }
    return w


def to_mxfp4(w: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The same checkpoint as the released MXFP4 repo stores it: up_proj / down_proj as uint8 codes [E, out, in / 2] (low
    nibble first) with e8m0 scales [E, out, in / 32] under `<name>_scale`."""
    from trnrt.models.dsv41_mxfp4 import quantize_exact

    out = {}
    for name, t in w.items():
        if name.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            packed, scale = quantize_exact(t.transpose(1, 2))
            out[name], out[name + "_scale"] = packed.contiguous(), scale.contiguous()
        else:
            out[name] = t
    return out


def save(path: str, c: dict, w: dict[str, torch.Tensor], quant: str | None = None) -> str:
    """config.json (with quantization_config for MXFP4), generation_config.json and model.safetensors at path."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    cfg = dict(c)
    if quant == "mxfp4":
        cfg["quantization_config"] = {"quant_method": "mxfp4"}
        w = to_mxfp4(w)
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f)
    with open(os.path.join(path, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": 2, "eos_token_id": [1, c["vocab_size"] - 1], "pad_token_id": 0}, f)
    return path


def reference_logits(w: dict[str, torch.Tensor], c: dict, ids: list[int], dtype=torch.float32) -> torch.Tensor:
    """fp32 logits [T, V] of transformers 5.25.1's Ergo arithmetic (tests/reference/ergo_hf.py) on the checkpoint."""
    with torch.no_grad():
        return ergo_hf.forward_logits(ergo_hf.convert(w), c, ids, dtype)


def ours(path: str, dtype=torch.float32, max_positions: int = 256, **kw):
    """The model trnrt builds for the checkpoint at path, through the real dispatch."""
    from trnrt.models.config import ModelConfig
    from trnrt.models.loader import load_model

    return load_model(path, ModelConfig.from_pretrained(path), dtype, torch.device("cpu"), max_positions, **kw)
