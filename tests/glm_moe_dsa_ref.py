"""Shared pieces of the GLM-5.3 (glm_moe_dsa) tests: a reduced random reference model from transformers 5.17.0, saved as
a checkpoint, and a way to run tp ranks as threads on the CPU.

The reduced configuration keeps the real config.json's structure (MLA with q_lora, RoPE, a DSA indexer with IndexShare
layers, dense then MoE layers, sigmoid routing with a selection bias, a shared expert) at small sizes: hidden 128,
4 heads, 8 experts (top 2), index_topk 8 over contexts of up to ~40 tokens so that the selection is sparse."""

from __future__ import annotations

import threading

import torch
from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

# One layer per case the model has: dense + full indexer, dense + full, MoE + shared indexer, MoE + shared, MoE +
# full, MoE + shared (a second IndexShare group).
INDEXER_TYPES = ["full", "full", "shared", "shared", "full", "shared"]


def tiny_config(**over) -> GlmMoeDsaConfig:
    kw = dict(  # noqa: C408
        vocab_size=96,
        hidden_size=128,
        intermediate_size=192,
        moe_intermediate_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        routed_scaling_factor=2.5,
        kv_lora_rank=32,
        q_lora_rank=64,
        qk_rope_head_dim=16,
        qk_nope_head_dim=32,
        v_head_dim=32,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-3,  # far from the latent norms' fixed 1e-6, so a wrong eps shows
        index_topk=8,
        index_head_dim=32,
        index_n_heads=8,
        first_k_dense_replace=2,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        indexer_types=list(INDEXER_TYPES),
        eos_token_id=95,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    kw.update(over)
    return GlmMoeDsaConfig(**kw)


def reference_model(seed: int = 0, **over) -> GlmMoeDsaForCausalLM:
    """A random fp32 transformers model (eval), its weights redrawn so that attention, the indexer's scores, the
    router and the experts are all far from uniform."""
    std = over.pop("std", 0.12)  # the projections' standard deviation (smaller for a wider hidden size)
    torch.manual_seed(seed)
    m = GlmMoeDsaForCausalLM(tiny_config(**over)).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("layernorm.weight", "norm.weight")):
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
            elif n.endswith("k_norm.bias"):
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif n.endswith("embed_tokens.weight"):
                p.copy_(torch.randn(p.shape, generator=g))
            elif n.endswith("gate.weight"):
                p.copy_(1.0 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(std * torch.randn(p.shape, generator=g))
        for mod in m.modules():
            if hasattr(mod, "e_score_correction_bias"):
                mod.e_score_correction_bias.copy_(0.3 * torch.randn(mod.e_score_correction_bias.shape, generator=g))
    return m


class Ranks:
    """Run `size` tensor-parallel ranks as threads of this process: `run(fn)` calls fn(rank) on every rank at once and
    returns the list of results. A model's _all_reduce is replaced by `reducer(rank)`, a sum over the ranks' tensors
    (every rank gets the same result)."""

    def __init__(self, size: int):
        self.size = size
        self._barrier = threading.Barrier(size)
        self._slots: list[torch.Tensor | None] = [None] * size

    def reducer(self, rank: int):
        def all_reduce(x: torch.Tensor, group=None) -> torch.Tensor:
            self._slots[rank] = x
            self._barrier.wait()
            total = sum(self._slots[1:], self._slots[0])  # same order of addition on every rank
            self._barrier.wait()
            return total

        return all_reduce

    def run(self, fn):
        out: list = [None] * self.size
        errs: list = []

        def work(rank):
            try:
                out[rank] = fn(rank)
            except BaseException as e:  # noqa: BLE001  # a failed rank must not leave the others waiting at a barrier
                errs.append(e)
                self._barrier.abort()

        threads = [threading.Thread(target=work, args=(r,)) for r in range(self.size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errs:
            raise errs[0]
        return out


# -- FP8 block-scaled checkpoints ------------------------------------------------------------

QUANTIZED = (
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.o_proj",
    "indexer.wq_b",
    "indexer.wk",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def quantize_checkpoint(src: str, dst_fp8: str, dst_deq: str, block: int) -> int:
    """Rewrite the checkpoint at src twice: at dst_fp8 with every projection (attention, indexer wq_b / wk, dense MLP,
    each expert, the shared expert) as float8_e4m3fn with a fp32 `weight_scale_inv` per block x block tile (a tile's
    absmax / 448, the released checkpoint's form) and quantization_config in config.json; at dst_deq with the same
    weights dequantized to fp32 (the reference's weights). The router, the norms, the indexer's weights_proj, the
    embedding and lm_head stay as they are. Returns the number of quantized weights."""
    import json
    import os
    import shutil

    from safetensors.torch import load_file, save_file

    w = load_file(os.path.join(src, "model.safetensors"))
    fp8, deq, n = {}, {}, 0
    for name, t in w.items():
        if t.dim() == 2 and name.endswith(".weight") and any(q in name for q in QUANTIZED):
            N, K = t.shape
            nb, kb = -(-N // block), -(-K // block)
            padded = torch.nn.functional.pad(t, (0, kb * block - K, 0, nb * block - N))
            tiles = padded.view(nb, block, kb, block)
            scale = (tiles.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-8)  # [nb, kb]
            q = (tiles / scale[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            back = (q.float() * scale[:, None, :, None]).view(nb * block, kb * block)[:N, :K]
            fp8[name] = q.view(nb * block, kb * block)[:N, :K].contiguous()
            fp8[name.replace(".weight", ".weight_scale_inv")] = scale.contiguous()
            deq[name] = back.contiguous()
            n += 1
        else:
            fp8[name], deq[name] = t, t
    with open(os.path.join(src, "config.json")) as f:
        c = json.load(f)
    os.makedirs(dst_fp8, exist_ok=True)
    os.makedirs(dst_deq, exist_ok=True)
    save_file(fp8, os.path.join(dst_fp8, "model.safetensors"), metadata={"format": "pt"})
    save_file(deq, os.path.join(dst_deq, "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(os.path.join(src, "config.json"), os.path.join(dst_deq, "config.json"))
    c["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [block, block],
        "modules_to_not_convert": ["lm_head", "model.embed_tokens", "model.norm"],
    }
    with open(os.path.join(dst_fp8, "config.json"), "w") as f:
        json.dump(c, f)
    return n
