"""Top-level Amazon Ergo reference model (ErgoForCausalLM).

F32 embeddings -> num_hidden_layers ErgoBlocks -> F32 final RMSNorm -> BF16 LM head.
This is the correctness oracle for the NKI serving kernels. Components and the block
math live in .ergo (ErgoBlock, ErgoConfig, ...). The checkpoint loader fills weights
from the packed MXFP4 safetensors exactly as Amazon released them.
"""

from __future__ import annotations

import json
import os

import safetensors
import torch
from torch import nn

from .ergo import ErgoBlock, ErgoConfig, ErgoRMSNorm


class ErgoForCausalLM(nn.Module):
    def __init__(self, cfg: ErgoConfig, num_layers: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.num_layers = cfg.num_hidden_layers if num_layers is None else num_layers
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32)
        self.layers = nn.ModuleList([ErgoBlock(cfg, i) for i in range(self.num_layers)])
        self.norm = ErgoRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids [B, S] -> logits [B, S, V] (BF16)."""
        x = self.embed(input_ids)  # [B, S, H] F32
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        for layer in self.layers:
            x = layer(x, positions)
        h = self.norm(x)  # F32 [B, S, H]
        return self.lm_head(h.to(torch.bfloat16))


def _get(ck: dict, wm: dict, path: str, name: str) -> torch.Tensor:
    shard = wm[name]
    with safetensors.safe_open(os.path.join(path, shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def load_ergo_causal(path: str, num_layers: int | None = None) -> ErgoForCausalLM:
    """Load ErgoForCausalLM from a Hugging Face checkpoint directory (the MXFP4 repo)."""
    cfg = ErgoConfig.from_json(os.path.join(path, "config.json"))
    wm = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    model = ErgoForCausalLM(cfg, num_layers)

    model.embed.weight.data.copy_(_get(None, wm, path, "tok_embeddings.weight"))
    model.norm.weight.data.copy_(_get(None, wm, path, "norm.weight"))
    model.lm_head.weight.data.copy_(_get(None, wm, path, "output.weight"))

    for i in range(model.num_layers):
        p = f"layers.{i}"
        b = model.layers[i]
        b.attention_norm.weight.data.copy_(_get(None, wm, path, f"{p}.attention_norm.weight"))
        b.attention.wqkv.weight.data.copy_(_get(None, wm, path, f"{p}.attention.wqkv.weight"))
        b.attention.wo.weight.data.copy_(_get(None, wm, path, f"{p}.attention.wo.weight"))
        b.attention.q_norm.weight.data.copy_(_get(None, wm, path, f"{p}.attention.q_norm.weight"))
        b.attention.k_norm.weight.data.copy_(_get(None, wm, path, f"{p}.attention.k_norm.weight"))
        b.post_attention_norm.weight.data.copy_(_get(None, wm, path, f"{p}.post_attention_norm.weight"))
        b.post_attention_residual.scale.data.copy_(_get(None, wm, path, f"{p}.post_attention_residual.scale"))
        b.ffn_norm.weight.data.copy_(_get(None, wm, path, f"{p}.ffn_norm.weight"))
        b.post_ffn_norm.weight.data.copy_(_get(None, wm, path, f"{p}.post_ffn_norm.weight"))
        b.post_ffn_residual.scale.data.copy_(_get(None, wm, path, f"{p}.post_ffn_residual.scale"))
        if cfg.is_moe_layer(i):
            ff = b.feed_forward
            ff.gate_kernel.data.copy_(_get(None, wm, path, f"{p}.feed_forward.gate_kernel"))
            ff.router_bias.data.copy_(_get(None, wm, path, f"{p}.feed_forward.router_bias"))
            ff.up_proj.data.copy_(_get(None, wm, path, f"{p}.feed_forward.up_proj"))
            ff.up_proj_scale.data.copy_(_get(None, wm, path, f"{p}.feed_forward.up_proj_scale"))
            ff.down_proj.data.copy_(_get(None, wm, path, f"{p}.feed_forward.down_proj"))
            ff.down_proj_scale.data.copy_(_get(None, wm, path, f"{p}.feed_forward.down_proj_scale"))
            ff.expert_output_norm_scale.data.copy_(_get(None, wm, path, f"{p}.feed_forward.expert_output_norm.scale"))
            ff.shared_up_proj.data.copy_(_get(None, wm, path, f"{p}.feed_forward.shared_up_proj"))
            ff.shared_down_proj.data.copy_(_get(None, wm, path, f"{p}.feed_forward.shared_down_proj"))
            ff.shared_norm.weight.data.copy_(_get(None, wm, path, f"{p}.feed_forward.shared_expert_output_norm.scale"))
        else:
            b.feed_forward.up.weight.data.copy_(_get(None, wm, path, f"{p}.feed_forward.up.weight"))
            b.feed_forward.down.weight.data.copy_(_get(None, wm, path, f"{p}.feed_forward.down.weight"))

    return model.eval()
