"""Ergo serving decoder (per-rank, TP=64) — the class the engine runs.

Holds one rank's sharded layers (attention + MoE/dense) and the replicated embeddings, final
norm and LM head, plus the paged-KV cache contract the engine expects. forward_decode /
forward_prefill run the torch-native reference loops from ergo_rank_decode; the `reduce` callable
is the TP AllReduce (funcol.all_reduce) in the real engine, identity for a single-rank reference.

This is the bridge between the validated serving math (ergo_rank_decode) and the trnrt engine.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from torch import nn

from .ergo import ErgoConfig
from .ergo_loader import load_rank
from .ergo_rank_decode import decode_forward, prefill_forward, serving_decode_step, prefill_step, HEAD_DIM


class ErgoServingDecoder(nn.Module):
    def __init__(self, path: str, cfg: ErgoConfig, rank: int = 0, tp_size: int = 64, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.cfg = cfg
        self.dtype = dtype
        self.rank = rank
        self.tp_size = tp_size
        self.page_size = 1
        wm = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]

        def get(name):
            import safetensors
            with safetensors.safe_open(os.path.join(path, wm[name]), framework="pt") as f:
                return f.get_tensor(name)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32)
        self.embed.weight.data.copy_(get("tok_embeddings.weight"))
        self.norm = nn.Parameter(get("norm.weight"), requires_grad=False)
        self.head = nn.Parameter(get("output.weight"), requires_grad=False)   # [V, H] BF16

        shards = load_rank(path, cfg, rank=rank)
        self.layers = []
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}"
            self.layers.append({
                "attn": shards[f"{p}.attention"],
                "moe": shards[f"{p}.ffn"] if cfg.is_moe_layer(i) else None,
                "dense": None if cfg.is_moe_layer(i) else shards[f"{p}.ffn"],
                "norms": {
                    "attention_norm": get(f"{p}.attention_norm.weight"),
                    "post_attention_norm": get(f"{p}.post_attention_norm.weight"),
                    "post_attention_residual": get(f"{p}.post_attention_residual.scale"),
                    "ffn_norm": get(f"{p}.ffn_norm.weight"),
                    "post_ffn_norm": get(f"{p}.post_ffn_norm.weight"),
                    "post_ffn_residual": get(f"{p}.post_ffn_residual.scale"),
                },
            })

    # ---- cache contract (mirrors DecoderForCausalLM) ----
    def kv_layers(self):
        return list(self.layers)

    def state_layers(self):
        return []

    def state_shapes(self):
        return []

    def kv_shapes(self):
        return [((1, HEAD_DIM), (1, HEAD_DIM)) for _ in self.layers]

    def token_state_shapes(self):
        return [{} for _ in self.layers]

    def aux_kv_shapes(self):
        return []

    def bind_state(self, conv_states, rec_states):
        if conv_states or rec_states:
            raise ValueError("Ergo has no recurrent state")

    def bind_aux_kv(self, caches):
        if caches:
            raise ValueError("Ergo has no per-token caches beside K and V")

    def bind_token_states(self, caches):
        pass

    def bind_kv_cache(self, k_caches, v_caches, page_size, fp8_max=None, max_rows=1, max_keys=None):
        for layer, k, v in zip(self.layers, k_caches, v_caches):
            layer["k_cache"] = k
            layer["v_cache"] = v
        self.page_size = page_size

    # ---- forward (torch-native reference loops) ----
    def forward_decode(self, input_ids, positions, k_caches, v_caches, slots, kv_lens, reduce=lambda t: t):
        """Decode one token per sequence (B=1 reference). Returns logits [V]."""
        x = F.embedding(input_ids, self.embed.weight)[0]                       # [H] F32
        for i, layer in enumerate(self.layers):
            out, k, v = serving_decode_step(
                layer["attn"], layer["moe"], layer["dense"], layer["norms"], x, positions,
                k_caches[i], v_caches[i], slots, kv_lens, i, self.cfg, reduce)
            x = out.to(self.dtype)
        h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        return F.linear(h.to(self.dtype), self.head)

    def forward_prefill(self, input_ids, positions, k_caches, v_caches, slot_start, reduce=lambda t: t):
        """Prefill one chunk. Returns logits [S, V]."""
        x = F.embedding(input_ids, self.embed.weight)                       # [S, H] F32
        for i, layer in enumerate(self.layers):
            x = prefill_step(layer["attn"], layer["moe"], layer["dense"], layer["norms"], x, positions,
                             k_caches[i], v_caches[i], slot_start, i, self.cfg, reduce)
            x = x.to(self.dtype)
        h = F.rms_norm(x.float(), (self.cfg.hidden_size,), self.norm.float(), self.cfg.rms_norm_eps)
        return F.linear(h.to(self.dtype), self.head)
