"""TP=64 weight sharding for the Ergo serving decoder.

Reads Amazon-FMR/Ergo's MXFP4 safetensors and returns one rank's weight shard per layer,
matching the buffers the Ergo kernels consume (same layout as ergo.ErgoAttention/ErgoMoELayer
.shard_weights_tp64). Reads are safetensors get_slice (mmap) where the slice is a leading
dimension; 3-D expert tensors are read whole and cut in torch (correct first, optimize later).

TP=64 (64 Q heads, 8 KV heads, head_dim 128, moe_intermediate 4096):
  - attention: 1 Q head per rank; KV head rank//8 replicated.
  - MoE: gate/router + per-expert norm replicated; up_proj/scale shard dim 1 (I -> 64);
    down_proj/scale shard dim 2 (packed I -> 32 / scale -> 2); shared expert shards I (-> 128).
"""

from __future__ import annotations

import json
import os

import safetensors
import torch

from .ergo import ErgoConfig


def _get(wm: dict, path: str, name: str) -> torch.Tensor:
    with safetensors.safe_open(os.path.join(path, wm[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def load_attention_rank(wm: dict, path: str, cfg: ErgoConfig, layer: int, rank: int) -> dict:
    d = cfg.head_dim
    p = f"layers.{layer}.attention"
    q0 = rank * d
    kv_idx = rank // 8
    k0 = cfg.num_attention_heads * d + kv_idx * d
    v0 = cfg.num_attention_heads * d + cfg.num_key_value_heads * d + kv_idx * d
    wqkv = _get(wm, path, f"{p}.wqkv.weight")   # [3*d*64? no: (64+2*8)*d, H]
    wqkv_shard = torch.cat([
        wqkv[q0:q0 + d],
        wqkv[k0:k0 + d],
        wqkv[v0:v0 + d],
    ], dim=0)
    wo = _get(wm, path, f"{p}.wo.weight")       # [H, 64*d]
    return {
        "wqkv": wqkv_shard.contiguous(),        # [3*d, H]
        "wo": wo[:, q0:q0 + d].contiguous(),    # [H, d]
        "q_norm": _get(wm, path, f"{p}.q_norm.weight"),
        "k_norm": _get(wm, path, f"{p}.k_norm.weight"),
    }


def load_moe_rank(wm: dict, path: str, cfg: ErgoConfig, layer: int, rank: int) -> dict:
    p = f"layers.{layer}.feed_forward"
    i_sh = cfg.moe_intermediate_size // 64       # 64
    r0, r1 = rank * i_sh, (rank + 1) * i_sh
    b0, b1 = r0 // 2, r1 // 2                    # packed down_proj (I/2)
    s0, s1 = r0 // 32, r1 // 32                  # down_proj_scale (I/32)
    up = _get(wm, path, f"{p}.up_proj")          # [E, I, H/2]
    up_s = _get(wm, path, f"{p}.up_proj_scale")  # [E, I, H/32]
    down = _get(wm, path, f"{p}.down_proj")      # [E, H, I/2]
    down_s = _get(wm, path, f"{p}.down_proj_scale")  # [E, H, I/32]
    sh = slice(rank * (cfg.shared_intermediate_size // 64), (rank + 1) * (cfg.shared_intermediate_size // 64))
    return {
        "gate_kernel": _get(wm, path, f"{p}.gate_kernel"),
        "router_bias": _get(wm, path, f"{p}.router_bias"),
        "up_proj": up[:, r0:r1, :].contiguous(),
        "up_proj_scale": up_s[:, r0:r1, :].contiguous(),
        "down_proj": down[:, :, b0:b1].contiguous(),
        "down_proj_scale": down_s[:, :, s0:s1].contiguous(),
        "expert_output_norm_scale": _get(wm, path, f"{p}.expert_output_norm.scale"),
        "shared_up_proj": _get(wm, path, f"{p}.shared_up_proj")[:, sh].contiguous(),
        "shared_down_proj": _get(wm, path, f"{p}.shared_down_proj")[sh, :].contiguous(),
        "shared_norm": _get(wm, path, f"{p}.shared_expert_output_norm.scale"),
    }


def load_dense_rank(wm: dict, path: str, cfg: ErgoConfig, layer: int, rank: int) -> dict:
    p = f"layers.{layer}.feed_forward"
    i_sh = cfg.first_dense_intermediate_size // 64       # 512
    r0, r1 = rank * i_sh, (rank + 1) * i_sh
    up = _get(wm, path, f"{p}.up.weight")                # [32768, H]
    down = _get(wm, path, f"{p}.down.weight")            # [H, 32768]
    return {
        "up": up[r0:r1, :].contiguous(),                 # [512, H]
        "down": down[:, r0:r1].contiguous(),             # [H, 512]
    }


def load_rank(path: str, cfg: ErgoConfig, rank: int, layers: list | None = None) -> dict:
    """One rank's shard for the given layers (default all)."""
    wm = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    idx = layers if layers is not None else list(range(cfg.num_hidden_layers))
    out = {}
    for i in idx:
        out[f"layers.{i}.attention"] = load_attention_rank(wm, path, cfg, i, rank)
        if cfg.is_moe_layer(i):
            out[f"layers.{i}.ffn"] = load_moe_rank(wm, path, cfg, i, rank)
        else:
            out[f"layers.{i}.ffn"] = load_dense_rank(wm, path, cfg, i, rank)
    return out
