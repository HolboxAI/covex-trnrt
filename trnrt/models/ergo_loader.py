"""TP=64 weight sharding for the Ergo serving decoder.

Reads Amazon-FMR/Ergo's MXFP4 safetensors and returns one rank's weight shard per layer, using
safetensors get_slice (mmap) so a rank materialises only its own shard, not the full 626 GB.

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
    """Read a small/replicated tensor whole."""
    with safetensors.safe_open(os.path.join(path, wm[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def _slice(wm: dict, path: str, name: str, idx) -> torch.Tensor:
    """Read a tensor whole (get_tensor, sequential/page-cached) and cut the shard in torch.

    The dim-1/dim-2 shards are strided in the checkpoint, and get_slice over a middle dimension is
    an I/O-bound seek-heavy read; a whole-tensor read is sequential and the OS page cache serves the
    other 63 ranks. Correctness-first; revisit with a shared mmap cache if load time ever matters."""
    with safetensors.safe_open(os.path.join(path, wm[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)[idx].contiguous()


def load_attention_rank(wm: dict, path: str, cfg: ErgoConfig, layer: int, rank: int) -> dict:
    d = cfg.head_dim
    p = f"layers.{layer}.attention"
    q0 = rank * d
    kv_idx = rank // 8
    k0 = cfg.num_attention_heads * d + kv_idx * d
    v0 = cfg.num_attention_heads * d + cfg.num_key_value_heads * d + kv_idx * d
    wqkv = _slice(wm, path, f"{p}.wqkv.weight", slice(None))          # [10240, H] rows (3 heads of d)
    wqkv_shard = torch.cat([wqkv[q0:q0 + d], wqkv[k0:k0 + d], wqkv[v0:v0 + d]], dim=0)
    wo = _slice(wm, path, f"{p}.wo.weight", (slice(None), slice(q0, q0 + d)))  # [H, d]
    return {
        "wqkv": wqkv_shard.contiguous(),          # [3*d, H]
        "wo": wo.contiguous(),                    # [H, d]
        "q_norm": _get(wm, path, f"{p}.q_norm.weight"),
        "k_norm": _get(wm, path, f"{p}.k_norm.weight"),
    }


def load_moe_rank(wm: dict, path: str, cfg: ErgoConfig, layer: int, rank: int) -> dict:
    p = f"layers.{layer}.feed_forward"
    i_sh = cfg.moe_intermediate_size // 64       # 64
    r0, r1 = rank * i_sh, (rank + 1) * i_sh
    b0, b1 = r0 // 2, r1 // 2                    # packed down_proj (I/2)
    s0, s1 = r0 // 32, r1 // 32                  # down_proj_scale (I/32)
    sh = slice(rank * (cfg.shared_intermediate_size // 64), (rank + 1) * (cfg.shared_intermediate_size // 64))
    up = _slice(wm, path, f"{p}.up_proj", (slice(None), slice(r0, r1), slice(None)))
    up_s = _slice(wm, path, f"{p}.up_proj_scale", (slice(None), slice(r0, r1), slice(None)))
    down = _slice(wm, path, f"{p}.down_proj", (slice(None), slice(None), slice(b0, b1)))
    down_s = _slice(wm, path, f"{p}.down_proj_scale", (slice(None), slice(None), slice(s0, s1)))
    shared_up = _slice(wm, path, f"{p}.shared_up_proj", (slice(None), sh))
    shared_down = _slice(wm, path, f"{p}.shared_down_proj", (sh, slice(None)))
    return {
        "gate_kernel": _get(wm, path, f"{p}.gate_kernel"),
        "router_bias": _get(wm, path, f"{p}.router_bias"),
        "up_proj": up, "up_proj_scale": up_s,
        "down_proj": down, "down_proj_scale": down_s,
        "expert_output_norm_scale": _get(wm, path, f"{p}.expert_output_norm.scale"),
        "shared_up_proj": shared_up,
        "shared_down_proj": shared_down,
        "shared_norm": _get(wm, path, f"{p}.shared_expert_output_norm.scale"),
    }


def load_dense_rank(wm: dict, path: str, cfg: ErgoConfig, layer: int, rank: int) -> dict:
    p = f"layers.{layer}.feed_forward"
    i_sh = cfg.first_dense_intermediate_size // 64       # 512
    r0, r1 = rank * i_sh, (rank + 1) * i_sh
    up = _slice(wm, path, f"{p}.up.weight", (slice(r0, r1), slice(None)))
    down = _slice(wm, path, f"{p}.down.weight", (slice(None), slice(r0, r1)))
    return {"up": up, "down": down}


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
