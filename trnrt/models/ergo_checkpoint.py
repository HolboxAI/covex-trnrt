"""Load Amazon-FMR/Ergo's packed-MXFP4 safetensors checkpoint into per-rank TP shards.

The released checkpoint (``source_tp_size: 1``) is unsharded, so every rank reads only its own
rows/columns of each weight through ``safetensors`` mmap slices: host memory per rank is its shard,
not the 626 GB model. Two checkpoint names differ from the module attribute paths in
``trnrt.models.ergo`` (the per-expert and shared expert output-norm scales), and the MoE/shared
tensors carry no ``.weight`` suffix, so the name map below is the single source of truth for both.
"""

from __future__ import annotations

import glob
import os

import torch
from safetensors import safe_open

from .ergo import ErgoConfig

# Checkpoint tensor name -> module attribute path. Only the two norm scales differ; every other
# name is identical (the MoE/shared tensors have no ".weight" suffix in either).
_CKPT_TO_MODULE = {
    "feed_forward.expert_output_norm.scale": "feed_forward.expert_output_norm_scale",
    "feed_forward.shared_expert_output_norm.scale": "feed_forward.shared_norm.weight",
}
_MODULE_TO_CKPT = {v: k for k, v in _CKPT_TO_MODULE.items()}


def module_path(ckpt_name: str) -> str:
    """Map a checkpoint tensor name to the module attribute path.

    Suffix-based so it works on both block-local names and full ``layers.{i}.`` paths.
    """
    for ckpt_suffix, module_suffix in _CKPT_TO_MODULE.items():
        if ckpt_name.endswith(ckpt_suffix):
            return ckpt_name[: -len(ckpt_suffix)] + module_suffix
    return ckpt_name


def ckpt_name(module_path: str) -> str:
    """Map a module attribute path to the checkpoint tensor name (inverse of ``module_path``)."""
    for module_suffix, ckpt_suffix in _MODULE_TO_CKPT.items():
        if module_path.endswith(module_suffix):
            return module_path[: -len(module_suffix)] + ckpt_suffix
    return module_path


class ErgoCheckpoint:
    """Lazy mmap view of a directory of Ergo safetensors shards."""

    def __init__(self, path: str):
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        self._handles = [safe_open(fn, framework="pt") for fn in files]
        self._where = {name: h for h in self._handles for name in h.keys()}

    def keys(self) -> set[str]:
        return set(self._where)

    def __contains__(self, name: str) -> bool:
        return name in self._where

    def shape(self, name: str) -> list[int]:
        return list(self._where[name].get_slice(name).get_shape())

    def get(self, name: str) -> torch.Tensor:
        if name not in self._where:
            raise KeyError(name)
        return self._where[name].get_tensor(name)

    def slice(self, name: str, index) -> torch.Tensor:
        """Read a lazy sub-tensor via ``get_slice`` (mmap); ``index`` is any tuple of slices."""
        if name not in self._where:
            raise KeyError(name)
        return self._where[name].get_slice(name)[index]


def _attention_shard(ck: ErgoCheckpoint, prefix: str, cfg: ErgoConfig, rank: int, tp: int) -> dict[str, torch.Tensor]:
    """One rank's attention weights, matching ``ErgoAttention.shard_weights_tp64``."""
    if cfg.num_key_value_heads == 0 or tp % cfg.num_key_value_heads != 0:
        raise ValueError(f"tp={tp} must be a multiple of num_key_value_heads={cfg.num_key_value_heads}")
    d = cfg.head_dim
    qw = cfg.num_attention_heads * d
    kw = cfg.num_key_value_heads * d
    kv_idx = rank // (tp // cfg.num_key_value_heads)
    wqkv = prefix + "attention.wqkv.weight"
    q = ck.slice(wqkv, (slice(rank * d, (rank + 1) * d),))
    k = ck.slice(wqkv, (slice(qw + kv_idx * d, qw + (kv_idx + 1) * d),))
    v = ck.slice(wqkv, (slice(qw + kw + kv_idx * d, qw + kw + (kv_idx + 1) * d),))
    return {
        "wqkv": torch.cat((q, k, v), dim=0).contiguous(),
        "wo": ck.slice(prefix + "attention.wo.weight", (slice(None), slice(rank * d, (rank + 1) * d))).contiguous(),
        "q_norm": ck.get(prefix + "attention.q_norm.weight").float().contiguous(),
        "k_norm": ck.get(prefix + "attention.k_norm.weight").float().contiguous(),
    }


def _moe_shard(ck: ErgoCheckpoint, prefix: str, cfg: ErgoConfig, rank: int, tp: int) -> dict[str, torch.Tensor]:
    """One rank's MoE weights, matching ``ErgoMoELayer.shard_weights_tp64``.

    The intermediate size is sharded (``Is = moe_intermediate_size / tp``); the packed hidden
    dimension and its E8M0 block scales stay whole because the hidden dim is reduced across ranks.
    """
    i_r = cfg.moe_intermediate_size // tp
    r0, r1 = rank * i_r, (rank + 1) * i_r
    b0, b1 = r0 // 2, r1 // 2  # packed I//2 nibbles
    s0, s1 = r0 // 32, r1 // 32  # E8M0 blocks over I (block width 32)
    sh = cfg.shared_intermediate_size // tp
    sh0, sh1 = rank * sh, (rank + 1) * sh
    return {
        "gate_kernel": ck.get(prefix + "feed_forward.gate_kernel").contiguous(),
        "router_bias": ck.get(prefix + "feed_forward.router_bias").contiguous(),
        "up_proj": ck.slice(prefix + "feed_forward.up_proj", (slice(None), slice(r0, r1), slice(None))).contiguous(),
        "up_proj_scale": ck.slice(
            prefix + "feed_forward.up_proj_scale", (slice(None), slice(r0, r1), slice(None))
        ).contiguous(),
        "down_proj": ck.slice(
            prefix + "feed_forward.down_proj", (slice(None), slice(None), slice(b0, b1))
        ).contiguous(),
        "down_proj_scale": ck.slice(
            prefix + "feed_forward.down_proj_scale", (slice(None), slice(None), slice(s0, s1))
        ).contiguous(),
        "expert_output_norm_scale": ck.get(prefix + "feed_forward.expert_output_norm.scale").contiguous(),
        "shared_up_proj": ck.slice(prefix + "feed_forward.shared_up_proj", (slice(None), slice(sh0, sh1))).contiguous(),
        "shared_down_proj": ck.slice(
            prefix + "feed_forward.shared_down_proj", (slice(sh0, sh1), slice(None))
        ).contiguous(),
        "shared_norm": ck.get(prefix + "feed_forward.shared_expert_output_norm.scale").contiguous(),
    }


def load_block_shard(
    ck: ErgoCheckpoint, cfg: ErgoConfig, rank: int, tp: int, layer_idx: int
) -> dict[str, torch.Tensor]:
    """Load one decoder block's per-rank shard, keyed by the module attribute paths of
    ``ErgoAttention`` / ``ErgoDenseFFN`` / ``ErgoMoELayer``."""
    prefix = f"layers.{layer_idx}."
    out: dict[str, torch.Tensor] = {}
    for name, tensor in _attention_shard(ck, prefix, cfg, rank, tp).items():
        out[f"attention.{name}"] = tensor
    out["attention_norm.weight"] = ck.get(prefix + "attention_norm.weight").contiguous()
    out["post_attention_norm.weight"] = ck.get(prefix + "post_attention_norm.weight").contiguous()
    out["post_attention_residual.scale"] = ck.get(prefix + "post_attention_residual.scale").contiguous()
    out["ffn_norm.weight"] = ck.get(prefix + "ffn_norm.weight").contiguous()
    out["post_ffn_norm.weight"] = ck.get(prefix + "post_ffn_norm.weight").contiguous()
    out["post_ffn_residual.scale"] = ck.get(prefix + "post_ffn_residual.scale").contiguous()
    if cfg.is_moe_layer(layer_idx):
        for name, tensor in _moe_shard(ck, prefix, cfg, rank, tp).items():
            out[f"feed_forward.{name}"] = tensor
    else:
        # Layer 0 dense FFN shards its intermediate across ranks (up rows, down cols).
        i = cfg.first_dense_intermediate_size // tp
        out["feed_forward.up.weight"] = ck.slice(
            prefix + "feed_forward.up.weight", (slice(rank * i, (rank + 1) * i), slice(None))
        ).contiguous()
        out["feed_forward.down.weight"] = ck.slice(
            prefix + "feed_forward.down.weight", (slice(None), slice(rank * i, (rank + 1) * i))
        ).contiguous()
    return out


def load_unsharded(ck: ErgoCheckpoint) -> dict[str, torch.Tensor]:
    """Load the whole checkpoint as an unsharded module state dict, applying the name renames."""
    return {module_path(name): ck.get(name) for name in ck.keys()}
