"""Lazy mmap TP=N weight loader and HBM footprint model for Amazon-FMR/Ergo."""

from __future__ import annotations

import glob
import os

import torch
from safetensors import safe_open

from ..kernels.ergo_moe_mxfp4 import pack_rank_mxfp4_weights_v2
from .ergo import MXFP4_BLOCK, ErgoConfig

# Checkpoint tensor names whose attribute path differs in trnrt.models.ergo.
_CKPT_TO_MODULE = {
    "feed_forward.expert_output_norm.scale": "feed_forward.expert_output_norm_scale",
    "feed_forward.shared_expert_output_norm.scale": "feed_forward.shared_norm.weight",
}
_MODULE_TO_CKPT = {v: k for k, v in _CKPT_TO_MODULE.items()}


def module_path(ckpt_name: str) -> str:
    """Map a checkpoint tensor name to its module attribute path."""
    for ckpt_suffix, mod_suffix in _CKPT_TO_MODULE.items():
        if ckpt_name.endswith(ckpt_suffix):
            return ckpt_name[: -len(ckpt_suffix)] + mod_suffix
    return ckpt_name


def ckpt_name(mod_path: str) -> str:
    """Map a module attribute path back to the safetensors checkpoint tensor name."""
    for mod_suffix, ckpt_suffix in _MODULE_TO_CKPT.items():
        if mod_path.endswith(mod_suffix):
            return mod_path[: -len(mod_suffix)] + ckpt_suffix
    return mod_path


class ErgoCheckpoint:
    """Lazy safetensors mmap reader over an Amazon-FMR/Ergo checkpoint directory."""

    def __init__(self, path: str) -> None:
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {path}")
        self._handles = [safe_open(fn, framework="pt", device="cpu") for fn in files]
        self._where = {name: handle for handle in self._handles for name in handle.keys()}

    def keys(self) -> set[str]:
        return set(self._where)

    def __contains__(self, name: str) -> bool:
        return name in self._where

    def shape(self, name: str) -> list[int]:
        if name not in self._where:
            raise KeyError(name)
        return list(self._where[name].get_slice(name).get_shape())

    def dtype(self, name: str) -> str:
        if name not in self._where:
            raise KeyError(name)
        return str(self._where[name].get_slice(name).get_dtype())

    def get(self, name: str) -> torch.Tensor:
        if name not in self._where:
            raise KeyError(name)
        return self._where[name].get_tensor(name)

    def slice(self, name: str, index: tuple[slice, ...]) -> torch.Tensor:
        """Read a lazy sub-tensor via safetensors get_slice."""
        if name not in self._where:
            raise KeyError(name)
        return self._where[name].get_slice(name)[index]


def _validate_tp(cfg: ErgoConfig, tp: int, rank: int) -> None:
    if tp < 1:
        raise ValueError(f"tp must be positive, got {tp}")
    if not 0 <= rank < tp:
        raise ValueError(f"rank must be in 0..{tp - 1}, got {rank}")
    if cfg.num_attention_heads % tp != 0:
        raise ValueError(f"num_attention_heads={cfg.num_attention_heads} not divisible by tp={tp}")
    if tp % cfg.num_key_value_heads != 0 and cfg.num_key_value_heads % tp != 0:
        raise ValueError(f"Incompatible num_key_value_heads={cfg.num_key_value_heads} for tp={tp}")
    for dim_name, dim_val in (
        ("moe_intermediate_size", cfg.moe_intermediate_size),
        ("shared_intermediate_size", cfg.shared_intermediate_size),
        ("first_dense_intermediate_size", cfg.first_dense_intermediate_size),
    ):
        if dim_val % tp != 0:
            raise ValueError(f"{dim_name}={dim_val} not divisible by tp={tp}")
    i_r = cfg.moe_intermediate_size // tp
    if i_r % MXFP4_BLOCK != 0:
        raise ValueError(f"Per-rank MoE intermediate {i_r} must be a multiple of MXFP4_BLOCK={MXFP4_BLOCK}")


def load_top_level_shard(
    ck: ErgoCheckpoint,
    cfg: ErgoConfig,
    rank: int = 0,
    tp: int = 64,
    *,
    vocab_parallel: bool = False,
) -> dict[str, torch.Tensor]:
    """Load embeddings (F32), final norm (F32), and untied output head (BF16)."""
    _validate_tp(cfg, tp, rank)
    v = cfg.vocab_size
    rows = -(-v // tp) if vocab_parallel else v
    start = rank * rows if vocab_parallel else 0
    stop = min(start + rows, v)
    sl = (slice(start, stop), slice(None))
    emb = ck.slice("tok_embeddings.weight", sl).contiguous()
    out = ck.slice("output.weight", sl).contiguous()
    if vocab_parallel and (stop - start) < rows:
        emb = torch.cat((emb, torch.zeros(rows - (stop - start), cfg.hidden_size, dtype=emb.dtype)), dim=0)
        out = torch.cat((out, torch.zeros(rows - (stop - start), cfg.hidden_size, dtype=out.dtype)), dim=0)
    return {
        "tok_embeddings": emb.float(),
        "norm": ck.get("norm.weight").float().contiguous(),
        "output": out.to(torch.bfloat16),
        "vocab_start": start,
        "vocab_end": stop,
    }


def _load_attention_shard(
    ck: ErgoCheckpoint, prefix: str, cfg: ErgoConfig, rank: int, tp: int
) -> dict[str, torch.Tensor]:
    d = cfg.head_dim
    qh_r = cfg.num_attention_heads // tp
    qw = cfg.num_attention_heads * d
    kw = cfg.num_key_value_heads * d
    q0, q1 = rank * qh_r * d, (rank + 1) * qh_r * d
    if tp >= cfg.num_key_value_heads:
        kvh_r = 1
        kv_idx = rank // (tp // cfg.num_key_value_heads)
    else:
        kvh_r = cfg.num_key_value_heads // tp
        kv_idx = rank * kvh_r
    k0, k1 = qw + kv_idx * d, qw + (kv_idx + kvh_r) * d
    v0, v1 = qw + kw + kv_idx * d, qw + kw + (kv_idx + kvh_r) * d
    wqkv_name = prefix + "attention.wqkv.weight"
    wo_name = prefix + "attention.wo.weight"
    wqkv_shape = ck.shape(wqkv_name)
    wo_shape = ck.shape(wo_name)
    if wqkv_shape != [qw + 2 * kw, cfg.hidden_size]:
        raise ValueError(f"Unexpected {wqkv_name} shape {wqkv_shape}")
    if wo_shape != [cfg.hidden_size, qw]:
        raise ValueError(f"Unexpected {wo_name} shape {wo_shape}")
    q = ck.slice(wqkv_name, (slice(q0, q1), slice(None)))
    k = ck.slice(wqkv_name, (slice(k0, k1), slice(None)))
    v = ck.slice(wqkv_name, (slice(v0, v1), slice(None)))
    return {
        "wqkv": torch.cat((q, k, v), dim=0).to(torch.bfloat16).contiguous(),
        "wo": ck.slice(wo_name, (slice(None), slice(q0, q1))).to(torch.bfloat16).contiguous(),
        "q_norm": ck.get(prefix + "attention.q_norm.weight").float().contiguous(),
        "k_norm": ck.get(prefix + "attention.k_norm.weight").float().contiguous(),
    }


def _load_moe_shard(
    ck: ErgoCheckpoint,
    prefix: str,
    cfg: ErgoConfig,
    rank: int,
    tp: int,
    *,
    pack_v2: bool,
    drop_raw_mxfp4: bool = False,
) -> dict[str, torch.Tensor]:
    p = prefix + "feed_forward."
    gk = ck.get(p + "gate_kernel").contiguous()
    sh_up_full_shape = ck.shape(p + "shared_up_proj")
    sh_dn_full_shape = ck.shape(p + "shared_down_proj")
    if gk.shape != (cfg.hidden_size, cfg.num_experts):
        raise ValueError(f"Unexpected {p}gate_kernel shape {tuple(gk.shape)}")
    if sh_up_full_shape != [cfg.hidden_size, cfg.shared_intermediate_size]:
        raise ValueError(f"Unexpected {p}shared_up_proj shape {sh_up_full_shape}")
    if sh_dn_full_shape != [cfg.shared_intermediate_size, cfg.hidden_size]:
        raise ValueError(f"Unexpected {p}shared_down_proj shape {sh_dn_full_shape}")

    i_r = cfg.moe_intermediate_size // tp
    r0, r1 = rank * i_r, (rank + 1) * i_r
    b0, b1 = r0 // 2, r1 // 2
    s0, s1 = r0 // MXFP4_BLOCK, r1 // MXFP4_BLOCK
    sh_r = cfg.shared_intermediate_size // tp
    sh0, sh1 = rank * sh_r, (rank + 1) * sh_r

    out: dict[str, torch.Tensor] = {
        "gate_kernel": gk,
        "router_bias": ck.get(p + "router_bias").float().contiguous(),
        "up_proj": ck.slice(p + "up_proj", (slice(None), slice(r0, r1), slice(None))).contiguous(),
        "up_proj_scale": ck.slice(p + "up_proj_scale", (slice(None), slice(r0, r1), slice(None))).contiguous(),
        "down_proj": ck.slice(p + "down_proj", (slice(None), slice(None), slice(b0, b1))).contiguous(),
        "down_proj_scale": ck.slice(p + "down_proj_scale", (slice(None), slice(None), slice(s0, s1))).contiguous(),
        "expert_output_norm_scale": ck.get(p + "expert_output_norm.scale").float().contiguous(),
        "shared_up_proj": ck.slice(p + "shared_up_proj", (slice(None), slice(sh0, sh1)))
        .to(torch.bfloat16)
        .contiguous(),
        "shared_down_proj": ck.slice(p + "shared_down_proj", (slice(sh0, sh1), slice(None)))
        .to(torch.bfloat16)
        .contiguous(),
        "shared_norm": ck.get(p + "shared_expert_output_norm.scale").float().contiguous(),
    }
    if pack_v2:
        packed = pack_rank_mxfp4_weights_v2(out, return_stats=True)
        out["blob_u8"] = packed["blob_u8"]
        out["exact_tiles"] = packed["exact_tiles"]
        if drop_raw_mxfp4:
            for k in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
                out.pop(k, None)
    return out


def load_layer_shard(
    ck: ErgoCheckpoint,
    cfg: ErgoConfig,
    layer_idx: int,
    rank: int = 0,
    tp: int = 64,
    *,
    pack_v2: bool = False,
    drop_raw_mxfp4: bool = False,
) -> dict[str, torch.Tensor]:
    """Load one decoder layer's per-rank shard via lazy mmap slices."""
    _validate_tp(cfg, tp, rank)
    prefix = f"layers.{layer_idx}."
    out: dict[str, torch.Tensor] = {
        "attention_norm": ck.get(prefix + "attention_norm.weight").float().contiguous(),
        "post_attention_norm": ck.get(prefix + "post_attention_norm.weight").float().contiguous(),
        "post_attention_residual_scale": ck.get(prefix + "post_attention_residual.scale").float().contiguous(),
        "ffn_norm": ck.get(prefix + "ffn_norm.weight").float().contiguous(),
        "post_ffn_norm": ck.get(prefix + "post_ffn_norm.weight").float().contiguous(),
        "post_ffn_residual_scale": ck.get(prefix + "post_ffn_residual.scale").float().contiguous(),
    }
    out.update(_load_attention_shard(ck, prefix, cfg, rank, tp))
    if cfg.is_moe_layer(layer_idx):
        out.update(_load_moe_shard(ck, prefix, cfg, rank, tp, pack_v2=pack_v2, drop_raw_mxfp4=drop_raw_mxfp4))
    else:
        i_r = cfg.first_dense_intermediate_size // tp
        r0, r1 = rank * i_r, (rank + 1) * i_r
        out["dense_up"] = (
            ck.slice(prefix + "feed_forward.up.weight", (slice(r0, r1), slice(None))).to(torch.bfloat16).contiguous()
        )
        out["dense_down"] = (
            ck.slice(prefix + "feed_forward.down.weight", (slice(None), slice(r0, r1))).to(torch.bfloat16).contiguous()
        )
    return out


def project_ergo_hbm_gib(
    cfg: ErgoConfig,
    *,
    tp: int = 64,
    batch_seqs: int = 16,
    ctx_len: int = 8192,
    kv_bytes: int = 2,
    vocab_parallel: bool = True,
) -> dict[str, float]:
    """Audit per-core HBM weight + KV footprint against 24.0 GiB NeuronCore HBM."""
    h = cfg.hidden_size
    n_moe = cfg.num_hidden_layers - cfg.num_dense_blocks
    f_cols = h + 4 * (h // 128)
    blob_bytes_per_layer = cfg.num_experts * 128 * f_cols
    expert_norm_bytes_per_layer = cfg.num_experts * h * 4

    v_rows = cfg.vocab_size // tp if vocab_parallel else cfg.vocab_size
    embed_bytes = v_rows * h * 4
    lm_head_bytes = v_rows * h * 2
    final_norm_bytes = h * 4

    qh_r = cfg.num_attention_heads // tp
    kvh_r = max(1, cfg.num_key_value_heads // tp) if tp < cfg.num_key_value_heads else 1
    attn_bytes_per_layer = (
        (qh_r + 2 * kvh_r) * cfg.head_dim * h + h * (qh_r * cfg.head_dim)
    ) * 2 + 2 * cfg.head_dim * 4
    norms_bytes_per_layer = 6 * h * 4
    dense_bytes = cfg.num_dense_blocks * (
        2 * h * (cfg.first_dense_intermediate_size // tp) * 2 + attn_bytes_per_layer + norms_bytes_per_layer
    )
    moe_other_per_layer = (
        attn_bytes_per_layer
        + norms_bytes_per_layer
        + h * cfg.num_experts * 2
        + cfg.num_experts * 4
        + 2 * h * (cfg.shared_intermediate_size // tp) * 2
        + h * 4
    )
    other_bytes = embed_bytes + lm_head_bytes + final_norm_bytes + dense_bytes + n_moe * moe_other_per_layer
    routed_bytes = n_moe * blob_bytes_per_layer
    exp_norm_bytes = n_moe * expert_norm_bytes_per_layer
    total_w_bytes = routed_bytes + exp_norm_bytes + other_bytes

    n_global = cfg.num_hidden_layers // cfg.global_attention_every_n_layers
    n_local = cfg.num_hidden_layers - n_global
    local_len = min(ctx_len, cfg.local_attention_window)
    kv_local_bytes = batch_seqs * n_local * 2 * kvh_r * local_len * cfg.head_dim * kv_bytes
    kv_global_bytes = batch_seqs * n_global * 2 * kvh_r * ctx_len * cfg.head_dim * kv_bytes
    kv_total_bytes = kv_local_bytes + kv_global_bytes

    gib = 1024**3
    weights_gib = total_w_bytes / gib
    kv_gib = kv_total_bytes / gib
    return {
        "routed_moe_v2_gib": round(routed_bytes / gib, 3),
        "expert_norm_f32_gib": round(exp_norm_bytes / gib, 3),
        "other_weights_gib": round(other_bytes / gib, 3),
        "weights_total_gib": round(weights_gib, 3),
        "kv_local_gib": round(kv_local_bytes / gib, 3),
        "kv_global_gib": round(kv_global_bytes / gib, 3),
        "kv_total_gib": round(kv_gib, 3),
        "headroom_gib": round(24.0 - weights_gib - kv_gib, 3),
    }


def compute_rank_weight_bytes(top_level: dict[str, object], layer_shards: list[dict[str, torch.Tensor]]) -> int:
    """Sum exact per-rank model weight bytes across top-level and layer shards."""
    total = 0
    for k, v in top_level.items():
        if isinstance(v, torch.Tensor) and k != "exact_tiles":
            total += v.numel() * v.element_size()
    for sh in layer_shards:
        for k, v in sh.items():
            if isinstance(v, torch.Tensor) and k != "exact_tiles":
                total += v.numel() * v.element_size()
    return total


def assert_rank_weight_budget(
    top_level: dict[str, object],
    layer_shards: list[dict[str, torch.Tensor]],
    *,
    max_gib: float = 18.5,
) -> float:
    """Raise MemoryError if per-rank weight bytes meet or exceed max_gib (guards 24 GiB HBM headroom)."""
    weight_gib = compute_rank_weight_bytes(top_level, layer_shards) / (1024**3)
    if weight_gib >= max_gib:
        raise MemoryError(
            f"Per-rank Ergo weight footprint {weight_gib:.3f} GiB >= {max_gib:.3f} GiB budget "
            "(ensure vocab_parallel=True and drop_raw_mxfp4=True)"
        )
    return weight_gib
