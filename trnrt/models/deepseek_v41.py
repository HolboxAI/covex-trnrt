"""DeepSeek-V4.1-Flash (`DeepseekV41ForCausalLM`): the model's configuration, the arithmetic of its small pieces, and
the family hooks of models/families.py.

The model is a 40-layer decoder whose residual stream is `hc_mult` parallel copies (manifold-constrained
hyper-connections), with attention over a sliding window of raw keys plus compressed keys chosen by an indexer, a
sqrt-softplus-routed MoE with one shared expert, and, at a few layers, n-gram embedding tables (Engram). DeepSeek's
released inference code (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, revision
2cba9e42aa026125f3ed06c6d98c1db82f7ca027, MIT) is the reference this module follows; transformers 5.17.0 has no
implementation of it.

Modules: this one (config, mHC, router, SwiGLU), dsv41_attn (compression, indexer, sparse attention), dsv41_engram (the
n-gram tables) and dsv41_model (layers and the decoder).

`V41Spec` spells its fields as the reference's `ModelArgs` does, so a parsed config can be compared with the reference
key by key. `config_from_hf` reads the Hugging Face config.json, whose keys are spelled differently (`_HF_TO_REF`).

Three choices to know before editing:

- The mHC "shift". Each sublayer computes `pre`, `post` and `comb` from the streams, but the `pre` it computes is used
  by the NEXT sublayer: attention collapses the streams with the previous sublayer's `pre`, the FFN with this layer's
  attention `pre`, and the first attention with the one-hot [1, 0, ..]. The unshifted form runs, gives finite logits and
  is wrong. Its effect is small where `comb` is close to the identity, as the released prior is (the tests plant the
  defect in a random fp32 model, where it is large, and show it by comparison with the reference), so `pre_mix` is a
  required argument everywhere it appears.
- `hc_pre_logit` / `hc_pre_from_logit`: the quantity carried from one sublayer to the next is `pre`'s argument before
  its sigmoid, and the consumer applies the sigmoid. The arithmetic is unchanged; it keeps a sigmoid output from being
  what crosses a graph boundary when a model is split into separately compiled graphs.
- The router (`route`) is separate from the experts, so the expert backend can change without touching it.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

from .config import AttnSpec, ModelConfig
from .dsv41_mxfp4 import quant_from_hf

ARCHITECTURES = ("DeepseekV41ForCausalLM",)


# ---------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class V41Spec:
    """The model's geometry, in the reference `ModelArgs`' spelling.

    No field has a default: a default equal to the released value would be indistinguishable from reading it, and a
    changed config would be silently mis-parsed.
    """

    # what ModelConfig also carries
    dim: int
    n_layers: int
    n_heads: int
    vocab_size: int
    moe_inter_dim: int
    n_routed_experts: int
    n_activated_experts: int
    n_shared_experts: int
    norm_topk_prob: bool
    score_func: str
    # attention
    head_dim: int  # the cached latent is this wide and is both key and value
    rope_head_dim: int  # the LAST dims of a head, rotated as interleaved (re, im) pairs
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    window_size: int
    # compression and indexing
    compress_ratios: tuple[int, ...]  # per layer; 0 = window only
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    # RoPE
    rope_theta: float
    compress_rope_theta: float
    rope_factor: float
    original_seq_len: int
    beta_fast: float
    beta_slow: float
    # hyper-connections
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    # Engram
    engram_layer_ids: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_id: int
    engram_compressed_vocab_size: int
    # the checkpoint's draft-head ("dspark") fields: parsed so that the config is complete, not used by the decoder
    dspark_block_size: int
    dspark_noise_token_id: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    dspark_n_activated_experts: int
    dspark_n_routed_experts: int
    # The router temperature. Absent from the released config.json (the reference's default is 1.0, which makes the
    # division an identity), so it is implemented and tested with other values.
    gate_temp: float
    # misc
    norm_eps: float
    swiglu_limit: float
    route_scale: float
    n_mtp_layers: int

    def ratio(self, layer: int) -> int:
        return self.compress_ratios[layer]

    def kind(self, layer: int) -> str:
        """What the layer is, derived from the config: "W" window only (ratio 0); "S2" / "S1" a layer that compresses
        its own keys at ratio 2 / 1 (a key source); "I1" a reader that runs its own indexer; "R2" / "R1" a reader of a
        source of ratio 2 / 1. Layers of one kind run the same arithmetic."""
        r = self.ratio(layer)
        is_kv_src = layer in self.kv_source_layers
        is_idx_src = layer in self.index_source_layers
        if r == 0:
            return "W"
        if is_kv_src and r == 2:
            return "S2"
        if is_kv_src and r == 1:
            return "S1"
        if is_idx_src:
            return "I1"
        return "R2" if r == 2 else "R1"


@dataclass(frozen=True, kw_only=True)
class DeepseekV41Config(ModelConfig):
    """ModelConfig plus what only this model has: its spec and the checkpoint's expert storage dtype."""

    v41: V41Spec
    expert_dtype: str | None = None  # quantization_config.expert_dtype: "fp4" in the release

    def truncated(self, n: int) -> DeepseekV41Config:
        """The first n layers only (debugging a large checkpoint layer by layer): the spec is cut too."""
        cut = super().truncated(n)
        return dataclasses.replace(cut, v41=dataclasses.replace(self.v41, n_layers=n))

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        """Paged-cache bytes per token on one rank (see kv_elements_per_token)."""
        return kv_elements_per_token(self.v41) * torch.finfo(dtype).bits // 8


# HF config.json (text_config) key -> the reference's ModelArgs field.
_HF_TO_REF = {
    "vocab_size": "vocab_size",
    "hidden_size": "dim",
    "moe_intermediate_size": "moe_inter_dim",
    "num_hidden_layers": "n_layers",
    "num_nextn_predict_layers": "n_mtp_layers",
    "num_attention_heads": "n_heads",
    "n_routed_experts": "n_routed_experts",
    "n_shared_experts": "n_shared_experts",
    "num_experts_per_tok": "n_activated_experts",
    "scoring_func": "score_func",
    "norm_topk_prob": "norm_topk_prob",
    "routed_scaling_factor": "route_scale",
    "swiglu_limit": "swiglu_limit",
    "q_lora_rank": "q_lora_rank",
    "head_dim": "head_dim",
    "qk_rope_head_dim": "rope_head_dim",
    "rms_norm_eps": "norm_eps",
    "o_groups": "o_groups",
    "o_lora_rank": "o_lora_rank",
    "sliding_window": "window_size",
    "compress_ratios": "compress_ratios",
    "kv_source_layer_ids": "kv_source_layers",
    "index_source_layer_ids": "index_source_layers",
    "compress_rope_theta": "compress_rope_theta",
    "rope_theta": "rope_theta",
    "index_n_heads": "index_n_heads",
    "index_head_dim": "index_head_dim",
    "index_topk": "index_topk",
    "candidate_source_layer_id": "candidate_source_layer",
    "candidate_topk_blocks": "candidate_topk_blocks",
    "candidate_block_size": "candidate_block_size",
    "hc_mult": "hc_mult",
    "hc_sinkhorn_iters": "hc_sinkhorn_iters",
    "hc_eps": "hc_eps",
    "engram_layer_ids": "engram_layer_ids",
    "engram_num_embeddings": "engram_num_embeddings",
    "engram_max_ngram_size": "engram_max_ngram_size",
    "engram_vocab_size": "engram_vocab_size",
    "engram_n_heads": "engram_n_heads",
    "engram_head_dim": "engram_head_dim",
    "engram_pad_token_id": "engram_pad_id",
    "engram_compressed_vocab_size": "engram_compressed_vocab_size",
    "dspark_block_size": "dspark_block_size",
    "dspark_noise_token_id": "dspark_noise_token_id",
    "dspark_target_layer_ids": "dspark_target_layer_ids",
    "dspark_markov_rank": "dspark_markov_rank",
    "dspark_n_routed_experts": "dspark_n_routed_experts",
    "dspark_num_experts_per_tok": "dspark_n_activated_experts",
}
# rope_scaling key -> the reference's ModelArgs field
_ROPE_TO_REF = {
    "factor": "rope_factor",
    "original_max_position_embeddings": "original_seq_len",
    "beta_fast": "beta_fast",
    "beta_slow": "beta_slow",
}


def _need(t: dict, key: str):
    v = t.get(key)
    if v is None:
        raise ValueError(f"DeepSeek-V4.1 text_config is missing {key!r}")
    return tuple(v) if isinstance(v, list) else v


def config_from_hf(cls, c: dict, eos_ids: tuple[int, ...]) -> DeepseekV41Config:
    """The configuration of a config.json already read (models/families.py's hook; `cls` is ModelConfig).

    Refuses what the model does not implement rather than approximating it: another RoPE scaling, scoring function,
    expert-selection method, activation or number of KV heads, and a compress_ratios list of the wrong length."""
    t = c.get("text_config") or c
    ref = {r: _need(t, h) for h, r in _HF_TO_REF.items()}

    rope = dict(t.get("rope_scaling") or t.get("rope_parameters") or {})
    if rope.get("rope_type", rope.get("type")) != "yarn":
        raise NotImplementedError(f"rope_scaling {rope!r}: only YaRN is implemented")
    for h, r in _ROPE_TO_REF.items():
        if rope.get(h) is None:
            raise ValueError(f"rope_scaling is missing {h!r}")
        ref[r] = rope[h]

    if ref["score_func"] != "sqrtsoftplus":
        raise NotImplementedError(f"scoring_func={ref['score_func']!r}")
    if t.get("topk_method") not in (None, "noaux_tc"):
        raise NotImplementedError(f"topk_method={t.get('topk_method')!r}")
    if t.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"hidden_act={t.get('hidden_act')!r}")
    if t.get("num_key_value_heads") not in (None, 1):
        raise NotImplementedError("DeepSeek-V4.1 attention is MQA with one KV head")
    n, nm = ref["n_layers"], ref["n_mtp_layers"]
    if len(ref["compress_ratios"]) != n + nm:
        raise ValueError(
            f"compress_ratios has {len(ref['compress_ratios'])} entries, expected n_layers + n_mtp_layers = {n + nm}"
        )

    ref["gate_temp"] = float(t.get("gate_temp", 1.0))
    if not (math.isfinite(ref["gate_temp"]) and ref["gate_temp"] > 0):
        raise ValueError(f"gate_temp={ref['gate_temp']}: the router temperature must be finite and positive")
    ref["norm_topk_prob"] = bool(ref["norm_topk_prob"])
    v41 = V41Spec(**{f.name: ref[f.name] for f in fields(V41Spec)})

    # One latent "head" of head_dim whose cached value is both key and value, so there is no kv_b / o_proj of the usual
    # kind. Layers that compress rotate at compress_rope_theta, the others at rope_theta (see dsv41_model).
    specs = tuple(
        AttnSpec(
            ref["n_heads"],
            1,
            ref["head_dim"],
            ref["head_dim"],
            ref["rope_head_dim"],
            ref["compress_rope_theta"] if v41.ratio(i) else ref["rope_theta"],
        )
        for i in range(n)
    )
    experts = ref["n_routed_experts"] or 0
    # DeepSeek's scheme (32 x 32 FP8 blocks with power-of-two scales, MXFP4 routed experts) is read by dsv41_ckpt, which
    # dequantizes at load: ModelConfig._quant would take it for ordinary 128 x 128 block FP8, so it is not called and
    # the generic quant_* fields stay at their defaults (nothing stays FP8 on the device).
    quant = quant_from_hf(c)
    return DeepseekV41Config(
        architecture=c["architectures"][0],
        vocab_size=ref["vocab_size"],
        hidden_size=ref["dim"],
        intermediate_size=ref["moe_inter_dim"],
        num_layers=n,
        num_heads=ref["n_heads"],
        num_kv_heads=1,
        head_dim=ref["head_dim"],
        rms_norm_eps=ref["norm_eps"],
        rope_theta=ref["rope_theta"],
        max_position_embeddings=t.get("max_position_embeddings", 1048576),
        tie_word_embeddings=bool(t.get("tie_word_embeddings", False)),
        eos_token_ids=eos_ids,
        num_experts=experts,
        num_experts_per_tok=ref["n_activated_experts"],
        moe_intermediate_size=ref["moe_inter_dim"],
        norm_topk_prob=bool(ref["norm_topk_prob"]),
        moe_layers=tuple(range(n)) if experts else (),
        attn_layers=specs,
        router_scoring="sqrtsoftplus",
        router_bias=bool(experts),
        routed_scaling_factor=float(ref["route_scale"]),
        n_shared_experts=ref["n_shared_experts"] if experts else 0,
        v41=v41,
        expert_dtype=quant.expert_dtype if quant else None,
    )


def load_model(path, cfg, dtype, device, max_positions, **kw):
    """models/families.py's loader hook: the engine's model of this family (dsv41_engine), filled from the checkpoint at
    `path` through dsv41_ckpt. Imported here, not at module import: the engine adapter pulls in the engine's sampler."""
    from . import dsv41_engine

    return dsv41_engine.load(path, cfg, dtype, device, max_positions, **kw)


def kv_elements_per_token(v: V41Spec, n_layers: int | None = None) -> int:
    """Paged-cache elements per token on one rank. Each layer that compresses its own keys (a key source) of ratio r
    stores head_dim / r latent elements and index_head_dim / r index-key elements per token slot; the window ring and
    the compressor's open group are per-sequence state rows, not pages. The released config: 3 x (256 + 64) + (512 +
    128) = 1,600 elements per token. (A key and a value per layer, as the generic ModelConfig count assumes, would be 25
    times that and size the pool wrongly.)"""
    n = v.n_layers if n_layers is None else n_layers
    return sum((v.head_dim + v.index_head_dim) // v.ratio(s) for s in v.kv_source_layers if s < n)


# -------------------------------------------------------------------------------------- mHC
def hc_pre_logit(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int) -> torch.Tensor:
    """`pre`'s argument before the sigmoid, fp32 [..., hc]: what one sublayer hands to the next."""
    return mixes.float()[..., :hc] * scale.float()[0] + base.float()[:hc]


def hc_pre_from_logit(z: torch.Tensor, eps: float) -> torch.Tensor:
    """`pre = sigmoid(z) + eps`, fp32."""
    return torch.sigmoid(z.float()) + eps


def hc_post(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int) -> torch.Tensor:
    """`post = 2 * sigmoid(.)`, fp32 [..., hc]."""
    return 2 * torch.sigmoid(mixes.float()[..., hc : 2 * hc] * scale.float()[1] + base.float()[hc : 2 * hc])


def hc_comb(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, iters: int, eps: float
) -> torch.Tensor:
    """The mixing matrix [..., hc, hc]: a row softmax plus eps, then exactly `iters` Sinkhorn passes ENDING ON A COLUMN
    division (a column step, then iters - 1 rounds of row step and column step; each step divides by the sum + eps).

    That is truncation, not convergence: with the released parameters the columns are exact after the last step while
    the rows are not, and more passes would give a different matrix, not a better one. The count is part of the
    model."""
    mixes, scale, base = mixes.float(), scale.float(), base.float()
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return comb


def hc_collapse(h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse the streams h [..., hc, dim] into one sublayer input: sum over n of pre_mix[n] * h[n].

    `pre_mix` is the SHIFTED weight, the previous sublayer's `pre` (see the module docstring), and is required."""
    return torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=-2).to(h.dtype)


def hc_expand(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """Spread a sublayer output x [..., dim] back over the streams: stream n = post[n] * x + sum over m of comb[m, n] *
    residual[m]."""
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=-3)
    return y.to(x.dtype)


# ----------------------------------------------------------------------------------- router
def topk_floor(dtype: torch.dtype) -> float:
    """The value NaN and -inf are given in front of a top-k whose ids feed a gather or scatter: the larger of `dtype`'s
    and bfloat16's lowest finite value. float32's lowest value is -inf once cast to bfloat16, so a top-k that runs in
    bfloat16 would see again the -inf the replacement removed; bfloat16's lowest value is exact and finite in both."""
    return max(torch.finfo(dtype).min, torch.finfo(torch.bfloat16).min)


def router_scores(logits: torch.Tensor, gate_temp: float) -> torch.Tensor:
    """`sqrt(softplus(logits / gate_temp))`, fp32: the temperature divides the logits, before the softplus."""
    return torch.sqrt(F.softplus(logits.float() / gate_temp))


def route(
    logits: torch.Tensor, bias: torch.Tensor, top_k: int, norm_prob: bool, scale: float, gate_temp: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The router: scores are `sqrt(softplus(logits))`, the correction `bias` picks the experts and the unbiased scores
    weight them. -> (weights [T, top_k] fp32, expert ids [T, top_k] int64).

    The weights are normalised over the chosen experts (by their sum + 1e-20, not the model's norm eps) when
    `norm_prob` and top_k > 1 (the reference leaves k == 1 alone), then multiplied by `scale`. A row that holds NaN or
    -inf is read at `topk_floor` and the ids are clamped into range, so a padded or dead row cannot index past the
    experts; a real row is unaffected. `gate_temp` is required, not defaulted (see V41Spec)."""
    scores = router_scores(logits, gate_temp)
    choice = scores + bias.float() if bias is not None else scores
    choice = torch.where(
        torch.isnan(choice) | torch.isneginf(choice), torch.full_like(choice, topk_floor(choice.dtype)), choice
    )
    idx = torch.topk(choice, top_k, dim=-1, sorted=True).indices.clamp(0, choice.shape[-1] - 1)
    w = scores.gather(-1, idx)
    if norm_prob and top_k > 1:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return w * scale, idx


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """silu(gate) * up with the clamps the model was trained with: `up` to [-limit, limit], `gate` from above only (a
    symmetric clamp is wrong where the gate is very negative: silu vanishes there, it does not saturate).

    `limit <= 0` means no clamp, the reference's sentinel; clamping the gate at 0 instead would zero every positive gate
    and with it the output."""
    if limit <= 0:
        return F.silu(gate) * up
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
