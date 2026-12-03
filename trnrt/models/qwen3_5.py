"""The Qwen3.5 dense family (Qwen3.8-27B): a config.json parser, the decoder and the loader.

Hugging Face names the architecture `Qwen3_5ForConditionalGeneration` for the released checkpoint (a vision-language
composite: the text model's config under `text_config`, its weights under `model.language_model.*`, beside a vision
tower and a multi-token-prediction head) and `Qwen3_5ForCausalLM` for a text-only save. Both run the same text decoder,
which is all this module serves: the vision tower and the prediction head are never read.

The decoder is a stack of pre-norm blocks with one residual stream. A block's token mixer is, by `layer_types`, either
Gated DeltaNet (models/gdn.py, a recurrent state per sequence) or gated grouped-query attention (models/gqa.py, a paged
KV cache); its MLP is a dense SwiGLU. Every RMSNorm outside the mixers is zero-centred: the checkpoint stores w and the
norm scales by 1 + w (transformers 5.17.0 models/qwen3_5/modeling_qwen3_5.py: Qwen3_5RMSNorm, Qwen3_5DecoderLayer,
Qwen3_5MLP, Qwen3_5ForCausalLM; configuration_qwen3_5.py: Qwen3_5TextConfig). The config is read from the Hugging Face
repo Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0.

Refused, not served: the mixture-of-experts variant, an attention without the output gate, an output-gate activation
other than swish (silu), a rotary type other than the default one, block-quantized checkpoints, attention biases and
speculative decoding with the checkpoint's prediction head.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import gdn, gqa
from .config import AttnSpec, LinearSpec, ModelConfig
from .plain import PlainDecoder, load, part

ARCHITECTURES = ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM")


@dataclass(frozen=True)
class Qwen35Config(ModelConfig):
    """ModelConfig plus what this family reads beyond it. Per-layer mixers are in `attn_layers` (AttnSpec for the gated
    attention layers, LinearSpec kind "gdn" for Gated DeltaNet)."""

    qk_norm: bool = True  # per-head RMSNorm on q and k, before RoPE (full-attention layers)
    attn_output_gate: bool = True  # q_proj emits [q | gate] per head; the attention output is scaled by sigmoid(gate)
    norm_offset: bool = True  # RMSNorm weights are zero-centred and applied as (1 + w)
    partial_rotary_factor: float = 0.25  # the fraction of head_dim that RoPE rotates
    mrope_section: tuple[int, ...] = ()  # rotary sections of the multimodal rotary embedding (text: plain rotary)
    checkpoint_mtp_layers: int = 0  # layers of the checkpoint's prediction head (never loaded; mtp_layers stays 0)


def _ids(e) -> tuple[int, ...]:
    return tuple(e) if isinstance(e, list) else ((e,) if e is not None else ())


def config_from_hf(cls: type[ModelConfig], c: dict, eos_ids: tuple[int, ...]) -> Qwen35Config:
    """The config of a Qwen3.5 / Qwen3.8 dense config.json already read: the composite one (decoder under
    `text_config`) or a text-only one. `cls` is the ModelConfig class the caller asked for (models/families.py)."""
    arch = (c.get("architectures") or [None])[0]
    t = c.get("text_config") or c
    if t.get("num_experts") or t.get("model_type") == "qwen3_5_moe_text" or c.get("model_type") == "qwen3_5_moe":
        raise NotImplementedError("Qwen3.5 mixture-of-experts (qwen3_5_moe) is not supported")
    if c.get("quantization_config") or t.get("quantization_config"):
        raise NotImplementedError("a quantized Qwen3.5 checkpoint is not supported (bf16 / fp16 / fp32 weights only)")
    if t.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"hidden_act {t.get('hidden_act')!r}")
    # transformers' gated norm always applies silu; Qwen3.8-27B writes output_gate_type "swish", the same function.
    gate = t.get("output_gate_type") or "silu"
    if gate not in ("silu", "swish"):
        raise NotImplementedError(f"output_gate_type {gate!r} (the only gate activation served is swish / silu)")
    if not t.get("attn_output_gate", True):
        raise NotImplementedError("attn_output_gate false (the attention layers here always carry the output gate)")
    if t.get("attention_bias"):
        raise NotImplementedError("attention_bias (q / k / v / o projections here have no bias)")
    # transformers' rule: a non-empty older rope_scaling replaces rope_parameters; the top-level rope_theta fills a theta
    # still missing (transformers' configuration_utils standardize_rope_params)
    scaling = t.get("rope_scaling")  # the text decoder's own, as transformers builds it from text_config alone
    rope = dict(scaling) if scaling else dict(t.get("rope_parameters") or {})
    if (rope.get("rope_type") or rope.get("type") or "default") != "default":
        raise NotImplementedError(f"rope type {rope.get('rope_type') or rope.get('type')!r} (rope_parameters / "
                                  f"rope_scaling: only the default rotary embedding is served)")
    theta = float(rope.get("rope_theta", t.get("rope_theta", 10000.0)))
    prf = float(rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25)))
    n = t["num_hidden_layers"]
    interval = t.get("full_attention_interval", 4)
    types = t.get("layer_types") or ["linear_attention" if (i + 1) % interval else "full_attention" for i in range(n)]
    if len(types) != n:
        raise ValueError(f"layer_types has {len(types)} entries for {n} layers")
    heads = t["num_attention_heads"]
    kv_heads = t.get("num_key_value_heads", 4)
    hd = t.get("head_dim", 256)
    rope_dim = int(hd * prf)
    if rope_dim % 2 or not 0 < rope_dim <= hd:
        raise ValueError(f"partial_rotary_factor {prf} gives rotary dim {rope_dim} of head_dim {hd}")
    full = AttnSpec(heads, kv_heads, hd, hd, rope_dim, theta)
    lin = LinearSpec(
        "gdn",
        t.get("linear_num_key_heads", 16),
        t.get("linear_num_value_heads", 32),
        t.get("linear_key_head_dim", 128),
        t.get("linear_value_head_dim", 128),
        t.get("linear_conv_kernel_dim", 4),
        "silu",
    )
    if lin.num_v_heads % lin.num_k_heads:
        raise ValueError(f"{lin.num_v_heads} value heads are not a multiple of {lin.num_k_heads} key heads")
    specs: list[AttnSpec | LinearSpec] = []
    for kind in types:
        if kind not in ("full_attention", "linear_attention"):
            raise NotImplementedError(f"layer type {kind!r}")
        specs.append(full if kind == "full_attention" else lin)
    return Qwen35Config(
        architecture=arch,
        vocab_size=t["vocab_size"],
        hidden_size=t["hidden_size"],
        intermediate_size=t["intermediate_size"],
        num_layers=n,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=hd,
        rms_norm_eps=t.get("rms_norm_eps", 1e-6),
        rope_theta=theta,
        max_position_embeddings=t.get("max_position_embeddings", 32768),
        tie_word_embeddings=bool(t.get("tie_word_embeddings", c.get("tie_word_embeddings", False))),
        eos_token_ids=eos_ids or _ids(t.get("eos_token_id")),
        attn_layers=tuple(specs),
        partial_rotary_factor=prf,
        mrope_section=tuple(rope.get("mrope_section") or ()),
        checkpoint_mtp_layers=int(t.get("mtp_num_hidden_layers") or 0),
    )


class Qwen35Layer(nn.Module):
    """One decoder block, flat: the norms, the dense MLP and the mixer's own tensors (models/gdn.py or models/gqa.py)
    are attributes of this module, as the runner's layer view requires (models/plain.py)."""

    def __init__(self, cfg: Qwen35Config, spec: AttnSpec | LinearSpec, dtype: torch.dtype, tp: int, rank: int):
        super().__init__()
        H, I = cfg.hidden_size, cfg.intermediate_size
        if I % tp:
            raise ValueError(f"tp={tp} does not divide intermediate_size {I}")
        self.spec = spec
        self.moe = False

        def p(*shape):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        self.in_norm = p(H)
        self.post_norm = p(H)
        self.gate = p(I // tp, H)
        self.up = p(I // tp, H)
        self.down = p(H, I // tp)
        if isinstance(spec, LinearSpec):
            gdn.init_mixer(self, spec, H, tp, dtype)
        else:
            gqa.init_mixer(self, spec, H, tp, rank, dtype)

    def kv_shape(self):
        return gqa.kv_shape(self, self.spec)

    def state_shape(self):
        return gdn.state_shape(self, self.spec)


class Qwen35ForCausalLM(PlainDecoder):
    """The text decoder of Qwen3.5 / Qwen3.8 (models/plain.py PlainDecoder: embedding, final norm, lm head, sampling and
    the engine's graph entry points). Each rank holds its share of the heads and of the MLP's intermediate width."""

    def build_layer(self, i: int) -> nn.Module:
        return Qwen35Layer(self.cfg, self.cfg.attn_layers[i], self.dtype, self.tp_size, self.tp_rank)

    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return gqa.zero_centred_norm(x, w, self.cfg.rms_norm_eps)

    def mixer(self, layer, x, positions, slot_mapping, table, bias, state_slot):
        if isinstance(layer.spec, LinearSpec):
            out = gdn.mix(self, layer, x, positions, slot_mapping, state_slot, chunk=table.dim() == 1)
        else:
            out = gqa.attend(self, layer, x, positions, slot_mapping, table, bias)
        return self._all_reduce(out)

    def mlp(self, layer, x):
        return self._all_reduce(F.linear(F.silu(F.linear(x, layer.gate)) * F.linear(x, layer.up), layer.down))


def _load_layer(model: Qwen35ForCausalLM, layer: Qwen35Layer, ck, i: int, pre: str) -> None:
    """Fill block i from the checkpoint names under `pre` (model.layers.{i}.), as the model's tensor-parallel rank."""
    rank, tp = model.tp_rank, model.tp_size
    dt = layer.in_norm.dtype
    layer.in_norm.data.copy_(ck.get(pre + "input_layernorm.weight").to(dt))  # stored zero-centred, used as 1 + w
    layer.post_norm.data.copy_(ck.get(pre + "post_attention_layernorm.weight").to(dt))
    inter = model.cfg.intermediate_size
    rows = part(inter, rank, tp)
    layer.gate.data.copy_(ck.get(pre + "mlp.gate_proj.weight", rows).to(dt))
    layer.up.data.copy_(ck.get(pre + "mlp.up_proj.weight", rows).to(dt))
    layer.down.data.copy_(ck.get(pre + "mlp.down_proj.weight", None, rows).to(dt))
    if isinstance(layer.spec, LinearSpec):
        gdn.load_mixer(layer, layer.spec, ck, pre, rank, tp)
    else:
        gqa.load_mixer(layer, layer.spec, ck, pre, rank, tp)


def load_model(path: str, cfg: Qwen35Config, dtype: torch.dtype, device: torch.device, max_positions: int, **kw):
    """Build the model on the meta device and fill it from the safetensors checkpoint in `path` one block at a time
    (models/loader.py load_model's keyword arguments). Reads `model.language_model.*` of a composite checkpoint as the
    text-only names; the vision tower (`model.visual.*`) and the prediction head (`mtp.*`) are not read."""
    return load(Qwen35ForCausalLM, path, cfg, dtype, device, max_positions, _load_layer, **kw)
