"""The released GLM-5.3 config.json (tests/fixtures/GLM-5.3-config.json, zai-org/GLM-5.3 at revision
ba32f8c19c8738e2c57c71798c601d477a7bf844) through the family dispatch: 78 layers, 256 experts top 8, the indexer layer
pattern, the cache widths, FP8 block scales, the multi-token prediction fields (parsed, not built)."""

import json
import os

import pytest
import torch

from trnrt.models import families
from trnrt.models.config import ModelConfig

PATH = os.path.join(os.path.dirname(__file__), "fixtures", "GLM-5.3-config.json")


def _c() -> dict:
    with open(PATH) as f:
        return json.load(f)


def test_released_config_parses_through_the_dispatch():
    from trnrt.models.glm_moe_dsa import GlmMoeDsaConfig

    cfg = ModelConfig.from_config_dict(_c(), (154820, 154827, 154829))
    assert isinstance(cfg, GlmMoeDsaConfig) and cfg.architecture == "GlmMoeDsaForCausalLM"
    assert families.family(cfg.architecture) is families.GLM_MOE_DSA
    assert (cfg.num_layers, cfg.hidden_size, cfg.vocab_size, cfg.num_heads) == (78, 6144, 154880, 64)
    assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size) == (256, 8, 2048)
    assert (cfg.n_shared_experts, cfg.routed_scaling_factor, cfg.norm_topk_prob) == (1, 2.5, True)
    assert (cfg.n_group, cfg.topk_group, cfg.router_scoring, cfg.router_bias) == (1, 1, "sigmoid", True)
    assert cfg.moe_layers == tuple(range(3, 78))  # layers 0..2 are dense
    assert cfg.intermediate_size == 12288 and cfg.rope_theta == 8_000_000.0
    assert cfg.eos_token_ids == (154820, 154827, 154829)


def test_indexer_layer_pattern():
    """layers 0-2 full, then full, shared, shared, shared repeating: 21 full layers (0, 1, 2 and every 4th from 6 to 74)."""
    cfg = ModelConfig.from_config_dict(_c())
    assert cfg.indexer_types == tuple(_c()["indexer_types"])
    full = [i for i, t in enumerate(cfg.indexer_types) if t == "full"]
    assert full[:5] == [0, 1, 2, 6, 10] and len(full) == 3 + 18 and full[-1] == 74
    assert all(s.mla.indexer.full == (t == "full") for s, t in zip(cfg.attn_layers, cfg.indexer_types))
    # the pattern is also what the schedule keys give when the explicit list is absent
    c = _c()
    del c["indexer_types"]
    assert ModelConfig.from_config_dict(c).indexer_types == cfg.indexer_types
    c["index_topk_pattern"] = "F" + "S" * 77
    assert ModelConfig.from_config_dict(c).indexer_types == ("full",) + ("shared",) * 77


def test_layer_shapes_and_cache_widths():
    cfg = ModelConfig.from_config_dict(_c())
    full, shared = cfg.attn_layers[0], cfg.attn_layers[3]
    m = full.mla
    assert (m.q_lora_rank, m.kv_lora_rank, m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim) == (
        2048,
        512,
        192,
        64,
        256,
    )
    assert (m.indexer.n_heads, m.indexer.head_dim, m.indexer.topk) == (32, 128, 2048)
    assert m.softmax_scale == pytest.approx(256**-0.5)
    # K = the 512-wide latent; V = the 64-wide rope key, plus the 128-wide indexer key on a layer with an indexer
    assert (full.head_dim, full.v_head_dim, shared.head_dim, shared.v_head_dim) == (512, 64 + 128, 512, 64)
    assert cfg.kv_bytes_per_token(torch.bfloat16) == (21 * (512 + 192) + 57 * (512 + 64)) * 2


def test_fp8_block_quantization_and_mtp_fields():
    cfg = ModelConfig.from_config_dict(_c())
    assert (cfg.quant_block, cfg.quant_expert_block, cfg.quant_blockwise) == (128, 128, True)
    assert "lm_head" in cfg.quant_ignored and "model.layers.36.mlp.gate" in cfg.quant_ignored
    assert cfg.is_quantized("model.layers.5.self_attn.q_b_proj") and not cfg.is_quantized("lm_head")
    assert cfg.is_quantized("model.layers.5.mlp.experts.gate_proj", expert=True)
    assert (cfg.mtp_layers, cfg.mtp_prefix, cfg.mtp_moe, cfg.mtp_index_share) == (1, "model.layers.78", True, True)


def test_unsupported_variants_are_refused():
    for key, val, msg in [
        ("rope_parameters", {"rope_theta": 1e4, "rope_type": "yarn", "factor": 4.0}, "rope scaling"),
        ("indexer_rope_interleave", False, "indexer_rope_interleave"),
        ("attention_bias", True, "attention_bias"),
        ("q_lora_rank", None, "q_lora_rank"),
        ("hidden_act", "gelu", "hidden_act"),
    ]:
        with pytest.raises(NotImplementedError, match=msg):
            ModelConfig.from_config_dict(dict(_c(), **{key: val}))
    c = _c()
    c["indexer_types"] = ["shared", *c["indexer_types"][1:]]
    with pytest.raises(ValueError, match="first layer"):
        ModelConfig.from_config_dict(c)
    with pytest.raises(NotImplementedError, match="quantization"):
        ModelConfig.from_config_dict(dict(_c(), quantization_config={"quant_method": "fp8", "fmt": "e4m3"}))


def test_truncated_keeps_the_indexer_types_in_step():
    cfg = ModelConfig.from_config_dict(_c()).truncated(5)
    assert cfg.num_layers == 5 and len(cfg.attn_layers) == 5 and cfg.indexer_types == tuple(_c()["indexer_types"][:5])
    assert cfg.moe_layers == (3, 4)


def test_an_explicit_zero_routed_scaling_factor_is_kept():
    """transformers multiplies every routed weight by routed_scaling_factor, zero included; only an absent or null
    field takes transformers' default (2.5)."""
    assert ModelConfig.from_config_dict(dict(_c(), routed_scaling_factor=0.0)).routed_scaling_factor == 0.0
    assert ModelConfig.from_config_dict(dict(_c(), routed_scaling_factor=None)).routed_scaling_factor == 2.5
    assert ModelConfig.from_config_dict(_c()).routed_scaling_factor == 2.5


@pytest.mark.parametrize(
    ("scaling", "match"),
    [
        ({"rope_type": "linear", "factor": 2.0}, "'linear' in rope_scaling"),
        ({"type": "yarn", "factor": 4.0}, "'yarn' in rope_scaling"),
        ({"rope_type": "dynamic", "factor": 2.0}, "'dynamic' in rope_scaling"),
    ],
)
def test_a_legacy_rope_scaling_field_is_refused_even_without_rope_parameters(scaling, match):
    c = _c()
    del c["rope_parameters"]
    c["rope_theta"] = 10000.0
    with pytest.raises(NotImplementedError, match=match):
        ModelConfig.from_config_dict(dict(c, rope_scaling=scaling))
    for plain in (None, {}, {"rope_type": "default"}, {"type": "default", "factor": 1.0}):
        assert ModelConfig.from_config_dict(dict(c, rope_scaling=plain)).rope_theta == 10000.0


@pytest.mark.parametrize(
    "key",
    [
        "routed_scaling_factor",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "n_shared_experts",
        "norm_topk_prob",
        "n_group",
        "topk_group",
        "rms_norm_eps",
        "max_position_embeddings",
        "index_topk",
        "index_n_heads",
        "index_head_dim",
        "tie_word_embeddings",
        "first_k_dense_replace",
    ],
)
def test_an_absent_key_takes_the_transformers_default(key):
    """Remove one key from the released config (and the lists derived from it): the parse reads what transformers'
    GlmMoeDsaConfig holds for that field."""
    from transformers import GlmMoeDsaConfig

    c = _c()
    del c[key]
    if key == "first_k_dense_replace":
        del c["mlp_layer_types"]
    cfg = ModelConfig.from_config_dict(c)
    want = getattr(GlmMoeDsaConfig(), key)
    spec = cfg.attn_layers[0].mla.indexer
    got = {
        "routed_scaling_factor": cfg.routed_scaling_factor,
        "n_routed_experts": cfg.num_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "n_shared_experts": cfg.n_shared_experts,
        "norm_topk_prob": cfg.norm_topk_prob,
        "n_group": cfg.n_group,
        "topk_group": cfg.topk_group,
        "rms_norm_eps": cfg.rms_norm_eps,
        "max_position_embeddings": cfg.max_position_embeddings,
        "index_topk": spec.topk,
        "index_n_heads": spec.n_heads,
        "index_head_dim": spec.head_dim,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "first_k_dense_replace": min(cfg.moe_layers),
    }[key]
    assert got == want


def test_the_defaults_table_is_the_transformers_class():
    from transformers import GlmMoeDsaConfig

    from trnrt.models.glm_moe_dsa import HF_DEFAULTS

    assert {k: getattr(GlmMoeDsaConfig(), k) for k in HF_DEFAULTS} == HF_DEFAULTS


@pytest.mark.parametrize(
    "fields",
    [
        {"num_experts": 8},
        {"num_local_experts": 7},
        {"n_routed_experts": 5, "num_experts": 8},
        {"n_routed_experts": 5, "num_local_experts": 7},
        {"num_experts": 8, "num_local_experts": 7},
        {"num_experts": None},
    ],
)
def test_the_expert_count_aliases_are_honoured_before_the_default(fields):
    """transformers' GlmMoeDsaConfig takes num_experts and num_local_experts (attribute_map) for n_routed_experts; an
    absent n_routed_experts then falls to its default only when neither is given."""
    from transformers import GlmMoeDsaConfig

    c = _c()
    del c["n_routed_experts"]
    c.update(fields)
    assert ModelConfig.from_config_dict(c).num_experts == GlmMoeDsaConfig(**fields).n_routed_experts


@pytest.mark.parametrize(
    "fields",
    [
        {"rope_scaling": {"rope_type": "default", "rope_theta": 123456}},
        {"rope_theta": 777},
        {"rope_theta": 777, "rope_scaling": {"rope_type": "default", "rope_theta": 123456}},
        {
            "rope_parameters": {"rope_theta": 5.0, "rope_type": "default"},
            "rope_scaling": {"rope_type": "default", "rope_theta": 123456},
        },
        {"rope_theta": 777, "rope_parameters": {"rope_type": "default"}},
        {"rope_scaling": {"rope_type": "default"}, "rope_theta": 9},
        {"rope_parameters": {"rope_theta": 5.0, "rope_type": "default"}, "rope_theta": 777},
        {"rope_scaling": {"type": "default"}},
    ],
)
def test_rope_theta_is_standardized_as_transformers_does(fields):
    """A non-empty rope_scaling replaces rope_parameters; the top-level rope_theta fills a theta that is missing from
    the result; 10000 fills what is still missing (transformers' convert_rope_params_to_dict)."""
    from transformers import GlmMoeDsaConfig

    c = _c()
    del c["rope_parameters"]
    c.update(fields)
    assert ModelConfig.from_config_dict(c).rope_theta == GlmMoeDsaConfig(**fields).rope_parameters["rope_theta"]
