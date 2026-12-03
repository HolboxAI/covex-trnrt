"""The released Qwen3.8-27B checkpoint's config.json and tensor names against the Qwen3.5 family code, on the CPU.

- tests/fixtures/Qwen3.8-27B-config.json (the composite `Qwen3_5ForConditionalGeneration` config, decoder under
  `text_config`) parses through ModelConfig.from_pretrained into 64 layers: 48 Gated DeltaNet and 16 gated attention.
- tests/fixtures/Qwen3.8-27B-tensor-names.json lists the 1,199 tensor names of the released checkpoint (names only). A
  model of the released layer pattern at tiny widths is loaded through the real loader with every checkpoint read
  recorded: each name the loader asks for exists in the release (as `model.language_model.*`), and the names it never
  reads are exactly the vision tower (333) and the prediction head (15).
- What the family refuses, with a reason.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from tests.qwen3_5_util import hf_causal_lm
from trnrt.models.config import AttnSpec, LinearSpec, ModelConfig
from trnrt.models.qwen3_5 import Qwen35Config

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _json(name):
    with open(os.path.join(FIX, name)) as f:
        return json.load(f)


RELEASED = _json("Qwen3.8-27B-config.json")
NAMES = _json("Qwen3.8-27B-tensor-names.json")


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def released(tmp_path) -> Qwen35Config:
    (tmp_path / "config.json").write_text(json.dumps(RELEASED))
    return ModelConfig.from_pretrained(str(tmp_path))


def test_released_config_parses(tmp_path):
    cfg = released(tmp_path)
    assert isinstance(cfg, Qwen35Config) and cfg.architecture == "Qwen3_5ForConditionalGeneration"
    assert cfg.num_layers == 64 and len(cfg.attn_layers) == 64
    gdn = [s for s in cfg.attn_layers if isinstance(s, LinearSpec)]
    attn = [s for s in cfg.attn_layers if isinstance(s, AttnSpec)]
    assert (len(gdn), len(attn)) == (48, 16)
    assert [type(s).__name__ for s in cfg.attn_layers[:8]] == ["LinearSpec"] * 3 + ["AttnSpec"] + ["LinearSpec"] * 3 + [
        "AttnSpec"]  # fmt: skip
    assert all(isinstance(cfg.attn_layers[i], AttnSpec) for i in range(3, 64, 4))
    assert set(gdn) == {LinearSpec("gdn", 16, 48, 128, 128, 4, "silu")}
    assert set(attn) == {AttnSpec(24, 4, 256, 256, 64, 1e7)}  # rotary dim 0.25 * 256
    assert (cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size) == (248320, 5120, 17408)
    assert (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps) == (24, 4, 256, 1e-6)
    assert cfg.tie_word_embeddings is False and cfg.eos_token_ids == (248044,)
    assert cfg.mrope_section == (11, 11, 10) and cfg.partial_rotary_factor == 0.25
    assert cfg.qk_norm and cfg.attn_output_gate and cfg.norm_offset
    assert cfg.checkpoint_mtp_layers == 1 and cfg.mtp_layers == 0  # the prediction head is not served
    assert cfg.num_experts == 0 and not cfg.moe_layers and cfg.quant_block is None


def test_released_config_sizes_the_cache(tmp_path):
    """What the engine's page sizing reads: bf16 KV bytes per token over the 16 attention layers (16 x 4 heads x (256 +
    256) x 2 bytes), no token-slot state, and the head counts the attention TP must divide."""
    from trnrt.models.decoder import attention_tp, kv_heads_per_rank, state_bytes_per_token_rank

    cfg = released(tmp_path)
    assert cfg.kv_bytes_per_token(torch.bfloat16) == 16 * 4 * 512 * 2
    assert state_bytes_per_token_rank(cfg, 8, torch.bfloat16) == 0
    assert [attention_tp(cfg, tp) for tp in (1, 2, 8, 16, 24)] == [1, 2, 8, 8, 8]  # 16 key heads, 24 query heads
    assert [kv_heads_per_rank(4, tp) for tp in (1, 2, 4, 8)] == [4, 2, 1, 1]


def test_text_only_config_equals_the_composite_one(tmp_path):
    text = {**RELEASED["text_config"], "architectures": ["Qwen3_5ForCausalLM"]}
    a = ModelConfig.from_config_dict(RELEASED, (248044,))
    b = ModelConfig.from_config_dict(text, (248044,))
    import dataclasses

    assert dataclasses.replace(b, architecture=a.architecture) == a


def test_the_loader_reads_exactly_the_text_weights_of_the_release(tmp_path, monkeypatch):
    """The released layer pattern (64 layers, 3 Gated DeltaNet then 1 attention, repeated) at tiny widths, loaded through
    the loader with every read recorded: the names asked for, renamed as the release spells them, all exist in its tensor
    list, and what is never asked for is the vision tower and the prediction head."""
    from trnrt.models import loader

    types = RELEASED["text_config"]["layer_types"]
    hf = hf_causal_lm(layer_types=types, hidden_size=32, intermediate_size=48, vocab_size=64, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=16, linear_num_key_heads=1, linear_num_value_heads=2,
                      linear_key_head_dim=8, linear_value_head_dim=8)  # fmt: skip
    path = str(tmp_path / "tiny")
    hf.save_pretrained(path)
    asked: set[str] = set()
    real_get, real_contains = loader._Checkpoint.get, loader._Checkpoint.__contains__

    def get(self, name, *a, **kw):
        asked.add(name)
        return real_get(self, name, *a, **kw)

    def contains(self, name):
        asked.add(name)
        return real_contains(self, name)

    monkeypatch.setattr(loader._Checkpoint, "get", get)
    monkeypatch.setattr(loader._Checkpoint, "__contains__", contains)
    cfg = ModelConfig.from_pretrained(path)
    loader.load_model(path, cfg, torch.float32, torch.device("cpu"), 256)

    def released_name(n: str) -> str:
        return "model.language_model." + n[len("model.") :] if n.startswith("model.") else n

    want = {released_name(n) for n in asked}
    have = set(NAMES)
    assert want <= have, sorted(want - have)[:5]
    skipped = have - want
    assert len(have) == 1199 and len(want) == 851 and len(skipped) == 348
    assert sum(n.startswith("model.visual.") for n in skipped) == 333
    assert sum(n.startswith("mtp.") for n in skipped) == 15
    assert not [n for n in skipped if not n.startswith(("model.visual.", "mtp."))]


# -- refusals ------------------------------------------------------------------------------------------------------


def text(**over):
    return {"architectures": ["Qwen3_5ForCausalLM"], **RELEASED["text_config"], **over}


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"num_experts": 8}, "mixture-of-experts"),
        ({"output_gate_type": "sigmoid"}, "output_gate_type"),
        ({"attn_output_gate": False}, "output gate"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0}}, "rope type"),
        ({"rope_parameters": None, "rope_scaling": {"rope_type": "linear", "factor": 2.0}}, "rope_scaling"),
        ({"rope_parameters": None, "rope_scaling": {"type": "dynamic", "factor": 2.0}}, "rope_scaling"),
        ({"layer_types": ["sliding_attention"] * 64}, "layer type"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ],
)
def test_what_is_not_expressed_is_refused(over, match):
    with pytest.raises(NotImplementedError, match=match):
        ModelConfig.from_config_dict(text(**over))


def test_swish_and_silu_are_the_same_output_gate():
    for name in ("swish", "silu"):
        assert ModelConfig.from_config_dict(text(output_gate_type=name)).attn_layers[0] == LinearSpec(
            "gdn", 16, 48, 128, 128, 4, "silu"
        )


def test_the_prediction_head_is_not_served():
    from trnrt.models.qwen3_5 import Qwen35ForCausalLM

    cfg = ModelConfig.from_config_dict(text())
    tiny = ModelConfig.truncated(cfg, 1)
    with pytest.raises(NotImplementedError, match="mtp"), torch.device("meta"):
        Qwen35ForCausalLM(tiny, torch.bfloat16, 128, mtp=True)


def test_rope_theta_is_read_from_the_older_rope_scaling_when_rope_parameters_is_absent():
    """transformers reads rope_theta from rope_parameters, then the older rope_scaling, then the top level."""
    cfg = ModelConfig.from_config_dict(
        text(rope_parameters=None, rope_scaling={"rope_type": "default", "rope_theta": 123456})
    )
    assert {s.rope_theta for s in cfg.attn_layers if isinstance(s, AttnSpec)} == {123456.0}


def test_a_root_rope_scaling_does_not_reach_the_text_decoder():
    """transformers builds the text decoder's config from text_config alone: a root-level rope_scaling of the composite
    config does not override text_config's rope_parameters."""
    c = json.loads(json.dumps(RELEASED))
    c["text_config"]["rope_parameters"] = {"rope_type": "default", "rope_theta": 5.0, "partial_rotary_factor": 0.25}
    c["rope_scaling"] = {"rope_type": "default", "rope_theta": 123456}
    cfg = ModelConfig.from_config_dict(c)
    assert {s.rope_theta for s in cfg.attn_layers if isinstance(s, AttnSpec)} == {5.0}
