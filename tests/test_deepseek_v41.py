"""DeepSeek-V4.1-Flash's configuration parser and the arithmetic of its small pieces (trnrt/models/deepseek_v41.py).

The released `config.json` (tests/fixtures/DeepSeek-V4.1-Flash-config.json, Hugging Face spelling) is parsed through
`ModelConfig.from_config_dict` and compared, field by field, with DeepSeek's own `inference/config.json` read through the
reference's `ModelArgs` (tests/fixtures/DeepSeek-V4.1-Flash-inference-config.json): two files from the same release in two
spellings, so no constant asserted here comes from the code under test. The numerics of the whole decoder are in
test_deepseek_v41_model.py.
"""

import dataclasses
import inspect
import json
import os

import pytest
import torch

from tests.reference.deepseek_v41 import harness
from trnrt.models import deepseek_v41 as D
from trnrt.models.config import AttnSpec, ModelConfig
from trnrt.models.dsv41_attn import safe_topk

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def load(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def hf():
    return load("DeepSeek-V4.1-Flash-config.json")


@pytest.fixture(scope="module")
def cfg(hf):
    return ModelConfig.from_config_dict(hf, (1,))


@pytest.fixture(scope="module")
def reference_args():
    """DeepSeek's ModelArgs for the released model, read from its own inference config."""
    fields = {f.name for f in dataclasses.fields(harness.load().model.ModelArgs)}
    raw = load("DeepSeek-V4.1-Flash-inference-config.json")
    return harness.load().model.ModelArgs(**{k: v for k, v in raw.items() if k in fields})


# ---------------------------------------------------------------------------------------------- the parser
def test_the_released_config_parses_through_the_family_dispatch(cfg, hf):
    assert type(cfg) is D.DeepseekV41Config and isinstance(cfg, ModelConfig)
    assert cfg.architecture == "DeepseekV41ForCausalLM"
    assert (cfg.num_layers, cfg.num_heads, cfg.hidden_size, cfg.vocab_size) == (40, 64, 5120, 129280)
    assert cfg.num_kv_heads == 1 and cfg.head_dim == 512 and cfg.eos_token_ids == (1,)
    assert cfg.router_scoring == "sqrtsoftplus" and cfg.router_bias and cfg.routed_scaling_factor == 1.5
    assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.n_shared_experts) == (384, 6, 1)
    assert cfg.moe_layers == tuple(range(40)) and not cfg.tie_word_embeddings
    text = hf[
        "text_config"
    ]  # the fields the key-coverage test allowlists as "read separately" are read from the config
    assert cfg.tie_word_embeddings == text["tie_word_embeddings"]
    assert cfg.max_position_embeddings == text["max_position_embeddings"]
    # DeepSeek's quantization is the checkpoint reader's (32 x 32 e8m0 blocks, MXFP4 experts): the generic block-FP8 fields
    # of ModelConfig._quant, which would misread it, stay unset
    assert cfg.expert_dtype == "fp4" and cfg.quant_block is None and not cfg.quant_blockwise
    assert len(cfg.attn_layers) == 40 and all(isinstance(s, AttnSpec) for s in cfg.attn_layers)
    assert {(s.num_heads, s.num_kv_heads, s.head_dim, s.rope_dim) for s in cfg.attn_layers} == {(64, 1, 512, 64)}


def test_the_spec_equals_the_references_modelargs_field_by_field(cfg, reference_args):
    """Every V41Spec field equals DeepSeek's ModelArgs value for the released model (gate_temp, which the config does not
    carry, takes the reference's default of 1.0)."""
    checked = 0
    for f in dataclasses.fields(D.V41Spec):
        want = getattr(reference_args, f.name)
        want = tuple(want) if isinstance(want, list) else want
        assert getattr(cfg.v41, f.name) == want, f"{f.name}: {getattr(cfg.v41, f.name)!r} != {want!r}"
        checked += 1
    assert checked == len(dataclasses.fields(D.V41Spec)) > 50


# Keys of the released text_config that the parser does not read, by design: they describe the Hugging Face model class
# (types, caching, initialisation), are implied (attention has no bias, one KV head), or belong to what is not served.
IGNORED = {
    "model_type",
    "hidden_act",  # checked: only silu
    "num_key_value_heads",  # checked: one
    "topk_method",  # checked: noaux_tc
    "rope_scaling",  # read separately
    "attention_bias",
    "attention_dropout",
    "initializer_range",
    "use_cache",
    "tie_word_embeddings",  # read separately
    "max_position_embeddings",  # read separately
}


def test_every_released_key_is_read_or_knowingly_ignored(hf):
    """A key renamed in a later release must fail here rather than leave a field at a stale value, and a key the parser
    expects must exist in the release (a misspelled one would otherwise only fail on a config that has it)."""
    text = hf["text_config"]
    unread = set(text) - set(D._HF_TO_REF) - IGNORED
    assert not unread, f"released keys the parser neither reads nor ignores: {sorted(unread)}"
    assert set(D._HF_TO_REF) <= set(text), sorted(set(D._HF_TO_REF) - set(text))
    assert set(D._ROPE_TO_REF) <= set(text["rope_scaling"])


def test_the_config_refuses_what_is_not_implemented(hf):
    """Each refusal names the unimplemented thing: a parser that approximated any of these would give a model that runs and
    is wrong."""

    def parse(**patch):
        c = {**hf, "text_config": {**hf["text_config"], **patch}}
        return ModelConfig.from_config_dict(c, ())

    with pytest.raises(NotImplementedError, match="scoring_func"):
        parse(scoring_func="sigmoid")
    with pytest.raises(NotImplementedError, match="one KV head"):
        parse(num_key_value_heads=8)
    with pytest.raises(NotImplementedError, match="hidden_act"):
        parse(hidden_act="gelu")
    with pytest.raises(NotImplementedError, match="YaRN"):
        parse(rope_scaling={"rope_type": "linear", "factor": 8})
    with pytest.raises(NotImplementedError, match="topk_method"):
        parse(topk_method="greedy")
    with pytest.raises(ValueError, match="compress_ratios"):
        parse(compress_ratios=[0, 2])
    with pytest.raises(ValueError, match="index_topk"):
        parse(index_topk=None)
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        parse(rope_scaling={"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1})


def test_tie_word_embeddings_and_max_positions_come_from_the_config(hf):
    """A hard-coded value would pass on the released numbers: other values must come through."""
    c = {**hf, "text_config": {**hf["text_config"], "tie_word_embeddings": True, "max_position_embeddings": 12345}}
    cfg = ModelConfig.from_config_dict(c, ())
    assert cfg.tie_word_embeddings is True and cfg.max_position_embeddings == 12345


def test_a_truncated_config_cuts_the_spec_too(cfg):
    cut = cfg.truncated(8)
    assert type(cut) is D.DeepseekV41Config and cut.num_layers == 8 and cut.v41.n_layers == 8
    assert len(cut.attn_layers) == 8 and cut.v41.compress_ratios == cfg.v41.compress_ratios  # the ratios stay whole
    assert cut.kv_bytes_per_token(torch.bfloat16) == 2 * (256 + 64)  # one key source (layer 2, ratio 2) is in the cut


def test_the_pool_is_sized_by_the_compressed_entries_not_by_a_key_and_value_per_layer(cfg):
    """3 sources of ratio 2 at (512 + 128) / 2 and one of ratio 1 at 512 + 128 = 1,600 elements per token: 3,200 bytes in
    bfloat16, 1,600 in float8. The generic ModelConfig count (a key and a value of 512 for each of 40 layers) would be 25.6
    times larger; this is what the engine's pool sizing reads."""
    assert D.kv_elements_per_token(cfg.v41) == 3 * (256 + 64) + (512 + 128) == 1600
    assert cfg.kv_bytes_per_token(torch.bfloat16) == 3200
    assert cfg.kv_bytes_per_token(torch.float8_e4m3fn) == 1600
    assert ModelConfig.kv_bytes_per_token(cfg, torch.bfloat16) == 40 * 1 * (512 + 512) * 2


def test_the_attention_degree_the_engine_picks_splits_the_heads(cfg):
    from trnrt.models.decoder import attention_tp

    assert attention_tp(cfg, 64) == 64 and attention_tp(cfg, 128) == 64


def test_the_layer_kinds_follow_the_released_topology(cfg):
    """The kinds are derived from the config, not tabulated: 40 layers, 5 kinds. Layers 0 and 1 are window-only (layer 1
    carries an Engram table), 2 / 8 / 14 compress at ratio 2 and own their keys, 20 is the ratio-1 source (and the candidate
    source), 24 / 28 / 32 / 36 index over 20's keys, and every other layer reads its source's entries."""
    kinds = [cfg.v41.kind(i) for i in range(40)]
    assert kinds[:2] == ["W", "W"]
    assert {kinds[i] for i in (2, 8, 14)} == {"S2"} and kinds[20] == "S1"
    assert {kinds[i] for i in (24, 28, 32, 36)} == {"I1"}
    assert kinds[3] == "R2" and kinds[19] == "R2" and kinds[21] == "R1" and kinds[39] == "R1"
    assert set(kinds) == {"W", "S2", "S1", "I1", "R2", "R1"}
    assert cfg.v41.compress_ratios[40:] == (0, 0, 0)  # the checkpoint's three extra layers are window-only


def test_the_model_module_is_imported_only_when_a_config_names_it():
    import subprocess
    import sys

    code = "import sys, trnrt.models, trnrt.models.config; assert 'trnrt.models.deepseek_v41' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------------------------------------- the mHC
def test_the_mhc_shift_cannot_be_omitted():
    """A `pre_mix` defaulting to this sublayer's own `pre` would be the unshifted form, which runs and is wrong, and whose
    effect at the released parameters is too small for a numerical test to be sure of; so it is required."""
    assert inspect.signature(D.hc_collapse).parameters["pre_mix"].default is inspect.Parameter.empty


def test_sinkhorn_truncates_under_the_released_prior():
    """20 iterations are part of the model, but only under the released prior (comb base 0 on the diagonal, -8 off it),
    which is what a test must use: with a flat base the loop reaches its fixed point within 20 passes, and a test on random
    weights would conclude it converges and pass whatever the count. Under the released prior the columns are exact after
    the last column step, the rows are not, more passes keep converging, and they give a DIFFERENT matrix."""
    hc, eps, iters = 4, 1e-6, 20
    mixes = torch.randn(64, (2 + hc) * hc, generator=torch.Generator().manual_seed(1))
    scale = torch.full((3,), 0.1)
    prior = torch.zeros((2 + hc) * hc)
    prior[2 * hc :] = (torch.eye(hc) * 8 - 8).flatten()
    c20, c400 = (D.hc_comb(mixes, scale, prior, hc, n, eps) for n in (iters, 400))
    col20, row20 = (c20.sum(-2) - 1).abs().max().item(), (c20.sum(-1) - 1).abs().max().item()
    assert col20 < 1e-5
    assert row20 > 10 * col20
    assert (c400.sum(-1) - 1).abs().max().item() < row20
    assert (c20 - c400).abs().max().item() > 1e-5
    flat = torch.zeros((2 + hc) * hc)
    assert torch.equal(D.hc_comb(mixes, scale, flat, hc, iters, eps), D.hc_comb(mixes, scale, flat, hc, 400, eps))


def test_pre_and_post_are_the_two_sigmoid_forms():
    hc, eps = 4, 1e-6
    mixes = torch.randn(2, 3, (2 + hc) * hc, generator=torch.Generator().manual_seed(0))
    scale, base = torch.tensor([0.3, 0.7, 0.1]), torch.randn((2 + hc) * hc, generator=torch.Generator().manual_seed(3))
    pre = D.hc_pre_from_logit(D.hc_pre_logit(mixes, scale, base, hc), eps)
    post = D.hc_post(mixes, scale, base, hc)
    torch.testing.assert_close(pre, torch.sigmoid(mixes[..., :hc] * 0.3 + base[:hc]) + eps)
    torch.testing.assert_close(post, 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * 0.7 + base[hc : 2 * hc]))
    assert pre.dtype == post.dtype == torch.float32


# ---------------------------------------------------------------------------------------- router and SwiGLU
def test_the_router_picks_with_the_bias_and_weights_without_it():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(8, 16, generator=g)
    bias = torch.randn(16, generator=g) * 5.0  # large enough to change the choice
    w, idx = D.route(logits, bias, top_k=4, norm_prob=True, scale=1.5, gate_temp=1.0)
    assert w.shape == idx.shape == (8, 4)
    torch.testing.assert_close(w.sum(-1), torch.full((8,), 1.5), rtol=0, atol=1e-5)
    scores = torch.sqrt(torch.nn.functional.softplus(logits.float()))
    assert torch.equal(idx, torch.topk(scores + bias, 4, dim=-1).indices)  # the biased scores choose the experts
    want = scores.gather(-1, idx)
    want = want / (want.sum(-1, keepdim=True) + 1e-20) * 1.5
    torch.testing.assert_close(w, want, rtol=0, atol=1e-6)
    assert not torch.equal(idx, torch.topk(scores, 4, dim=-1).indices), "the bias did not change the choice"


def test_gate_temp_is_required_and_divides_the_logits():
    assert inspect.signature(D.route).parameters["gate_temp"].default is inspect.Parameter.empty
    logits = torch.randn(4, 8, generator=torch.Generator().manual_seed(5)) * 3.0
    w1, _ = D.route(logits, None, top_k=2, norm_prob=False, scale=1.0, gate_temp=1.0)
    w2, idx = D.route(logits, None, top_k=2, norm_prob=False, scale=1.0, gate_temp=2.0)
    assert not torch.allclose(w1, w2)
    half = torch.sqrt(torch.nn.functional.softplus(logits / 2.0))  # not sqrt(softplus(x)) / 2
    torch.testing.assert_close(w2, half.gather(-1, idx), rtol=0, atol=1e-6)


def test_the_router_does_not_normalise_a_single_expert():
    """At k = 1 the reference skips the normalisation (it would make every weight 1): the weight is the score times scale."""
    logits = torch.randn(3, 8, generator=torch.Generator().manual_seed(6))
    w, idx = D.route(logits, None, top_k=1, norm_prob=True, scale=2.0, gate_temp=1.0)
    scores = torch.sqrt(torch.nn.functional.softplus(logits))
    torch.testing.assert_close(w, 2.0 * scores.gather(-1, idx))
    assert not torch.allclose(w, torch.full_like(w, 2.0))


def test_swiglu_clamps_the_gate_from_above_only():
    gate = torch.tensor([[-50.0, 0.0, 50.0]])
    up = torch.ones(1, 3)
    out = D.clamped_swiglu(gate, up, 10.0)
    sym = torch.nn.functional.silu(gate.clamp(-10.0, 10.0)) * up.clamp(-10.0, 10.0)
    assert abs(out[0, 0].item()) < 1e-6, "silu(-50) vanishes; it does not saturate at silu(-10)"
    assert not torch.allclose(out, sym)
    torch.testing.assert_close(D.clamped_swiglu(gate, up, 0.0), torch.nn.functional.silu(gate) * up)  # 0: no clamp
    assert D.clamped_swiglu(gate, 20 * up, 10.0)[0, 2] == torch.nn.functional.silu(torch.tensor(10.0)) * 10.0


# ------------------------------------------------------------------------------------- the top-k floor
def bf16_device_topk(real):
    """A top-k that computes in bfloat16 and answers a row holding NaN or -inf with the id 0xFFFFFFFF, as an accelerator's
    top-k may for a row it cannot rank; a row with only SOME -inf entries is not known to behave so, and takes the worst
    case here."""

    def topk(x, k, dim=-1, largest=True, sorted=True, out=None):  # noqa: A002 - torch.topk's signature
        xb = x.to(torch.bfloat16)
        r = real(xb.float(), k, dim=dim, largest=largest, sorted=sorted)
        bad = ~torch.isfinite(xb).all(dim=-1, keepdim=True)
        return torch.return_types.topk((r.values, torch.where(bad, torch.full_like(r.indices, 0xFFFFFFFF), r.indices)))

    return topk


def test_safe_topk_replaces_nan_and_minus_inf_and_clamps():
    s = torch.tensor([[[float("nan"), 1.0, float("-inf"), 3.0]]])
    assert safe_topk(s, 2).tolist() == [[[3, 1]]]


def test_the_floor_is_finite_in_bfloat16_too():
    """float32's lowest value is -inf once cast to bfloat16, which would undo the replacement in front of a top-k that runs
    in bfloat16; the floor is the larger of the dtype's and bfloat16's, which is finite in both."""
    assert torch.isneginf(torch.tensor(torch.finfo(torch.float32).min).to(torch.bfloat16))  # the hazard itself
    assert torch.isfinite(torch.tensor(D.topk_floor(torch.float32)).to(torch.bfloat16))
    assert D.topk_floor(torch.float32) == torch.finfo(torch.bfloat16).min
    seen = []
    real = torch.topk
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, "topk", lambda x, k, **kw: (seen.append(x), real(x, k, **kw))[1])
        safe_topk(torch.tensor([[float("nan"), 1.0, float("-inf"), 3.0]]), 2)
    assert seen and torch.isfinite(seen[0].to(torch.bfloat16)).all()


def test_a_bfloat16_device_topk_still_picks_the_real_entries():
    """The indexer's masked row (unreachable entries -inf) and a router row with a NaN expert score must still pick the
    reachable entries through a bfloat16 top-k that fails on non-finite rows: with the replacement at float32's lowest
    value both rows would come back as the out-of-range id, clamped to the last column, which is in range and wrong."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, "topk", bf16_device_topk(torch.topk))
        score = torch.tensor([[[0.5, float("-inf"), 2.0, float("-inf"), 1.0, float("-inf")]]])
        assert sorted(safe_topk(score, 2).flatten().tolist()) == [2, 4]
        logits = torch.tensor([[0.3, 2.0, float("nan"), -1.0, 1.5, 0.1, -0.2, 0.8]])
        _, idx = D.route(logits, torch.zeros(8), 2, True, 1.5, 1.0)
        assert sorted(idx.flatten().tolist()) == [1, 4]


def test_ids_a_device_top_k_returns_out_of_range_are_clamped_into_the_row(monkeypatch):
    """A device top-k may answer 0xFFFFFFFF for every id of a row it cannot rank. Whatever the top-k returns, the ids that
    feed a gather or scatter leave `safe_topk` and `route` inside the row: here every id of every row is out of range."""
    real = torch.topk

    def hostile(x, k, dim=-1, largest=True, sorted=True, out=None):  # noqa: A002 - torch.topk's signature
        r = real(x, k, dim=dim, largest=largest, sorted=sorted)
        return torch.return_types.topk((r.values, torch.full_like(r.indices, 0xFFFFFFFF)))

    monkeypatch.setattr(torch, "topk", hostile)
    idx = safe_topk(torch.randn(2, 3, 8), 4)
    assert idx.shape == (2, 3, 4) and ((idx >= 0) & (idx < 8)).all() and (idx == 7).all()
    _, ids = D.route(torch.randn(5, 16), torch.zeros(16), 3, True, 1.0, 1.0)
    assert ids.shape == (5, 3) and ((ids >= 0) & (ids < 16)).all()


def test_the_top_k_is_called_in_its_function_form(monkeypatch):
    """`torch.topk(x, k, ...)`, never the method `x.topk(k)`: a device lowering replaces the function (a Tensor method
    cannot be intercepted the same way)."""
    calls = []
    real = torch.topk
    monkeypatch.setattr(torch, "topk", lambda x, k, **kw: (calls.append(k), real(x, k, **kw))[1])
    safe_topk(torch.randn(2, 8), 3)
    D.route(torch.randn(2, 8), torch.zeros(8), 2, True, 1.0, 1.0)
    assert calls == [3, 2]


@pytest.mark.parametrize("temp", [0, -1.0, float("inf"), float("nan")])
def test_a_router_temperature_that_is_not_finite_and_positive_is_refused(hf, temp):
    c = {**hf, "text_config": {**hf["text_config"], "gate_temp": temp}}
    with pytest.raises(ValueError, match="gate_temp"):
        ModelConfig.from_config_dict(c, ())
    ok = {**hf, "text_config": {**hf["text_config"], "gate_temp": 2.5}}
    assert ModelConfig.from_config_dict(ok, ()).v41.gate_temp == 2.5
    assert ModelConfig.from_config_dict(hf, ()).v41.gate_temp == 1.0
