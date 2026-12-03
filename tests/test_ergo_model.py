"""Amazon Ergo (models/ergo.py) through the real dispatch (ModelConfig.from_pretrained, then loader.load_model) against the
reference arithmetic of transformers 5.25.1 (tests/reference/ergo_hf.py), driven through tests/family_harness.py's
paged caches.

Model: tests/ergo_util.py's TINY (hidden 64, 4 query / 2 KV heads of 16, 6 layers with layers 2 and 5 global, a
sliding window of 6 keys, a dense layer 0 of 96, 8 experts of 32 with top 3, a shared expert of 48, vocab 160), fp32,
saved in the released checkpoint's names and layouts. Prompt of 20 tokens in chunks of 5 (padded to 8), then 6
teacher-forced decode steps: every key older than 6 positions is outside the sliding layers' window. Every position's
logits must match the reference within 1e-4 absolute (logits of order 1 to 5; measured errors ~4e-6). tp=2 and tp=4 run
the ranks as threads with an in-process all-reduce (tests/glm_moe_dsa_ref.py Ranks): at tp=2 each rank holds 2 query
heads and 1 KV head, at tp=4 one query head and a replicated KV head; the experts are expert-parallel (4 or 2 whole
experts a rank); the dense MLP and the shared expert are split.

transformers' own Ergo (5.25.1 and later) is not installed in the test environment (it pins 5.17.0);
test_reference_equals_transformers compares the reference with it wherever it is, and was run with 5.25.1: equal at 0.0 in
fp32 and bf16, the checkpoint read by from_pretrained to exactly the reference's state dict.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from tests import ergo_util as U
from tests.family_harness import Harness
from tests.glm_moe_dsa_ref import Ranks
from trnrt.models.config import ModelConfig

ATOL = 1e-4
# bf16 against the bf16 reference: the same roundings except the order of a few sums (the routed experts per rank, the
# paged attention's). Measured 0.012 to 0.015 over five prompts; 0.05 leaves a 3x margin.
BF16_ATOL = 0.05
PROMPT, DECODE = 20, 6


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    c = U.config()
    w = U.checkpoint(c, seed=1)
    path = U.save(str(tmp_path_factory.mktemp("ergo_tiny")), c, w)
    mx = U.save(str(tmp_path_factory.mktemp("ergo_tiny_mxfp4")), c, w, quant="mxfp4")
    return c, w, path, mx


def _ids(seed: int = 3, n: int = PROMPT + DECODE) -> list[int]:
    return torch.randint(3, 160, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def _run(model, ids: list[int]) -> torch.Tensor:
    """fp32 logits [len(ids), V] of every position: the prompt in padded chunks of 5, then teacher-forced decode steps."""
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    parts = [h.prefill(ids[a : min(a + 5, PROMPT)], start=a, seq=1, bucket=8) for a in range(0, PROMPT, 5)]
    parts += [h.decode([ids[p]], [p], seqs=[1]) for p in range(PROMPT, len(ids))]
    return torch.cat(parts)


# The released Amazon-FMR/Ergo config.json's values (revision 746d7568105afa62f08e88f7632cef007897e1be).
RELEASED = {
    "architectures": ["ErgoForCausalLM"], "bos_token_id": 2, "eos_token_id": 1, "first_dense_intermediate_size": 32768,
    "global_attention_every_n_layers": 4, "global_attention_scale": None, "head_dim": 128, "hidden_size": 8192,
    "intermediate_size": 4096, "local_attention_window": 512, "max_position_embeddings": 1048576,
    "model_flavor": "55b", "model_type": "ergo", "moe_expert_output_rms_norm": True, "moe_intermediate_size": 4096,
    "moe_latent_size": 0, "moe_load_balance_strategy": "deepseek", "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk", "num_attention_heads": 64, "num_dense_blocks": 1, "num_experts": 256,
    "num_experts_per_tok": 8, "num_hidden_layers": 64, "num_key_value_heads": 8, "pad_token_id": 0,
    "quantization_config": {"quant_method": "mxfp4"}, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192, "source_tp_size": 1, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "vocab_size": 262144,
}  # fmt: skip


def test_the_released_config_parses():
    """64 layers: the 16 global ones (3, 7, ..., 63) without RoPE, the 48 others with a 512-key window; layer 0 dense; MXFP4
    experts (kept FP8 on a device: quant_expert_block set); generation_config's two EOS ids win over config.json's."""
    from trnrt.models.ergo import ErgoConfig, config_from_hf, rank_weight_bytes

    cfg = config_from_hf(ModelConfig, RELEASED, (1, 248))
    assert isinstance(cfg, ErgoConfig) and cfg.num_layers == 64 and cfg.eos_token_ids == (1, 248)
    glob = [i for i, w in enumerate(cfg.windows) if w == 0]
    assert glob == list(range(3, 64, 4)) and set(cfg.windows) == {0, 512}
    assert all((s.rope_dim == 0) == (w == 0) for s, w in zip(cfg.attn_layers, cfg.windows))
    assert cfg.moe_layers == tuple(range(1, 64)) and cfg.intermediate_size == 32768
    assert cfg.expert_quant == "mxfp4" and cfg.quant_expert_block is not None
    assert cfg.head_dim == 128 and cfg.routed_scaling_factor == pytest.approx(8**0.5)
    # One rank's weights at tp = 64 (4 whole FP8 experts a layer): under the 24 GiB of a trn2 logical core.
    gib = rank_weight_bytes(cfg, 64) / 2**30
    assert 15 < gib < 20, gib


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"global_attention_scale": 2.0}, "global_attention_scale"),
        ({"quantization_config": {"quant_method": "mxfp8"}}, "MXFP4"),
        ({"moe_routing_method": "softmax_topk"}, "moe_routing_method"),
        ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}, "default rotary"),
        ({"head_dim": 256}, "head_dim"),
    ],
)
def test_configs_it_does_not_serve_are_refused(over, match):
    from trnrt.models.ergo import config_from_hf

    with pytest.raises(NotImplementedError, match=match):
        config_from_hf(ModelConfig, {**RELEASED, **over}, ())


def test_dispatch_builds_the_family_model(tiny):
    from trnrt.models.ergo import ErgoConfig, ErgoForCausalLM

    _, _, path, _ = tiny
    cfg = ModelConfig.from_pretrained(path)
    assert isinstance(cfg, ErgoConfig) and cfg.windows == (6, 6, 0, 6, 6, 0)
    model = U.ours(path)
    assert isinstance(model, ErgoForCausalLM) and model.window == 6
    assert not model.state_layers() and len(model.kv_layers()) == 6
    assert model.kv_shapes() == [((2, 16), (2, 16))] * 6
    assert model.embed.dtype == model.norm.dtype == torch.float32


def test_every_position_matches_at_tp1_and_greedy_is_identical(tiny):
    c, w, path, _ = tiny
    ids = _ids()
    want = U.reference_logits(w, c, ids)
    got = _run(U.ours(path), ids)
    assert got.shape == want.shape == (PROMPT + DECODE, 160)
    torch.testing.assert_close(got, want, atol=ATOL, rtol=0)
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    # a free-running greedy decode, each token checked against the reference's full forward
    h = Harness(U.ours(path), page_size=4, num_pages=64, seqs=1)
    seq = ids[:PROMPT]
    logits = h.prefill(seq, start=0, seq=0, bucket=32)[-1]
    for _ in range(DECODE):
        nxt = int(logits.argmax())
        assert nxt == int(U.reference_logits(w, c, seq)[-1].argmax())
        seq.append(nxt)
        logits = h.decode([nxt], [len(seq) - 1], seqs=[0])[0]


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_and_expert_parallel_ranks_match_the_reference(tiny, tp):
    c, w, path, _ = tiny
    ids = _ids(10)
    want = U.reference_logits(w, c, ids)
    ranks = Ranks(tp)
    models = [U.ours(path, tp_rank=r, tp_size=tp) for r in range(tp)]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
        assert m.layers[0].nh == 4 // tp and m.layers[0].nkv == (2 // tp if tp <= 2 else 1)
        assert m.layers[1].ep_ids.tolist() == list(range(r * 8 // tp, (r + 1) * 8 // tp))
    for o in ranks.run(lambda r: _run(models[r], ids)):
        torch.testing.assert_close(o, want, atol=ATOL, rtol=0)


def test_vocab_parallel_head_at_tp2(tiny):
    c, w, path, _ = tiny
    ids = _ids(11)
    want = U.reference_logits(w, c, ids)
    ranks = Ranks(2)
    models = [U.ours(path, tp_rank=r, tp_size=2, vocab_parallel=True) for r in range(2)]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
        assert m.embed.shape == (80, 64)
    for o in ranks.run(lambda r: _run(models[r], ids)):
        torch.testing.assert_close(o, want, atol=ATOL, rtol=0)


@pytest.mark.parametrize("keep_fp8", [False, True], ids=["dequantized", "fp8-per-row"])
def test_mxfp4_experts_load_exactly(tiny, keep_fp8):
    """The same experts stored as MXFP4 codes (uint8 [E, out, in / 2], e8m0 scales [E, out, in / 32]) give bit-identical
    logits to the unquantized layout: decoded exactly, and with keep_fp8 refit to e4m3 with one power-of-two scale per
    output row, which dequantizes to exactly the same weights."""
    _, _, path, mx = tiny
    ids = _ids(12)
    want = _run(U.ours(path), ids)
    model = U.ours(mx, keep_fp8=keep_fp8)
    layer = model.layers[1]
    if keep_fp8:
        assert layer.w_up.dtype == torch.float8_e4m3fn and layer.w_up_scale.shape == (8, 32, 1)
        assert torch.equal(torch.log2(layer.w_up_scale).round(), torch.log2(layer.w_up_scale))  # powers of two
    else:
        assert layer.w_up.dtype == torch.float32 and layer.w_up_scale is None
    assert torch.equal(_run(model, ids), want)
    assert model.refit_stats.get("rounded", 0) == 0  # these rows span at most 5 binades: every value lands exactly


def test_rows_spanning_more_than_13_binades_round_only_their_smallest_values(tiny, tmp_path):
    """Released Ergo has expert rows whose 32-blocks span more than 13 binades (layers 5, 61 and 62's down_proj); as FP8
    with one scale per row their smallest values fall between e4m3's subnormal steps. They round there, by at most
    2^-10 / 120 ~ 8.1e-6 of the row's largest value, and nothing else changes: here one block of one row is 2^-24 below
    the rest, its values rounded, and the logits move by under 1e-5."""
    c, w, _, _ = tiny
    w = dict(w)
    up = w["layers.1.feed_forward.up_proj"].clone()  # [E, in, out]
    up[0, :32, 0] *= 2.0**-24  # expert 0, output row 0, the first 32-block of its inputs
    w["layers.1.feed_forward.up_proj"] = up
    exact = U.save(str(tmp_path / "exact"), c, w)
    mx = U.save(str(tmp_path / "mx"), c, w, quant="mxfp4")
    ids = _ids(16)
    want = _run(U.ours(exact), ids)
    model = U.ours(mx, keep_fp8=True)
    st = model.refit_stats
    assert 0 < st["rounded"] <= 32 and st["max_rel"] <= 2.0**-10 / 120
    assert (_run(model, ids) - want).abs().max() < 1e-5
    assert torch.equal(_run(U.ours(mx, keep_fp8=False), ids), want)  # decoded without the refit: exact


def test_the_refit_refuses_values_that_are_not_mxfp4():
    from trnrt.models.ergo import refit_rows

    w = torch.randn(4, 64, generator=torch.Generator().manual_seed(0))  # 24 significant bits: not e2m1 values
    with pytest.raises(ValueError, match="not MXFP4"):
        refit_rows(w, 240.0, name="x")


def test_rotary_tables_hold_the_phase_at_long_positions():
    """Angles split at 1024 positions and joined in fp32 stay within 1e-6 of float64 cos / sin up to position 2^20, where
    a plain fp32 angle is off by up to ~0.1 (the reason for the split; the reference computes in float64)."""
    from trnrt.models.ergo import rope_cos_sin, rope_tables

    d, theta = 128, 1e6
    pos = torch.tensor([0, 1, 511, 512, 1023, 1024, 4097, 70001, 524287, 1048575])
    cos, sin = rope_cos_sin(rope_tables(d, theta, 1 << 20), pos)
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    ang = pos.double().unsqueeze(-1) * inv.double()
    assert (cos.double() - ang.cos()).abs().max() < 1e-6 and (sin.double() - ang.sin()).abs().max() < 1e-6
    naive = pos.float().unsqueeze(-1) * inv
    assert (naive.cos().double() - ang.cos()).abs().max() > 1e-3


def test_the_runners_traced_layer_groups_compute_the_same(tiny):
    """ModelRunner runs a prefill chunk as prep_prefill, then group_fn over runs of layers with the window bias as bias_w
    (model_runner._piecewise), then the head: two groups (layers 0-2, 3-5) give the reference's logits."""
    c, w, path, _ = tiny
    model = U.ours(path)
    h = Harness(model, page_size=4, num_pages=64, seqs=1)
    ids = _ids(13, 16)
    pos = torch.arange(16)
    table = torch.tensor(h.pages(0)[:4])
    hidden, attn = model.prep_prefill(torch.tensor(ids), pos, table)
    bias, tab = attn[None]
    bias_w = attn[model.window][0]
    for idxs in (range(3), range(3, 6)):
        ts = [t for i in idxs for t in model.layer_tensors(i)]
        hidden = model.group_fn(idxs)(hidden, pos, h._slots(0, pos), tab, bias, tab, bias_w, *ts)
    got = model._head(model._final(hidden))
    torch.testing.assert_close(got, U.reference_logits(w, c, ids), atol=ATOL, rtol=0)
    # layers 0 (dense), 1 (MoE) and 2 (global) are three kinds; 1 and 4 (sliding MoE) are one
    kinds = [model.layer_kind(i) for i in range(6)]
    assert len({kinds[0], kinds[1], kinds[2]}) == 3 and kinds[1] == kinds[4] and kinds[2] == kinds[5]


def test_bf16_matches_the_bf16_reference(tiny):
    """bf16 (as served): the residual stream, embedding and norms stay fp32, the blocks run in bf16. Compared with the
    reference run the same way (bf16 blocks, fp32 kept modules; equal to transformers' bf16 at 0.0): every position
    within BF16_ATOL. Against the fp32 reference this random tiny model moves by up to ~1.9 in bf16 (transformers' own
    bf16 forward does too), so fp32 is not the yardstick here."""
    c, w, path, _ = tiny
    ids = _ids(14)
    model = U.ours(path, dtype=torch.bfloat16)
    assert model.layers[0].wqkv.dtype == torch.bfloat16 and model.layers[0].in_norm.dtype == torch.float32
    got, want = _run(model, ids), U.reference_logits(w, c, ids, dtype=torch.bfloat16)
    err = (got - want).abs().max().item()
    assert err < BF16_ATOL, err
    assert (got.argmax(-1) == want.argmax(-1)).float().mean() >= 0.9


def test_tp_that_does_not_fit_is_refused(tiny):
    _, _, path, _ = tiny
    with pytest.raises(ValueError, match="tp=3"):
        U.ours(path, tp_rank=0, tp_size=3)


def test_speculative_decoding_is_refused(tiny):
    _, _, path, _ = tiny
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        U.ours(path, mtp=True)


def test_truncated_config_keeps_the_windows(tiny):
    _, _, path, _ = tiny
    cfg = ModelConfig.from_pretrained(path).truncated(3)
    assert cfg.num_layers == 3 and cfg.windows == (6, 6, 0) and dataclasses.is_dataclass(cfg)


def test_reference_equals_transformers(tiny):
    """The transcription in tests/reference/ergo_hf.py against transformers' own ErgoForCausalLM (5.25.1 and later),
    reading the same released-layout checkpoint: the state dicts equal, the logits equal in fp32."""
    transformers = pytest.importorskip("transformers")
    try:
        from transformers import ErgoForCausalLM
    except ImportError:
        pytest.skip(f"transformers {transformers.__version__} has no Ergo (5.25.1 and later do)")
    from tests.reference import ergo_hf

    c, w, path, _ = tiny
    hf = ErgoForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager", use_kernels=False)
    sd, conv = hf.eval().state_dict(), ergo_hf.convert(w)
    assert set(sd) == set(conv)
    assert all(torch.equal(sd[k].float(), conv[k].float()) for k in conv)
    ids = _ids(15)
    want = hf(torch.tensor([ids])).logits[0].float()
    assert torch.equal(U.reference_logits(w, c, ids), want)
    torch.testing.assert_close(_run(U.ours(path), ids), want, atol=ATOL, rtol=0)
