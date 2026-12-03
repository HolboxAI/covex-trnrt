"""The Qwen3.5 dense family, whole model, on the CPU against transformers 5.17.0 `qwen3_5`.

A tiny random Qwen3_5ForCausalLM (5 layers: Gated DeltaNet at 0, 2, 3 and gated attention at 1, 4; hidden 64, 4 query /
2 KV heads of 32 with rotary dim 8, 2 key / 4 value linear heads of 16 / 24, MLP 96, vocab 128; fp32, tp=1) is saved with
save_pretrained and loaded through ModelConfig.from_pretrained and trnrt.models.loader.load_model, the real dispatch.
Logits of every position, from chunked prefill (padded chunks) and batched decode through paged caches and state rows
(tests/family_harness.py), are compared with transformers' full forward: max abs error under LOGIT_TOL (fp32 rounding
of two different summation orders; the logits are of order 1). Greedy tokens are compared exactly, against
transformers' generate.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from tests.family_harness import Harness
from tests.qwen3_5_util import hf_causal_lm, ours, randomize, text_config
from trnrt.models.config import AttnSpec, LinearSpec, ModelConfig
from trnrt.models.qwen3_5 import Qwen35Config, Qwen35ForCausalLM

LOGIT_TOL = 5e-5


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    hf = hf_causal_lm(seed=0)
    path = str(tmp_path_factory.mktemp("qwen35_tiny"))
    hf.save_pretrained(path)
    return hf, path


def ids(n, seed):
    return torch.randint(2, 128, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def hf_logits(hf, tokens):
    return hf(torch.tensor([tokens])).logits[0]


def prefill_all(h: Harness, tokens, seq, chunk=16, **kw):
    """Every position's logits of `tokens` prefilled in padded chunks of `chunk` rows."""
    return torch.cat(
        [h.prefill(tokens[s : s + chunk], start=s, seq=seq, bucket=chunk, **kw) for s in range(0, len(tokens), chunk)]
    )


def test_dispatch_builds_the_decoder_and_the_config(tiny):
    _, path = tiny
    cfg = ModelConfig.from_pretrained(path)
    assert isinstance(cfg, Qwen35Config) and cfg.architecture == "Qwen3_5ForCausalLM"
    kinds = [type(s) for s in cfg.attn_layers]
    assert kinds == [LinearSpec, AttnSpec, LinearSpec, LinearSpec, AttnSpec]
    assert cfg.attn_layers[1] == AttnSpec(4, 2, 32, 32, 8, 10000.0)
    assert (cfg.attn_layers[0].num_k_heads, cfg.attn_layers[0].num_v_heads) == (2, 4)
    model = ours(path)
    assert isinstance(model, Qwen35ForCausalLM)
    assert [layer.spec for layer in model.state_layers()] == [cfg.attn_layers[i] for i in (0, 2, 3)]
    assert model.kv_shapes() == [((2, 32), (2, 32))] * 2
    assert model.state_shapes() == [((3, 2 * 2 * 16 + 4 * 24), (4, 16, 24))] * 3


def test_chunked_prefill_and_batched_decode_match_transformers(tiny):
    hf, path = tiny
    A, B = ids(45 + 6, 1), ids(29 + 6, 2)  # prompts of 45 and 29 tokens, then 6 teacher-forced decode steps each
    want_a, want_b = hf_logits(hf, A), hf_logits(hf, B)
    h = Harness(ours(path), page_size=16, num_pages=64, seqs=4)
    got_a = prefill_all(h, A[:45], seq=0)
    got_b = prefill_all(h, B[:29], seq=1)
    assert (got_a - want_a[:45]).abs().max().item() < LOGIT_TOL
    assert (got_b - want_b[:29]).abs().max().item() < LOGIT_TOL
    worst = 0.0
    for i in range(6):  # both sequences in one decode batch, at different positions
        got = h.decode([A[45 + i], B[29 + i]], [45 + i, 29 + i], seqs=[0, 1])
        worst = max(worst, (got[0] - want_a[45 + i]).abs().max().item(), (got[1] - want_b[29 + i]).abs().max().item())
    assert worst < LOGIT_TOL, worst


def test_prefill_chunks_of_one_to_three_rows_are_chunks(tiny):
    """A prefill chunk of 1, 2 or 3 rows carries the runner's [row, ckpt_row, k] state slot, whose length equals a decode
    batch's of 3: the block table's rank ([P], not [B, P]) makes it a chunk. Every position against transformers."""
    hf, path = tiny
    A = ids(18, 9)
    want = hf_logits(hf, A)
    for chunk in (1, 2, 3):
        got = prefill_all(Harness(ours(path)), A, seq=0, chunk=chunk)
        assert (got - want).abs().max().item() < LOGIT_TOL, chunk


def test_decode_from_position_zero_one_token_at_a_time(tiny):
    """No prefill: every token of a sequence is a decode step, the first one from zero state."""
    hf, path = tiny
    A = ids(20, 5)
    want = hf_logits(hf, A)
    h = Harness(ours(path))
    worst = max((h.decode([A[i]], [i], seqs=[2])[0] - want[i]).abs().max().item() for i in range(20))
    assert worst < LOGIT_TOL, worst


def test_greedy_tokens_equal_transformers_generate(tiny):
    hf, path = tiny
    prompt = ids(37, 3)
    new = 14
    want = hf.generate(torch.tensor([prompt]), max_new_tokens=new, do_sample=False, eos_token_id=-1,
                       pad_token_id=0)[0, 37:].tolist()  # fmt: skip
    h = Harness(ours(path))
    logits = prefill_all(h, prompt, seq=0, chunk=16)
    tok = int(logits[-1].argmax())
    got = [tok]
    for i in range(new - 1):
        tok = int(h.decode([tok], [37 + i], seqs=[0])[0].argmax())
        got.append(tok)
    assert got == want


def test_in_chunk_checkpoint_then_resume_equals_no_checkpoint(tiny):
    """The prefix cache of a hybrid model: a chunk of 48 tokens saves the state after its first 32 into a checkpoint row;
    a second sequence with the same 32-token prefix (its KV pages copied, as the radix cache shares them) restores that
    row and prefills the rest. Its logits equal the cold run's, and a checkpoint is only a copy of the state."""
    hf, path = tiny
    A = ids(70, 7)
    want = hf_logits(hf, A)
    h = Harness(ours(path), page_size=16, num_pages=64, seqs=4, ckpt_rows=4)
    ckpt_row = 5  # rows: 0 scratch, 1..4 seats, 5..8 checkpoints
    cold = torch.cat([h.prefill(A[:48], 0, seq=0, bucket=48, ckpt=(32, ckpt_row)), h.prefill(A[48:], 48, seq=0)])
    assert (cold - want).abs().max().item() < LOGIT_TOL
    # share the first two KV pages of sequence 0 with sequence 1 and resume it from the checkpoint at position 32
    ps = h.ps
    for layer in h.model.kv_layers():
        for cache in (layer.k_cache, layer.v_cache):
            for j in range(2):
                src, dst = h.pages(0)[j] * ps, h.pages(1)[j] * ps
                cache[dst : dst + ps] = cache[src : src + ps]
    h.copy_state(ckpt_row, 2)
    warm = h.prefill(A[32:], 32, seq=1)
    assert (warm - want[32:]).abs().max().item() < LOGIT_TOL
    assert (warm - cold[32:]).abs().max().item() < LOGIT_TOL


def test_checkpoint_row_holds_the_state_after_k_rows(tiny):
    """The checkpoint row's conv window and recurrent state equal those of a sequence that stopped after k rows."""
    _, path = tiny
    A = ids(40, 9)
    h = Harness(ours(path), ckpt_rows=4)
    h.prefill(A, 0, seq=0, bucket=40, ckpt=(25, 5))
    ref = Harness(ours(path))
    ref.prefill(A[:25], 0, seq=0, bucket=40)
    for pool_h, pool_r in zip(h.conv + h.rec, ref.conv + ref.rec):
        assert (pool_h[5] - pool_r[1]).abs().max().item() < 1e-5


def test_released_layout_is_read_identically(tiny, tmp_path):
    """The composite Qwen3_5ForConditionalGeneration layout: weights under model.language_model.*, a vision tower and
    prediction-head tensors beside them. It loads to the same logits as the text-only save, bitwise."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    hf, path = tiny
    vision = {"depth": 1, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 64,
              "patch_size": 4, "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 16,
              "in_channels": 3}  # fmt: skip
    comp = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text_config().to_dict(), vision_config=vision))
    comp.eval()
    randomize(comp, seed=11)  # the vision weights too; the text part is replaced below by the tiny model's
    comp.model.language_model.load_state_dict(hf.model.state_dict())
    comp.lm_head.load_state_dict(hf.lm_head.state_dict())
    out = str(tmp_path / "composite")
    comp.save_pretrained(out)
    with safe_open(os.path.join(out, "model.safetensors"), "pt") as f:
        names = sorted(f.keys())
    assert any(n.startswith("model.language_model.layers.0.") for n in names)
    assert any(n.startswith("model.visual.") for n in names)
    # the prediction head's tensors, as the released checkpoint carries them (dummy values, never read)
    g = torch.Generator().manual_seed(0)
    save_file(
        {
            "mtp.fc.weight": torch.randn(64, 128, generator=g),
            "mtp.norm.weight": torch.zeros(64),
            "mtp.layers.0.mlp.up_proj.weight": torch.randn(96, 64, generator=g),
        },
        os.path.join(out, "mtp.safetensors"),
    )
    cfg = ModelConfig.from_pretrained(out)
    assert cfg.architecture == "Qwen3_5ForConditionalGeneration" and cfg.num_layers == 5
    A = ids(33, 4)
    got = prefill_all(Harness(ours(out)), A, seq=0)
    same = prefill_all(Harness(ours(path)), A, seq=0)
    assert torch.equal(got, same)
    assert (got - hf_logits(hf, A)).abs().max().item() < LOGIT_TOL
    with open(os.path.join(out, "config.json")) as f:
        assert json.load(f)["architectures"] == ["Qwen3_5ForConditionalGeneration"]


def test_the_runners_traced_layer_groups_compute_the_same(tiny):
    """ModelRunner runs layers through group_fn's flat views of each layer's attributes (models/plain.py): one group of
    all 5 layers over a 16-row prefill chunk gives the logits transformers does (max abs error under LOGIT_TOL)."""
    hf, path = tiny
    model = ours(path)
    h = Harness(model)
    A = ids(16, 6)
    pos = torch.arange(16)
    table = torch.tensor(h.pages(0)[:1])
    hidden, attn = model.prep_prefill(torch.tensor(A), pos, table)
    bias, tab = attn[None]
    tensors = [t for i in range(5) for t in model.layer_tensors(i)]
    out = model.group_fn(range(5))(hidden, pos, h._slots(0, pos), tab, bias, None, None, *tensors,
                                   state_slot=torch.tensor([1, 0, 16]))  # fmt: skip
    got = model._head(model._final(out))
    assert (got - hf_logits(hf, A)).abs().max().item() < LOGIT_TOL
    assert model.layer_kind(0) != model.layer_kind(1) and model.layer_kind(2) == model.layer_kind(3)


def test_bf16_keeps_the_state_dtypes_and_stays_near_the_fp32_reference(tiny):
    """bf16 weights: the conv window pool is bf16, the recurrent pool fp32 (the engine's state pool contract), and the
    logits of a 30-token prefill and a decode step are within 0.25 of transformers' fp32 ones (logits of order 1 to 3;
    bf16 has 8 bits of mantissa)."""
    hf, path = tiny
    A = ids(31, 8)
    want = hf_logits(hf, A)
    h = Harness(ours(path, dtype=torch.bfloat16))
    assert h.conv[0].dtype == torch.bfloat16 and h.rec[0].dtype == torch.float32
    assert (prefill_all(h, A[:30], seq=0) - want[:30]).abs().max().item() < 0.25
    assert (h.decode([A[30]], [30], seqs=[0])[0] - want[30]).abs().max().item() < 0.25
