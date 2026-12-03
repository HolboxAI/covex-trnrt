"""The Qwen3.5 family through the real engine (LLMEngine: dispatch, loader, runner, scheduler, state pool, radix cache) on
the CPU, against transformers 5.17.0 `qwen3_5`.

Tiny random model of tests/test_qwen3_5_model.py (5 layers: Gated DeltaNet at 0, 2, 3, gated attention at 1, 4; hidden 64;
vocab 128; fp32; tp=1), page size 4, 128 pages, 3 seats, prefill chunks of at most 8 tokens.
- greedy generation of several requests of different lengths at once (chunked prefill, batched decode, overlap
  scheduling) equals transformers' greedy token for token;
- a prompt that extends an earlier one resumes from a Gated DeltaNet state checkpoint (20 cached tokens) and
  generates what a cold engine does, at tp=1 (chunks of 8 and one chunk) and tp=2.
"""

from __future__ import annotations

import pytest
import torch

from tests.qwen3_5_util import hf_causal_lm
from trnrt.engine.request import SamplingParams


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    hf = hf_causal_lm(seed=3)
    path = str(tmp_path_factory.mktemp("qwen35_engine"))
    hf.save_pretrained(path)
    return hf, path


def engine(path, **kw):
    from trnrt.config import EngineConfig
    from trnrt.engine.engine import LLMEngine

    base = {
        "model_path": path,
        "device": "cpu",
        "dtype": torch.float32,
        "page_size": 4,
        "num_pages": 128,
        "max_num_seqs": 3,
        "max_model_len": 128,
        "max_prefill_tokens": 8,
    }
    base.update(kw)
    return LLMEngine(EngineConfig(**base))


def greedy(hf, prompt, n):
    out = hf.generate(torch.tensor([prompt]), max_new_tokens=n, do_sample=False, eos_token_id=-1, pad_token_id=0)
    return out[0, len(prompt) :].tolist()


def prompts(lengths, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(2, 128, (n,), generator=g).tolist() for n in lengths]


def test_engine_greedy_equals_transformers(tiny):
    hf, path = tiny
    eng = engine(path)
    assert eng.runner.state is not None and eng.scheduler.cfg.recurrent
    ps = prompts((5, 17, 11), 1)
    sp = SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True)
    for p, r in zip(ps, eng.generate(ps, sp)):
        assert r.output_ids == greedy(hf, p, 8)


@pytest.mark.parametrize("chunk", [8, 64], ids=["chunks-of-8", "one-chunk-in-chunk-checkpoint"])
def test_a_prefix_hit_resumes_from_a_state_checkpoint(tiny, chunk):
    """The first prompt (22 tokens) leaves a checkpoint at its last page boundary (20), written between chunks (chunks of
    8) or inside the one chunk (64); the longer prompt resumes there."""
    hf, path = tiny
    base = prompts((22,), 2)[0]
    longer = base + prompts((9,), 3)[0]
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    eng = engine(path, max_prefill_tokens=chunk)
    (first,) = eng.generate([base], sp)
    (hit,) = eng.generate([longer], sp)
    assert first.num_cached_tokens == 0
    assert hit.num_cached_tokens == 20
    assert hit.output_ids == greedy(hf, longer, 6)
    (cold,) = engine(path, max_prefill_tokens=chunk).generate([longer], sp)
    assert cold.num_cached_tokens == 0 and cold.output_ids == hit.output_ids


def test_requests_sharing_a_prefix_in_one_batch(tiny):
    """Three prompts with a common 13-token prefix submitted together: whatever the scheduler shares or recomputes, each
    generates what transformers does."""
    hf, path = tiny
    common = prompts((13,), 4)[0]
    ps = [common + t for t in prompts((4, 9, 15), 5)]
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    for p, r in zip(ps, engine(path).generate(ps, sp)):
        assert r.output_ids == greedy(hf, p, 6)


def test_two_tensor_parallel_ranks_serve_the_same_tokens(tiny):
    """tp=2 (the CPU engine's gloo ranks): each rank holds one of the 2 key heads and 2 of the 4 value heads of every Gated
    DeltaNet layer, one of the 2 KV heads of every attention layer and half of the MLP. Greedy tokens equal transformers',
    and a prefix hit resumes from a state checkpoint (20 cached tokens)."""
    hf, path = tiny
    eng = engine(path, tp=2)
    try:
        ps = prompts((5, 17, 11), 1)
        sp = SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True)
        for p, r in zip(ps, eng.generate(ps, sp)):
            assert r.output_ids == greedy(hf, p, 8)
        base = prompts((22,), 2)[0]
        longer = base + prompts((9,), 3)[0]
        eng.generate([base], sp)
        (hit,) = eng.generate([longer], sp)
        assert hit.num_cached_tokens == 20 and hit.output_ids == greedy(hf, longer, 8)
    finally:
        eng.close()
