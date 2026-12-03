"""Amazon Ergo (models/ergo.py) served through LLMEngine on the CPU: chunked prefill, batched decode with overlap
scheduling, the scheduler and the prefix cache over the real dispatch, loader and runner, against the reference arithmetic
of transformers 5.25.1 (tests/reference/ergo_hf.py).

Model: tests/ergo_util.py's TINY (6 layers, 2 of them global, a sliding window of 6 keys, 8 experts top 3), fp32. Engine:
page 4, prefill chunks of at most 8 tokens, three sequences at once. Ergo has no recurrent state, so the scheduler runs
without state checkpoints (recurrent False) and a prefix hit resumes any cached page. Prompts of 5, 17 and 11 tokens plus
6 generated ones run past the window. Greedy tokens must equal the reference's greedy (a full forward at every step)."""

from __future__ import annotations

import pytest
import torch

from tests import ergo_util as U
from tests.test_engine_kv_only import _engine
from trnrt.engine.request import SamplingParams


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    c = U.config()
    w = U.checkpoint(c, seed=2)
    path = U.save(str(tmp_path_factory.mktemp("ergo_engine")), c, w)
    mx = U.save(str(tmp_path_factory.mktemp("ergo_engine_mxfp4")), c, w, quant="mxfp4")
    return c, w, path, mx


def _greedy(c, w, ids: list[int], n: int) -> list[int]:
    out = list(ids)
    for _ in range(n):
        out.append(int(U.reference_logits(w, c, out)[-1].argmax()))
    return out[len(ids) :]


def _prompts(seed: int, lengths) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(3, 160, (n,), generator=g).tolist() for n in lengths]


def test_greedy_generation_matches_the_reference(tiny):
    c, w, path, _ = tiny
    eng = _engine(path)
    assert eng.runner.state is None and not eng.scheduler.cfg.recurrent
    assert eng.model.window == 6
    prompts = _prompts(1, (5, 17, 11))
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    reqs = eng.generate(prompts, sp)
    assert len(reqs) == len(prompts)
    for p, r in zip(prompts, reqs):
        assert r.output_ids == _greedy(c, w, p, 6)


def test_mxfp4_checkpoint_generates_the_same(tiny):
    """The MXFP4 checkpoint through the engine (its experts decoded exactly) generates what the unquantized one does."""
    c, w, _, mx = tiny
    prompts = _prompts(3, (9, 14))
    sp = SamplingParams(temperature=0.0, max_new_tokens=5, ignore_eos=True)
    for p, r in zip(prompts, _engine(mx).generate(prompts, sp)):
        assert r.output_ids == _greedy(c, w, p, 5)


def test_a_prefix_hit_resumes_from_the_cached_pages(tiny):
    """The second prompt extends the first: it resumes from the cached pages (every layer's keys and values, the sliding
    layers' included) and generates what a cold engine does."""
    c, w, path, _ = tiny
    base, extra = _prompts(2, (14, 5))
    longer = base + extra
    sp = SamplingParams(temperature=0.0, max_new_tokens=5, ignore_eos=True)
    eng = _engine(path)
    eng.generate([base], sp)
    (hit,) = eng.generate([longer], sp)
    assert hit.num_cached_tokens >= 12  # three 4-token pages of the shared prefix
    assert hit.output_ids == _greedy(c, w, longer, 5)
    (cold,) = _engine(path).generate([longer], sp)
    assert cold.num_cached_tokens == 0 and cold.output_ids == hit.output_ids


def test_speculative_decoding_is_refused(tiny):
    _, _, path, _ = tiny
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        _engine(path, spec_method="mtp")
