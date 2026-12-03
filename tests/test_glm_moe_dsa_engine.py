"""GLM-5.3 (models/glm_moe_dsa.py) served through LLMEngine on the CPU: chunked prefill, batched decode, the scheduler and
the prefix cache over the real dispatch, loader and runner, against transformers 5.17.0 glm_moe_dsa.

Reference: the reduced random fp32 model of tests/glm_moe_dsa_ref.py (6 layers, hidden 128, 8 experts, index_topk 8,
indexer types full, full, shared, shared, full, shared). Engine: page 4, prefill chunks of at most 8 tokens, three
sequences at once. Prompts of 5, 17 and 11 tokens plus 6 generated ones make contexts of up to 23 tokens, past
index_topk, so the selection is sparse and IndexShare layers read the scratch. Greedy tokens must equal the reference's
greedy (full forward at every step)."""

from __future__ import annotations

import pytest
import torch

from tests.glm_moe_dsa_ref import reference_model
from tests.test_engine_kv_only import _engine
from trnrt.engine.request import SamplingParams
from trnrt.models import topk as topk_mod


@pytest.fixture(scope="module")
def ref_dir(tmp_path_factory):
    ref = reference_model(seed=5)
    path = str(tmp_path_factory.mktemp("glm_moe_dsa_engine"))
    ref.save_pretrained(path)
    return ref, path


def _greedy(ref, ids: list[int], n: int) -> list[int]:
    out = list(ids)
    for _ in range(n):
        with torch.no_grad():
            out.append(int(ref(torch.tensor([out])).logits[0, -1].argmax()))
    return out[len(ids) :]


def _prompts(seed: int, lengths) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 94, (n,), generator=g).tolist() for n in lengths]


def test_greedy_generation_matches_the_reference_with_the_sparse_selection(ref_dir, monkeypatch):
    ref, path = ref_dir
    calls = []
    real = topk_mod.topk_mask
    monkeypatch.setattr(topk_mod, "topk_mask", lambda s, k: calls.append(tuple(s.shape)) or real(s, k))
    eng = _engine(path)
    assert eng.runner.state is None and not eng.scheduler.cfg.recurrent
    prompts = _prompts(1, (5, 17, 11))
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    reqs = eng.generate(prompts, sp)
    assert len(reqs) == len(prompts)
    for p, r in zip(prompts, reqs):
        assert r.output_ids == _greedy(ref, p, 6)
    assert calls, "the indexer's selection never ran: no context was longer than index_topk"


def test_a_prefix_hit_resumes_from_the_cached_pages(ref_dir):
    """The second prompt extends the first: it resumes from the cached pages (their latents, rope keys and indexer keys
    are in the paged cache) and generates what a cold engine does."""
    ref, path = ref_dir
    base, extra = _prompts(2, (14, 5))
    longer = base + extra
    sp = SamplingParams(temperature=0.0, max_new_tokens=5, ignore_eos=True)
    eng = _engine(path)
    eng.generate([base], sp)
    (hit,) = eng.generate([longer], sp)
    assert hit.num_cached_tokens >= 12  # three 4-token pages of the shared prefix
    assert hit.output_ids == _greedy(ref, longer, 5)
    (cold,) = _engine(path).generate([longer], sp)
    assert cold.num_cached_tokens == 0 and cold.output_ids == hit.output_ids


def test_speculative_decoding_is_refused(ref_dir):
    _, path = ref_dir
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        _engine(path, spec_method="mtp")
