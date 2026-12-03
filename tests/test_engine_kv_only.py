"""The engine serves a model with no recurrent state (every layer attends over its KV cache), on tests/toy_family.py's
model: the single-stream decoder (models/plain.py) through the real dispatch, loader, runner and scheduler.

- prefill in chunks and batched decode give the reference forward's logits at every position;
- greedy generation through LLMEngine equals greedy on the reference, for several requests of different lengths at
  once (chunked prefill, batched decode, overlap scheduling);
- a prompt sharing a cached prefix resumes from it (no state checkpoint needed) and generates the same tokens as cold;
- the host cache tier, which restores prefixes from state checkpoints, is off for such a model (with a warning), so
  the presets, which all set host_cache_gb, still start it.
"""

from __future__ import annotations

import pytest
import torch

from tests import toy_family as toy
from tests.family_harness import Harness


@pytest.fixture
def ckpt(tmp_path, monkeypatch):
    toy.register(monkeypatch)
    w = toy.save(str(tmp_path), seed=4)
    return str(tmp_path), w, toy.config()


def _engine(path, **kw):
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


def _greedy_ref(w, c, ids, n):
    out = list(ids)
    for _ in range(n):
        out.append(int(toy.reference_logits(w, c, out)[-1].argmax()))
    return out[len(ids) :]


def test_dispatch_and_loader(ckpt):
    from trnrt.models.config import ModelConfig
    from trnrt.models.loader import load_model

    path, w, _c = ckpt
    cfg = ModelConfig.from_pretrained(path)
    assert cfg.architecture == toy.ARCH and cfg.num_layers == 3
    model = load_model(path, cfg, torch.float32, torch.device("cpu"), 128)
    assert isinstance(model, toy.ToyKvForCausalLM)
    assert not model.state_layers() and len(model.kv_layers()) == 3
    assert torch.equal(model.lm_head, w["lm_head.weight"])


def test_chunked_prefill_and_decode_match_the_reference(ckpt):
    """fp32, 3 layers, hidden 32, 4 query / 2 KV heads, page 4: a 13-token prompt in chunks of 5 (padded to 8), then 4
    decode steps of two sequences at once. Max abs error 1e-4 against the full-sequence reference."""
    from trnrt.models.config import ModelConfig
    from trnrt.models.loader import load_model

    path, w, c = ckpt
    model = load_model(path, ModelConfig.from_pretrained(path), torch.float32, torch.device("cpu"), 128)
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randint(0, c["vocab_size"], (n,), generator=g).tolist() for n in (13, 9)]
    for s, ids in enumerate(seqs):
        got = torch.cat([h.prefill(ids[a : a + 5], start=a, seq=s, bucket=8) for a in range(0, len(ids), 5)])
        torch.testing.assert_close(got, toy.reference_logits(w, c, ids), atol=1e-4, rtol=0)
    for _step in range(4):
        nxt = [int(toy.reference_logits(w, c, ids)[-1].argmax()) for ids in seqs]
        got = h.decode(nxt, [len(ids) for ids in seqs])
        for s, ids in enumerate(seqs):
            ids.append(nxt[s])
            torch.testing.assert_close(got[s], toy.reference_logits(w, c, ids)[-1], atol=1e-4, rtol=0)


def test_engine_greedy_matches_the_reference(ckpt):
    from trnrt.engine.request import SamplingParams

    path, w, c = ckpt
    eng = _engine(path)
    assert eng.runner.state is None and not eng.scheduler.cfg.recurrent
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(0, c["vocab_size"] - 1, (n,), generator=g).tolist() for n in (5, 17, 11)]
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    reqs = eng.generate(prompts, sp)
    for p, r in zip(prompts, reqs):
        assert r.output_ids == _greedy_ref(w, c, p, 6)


def test_prefix_hit_resumes_without_a_checkpoint(ckpt):
    """A second request whose prompt extends the first's resumes from the cached pages (num_cached_tokens > 0) and
    generates what a cold engine does."""
    from trnrt.engine.request import SamplingParams

    path, w, c = ckpt
    g = torch.Generator().manual_seed(2)
    base = torch.randint(0, c["vocab_size"] - 1, (14,), generator=g).tolist()
    longer = base + torch.randint(0, c["vocab_size"] - 1, (5,), generator=g).tolist()
    sp = SamplingParams(temperature=0.0, max_new_tokens=5, ignore_eos=True)
    eng = _engine(path)
    eng.generate([base], sp)
    (hit,) = eng.generate([longer], sp)
    assert hit.num_cached_tokens >= 12  # three 4-token pages of the shared prefix
    assert hit.output_ids == _greedy_ref(w, c, longer, 5)


def test_host_cache_tier_is_off_without_recurrent_state(ckpt, caplog):
    """Every preset sets host_cache_gb; the tier restores prefixes from state checkpoints, so a model without recurrent
    state starts without it (with a warning) and still generates, its device prefix cache serving hits."""
    from trnrt.engine.request import SamplingParams

    path, w, c = ckpt
    with caplog.at_level("WARNING", logger="trnrt.engine.engine"):
        eng = _engine(path, host_cache_gb=0.01)
    assert eng.host_tier is None
    assert any("host cache tier off" in r.getMessage() for r in caplog.records)
    prompt = list(range(3, 12))
    (r,) = eng.generate([prompt], SamplingParams(temperature=0.0, max_new_tokens=3, ignore_eos=True))
    assert r.output_ids == _greedy_ref(w, c, prompt, 3)


def test_a_flash_truncation_without_recurrent_state_is_still_refused(tmp_path):
    """GLM-5.3-Flash keeps its refusal of a model with no recurrent state: truncated to no layers (num_layers 0) it has
    none, and only a family of models/families.py is served without one."""
    from tests import test_glm5_next as glm

    path = str(tmp_path)
    glm.build(path, layers=2)
    with pytest.raises(ValueError, match="no recurrent state"):
        _engine(path, num_layers=0)
