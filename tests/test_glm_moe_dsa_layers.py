"""GLM-5.3's layers (MLA with RoPE, the DSA indexer, IndexShare, dense and MoE MLPs; models/glm_moe_dsa.py,
models/mla_rope.py) against transformers 5.17.0 glm_moe_dsa, layer by layer.

Reference: a random fp32 GlmMoeDsaForCausalLM, 6 layers, hidden 128, 4 heads, q_lora 64, kv_lora 32, rope 16, nope 32,
value 32, indexer 8 heads x 32 dims with index_topk 8, 8 experts (top 2) with a shared expert, layers 0-1 dense,
indexer types full, full, shared, shared, full, shared (tests/glm_moe_dsa_ref.py). Ours: the checkpoint it saves, read
back through the dispatch and loader at tp=1 in fp32, a page of 4 tokens. A 30-token sequence runs as chunks of 7 rows
padded to 8 (the first chunk sees 8 keys, so it is dense; later chunks see 12 to 32 keys, sparse), then single-token
decode steps of two sequences at once. The hidden state after every layer matches within 1e-4 (absolute; hidden states
are of order 1 to 10, the measured error is of order 1e-5)."""

from __future__ import annotations

import pytest
import torch

from tests.family_harness import Harness
from tests.glm_moe_dsa_ref import reference_model
from trnrt.models import mla_rope
from trnrt.models import topk as topk_mod
from trnrt.models.config import ModelConfig
from trnrt.models.loader import load_model

ATOL = 1e-4
TOPK = 8


@pytest.fixture(scope="module")
def ref_dir(tmp_path_factory):
    ref = reference_model(seed=0)
    path = str(tmp_path_factory.mktemp("glm_moe_dsa"))
    ref.save_pretrained(path)
    return ref, path


def _model(path):
    return load_model(path, ModelConfig.from_pretrained(path), torch.float32, torch.device("cpu"), 256)


def _record_layers(model) -> list[torch.Tensor]:
    """Every call of a decoder layer's output (the hidden state after the layer), in call order."""
    outs: list[torch.Tensor] = []
    real = model._layer

    def wrapped(layer, h, *a, **k):
        y = real(layer, h, *a, **k)
        outs.append(y.detach().clone())
        return y

    model._layer = wrapped
    return outs


def _reference_layers(ref, ids: list[int]):
    """(hidden state after each layer [L][S, H], the indexer's top-k indices of each full layer {layer: [S, k]})."""
    outs, idx, hooks = [], {}, []
    for i, layer in enumerate(ref.model.layers):
        hooks.append(layer.register_forward_hook(lambda m, a, o: outs.append(o[0][0].detach())))
        if layer.self_attn.indexer is not None:
            hooks.append(layer.self_attn.indexer.register_forward_hook(lambda m, a, o, i=i: idx.__setitem__(i, o[0])))
    try:
        with torch.no_grad():
            ref(torch.tensor([ids]))
    finally:  # the reference is shared by the module's tests: no hook outlives this call
        for h in hooks:
            h.remove()
    return outs, idx


def _ids(seed: int, n: int) -> list[int]:
    return torch.randint(0, 95, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_the_reduced_model_exercises_the_sparse_selection_and_index_share(ref_dir):
    ref, path = ref_dir
    cfg = ModelConfig.from_pretrained(path)
    assert cfg.indexer_types == ("full", "full", "shared", "shared", "full", "shared")
    assert cfg.moe_layers == (2, 3, 4, 5) and cfg.attn_layers[0].mla.indexer.topk == TOPK
    model = _model(path)
    assert [layer.publish for layer in model.layers] == [False, True, False, False, True, False]
    assert [layer.shared for layer in model.layers] == [False, False, True, True, False, True]
    # selecting 8 of up to 32 keys changes the logits a lot: a dense reference is far from the sparse one
    dense = reference_model(seed=0, index_topk=64)
    dense.load_state_dict(ref.state_dict())
    ids = torch.tensor([_ids(0, 30)])
    with torch.no_grad():
        assert (dense(ids).logits - ref(ids).logits).abs().max() > 0.5


def test_chunked_prefill_layers_and_selections_match(ref_dir, monkeypatch):
    """Per layer and per chunk row: the hidden state, and (full layers, sparse chunks) the set of selected keys equal
    to the reference indexer's top-k restricted to the keys the row can see."""
    ref, path = ref_dir
    ids = _ids(0, 30)
    want, want_idx = _reference_layers(ref, ids)
    model = _model(path)
    outs = _record_layers(model)
    sels: list[torch.Tensor] = []
    real_mask = topk_mod.topk_mask

    def spy(scores, keep):
        sels.append(real_mask(scores, keep))
        return sels[-1]

    monkeypatch.setattr(topk_mod, "topk_mask", spy)
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    full_layers = [0, 1, 4]
    sparse_chunks = 0
    for start in range(0, 30, 7):
        n = min(7, 30 - start)
        outs.clear()
        sels.clear()
        h.prefill(ids[start : start + n], start=start, seq=0, bucket=8)
        assert len(outs) == 6
        for i in range(6):
            torch.testing.assert_close(outs[i][:n], want[i][start : start + n], atol=ATOL, rtol=0)
        if start == 0:
            assert not sels  # 8 keys <= index_topk: every visible key is selected, no selection is computed
            continue
        sparse_chunks += 1
        assert len(sels) == len(full_layers)
        for sel, i in zip(sels, full_layers):
            for j in range(n):
                pos = start + j
                got = {k for k in sel[0, j].nonzero().flatten().tolist() if k <= pos}
                exp = {k for k in want_idx[i][pos].tolist() if k <= pos}
                assert got == exp, (i, pos)
                assert int(sel[0, j].sum()) == TOPK
    assert sparse_chunks == 4


def test_the_scratch_carries_the_selection_to_the_shared_layers(ref_dir, monkeypatch):
    """A shared layer attends with the selection of the nearest earlier full layer, read from the scratch: the last full
    layer's indices are what the scratch holds after the call, and a shared layer given another scratch (nothing
    published to it) no longer matches the reference."""
    ref, path = ref_dir
    ids = _ids(1, 30)
    want, _ = _reference_layers(ref, ids)
    model = _model(path)
    outs = _record_layers(model)
    sels: list[torch.Tensor] = []
    real_mask = topk_mod.topk_mask
    monkeypatch.setattr(topk_mod, "topk_mask", lambda s, k: sels.append(real_mask(s, k)) or sels[-1])
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    h.prefill(ids[:24], start=0, seq=0, bucket=24)
    n = 6
    outs.clear()
    sels.clear()
    h.prefill(ids[24:], start=24, seq=0, bucket=8)
    scratch = model.layers[5].dsa_topk
    assert scratch is model.layers[4].dsa_topk is model.layers[1].dsa_topk is model.layers[2].dsa_topk
    last = sels[-1]  # layer 4's selection [1, 8, L]
    for j in range(n):
        assert set(scratch[j].tolist()) == set(last[0, j].nonzero().flatten().tolist())
    torch.testing.assert_close(outs[5][:n], want[5][24:], atol=ATOL, rtol=0)
    # a mutation: layer 5 reads a scratch that nobody wrote (every index 0)
    model.layers[5].dsa_topk = torch.zeros_like(scratch)
    outs.clear()
    h.prefill(ids[24:], start=24, seq=0, bucket=8)
    torch.testing.assert_close(outs[4][:n], want[4][24:], atol=ATOL, rtol=0)
    assert (outs[5][:n] - want[5][24:]).abs().max() > 0.1


def test_decode_layers_match_for_two_sequences(ref_dir):
    """Teacher-forced decode of two sequences of different lengths in one batch (B=2, one token each, positions 20..29
    and 14..23) after a chunked prefill: the hidden state after every layer matches the reference's."""
    ref, path = ref_dir
    seqs = [_ids(2, 30), _ids(3, 24)]
    want = [_reference_layers(ref, s)[0] for s in seqs]
    model = _model(path)
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    starts = [20, 14]
    for s, ids in enumerate(seqs):
        for a in range(0, starts[s], 7):
            h.prefill(ids[a : min(a + 7, starts[s])], start=a, seq=s, bucket=8)
    outs = _record_layers(model)
    for step in range(10):
        pos = [starts[0] + step, starts[1] + step]
        outs.clear()
        h.decode([seqs[0][pos[0]], seqs[1][pos[1]] if pos[1] < 24 else 0], pos)
        assert len(outs) == 6
        for i in range(6):
            torch.testing.assert_close(outs[i][0], want[0][i][pos[0]], atol=ATOL, rtol=0)
            if pos[1] < 24:
                torch.testing.assert_close(outs[i][1], want[1][i][pos[1]], atol=ATOL, rtol=0)


def test_decode_selection_matches_the_reference(ref_dir, monkeypatch):
    ref, path = ref_dir
    ids = _ids(4, 30)
    _, want_idx = _reference_layers(ref, ids)
    model = _model(path)
    h = Harness(model, page_size=4, num_pages=64, seqs=1)
    h.prefill(ids[:20], start=0, seq=0, bucket=24)
    sels: list[torch.Tensor] = []
    real_mask = topk_mod.topk_mask
    monkeypatch.setattr(topk_mod, "topk_mask", lambda s, k: sels.append(real_mask(s, k)) or sels[-1])
    for pos in range(20, 30):
        sels.clear()
        h.decode([ids[pos]], [pos], seqs=[0])
        assert len(sels) == 3  # layers 0, 1 and 4 run an indexer
        for sel, i in zip(sels, [0, 1, 4]):
            assert {k for k in sel[0, 0].nonzero().flatten().tolist() if k <= pos} == set(want_idx[i][pos].tolist())


def test_interleaved_rope_is_transformers():
    """mla_rope.rope_interleaved is transformers' apply_rotary_pos_emb_interleave on the same cos / sin (exact)."""
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import apply_rotary_pos_emb_interleave

    g = torch.Generator().manual_seed(7)
    q, k = torch.randn(1, 3, 5, 16, generator=g), torch.randn(1, 1, 5, 16, generator=g)
    pos = torch.arange(5)
    cos, sin = mla_rope.rope_tables(pos, 16, 10000.0, torch.float32)
    full_cos, full_sin = torch.cat([cos, cos], -1)[None], torch.cat([sin, sin], -1)[None]
    qe, ke = apply_rotary_pos_emb_interleave(q, k, full_cos, full_sin)
    torch.testing.assert_close(mla_rope.rope_interleaved(q, cos, sin), qe, atol=0, rtol=0)
    torch.testing.assert_close(mla_rope.rope_interleaved(k, cos, sin), ke, atol=0, rtol=0)


@pytest.mark.parametrize("groups", [[[0], [1], [2], [3], [4], [5]], [[0, 1], [2, 3], [4, 5]], [[0, 1, 2, 3, 4, 5]]])
def test_layer_graphs_carry_the_selection_through_the_scratch(ref_dir, groups):
    """The runner traces runs of layers as separate graphs (models/plain.py group_fn: each layer a flat view of its
    attributes and tensors). A prefill chunk of 8 rows over 32 keys run that way, one graph per layer, per pair of
    layers or whole, gives the very logits of the whole-model call: the shared layers read what the full layer before
    them wrote to the scratch, whichever graph that was. The two runs have caches of their own (two models), both
    holding positions 0 to 23, so a piecewise run that skipped writing the chunk's rows would read zeros."""
    _, path = ref_dir
    ids = _ids(6, 32)
    whole_model, model = _model(path), _model(path)
    h_whole = Harness(whole_model, page_size=4, num_pages=64, seqs=1)
    h_whole.prefill(ids[:24], start=0, seq=0, bucket=24)
    whole = h_whole.prefill(ids[24:], start=24, seq=0)  # 8 rows, no padding
    h = Harness(model, page_size=4, num_pages=64, seqs=1)
    h.prefill(ids[:24], start=0, seq=0, bucket=24)
    pos = torch.arange(24, 32)
    table = torch.tensor(h.pages(0)[:8])
    slot = h._slots(0, pos)
    with torch.no_grad():
        hid, attn = model.prep_prefill(torch.tensor(ids[24:]), pos, table)
        bias, tbl = attn[None]
        for g in groups:
            fn = model.group_fn(g)
            tensors = [t for i in g for t in model.layer_tensors(i)]
            hid = fn(hid, pos, slot, tbl, bias, None, None, *tensors)
        piecewise = model._head(model._final(hid))
    assert torch.equal(piecewise, whole)
    assert len({model.layer_kind(i) for i in range(6)}) == 4  # layers 0, 1, 4 and the shared 2, 3, 5: four kinds
