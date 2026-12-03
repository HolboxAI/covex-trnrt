"""DeepSeek-V4.1-Flash through the real engine (dispatch, loader, runner, scheduler, state pool, radix cache) on the CPU, and
the adapter's cache contract directly, against DeepSeek's released model code (vendored; tests/reference/deepseek_v41).

The checkpoint is tests/dsv41_engine_util.py's: the harness's SMALL model with Engram (6 layers: a window-only layer, ratio-2
and ratio-1 key sources with indexers, their readers, a second-level indexer; dim 64, window 16, vocab 512), in the
RELEASED format (FP8 32 x 32 blocks with e8m0 scales, MXFP4 routed experts, raw Engram tables, a tokenizer), fp32, page
size 4, 128 pages, 3 seats, prefill chunks of at most 8 tokens. The reference is loaded with the dequantized values of the
same files. Tolerances: 1e-4 relative on logits (agreement is about 1e-6), and greedy tokens equal token for token.

- the config parses, the dispatch builds the adapter, and the cache hooks are the documented ones;
- chunked prefill (odd chunks, padded rows) and batched decode give the reference's logits, with Engram ids computed in the
  graph equal to the reference's stateful hash across chunk boundaries, decode and a state restore;
- the state rows hold the reference's window ring, open compressor group and Engram history, and a copied row reproduces a
  decode step;
- greedy generation through LLMEngine on several prompts of odd lengths at once (chunked prefill, batched decode, overlap
  scheduling) equals greedy on the reference; two requests together equal each alone;
- a prefix hit across an odd compression boundary, and a resume from a checkpoint written inside a prefill chunk, generate
  what a cold engine does; at tp=2 as well.
"""

from __future__ import annotations

import pytest
import torch

from tests import dsv41_engine_util as U
from tests.family_harness import Harness
from tests.reference.deepseek_v41 import harness as RH
from trnrt.engine.request import SamplingParams

TOL = 1e-4


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(autouse=True)
def full_precision(request, monkeypatch):
    """The adapter's cache contract and engine behaviour are compared with the reference in FULL precision (the adapter built
    with `quantize=False`, the reference in its exact mode), because they run the same model through different chunkings
    and batch shapes, whose last-bit differences the released numerics would turn into rounding-boundary flips (a 6 percent
    change of one activation: see test_deepseek_v41_released.py). The released numerics through the engine are the tests
    named `..._released_...`, which compare shapes that agree bit for bit."""
    # an environment variable, so the spawned ranks build the same form; pinned both ways, whatever the caller exported
    monkeypatch.setenv("TRNRT_DSV41_QUANTIZE", "1" if "released" in request.node.name else "0")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("dsv41_engine")
    state, args = U.make(path, seed=3)
    return str(path), state, args


def load(path, **kw):
    from trnrt.models.config import ModelConfig
    from trnrt.models.loader import load_model

    return load_model(path, ModelConfig.from_pretrained(path), torch.float32, torch.device("cpu"), 128, **kw)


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


def prompts(lengths, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(2, 512, (n,), generator=g).tolist() for n in lengths]


def rel(want, got):
    return ((want - got).abs().max() / want.abs().max()).item()


def greedy_ref(state, prompt, n):
    return U.greedy(U.reference(state), prompt, n)


# ------------------------------------------------------------------------------------ dispatch and caches
def test_the_config_and_the_dispatch_build_the_adapter(tiny):
    from trnrt.models import dsv41_engine
    from trnrt.models.config import ModelConfig
    from trnrt.models.plain import PlainDecoder

    path, _, _ = tiny
    cfg = ModelConfig.from_pretrained(path)
    assert cfg.architecture == "DeepseekV41ForCausalLM" and cfg.num_layers == 6 and cfg.expert_dtype == "fp4"
    assert (
        cfg.quant_block is None and not cfg.quant_blockwise
    )  # DeepSeek's scheme is the reader's, not ModelConfig._quant's
    model = load(path)
    assert isinstance(model, dsv41_engine.DeepseekV41ForCausalLM) and isinstance(model, PlainDecoder)
    assert model.engram_layers == (1, 4) and model.kv_sources == (1, 3) and model.r2 == (1,)
    v = cfg.v41
    # one pseudo KV layer per key source (K: the latent's pieces, V: the index keys' pieces, one per token slot) ...
    assert model.kv_shapes() == [
        ((1, v.head_dim // 2), (1, v.index_head_dim // 2)),
        ((1, v.head_dim), (1, v.index_head_dim)),
    ]
    # ... and the window ring + open groups, then the Engram history, as state rows
    assert model.state_shapes() == [
        ((6, v.window_size, v.head_dim), (1, 2, v.head_dim)),
        ((1,), (v.engram_max_ngram_size - 1,)),
    ]
    assert cfg.kv_bytes_per_token(torch.float32) == sum(
        (k[1] + v_[1]) * 4 for k, v_ in model.kv_shapes()
    )  # the engine's pool sizing is the layers' real widths


def test_the_test_helpers_follow_the_configuration_and_the_token_count(tmp_path):
    """`reference` builds the model of the ModelArgs `make` returned, overrides on top; `greedy` of no tokens runs nothing."""
    state, args = U.make(tmp_path, seed=1, window_size=8)
    assert args.window_size == 8
    ref = U.reference(state, args)
    assert (
        ref.layers[0].attn.window_size == 8
        and U.reference(state, args, window_size=16).layers[0].attn.window_size == 16
    )
    assert U.greedy(ref, [1, 2, 3], 0) == [] and U.greedy(ref, [1, 2, 3], -1) == []
    assert len(U.greedy(ref, [1, 2, 3], 2)) == 2


def test_a_page_size_that_would_split_a_compressed_group_is_refused(tiny):
    path, _, _ = tiny
    model = load(path)
    k = [torch.zeros(8, *s) for s, _ in model.kv_shapes()]
    v = [torch.zeros(8, *s) for _, s in model.kv_shapes()]
    with pytest.raises(ValueError, match="compress ratio"):
        model.bind_kv_cache(k, v, 3)
    with pytest.raises(NotImplementedError, match="FP8 KV"):
        model.bind_kv_cache(k, v, 4, fp8_max=240.0)
    model.bind_kv_cache(k, v, 4)


def test_every_parameter_is_filled_from_the_files(tiny):
    """Loaded weights are the files' dequantized values (the reference's state dict), exactly: the reader's FP8 and MXFP4
    dequantization against the straightforward formulas of the test helper."""
    path, state, _ = tiny
    model = load(path)
    assert torch.equal(model.embed, state["embed.weight"]) and torch.equal(model.lm_head, state["head.weight"])
    assert torch.equal(model.norm, state["norm.weight"])
    for i, blk in enumerate(model.layers):
        for n, p in blk.named_parameters():
            if ".experts." in n:
                continue
            want = state[f"layers.{i}.{n}"]
            got = p.data if p.dtype == torch.uint8 else p.data.to(want.dtype)  # the Engram tables stay raw bytes
            assert torch.equal(got, want.view(torch.uint8) if p.dtype == torch.uint8 else want), f"layers.{i}.{n}"
        for j in range(8):
            for w in ("w1", "w2", "w3"):
                assert torch.equal(
                    blk.ffn.experts[j].get_parameter(f"{w}.weight"), state[f"layers.{i}.ffn.experts.{j}.{w}.weight"]
                )
    assert (model.engram_token_map[:512] == torch.arange(512) % 300).all()  # the tokenizer's compressed ids


# ------------------------------------------------------------------------- logits through the runner's contract
def test_chunked_prefill_and_batched_decode_match_the_reference(tiny):
    """Two sequences of 29 and 22 tokens in chunks of 7 padded to 8 (odd boundaries inside ratio-2 groups, a window of 16
    wrapped), then 6 decode steps of both at once: every position's logits equal the released model's within 1e-4."""
    path, state, _ = tiny
    h = Harness(load(path), page_size=4, num_pages=64, seqs=2)
    seqs = prompts((29, 22), 0)
    want = [RH.logits(U.reference(state), torch.tensor([s]))[0] for s in seqs]
    for s, ids in enumerate(seqs):
        got = torch.cat([h.prefill(ids[a : a + 7], start=a, seq=s, bucket=8) for a in range(0, len(ids), 7)])
        assert rel(want[s], got) < TOL
    refs = [U.reference(state) for _ in seqs]
    for r, s in zip(refs, seqs, strict=True):
        RH.logits(r, torch.tensor([s]))
    for step in range(6):
        nxt = [int(w[-1].argmax()) for w in want]
        want = [RH.logits(r, torch.tensor([[t]]), len(s) + step)[0] for r, s, t in zip(refs, seqs, nxt, strict=True)]
        got = h.decode(nxt, [len(s) + step for s in seqs])
        for s in range(2):
            assert rel(want[s], got[s]) < TOL and int(want[s][-1].argmax()) == int(got[s].argmax())


def test_a_padded_chunk_leaves_the_same_state_as_an_unpadded_one(tiny):
    """Padded rows (slot_mapping below the page size) write no state and no pages: the rows of the state pool after a
    chunk padded from 13 to 32 rows equal those after the same chunk unpadded (1e-5: the matmuls differ in blocking)."""
    path, _, _ = tiny
    ids = prompts((13,), 4)[0]
    a, b = Harness(load(path), page_size=4, num_pages=64), Harness(load(path), page_size=4, num_pages=64)
    la, lb = a.prefill(ids, bucket=32), b.prefill(ids)
    assert rel(lb, la) < 1e-6
    for pa, pb in zip(a.conv + a.rec, b.conv + b.rec, strict=True):
        torch.testing.assert_close(pa[1], pb[1], rtol=1e-5, atol=1e-5)  # float noise of 32 rows against 13
    assert not a.conv[0][2].any() and not a.rec[1][2].any()  # an unused row is untouched


def test_the_state_rows_hold_the_references_ring_open_group_and_history(tiny):
    """After an odd-length prefill and then decode steps, row 1 of the pools equals what the released model keeps: each
    layer's window ring (slot = position mod 16), the open group's kv and score of the last token of ratio-2 source 1, and
    the compressed ids of the last three tokens (Engram's history). 29 tokens, then 3 decode steps; 1e-5 relative."""
    path, state, _ = tiny
    h = Harness(load(path), page_size=4, num_pages=64, seqs=1)
    ref = U.reference(state)
    ids = prompts((29,), 5)[0]
    RH.logits(ref, torch.tensor([ids]))
    for a in range(0, 29, 7):
        h.prefill(ids[a : a + 7], start=a, seq=0, bucket=8)
    for step in range(4):
        pos = 29 + step
        t = (ids[-1] * 7 + 3) % 512
        ids.append(t)
        RH.logits(ref, torch.tensor([[t]]), pos)
        h.decode([t], [pos])
        ring, (op,), hist = h.conv[0][1], h.rec[0][1], h.rec[1][1]
        for i, layer in enumerate(ref.layers):
            want = layer.attn.window_kv_cache[0]
            assert rel(want, ring[i]) < 1e-5, f"ring of layer {i} after position {pos}"
        comp = ref.layers[1].attn.compressor
        assert rel(comp.kv_state[0, pos % 2], op[0]) < 1e-5 and rel(comp.score_state[0, pos % 2], op[1]) < 1e-5
        want_hist = [float(ref.engram_hash.token_map[t_]) for t_ in ids[-3:]]
        assert hist.tolist() == want_hist, (pos, hist.tolist(), want_hist)


def test_a_copied_row_reproduces_a_decode_step(tiny):
    """The state pools are the whole per-request state: copy row 1 onto row 6 (a checkpoint restore, a seat move) and a
    decode step from either row, over the same pages, gives the same logits and leaves the same rows."""
    path, _, _ = tiny
    h = Harness(load(path), page_size=4, num_pages=64, seqs=2)
    ids = prompts((26,), 6)[0]
    h.prefill(ids, seq=0)
    h.copy_state(1, 6)
    a = h.decode([17], [26], seqs=[0], rows=[1])
    b = h.decode([17], [26], seqs=[0], rows=[6])
    assert torch.equal(a, b)
    for p in h.conv + h.rec:
        assert torch.equal(p[1], p[6])


@pytest.mark.parametrize("k", [11, 12, 3, 19])
def test_a_checkpoint_inside_a_chunk_resumes_exactly_at_any_row(tiny, k):
    """The state after the first k real rows of a 21-token chunk (padded to 24), written into a checkpoint row by the chunk's
    own graph, resumed on another row for the rest: the same logits as the reference's, for k odd (a ratio-2 group open
    across the checkpoint, which the engine's page-aligned checkpoints never leave open) and even, below the window (3)
    and past it (19)."""
    path, state, _ = tiny
    ids = prompts((21,), 15)[0]
    want = RH.logits(U.reference(state), torch.tensor([ids]))[0]
    h = Harness(load(path), page_size=4, num_pages=64, seqs=2, ckpt_rows=2)
    assert rel(want, h.prefill(ids, seq=0, bucket=24, ckpt=(k, 3))) < TOL
    h.copy_state(3, 2)
    # the resume must write its own compressed entries: the first prefill left the same values in these slots, so poison
    # the pages of positions k onward (a group that straddles k keeps its first piece, which the resume rewrites)
    poison = h._slots(0, torch.arange(k, 24))
    for layer in h.model.kv_layers():
        layer.k_cache[poison] = layer.v_cache[poison] = torch.nan
    assert rel(want[k:], h.prefill(ids[k:], start=k, seq=0, row=2, bucket=24)) < TOL


@pytest.mark.parametrize("part", ["window ring", "open group", "Engram history"])
def test_the_checkpoint_comparison_catches_a_part_left_out(tiny, part, monkeypatch):
    """The comparison above is sensitive to each of the three parts of a checkpoint row: with the ring, the open group or the
    history missing from the checkpoint row, the resumed logits are far off (more than 10 x the tolerance)."""
    from trnrt.models import dsv41_engine as E

    path, state, _ = tiny
    ids = prompts((21,), 15)[0]
    want = RH.logits(U.reference(state), torch.tensor([ids]))[0]
    if part == "window ring":
        real = E.EngineCaches._ring_after
        monkeypatch.setattr(
            E.EngineCaches,
            "_ring_after",
            lambda self, pos, val, live, old: real(self, pos, val, live, old) if live is self.step.live else old,
        )
    else:
        # the checkpoint row as the chunk's graph leaves it, with one part spoilt after the deferred writes land
        flush = E.EngineCaches.flush

        def spoilt(self):
            flush(self)
            if self.ckpt is not None:
                if part == "open group":
                    self.m.open_group[self.ckpt[0]] = 123.0
                else:
                    self.m.hist[self.ckpt[0]] = 0

        monkeypatch.setattr(E.EngineCaches, "flush", spoilt)
    h = Harness(load(path), page_size=4, num_pages=64, seqs=2, ckpt_rows=2)
    h.prefill(ids, seq=0, bucket=24, ckpt=(11, 3))
    h.copy_state(3, 2)
    assert rel(want[11:], h.prefill(ids[11:], start=11, seq=0, row=2, bucket=24)) > 10 * TOL


def test_what_the_adapter_cannot_serve_is_refused(tiny, tmp_path):
    import json
    import shutil

    path, _, _ = tiny
    cfg = __import__("trnrt.models.config", fromlist=["ModelConfig"]).ModelConfig.from_pretrained(path)
    from trnrt.models.dsv41_engine import DeepseekV41ForCausalLM as M

    with pytest.raises(NotImplementedError, match="XLA path"):
        M(cfg, torch.float32, 128, moe_kernel="nki")
    with pytest.raises(NotImplementedError, match="vocab_parallel"):
        M(cfg, torch.float32, 128, tp_rank=0, tp_size=2)
    # a tokenizer whose compressed vocabulary is not the config's: every hash multiplier would change
    bad = tmp_path / "ckpt"
    shutil.copytree(path, bad)
    c = json.loads((bad / "config.json").read_text())
    c["text_config"]["engram_compressed_vocab_size"] = 299
    (bad / "config.json").write_text(json.dumps(c))
    with pytest.raises(ValueError, match="engram_compressed_vocab_size"):
        load(str(bad))


def test_engram_ids_in_the_graph_equal_the_references_stateful_hash(tiny, monkeypatch):
    """The n-gram hash computed in the graph from the compressed ids of the chunk and of the history row, for odd chunks, decode
    steps and a restore of the state after 12 tokens onto another row (a prefix-cache resume), equals the released
    NgramHashState's rows for the same sequence, bitwise."""
    from trnrt.models import dsv41_engine

    path, state, args = tiny
    seen = []
    real = dsv41_engine.DeepseekV41ForCausalLM._engram_ids

    def spy(self, h, caches, step):
        out = real(self, h, caches, step)
        seen.append((step.pos.clone(), step.live.clone(), out.clone()))
        return out

    monkeypatch.setattr(dsv41_engine.DeepseekV41ForCausalLM, "_engram_ids", spy)
    model = load(path)
    h = Harness(model, page_size=4, num_pages=64, seqs=2, ckpt_rows=2)  # rows: scratch, seats 1-2, checkpoints 3-4
    ids = prompts((24,), 7)[0]
    ref = U.reference(state)
    layout = RH.load().engram.EngramLayout.from_args(args)
    with RH._synthetic_token_map():
        hasher = RH.load().engram.NgramHashState(args, layout, None)
    want = hasher(torch.tensor([ids]), 0)[0]  # [24, layers, cols] global rows (stateful, one call: the reference's)
    del ref

    def global_rows(out, pos, live):
        """The graph's (shard | local) ids [1, T, L * 2 * cols] -> global rows [T, L, cols], at the live positions."""
        v = model.v
        L, cols = len(v.engram_layer_ids), (v.engram_max_ngram_size - 1) * v.engram_n_heads
        x = out.view(-1, L, 2, cols)
        per = model.engram_per_rank.view(1, L, 1)
        return (x[:, :, 0] * per + x[:, :, 1])[live.view(-1)], pos.view(-1)[live.view(-1)]

    def check(a, b):
        pos, live, out = seen[-1]
        rows, pos = global_rows(out, pos, live)
        assert pos.tolist() == list(range(a, b))
        assert torch.equal(rows, want[a:b]), (a, b)

    for a in range(0, 12, 5):  # chunks (5, 5, 2): odd boundaries; the checkpoint after 12 tokens
        b = min(a + 5, 12)
        h.prefill(ids[a:b], start=a, seq=0, bucket=8, ckpt=(b - a, 3) if b == 12 else None)
        check(a, b)
    h.prefill(ids[12:19], start=12, seq=0, bucket=8)
    check(12, 19)
    for t in range(19, 22):  # decode steps
        h.decode([ids[t]], [t], seqs=[0], rows=[1])
        check(t, t + 1)
    h.copy_state(3, 2)  # the state after 12 tokens, restored onto another row: the sequence resumes from 12
    h.prefill(ids[12:24], start=12, seq=0, row=2, bucket=16)
    check(12, 24)


# ------------------------------------------------------------------------------------------ deferred writes
def snapshot(h: Harness):
    """Every cache the adapter writes: the pseudo KV layers' pages and the state pools."""
    return [t.clone() for layer in h.model.kv_layers() for t in (layer.k_cache, layer.v_cache)] + [
        t.clone() for t in h.conv + h.rec
    ]


def run_both(path, calls):
    """The same sequence of calls on two models, writes forced immediate and forced deferred: after every call the logits and
    every cache are bit-equal. `calls(h)` yields after each call of its Harness."""
    models = [load(path), load(path)]
    models[0].defer_writes, models[1].defer_writes = False, True
    hs = [Harness(m, page_size=4, num_pages=64, seqs=3, ckpt_rows=2) for m in models]
    n = 0
    for out in zip(*(calls(h) for h in hs), strict=True):
        assert torch.equal(out[0], out[1]), f"logits of call {n}"
        for a, b in zip(snapshot(hs[0]), snapshot(hs[1]), strict=True):
            assert torch.equal(a, b), f"call {n}"
        n += 1
    return n


def test_deferred_writes_leave_the_caches_bit_equal_to_the_immediate_form(tiny):
    """Prefill chunks (with an in-chunk checkpoint, padded), then decode at B = 1, 2 and 3 (the last with a padded row, as the
    runner pads a batch: scratch state row, null-page slot): the logits, the pages of every key source and every state pool
    are bit-equal whether the graph writes in place as it goes or defers each tensor's writes to one flat index_copy_."""
    path, _, _ = tiny
    seqs = prompts((17, 12, 9), 31)

    def calls(h):
        for s, ids in enumerate(seqs):  # odd chunks; sequence 0's second chunk leaves a checkpoint after 4 of its rows
            yield h.prefill(ids[:7], seq=s, bucket=8)
            yield h.prefill(ids[7:], start=7, seq=s, bucket=16, ckpt=(4, 4) if s == 0 else None)
        cur = [len(ids) for ids in seqs]  # the next position of each sequence
        for step in range(3):  # B = 1, 2, 3
            for b in (1, 2, 3):
                yield h.decode([5 + step + s for s in range(b)], cur[:b], seqs=list(range(b)))
                cur[:b] = [c + 1 for c in cur[:b]]
        # a padded batch of 3: two real rows and one padded (position 0, state row 0, a null-page slot)
        pos = torch.tensor([cur[0], cur[1], 0])
        table = torch.zeros(3, 8, dtype=torch.int64)
        for b in range(2):
            table[b, : len(h.pages(b)[:8])] = torch.tensor(h.pages(b)[:8])
        slot = torch.stack([h._slots(b, pos[b : b + 1])[0] for b in range(2)] + [torch.tensor(1)])
        with torch.no_grad():
            yield h.model.decode_logits(torch.tensor([3, 4, 0]), pos, table, pos + 1, slot, torch.tensor([1, 2, 0]))

    assert run_both(path, calls) == 6 + 9 + 1


def test_the_deferred_form_is_taken_for_n_rows_and_prefill_and_groups_by_string_tags(tiny, monkeypatch):
    """The write rule: decode at B = 1 writes in place; decode at B >= 2 and every prefill chunk (which writes its row and
    its checkpoint row) defer. A deferred tensor is queued under a string tag (no tensor id() reaches the grouping), one
    entry for the ring, the open groups, the Engram history and each key source's two page tensors."""
    from trnrt.models import dsv41_engine as E

    path, _, _ = tiny
    seen = []
    flush = E.EngineCaches.flush

    def spy(self):
        seen.append((self.defer, list(self._pending)))
        flush(self)

    monkeypatch.setattr(E.EngineCaches, "flush", spy)
    h = Harness(load(path), page_size=4, num_pages=64, seqs=3)
    ids = prompts((9,), 32)[0]
    for s in range(3):
        h.prefill(ids, seq=s)
    h.decode([4], [9], seqs=[0])
    h.decode([4, 5], [9, 9], seqs=[0, 1])
    flags = [d for d, _ in seen]
    assert flags == [True, True, True, False, True], flags
    tags = seen[0][1]
    assert all(isinstance(t, str) for _, ts in seen for t in ts)
    assert sorted(tags) == ["comp:1", "comp:3", "hist", "index_k:1", "index_k:3", "open", "ring"], tags
    assert seen[3][1] == []  # B = 1 decode queued nothing


def test_no_tensor_id_is_used_to_group_writes():
    """id(tensor) in traced code makes the tracer install a guard on that tensor's identity, which cannot be built for a
    device tensor; the grouping is by string tags only."""
    import ast
    import pathlib

    from trnrt.models import dsv41_engine as E

    tree = ast.parse(pathlib.Path(E.__file__).read_text())
    calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "id"
    ]
    assert not calls, [c.lineno for c in calls]


# --------------------------------------------------------------------------------------- the engine
def test_engine_greedy_equals_the_reference(tiny):
    path, state, _ = tiny
    eng = engine(path)
    assert eng.runner.state is not None and eng.scheduler.cfg.recurrent
    ps = prompts((5, 17, 11), 1)
    sp = SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True)
    for p, r in zip(ps, eng.generate(ps, sp), strict=True):
        assert r.output_ids == greedy_ref(state, p, 8), len(p)


def test_the_engines_state_pool_rows_hold_the_references_state(tiny):
    """Mid-generation, the request's row of the ENGINE's state pools (allocated and bound by the runner, written by chunked
    prefill and overlapped decode) holds what the released model keeps after the same tokens: each layer's window ring, the
    open group of the ratio-2 source and the Engram history. 19-token prompt, 24 positions computed; 1e-5 relative."""
    path, state, _ = tiny
    eng = engine(path)
    p = prompts((19,), 21)[0]
    req = eng.add_request(p, SamplingParams(temperature=0.0, max_new_tokens=12, ignore_eos=True))
    while req.num_computed < 24:
        eng.step()
    eng._drain()  # the step in flight lands: the tokens it computed are known
    n = req.num_computed
    ids = req.token_ids[:n]
    pool, row = eng.runner.state, eng.runner.state.row(req)
    ref = U.reference(state)
    RH.logits(ref, torch.tensor([ids[: len(p)]]))
    for i, t in enumerate(ids[len(p) :]):
        RH.logits(ref, torch.tensor([[t]]), len(p) + i)
    for i, layer in enumerate(ref.layers):
        assert rel(layer.attn.window_kv_cache[0], pool.conv[0][row][i]) < 1e-5, f"ring of layer {i}"
    assert rel(ref.layers[1].attn.compressor.kv_state[0, (n - 1) % 2], pool.rec[0][row][0, 0]) < 1e-5
    assert pool.rec[1][row].tolist() == [float(ref.engram_hash.token_map[t]) for t in ids[-3:]]


def test_two_requests_decoding_together_equal_each_alone(tiny):
    path, state, _ = tiny
    a, b = prompts((9, 14), 8)
    sp = SamplingParams(temperature=0.0, max_new_tokens=10, ignore_eos=True)
    together = engine(path).generate([a, b], sp)
    alone = [engine(path).generate([p], sp)[0] for p in (a, b)]
    for t, s, p in zip(together, alone, (a, b), strict=True):
        assert t.output_ids == s.output_ids == greedy_ref(state, p, 10)


def test_a_prefix_hit_across_an_odd_compression_boundary_equals_cold(tiny):
    """The first request leaves checkpoints at its page boundaries; a second whose prompt extends the first's 15-token prompt
    by 3 generated tokens (an odd position: a ratio-2 group opens at 14 and closes at 15) and 8 new ones resumes from the
    deepest checkpoint at or below the hit and generates what the reference and a cold engine do."""
    path, state, _ = tiny
    base = prompts((15,), 9)[0]
    sp = SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True)
    eng = engine(path)
    (first,) = eng.generate([base], sp)
    longer = base + first.output_ids[:3] + prompts((8,), 10)[0]
    (hit,) = eng.generate([longer], sp)
    assert hit.num_cached_tokens >= 12 and hit.num_cached_tokens % 4 == 0
    cold = engine(path).generate([longer], sp)[0]
    assert cold.num_cached_tokens == 0
    assert hit.output_ids == cold.output_ids == greedy_ref(state, longer, 8)


def test_a_resume_from_a_checkpoint_written_inside_a_chunk_equals_cold(tiny, monkeypatch):
    """A 22-token prompt in one prefill chunk leaves its checkpoint at the last page boundary (20) inside the chunk, by the
    chunk's own graph (state_slot [row, ckpt_row, 20]); the longer prompt resumes there."""
    from trnrt.models import dsv41_engine

    path, state, _ = tiny
    slots = []
    real = dsv41_engine.DeepseekV41ForCausalLM._run_layers

    def spy(self, h, positions, slot_mapping, attn, state_slot=None):
        if attn[None][1].dim() == 1:
            slots.append(state_slot.tolist())
        return real(self, h, positions, slot_mapping, attn, state_slot)

    monkeypatch.setattr(dsv41_engine.DeepseekV41ForCausalLM, "_run_layers", spy)
    base = prompts((22,), 11)[0]
    longer = base + prompts((9,), 12)[0]
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    eng = engine(path, max_prefill_tokens=64)
    (first,) = eng.generate([base], sp)
    assert any(s[1] != 0 and s[2] == 20 for s in slots), slots  # the in-chunk checkpoint
    (hit,) = eng.generate([longer], sp)
    assert first.num_cached_tokens == 0 and hit.num_cached_tokens == 20
    assert hit.output_ids == greedy_ref(state, longer, 6)
    (cold,) = engine(path, max_prefill_tokens=64).generate([longer], sp)
    assert cold.num_cached_tokens == 0 and cold.output_ids == hit.output_ids


def test_requests_sharing_a_prefix_in_one_batch(tiny):
    path, state, _ = tiny
    common = prompts((13,), 13)[0]
    ps = [common + t for t in prompts((4, 9, 15), 14)]
    sp = SamplingParams(temperature=0.0, max_new_tokens=6, ignore_eos=True)
    for p, r in zip(ps, engine(path).generate(ps, sp), strict=True):
        assert r.output_ids == greedy_ref(state, p, 6)


def test_two_tensor_parallel_ranks_serve_the_same_tokens(tiny):
    """tp=2 (the CPU engine's gloo ranks): each rank holds two of the four heads, half of every expert's and the shared
    expert's columns, half the vocabulary and half of each Engram table. Greedy tokens equal the reference's and a prefix
    hit resumes from a checkpoint."""
    path, state, _ = tiny
    ps = prompts((5, 17, 11), 1)
    base = prompts((22,), 2)[0]
    longer = base + prompts((9,), 3)[0]
    # the references first: building one after the engine's process group exists would shard it over the group too
    want = [greedy_ref(state, p, 8) for p in ps] + [greedy_ref(state, longer, 8)]
    eng = engine(path, tp=2)
    try:
        sp = SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True)
        for r, w in zip(eng.generate(ps, sp), want[: len(ps)], strict=True):
            assert r.output_ids == w
        eng.generate([base], sp)
        (hit,) = eng.generate([longer], sp)
        assert hit.num_cached_tokens == 20 and hit.output_ids == want[-1]
    finally:
        eng.close()


def test_a_dead_compressed_write_stays_in_the_null_page_even_at_page_size_one():
    """At page size 1 the null page has only slot 0: a dead row's compressed piece goes there, never to page 1's slot."""
    import types

    from trnrt.models import dsv41_engine as E

    for ps in (1, 4):
        cache = torch.zeros(8 * ps, 1, 4)
        layer = types.SimpleNamespace(k_cache=cache, v_cache=cache)
        m = types.SimpleNamespace(
            page_size=ps, ratio=lambda _k: 1, source_index=lambda _k: 0, kv_sources_layers=[layer]
        )
        step = types.SimpleNamespace(pos=torch.zeros(1, 1, dtype=torch.long), T=1)
        c = E.EngineCaches(m, torch.arange(1, 5).view(1, 4), torch.zeros(1, dtype=torch.long), step)
        idx, live = torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.bool)
        c.write("comp", 0, idx, torch.ones(1, 1, 4), live)  # dead: lands on the null page
        assert (cache[ps:] == 0).all() and cache[:ps].any(), ps


def staged_caches(target):
    import types

    from trnrt.models import dsv41_engine as E

    m = types.SimpleNamespace(page_size=4)
    step = types.SimpleNamespace(pos=torch.zeros(1, 1, dtype=torch.long), T=1)
    c = E.EngineCaches(m, torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, dtype=torch.long), step, defer=True)
    dev = target.device
    c._stage("t", target, torch.tensor([1, 4, 2], device=dev), torch.tensor([[1.0, 1], [4, 4], [2, 2]], device=dev))
    c._stage("t", target, torch.tensor([2, 1, 5], device=dev), torch.tensor([[20.0, 20], [10, 10], [5, 5]], device=dev))
    c._stage("t", target, torch.tensor([1], device=dev), torch.tensor([[11.0, 11]], device=dev))  # a third write of 1
    return c


def test_a_flush_gives_every_write_of_a_destination_the_last_value(monkeypatch):
    """index_copy_ leaves a destination that appears twice in its index undefined: every queued row of a destination written
    more than once carries the LAST queued value, so whichever lands, the later value does; all rows are kept (static
    shapes)."""
    target = torch.zeros(6, 2)
    c = staged_caches(target)
    seen, real = [], torch.Tensor.index_copy_

    def spy(self, dim, index, source):
        seen.append((index.clone(), source.clone()))
        return real(self, dim, index, source)

    monkeypatch.setattr(torch.Tensor, "index_copy_", spy)
    c.flush()
    ((index, source),) = seen
    assert index.tolist() == [1, 4, 2, 2, 1, 5, 1] and not c._pending  # every row kept, in queue order
    for dest, last in ((1, 11.0), (2, 20.0), (4, 4.0), (5, 5.0)):
        assert (source[index == dest][:, 0] == last).all(), dest  # every copy of a destination carries its last value
    assert target[:, 0].tolist() == [0.0, 11.0, 20.0, 0.0, 4.0, 5.0]


def test_a_flush_has_static_shapes():
    """On the meta device (shapes only: a data-dependent shape would raise) and traced by dynamo with fullgraph."""
    staged_caches(torch.zeros(6, 2, device="meta")).flush()
    target = torch.zeros(6, 2)
    c = staged_caches(target)
    torch.compile(c.flush, backend="eager", fullgraph=True)()
    assert target[:, 0].tolist() == [0.0, 11.0, 20.0, 0.0, 4.0, 5.0]


# ------------------------------------------------------------------------------------- released numerics
def released_reference(path):
    """The vendored reference with the released numerics, holding the checkpoint's own quantized tensors (read from the files
    by the test helper, not by the reader under test)."""
    return U.released_reference(U.raw_state(path))


def test_the_released_numerics_through_the_harness_equal_the_released_reference(tiny):
    """The adapter's default (released) numerics, a whole prompt in one chunk then decode steps (the shapes of the reference's
    own calls, so the arithmetic agrees bit for bit): the logits of every position equal the reference's with its quantized
    linears and cached roundings on, within 1e-4 (measured: equal), and the window rings the pools hold are the reference's
    rounded keys."""
    path, _, _ = tiny
    ref = released_reference(path)
    ids = prompts((26,), 41)[0]
    want = RH.logits(ref, torch.tensor([ids]))[0]
    h = Harness(load(path), page_size=4, num_pages=64, seqs=1)
    assert rel(want, h.prefill(ids, seq=0)) < TOL
    for step in range(6):
        t, pos = (ids[-1] * 5 + step) % 512, 26 + step
        ids.append(t)
        got = h.decode([t], [pos])
        assert rel(RH.logits(ref, torch.tensor([[t]]), pos)[0], got) < TOL, pos
    for i, layer in enumerate(ref.layers):
        assert rel(layer.attn.window_kv_cache[0], h.conv[0][1][i]) < 1e-5, f"ring of layer {i}"


def test_engine_greedy_in_the_released_numerics_equals_the_released_reference(tiny):
    """Requests alone, each prompt in one prefill chunk (max_prefill_tokens 64): the engine's tokens equal greedy on the
    reference with the released numerics, token for token."""
    path, _, _ = tiny
    for n in (5, 13, 22):
        (p,) = prompts((n,), 50 + n)
        (r,) = engine(path, max_prefill_tokens=64).generate(
            [p], SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True)
        )
        assert r.output_ids == U.greedy(released_reference(path), p, 8), n
