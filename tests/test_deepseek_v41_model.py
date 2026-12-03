"""The DeepSeek-V4.1-Flash decoder (trnrt/models/dsv41_model.py) against DeepSeek's released model code, on the CPU.

These are the full-precision numerics (the decoder with `quantize=False`) against the reference's exact mode, which does not
round its caches and runs unquantized linears; the released numerics are in test_deepseek_v41_released.py.

The reference is the vendored model.py / engram.py run through tests/reference/deepseek_v41/harness.py. Both sides compute
from the same weights: the reference's state dict is loaded into the decoder with `strict=True`, so a parameter one side
has and the other does not fails before any number is compared, and a disagreement afterwards is a disagreement about the
computation. The configuration is the harness's SMALL (dim 64, 6 layers: a window-only layer, ratio-2 and ratio-1 key
sources with indexers, their readers, and a second-level indexer; window 16, top-k 8, so a 32-token prompt wraps the window
and selects live), fp32, the reference in its exact mode (the decoder does not round its caches to fp8 / fp4).

Tolerance: 1e-4 relative, the largest absolute difference over the largest reference logit. The two agree to about 1e-6 on
the unmodified decoder. Each mutation below plants one defect this port is likely to contain and must move the logits by
more than 10 x the tolerance, so a passing run shows the comparison can see it. Measured at this size (relative error): mHC
unshifted 2e-1 (with these random hyper-connection parameters, which mix the streams strongly; no model with the
released parameters was measured, so how visible the defect is there is not shown here), no inverse rotation 1.0, no attention sink
0.8, rotary dims split in halves 1.1, routing weights from the biased scores 0.8, a window one position short 0.7, Engram
dropped at one layer 0.8.

The reference is pinned against one defect of the released code (harness.build, pin_index_keys), and the decoder's prefill
semantics are what both then compute.

Not covered here: engine adapters and device graphs (a separate step), the vision tower (the model is text-only), the
draft head of the checkpoint (not part of this decoder).
"""

from __future__ import annotations

import dataclasses
import threading

import numpy as np
import pytest
import torch

from tests.reference.deepseek_v41 import harness
from trnrt.models import dsv41_attn as A
from trnrt.models import dsv41_model as M
from trnrt.models.deepseek_v41 import V41Spec, router_scores
from trnrt.models.dsv41_engram import EngramHasher, EngramHostIds

TOL = 1e-4
CACHE: dict = {}


def spec_from_args(args) -> V41Spec:
    """A V41Spec from the reference's ModelArgs, field by field (the spec uses the reference's spelling)."""
    missing = [f.name for f in dataclasses.fields(V41Spec) if not hasattr(args, f.name)]
    assert not missing, f"V41Spec fields the reference's ModelArgs lacks: {missing}"
    return V41Spec(**{f.name: getattr(args, f.name) for f in dataclasses.fields(V41Spec)})


def pair(**kw):
    """(reference, decoder, spec, ids hasher or None) with the same weights; built once per distinct configuration."""
    key = tuple(sorted(kw.items()))
    if key not in CACHE:
        engram = bool(kw.get("engram"))
        ref, args = harness.build(0, **kw)
        v = spec_from_args(args)
        dec = M.V41Decoder(v, quantize=False)
        dec.load_state_dict(ref.state_dict(), strict=True)
        hid = (
            EngramHostIds(v, 1, hasher=EngramHasher(v, harness.ENGRAM_TOKEN_MAP, harness.ENGRAM_COMPRESSED_VOCAB))
            if engram
            else None
        )
        CACHE[key] = (ref, dec.eval(), v, hid)
    return CACHE[key]


def fresh_ref(**kw):
    """A new reference with the same weights as pair(**kw)'s: the reference keeps per-request state in its caches."""
    ref, _ = harness.build(0, **kw)
    return ref


def tokens(n: int, T: int, seed: int = 11) -> torch.Tensor:
    return torch.randint(0, 512, (n, T), generator=torch.Generator().manual_seed(seed))


def rel(want: torch.Tensor, got: torch.Tensor) -> float:
    return ((want - got).abs().max() / want.abs().max()).item()


class Run:
    """Feeds a decoder chunk by chunk, with flat or paged caches and the host's Engram ids."""

    def __init__(self, dec, ids: torch.Tensor, hid=None, paged: int | None = None):
        self.dec, self.ids, self.hid = dec, ids, hid
        n = ids.shape[0]
        # a page pool for n requests: every group (a window per layer, four per key source) reserves 64 positions' pages
        pages = 1 + n * 20 * (64 // paged) if paged else 0
        self.caches = dec.paged_caches(n, paged, pages, reserve=64) if paged else dec.caches(n, 64)

    def feed(self, start: int, end: int, rows: slice | None = None) -> torch.Tensor:
        ids = self.ids[:, start:end]
        n, T = ids.shape
        pos = (start + torch.arange(T)).unsqueeze(0).expand(n, T)
        step = A.Step(pos=pos, live=torch.ones(n, T, dtype=torch.bool), decode=(T == 1 and start > 0))
        ng = None
        if self.hid is not None:
            ng = torch.from_numpy(np.stack([self.hid.rows(self.ids[b].tolist(), start, end) for b in range(n)]))
        with torch.no_grad():
            return self.dec(ids, step, self.caches, ng)


def test_a_decoder_built_on_the_meta_device_gets_its_buffers_back_from_reset_buffers():
    """The engine builds a model on the meta device and fills it layer by layer; a buffer made at construction (rotary
    tables, expert slot ids, the vocabulary offset, the Engram byte tables and rank) is then empty and `reset_buffers`
    rebuilds it from the CPU. Equal, bit for bit, to an eagerly built decoder's."""
    _, eager, v, _ = pair(engram=True)
    with torch.device("meta"):
        meta = M.V41Decoder(v)
    meta.to_empty(device="cpu")
    meta.reset_buffers()
    want = dict(eager.named_buffers(remove_duplicate=False))
    got = dict(meta.named_buffers(remove_duplicate=False))
    assert (
        set(want) == set(got) and len(want) == 19
    )  # 6 rotary tables, 6 slot-id tables, the vocabulary offset, 2 x 3 Engram
    for name in want:
        torch.testing.assert_close(
            got[name], want[name], rtol=0, atol=0, equal_nan=True
        )  # the byte tables hold NaN codes


# ---------------------------------------------------------------------------------------------- layer kinds
KINDS = ("W", "S2", "R2", "S1", "R1", "I1")


def test_the_state_dict_lines_up_with_the_reference_in_both_directions():
    """`load_state_dict(strict=True)` reports a parameter only one side has (an invented weight, or a weight left at its
    initialisation, which is a model that runs and is wrong)."""
    ref, dec, v, _ = pair()
    ref_keys = set(ref.state_dict())
    assert ref_keys == set(dec.state_dict()), sorted(ref_keys ^ set(dec.state_dict()))[:6]
    assert [v.kind(i) for i in range(6)] == list(KINDS)


@pytest.mark.parametrize("n_layers", range(1, 7))
def test_each_layer_kind_matches_the_reference(n_layers):
    """Layers are added one at a time so the first failing kind is named. A 32-token prompt, window 16, index_topk 8 and
    16 or 32 reachable entries: both selection stages are live, including the candidate-block stage that layer 5 takes from
    layer 3. Tolerance 1e-4."""
    ref, dec, _v, _ = pair(n_layers=n_layers)
    ids = tokens(1, 32)
    want = harness.logits(ref, ids)
    got = Run(dec, ids).feed(0, 32)
    assert rel(want, got) < TOL, f"{KINDS[n_layers - 1]} layer: {rel(want, got):.2e}"
    assert torch.equal(want.argmax(-1), got.argmax(-1))  # greedy decoding picks the same token at every position


def test_a_batch_of_two_matches_the_reference():
    """Two requests at once: every cache read is per request."""
    ref, dec, _v, _ = pair()
    ids = tokens(2, 32, seed=5)
    assert rel(harness.logits(ref, ids), Run(dec, ids).feed(0, 32)) < TOL


# ------------------------------------------------------------------------------- the prefill / decode seam
@pytest.mark.parametrize("prompt", [16, 15, 21, 33])
def test_prefill_then_decode_matches_the_reference_at_every_step(prompt):
    """A prompt of `prompt` tokens, then decode to position 60, one token per step. Odd prompts leave a ratio-2
    compression group open at the seam, the window (16) is passed and wrapped, and a step alternately closes a group and
    leaves it open. Compared at every step (tolerance 1e-4) with the greedy token."""
    ref = fresh_ref()
    _, dec, _v, _ = pair()
    ids = tokens(1, 60)
    run = Run(dec, ids)
    assert rel(harness.logits(ref, ids[:, :prompt]), run.feed(0, prompt)) < TOL
    worst = 0.0
    for t in range(prompt, 60):
        want = harness.logits(ref, ids[:, t : t + 1], t)
        got = run.feed(t, t + 1)
        err = rel(want, got)
        assert err < TOL, f"step {t}: {err}"  # also rejects a NaN, which max() would drop
        worst = max(worst, err)
        assert want.argmax(-1).item() == got.argmax(-1).item(), f"step {t}"
    assert worst < TOL, worst


@pytest.mark.parametrize("chunks", [(16, 16), (15, 17), (13, 9, 10), (1, 31), (31, 1), (8, 8, 8, 8)])
def test_any_chunking_gives_the_references_logits(chunks):
    """A position's logits do not depend on how the prefix was chunked, including odd boundaries inside a ratio-2 group.
    The target is the reference's single-chunk logits (it cannot continue a prefill with more than one token), so this is not
    self-consistency. Tolerance 1e-4 over all 32 positions."""
    ref, dec, _v, _ = pair()
    ids = tokens(1, 32)
    want = harness.logits(ref, ids)
    run, parts, s = Run(dec, ids), [], 0
    for c in chunks:
        parts.append(run.feed(s, s + c))
        s += c
    assert rel(want, torch.cat(parts, dim=1)) < TOL


@pytest.mark.parametrize("page_size", [4, 8, 16, 32])
def test_paged_caches_agree_with_the_reference(page_size):
    """The same decoder over a page pool with a block table per group (pages start as NaN, so a stray read poisons the
    logits), through odd chunks, then decode steps."""
    ref = fresh_ref()
    _, dec, _v, _ = pair()
    ids = tokens(1, 40)
    run = Run(dec, ids, paged=page_size)
    want = harness.logits(ref, ids[:, :29])
    got = torch.cat([run.feed(0, 13), run.feed(13, 29)], dim=1)
    assert rel(want, got) < TOL
    for t in range(29, 40):
        assert rel(harness.logits(ref, ids[:, t : t + 1], t), run.feed(t, t + 1)) < TOL


def test_requests_at_different_positions_decode_in_one_batch():
    """Two requests, 13 and 22 tokens in, take one decode step together; each is compared with the reference run alone."""
    _, dec, v, _ = pair()
    a, b = tokens(1, 40, seed=21), tokens(1, 40, seed=22)
    refs = [fresh_ref(), fresh_ref()]
    lens = (13, 22)
    for r, x, n in zip(refs, (a, b), lens):
        harness.logits(r, x[:, :n])
    caches = dec.caches(2, 64)
    for row, (x, n) in enumerate(zip((a, b), lens)):  # prefill each request into its own cache row
        solo = A.FlatCaches(1, 64, v.head_dim, v.index_head_dim, range(v.n_layers), dec.kv_sources)
        step = A.Step(pos=torch.arange(n).unsqueeze(0), live=torch.ones(1, n, dtype=torch.bool), decode=False)
        with torch.no_grad():
            dec(x[:, :n], step, solo)
        for key, c in solo._p.items():
            caches._p[key][row : row + 1] = c
    ids = torch.cat([a[:, 13:14], b[:, 22:23]])
    step = A.Step(pos=torch.tensor([[13], [22]]), live=torch.ones(2, 1, dtype=torch.bool), decode=True)
    with torch.no_grad():
        got = dec(ids, step, caches)
    for row, (r, x, n) in enumerate(zip(refs, (a, b), lens)):
        assert rel(harness.logits(r, x[:, n : n + 1], n), got[row : row + 1]) < TOL


def test_a_dead_row_changes_nothing_for_the_live_ones():
    """A padded decode row repeats a live row's position and carries a different token; with live False it must not touch
    the live row's cache writes or logits."""
    ref = fresh_ref()
    _, dec, _v, _ = pair()
    ids = tokens(1, 24)
    run = Run(dec, ids)
    harness.logits(ref, ids[:, :20])
    run.feed(0, 20)
    want = harness.logits(ref, ids[:, 20:21], 20)
    step = A.Step(pos=torch.tensor([[20, 20]]), live=torch.tensor([[True, False]]), decode=False)
    with torch.no_grad():
        got = dec(torch.stack([ids[0, 20], (ids[0, 20] + 7) % 512]).unsqueeze(0), step, run.caches)
    assert rel(want, got[:, :1]) < TOL
    assert rel(harness.logits(ref, ids[:, 21:22], 21), run.feed(21, 22)) < TOL  # and the cache is intact afterwards


# ------------------------------------------------------------------------------------------------ Engram
def test_engram_layers_are_where_the_config_says():
    _, dec, v, _ = pair(engram=True)
    assert dec.engram_layers == (1, 4) == tuple(v.engram_layer_ids)
    assert pair()[1].engram_layers == ()


@pytest.mark.parametrize("n", [1, 2])
def test_the_model_with_engram_matches_the_reference(n):
    """SMALL plus two Engram layers (1, a key source, and 4, a reader) over a synthetic compressed-token map
    (token t -> t % 300), the reference hashing statefully and the decoder from host ids. Tolerance 1e-4."""
    ref, dec, _v, hid = pair(engram=True)
    ids = tokens(n, 32, seed=3)
    assert rel(harness.logits(ref, ids), Run(dec, ids, hid).feed(0, 32)) < TOL


def test_engram_prefill_then_decode_matches_the_reference_at_every_step():
    ref = fresh_ref(engram=True)
    _, dec, _v, hid = pair(engram=True)
    ids = tokens(1, 44)
    run = Run(dec, ids, hid)
    assert rel(harness.logits(ref, ids[:, :19]), run.feed(0, 19)) < TOL
    for t in range(19, 44):
        want = harness.logits(ref, ids[:, t : t + 1], t)
        got = run.feed(t, t + 1)
        assert rel(want, got) < TOL, t
        assert want.argmax(-1).item() == got.argmax(-1).item()


@pytest.mark.parametrize("chunks", [(15, 17), (13, 9, 10), (1, 31)])
def test_engram_any_chunking_gives_the_references_logits(chunks):
    """Hash look-back crosses the chunk boundary (it needs the 3 tokens before a row), not only the cache."""
    ref, dec, _v, hid = pair(engram=True)
    ids = tokens(1, 32, seed=4)
    want = harness.logits(ref, ids)
    run, parts, s = Run(dec, ids, hid), [], 0
    for c in chunks:
        parts.append(run.feed(s, s + c))
        s += c
    assert rel(want, torch.cat(parts, dim=1)) < TOL


def test_the_model_with_engram_refuses_to_run_without_ids():
    """A missing n-gram contribution is a smooth accuracy loss with no shape error, so there is no path that skips it."""
    _, dec, _v, _ = pair(engram=True)
    ids = tokens(1, 8)
    step = A.Step(pos=torch.arange(8).unsqueeze(0), live=torch.ones(1, 8, dtype=torch.bool), decode=False)
    with pytest.raises(ValueError, match="ngram_ids"):
        dec(ids, step, dec.caches(1, 64))


# ------------------------------------------------------------------------------------------- mutations
# Each patches one defect into the decoder and requires the comparison with the reference to see it: the error it
# produces must exceed 10 x TOL. Measured on this configuration: the errors are recorded in the assertion message.


def _unshifted_mhc(monkeypatch):
    """Each sublayer collapses with its own `pre`, not the previous sublayer's."""
    real = M.Block._mixes

    def mixes(self, *a):
        z, post, comb = real(self, *a)
        self._own = z
        return z, post, comb

    monkeypatch.setattr(M.Block, "_mixes", mixes)
    monkeypatch.setattr(M.Block, "pre_of", lambda self, z: M.hc_pre_from_logit(self._own, self.v.hc_eps))


def _no_inverse_rope(monkeypatch):
    real = A.rope_tail
    monkeypatch.setattr(A, "rope_tail", lambda x, c, s, rd, inverse=False: x if inverse else real(x, c, s, rd))


def _no_sink(monkeypatch):
    real = A.attend
    monkeypatch.setattr(A, "attend", lambda q, k, m, sink, sc: real(q, k, m, torch.full_like(sink, -torch.inf), sc))


def _split_halves_rope(monkeypatch):
    def rope(x, cos, sin, rd, inverse=False):
        head, tail = x[..., :-rd], x[..., -rd:].float()
        a, b = tail.chunk(2, dim=-1)
        sin = -sin if inverse else sin
        return torch.cat([head, torch.cat([a * cos - b * sin, a * sin + b * cos], -1).to(x.dtype)], -1)

    monkeypatch.setattr(A, "rope_tail", rope)


def _weights_from_biased_scores(monkeypatch):
    def route(logits, bias, k, norm, scale, temp):
        s = router_scores(logits, temp) + bias.float()
        w, idx = torch.topk(s, k, dim=-1)
        return (w / (w.sum(-1, keepdim=True) + 1e-20) if norm else w) * scale, idx

    monkeypatch.setattr(M, "route", route)


def _window_one_too_short(monkeypatch):
    """The window the model reads is one position shorter than the spec's (the spec is frozen, so it is swapped around
    the call)."""
    real_attn = M.attention

    def attention(at, x, st, caches, shared):
        v = at.v
        at.v = dataclasses.replace(v, window_size=v.window_size - 1)
        try:
            return real_attn(at, x, st, caches, shared)
        finally:
            at.v = v

    monkeypatch.setattr(M, "attention", attention)


MUTATIONS = [
    ("mHC unshifted", _unshifted_mhc),
    ("no inverse RoPE on the output", _no_inverse_rope),
    ("no attention sink", _no_sink),
    ("rotary dims split in halves, not interleaved", _split_halves_rope),
    ("routing weights from the biased scores", _weights_from_biased_scores),
    ("window one position short", _window_one_too_short),
]


@pytest.mark.parametrize(("name", "mutate"), MUTATIONS, ids=[m.__name__.strip("_") for _, m in MUTATIONS])
def test_the_comparison_catches_a_planted_defect(name, mutate, monkeypatch):
    ref, dec, _v, _ = pair()
    ids = tokens(1, 32)
    want = harness.logits(ref, ids)
    mutate(monkeypatch)
    err = rel(want, Run(dec, ids).feed(0, 32))
    assert err > 10 * TOL, f"{name}: only {err:.2e}"


def test_engram_defects_are_caught(monkeypatch):
    """Engram dropped, and applied after the layer's collapse instead of before it, both change the logits far past the
    tolerance."""
    ref, dec, _v, hid = pair(engram=True)
    ids = tokens(1, 32)
    want = harness.logits(ref, ids)
    with monkeypatch.context() as mp:
        mp.setattr(type(dec.layers[1].engram), "add_lookup", lambda self, h, rows: h)
        assert rel(want, Run(dec, ids, hid).feed(0, 32)) > 10 * TOL
    with monkeypatch.context() as mp:
        real = M.Block.forward

        def late(self, h, pre_z, step, caches, shared, ngram_ids=None, engram_rows=None):
            # run the block without Engram, then add its gate to the streams afterwards
            eng, self.engram = self.engram, None
            try:
                out, z = real(self, h, pre_z, step, caches, shared, None)
            finally:
                self.engram = eng
            return (out if eng is None else eng(out, ngram_ids)), z

        mp.setattr(M.Block, "forward", late)
        assert rel(want, Run(dec, ids, hid).feed(0, 32)) > 10 * TOL


# --------------------------------------------------------------------------------- parameters of the arithmetic
@pytest.mark.parametrize("temp", [1.0, 2.5, 0.4])
def test_gate_temp_divides_the_router_logits(temp):
    """gate_temp is absent from the released config.json, so the released model never exercises it; the reference's
    default of 1.0 would hide a missing division. Built with other values on both sides: 1e-4."""
    ref, args = harness.build(0, gate_temp=temp)
    dec = M.V41Decoder(spec_from_args(args), quantize=False)
    dec.load_state_dict(ref.state_dict(), strict=True)
    ids = tokens(1, 24)
    assert rel(harness.logits(ref, ids), Run(dec, ids).feed(0, 24)) < TOL


@pytest.mark.parametrize("limit", [0.0, 0.5, 10.0])
def test_swiglu_limit_zero_means_no_clamp(limit):
    """0 is the reference's sentinel for no clamp (`if swiglu_limit > 0`), not a clamp of the gate at 0, which would
    zero every positive gate. At 0.5 the clamp is active on the small model's activations. Tolerance 1e-4 relative; the
    weights keep the experts' activations below the larger limits, where the two agree trivially."""
    ref, args = harness.build(0, swiglu_limit=limit)
    dec = M.V41Decoder(spec_from_args(args), quantize=False)
    dec.load_state_dict(ref.state_dict(), strict=True)
    ids = tokens(1, 24)
    assert rel(harness.logits(ref, ids), Run(dec, ids).feed(0, 24)) < TOL


# --------------------------------------------------------------------------------------- tensor parallelism
class World:
    """tp ranks as threads in one process, with a sum all-reduce over barriers (every rank adds in the same order)."""

    def __init__(self, n: int):
        self.n, self.slots = n, [None] * n
        self.barrier = threading.Barrier(n, timeout=120)

    def all_reduce(self, rank: int):
        def f(x):
            self.slots[rank] = x.clone()
            self.barrier.wait()
            y = torch.stack(self.slots).sum(0)
            self.barrier.wait()
            return y

        return f


def shard(sd: dict, v: V41Spec, tp: int, rank: int) -> dict:
    """The reference's full state dict cut to one rank, by the layout the decoder documents: vocabulary rows; attention
    heads (wq_b rows, attn_sink), wo_a rows of the rank's groups (and, past o_groups ranks, the columns of its heads) and
    wo_b columns of its groups; every expert's and the shared expert's intermediate columns [rank * I / tp, ...)."""
    nl, per_group = v.n_heads // tp, v.n_heads // v.o_groups
    h0 = rank * nl
    g0, in_group = h0 // per_group, h0 % per_group
    ng = nl // per_group if nl >= per_group else 1
    r, hd = v.o_lora_rank, v.head_dim
    v0, v1 = rank * (v.vocab_size // tp), (rank + 1) * (v.vocab_size // tp)
    c0, c1 = rank * (v.moe_inter_dim // tp), (rank + 1) * (v.moe_inter_dim // tp)
    out = {}
    for k, full in sd.items():
        t = full
        if k in ("embed.weight", "head.weight"):
            t = t[v0:v1]
        elif k.endswith(".attn.wq_b.weight"):
            t = t[h0 * hd : (h0 + nl) * hd]
        elif k.endswith(".attn.attn_sink"):
            t = t[h0 : h0 + nl]
        elif k.endswith(".attn.wo_a.weight"):
            t = t[g0 * r : (g0 + ng) * r]
            if nl < per_group:
                t = t[:, in_group * hd : (in_group + nl) * hd]
        elif k.endswith(".attn.wo_b.weight"):
            t = t[:, g0 * r : (g0 + ng) * r]
        elif k.endswith((".w1.weight", ".w3.weight")) and ".ffn." in k:
            t = t[c0:c1]
        elif k.endswith(".w2.weight") and ".ffn." in k:
            t = t[:, c0:c1]
        out[k] = t.contiguous()
    return out


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_ranks_sum_to_the_reference(tp):
    """tp ranks (threads, all-reduce over barriers), each holding its cut of the reference's weights, with Engram, over a
    prefill then two decode steps; every rank's logits equal the reference's within 1e-4. tp 2 gives each rank two heads
    (one o_group of two); tp 4 gives one head, below an o_group's two, the layout where ranks share a group and each
    holds the partial projection of its own head. Also compared: a head that is not the full vocabulary (512 / tp rows)."""
    _, _, v, _ = pair(engram=True)
    hid = EngramHostIds(v, tp, hasher=EngramHasher(v, harness.ENGRAM_TOKEN_MAP, harness.ENGRAM_COMPRESSED_VOCAB))
    ref = fresh_ref(engram=True)
    ids = tokens(1, 26, seed=8)
    want = [harness.logits(ref, ids[:, :24])] + [harness.logits(ref, ids[:, t : t + 1], t) for t in (24, 25)]
    sd = ref.state_dict()
    world, results, errors = World(tp), [None] * tp, []

    def work(rank):
        try:
            dec = M.V41Decoder(v, tp, rank, world.all_reduce(rank), quantize=False)
            dec.load_state_dict(shard(sd, v, tp, rank), strict=True)
            run = Run(dec.eval(), ids, hid)
            results[rank] = [run.feed(0, 24), run.feed(24, 25), run.feed(25, 26)]
        except Exception as e:  # noqa: BLE001 - reported below; a failed rank would otherwise leave the others waiting
            errors.append(e)
            world.barrier.abort()

    threads = [threading.Thread(target=work, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for rank in range(tp):
        for w, g in zip(want, results[rank], strict=True):
            assert rel(w, g) < TOL, (tp, rank)


# ----------------------------------------------------------------------------------- review follow-ups
def test_a_refused_page_reservation_changes_nothing():
    """Two requests that need four pages with three free: the reservation is refused before any page leaves the free list,
    so a later one that fits still succeeds."""
    c = A.PagedCaches(2, 4, 4, 8, 8, [0], [])  # pages 1 .. 3 free
    with pytest.raises(ValueError, match="pages wanted"):
        c.reserve("window", 0, 8)  # two pages for each of two requests
    assert c._free == [1, 2, 3] and c._tab[("window", 0)].shape == (2, 0)
    c.reserve("window", 0, 4)  # one page each
    assert c._free == [3] and c._tab[("window", 0)].tolist() == [[1], [2]]


def test_prefix_sharing_checks_every_group_before_it_changes_one():
    """A 4-token prefix over page size 4 is whole pages for the window and token groups but 2 entries for a ratio-2
    compressed group: refused, and the destination's tables are as they were. 8 tokens share both."""
    c = A.PagedCaches(2, 4, 60, 8, 8, [0], [1])
    c.reserve_all(16)
    before = {k: t.clone() for k, t in c._tab.items()}
    with pytest.raises(ValueError, match="not a multiple of page_size"):
        c.share_prefix(0, 1, 4, {1: 2})
    assert all(torch.equal(before[k], t) for k, t in c._tab.items())
    c.share_prefix(0, 1, 8, {1: 2})
    assert torch.equal(c._tab[("window", 0)][1, :2], c._tab[("window", 0)][0, :2])
    assert torch.equal(c._tab[("comp", 1)][1, :1], c._tab[("comp", 1)][0, :1])


def test_a_standalone_tp_block_holds_its_share_of_the_experts():
    """Block(tp=2) without a layout cuts the routed and shared experts by columns like V41Decoder does: with the same
    weights on every rank, a full copy per rank would double the FFN's contribution in the sum."""
    _, _, v, _ = pair()
    blk = M.Block(v, 1, 2, 1, all_reduce=lambda x: x)
    half = v.moe_inter_dim // 2
    assert blk.ffn.width == half and blk.ffn.shared_cols == (half, 2 * half) and blk.ffn.slot_col0 == (half,) * 8
    assert M.Block(v, 1).ffn.width == v.moe_inter_dim


def test_a_non_finite_local_logit_stays_in_its_own_column():
    """Rank 1 of 2 with +inf among its logits: the logits of rank 0's columns in the same row stay finite (placed by a select,
    not a multiply by 0, which is NaN against inf)."""
    w = torch.zeros(4, 3)
    w[1, 0] = float("inf")  # logit 1 of this rank's 4 rows is inf for an input with x[0] > 0
    x = torch.tensor([[1.0, 0.0, 0.0]])
    out = M.vocab_logits(w, x, torch.tensor(4), 4, 8, lambda t: t)  # this rank holds columns 4 .. 7
    assert out.shape == (1, 8) and torch.isinf(out[0, 5]) and torch.isfinite(out[0, [0, 1, 2, 3, 4, 6, 7]]).all()
    assert (out[0, :4] == 0).all()


def test_the_decoder_can_be_walked_with_module_apply():
    """Engram's gate is `add_lookup`, so nn.Module.apply(fn) reaches every module of a decoder with Engram layers."""
    _, dec, _, _ = pair(engram=True)
    seen = []
    dec.apply(lambda m: seen.append(type(m).__name__))
    assert "Engram" in seen
