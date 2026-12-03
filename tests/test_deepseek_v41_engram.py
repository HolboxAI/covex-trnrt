"""DeepSeek-V4.1-Flash's Engram (trnrt/models/dsv41_engram.py) against DeepSeek's released engram.py / model.py.

The n-gram hash (bucket primes, multipliers, hashed rows, the compressed-token map), the byte decode of the fp8 / e8m0
tables, the table split over ranks and the gate are each compared with the vendored reference (tests/reference/
deepseek_v41); the whole decoder with Engram layers is compared in test_deepseek_v41_model.py. The compressed-token map
of the small configuration is synthetic (token t -> t % 300, harness.ENGRAM_TOKEN_MAP): the released tokenizer is not
available offline, and one test checks the real map-building function against the reference's on a toy tokenizer.
"""

import dataclasses

import numpy as np
import pytest
import torch

from tests.reference.deepseek_v41 import harness
from tests.test_deepseek_v41 import load
from tests.test_deepseek_v41_model import pair, spec_from_args
from trnrt.models import dsv41_engram as E

CV, VOCAB = harness.ENGRAM_COMPRESSED_VOCAB, harness.SMALL["vocab_size"]
TOKEN_MAP = harness.ENGRAM_TOKEN_MAP
REF = harness.load()


def small_args(**over):
    return harness.args(engram=True, **over)


def released_args():
    """The released model's ModelArgs (DeepSeek's inference config), at a small batch and sequence length."""
    fields = {f.name for f in dataclasses.fields(REF.model.ModelArgs)}
    raw = load("DeepSeek-V4.1-Flash-inference-config.json")
    return REF.model.ModelArgs(**{**{k: v for k, v in raw.items() if k in fields}, "max_batch_size": 1})


def hasher(args):
    return E.EngramHasher(args, TOKEN_MAP, CV)


def reference_state(args):
    """The reference's NgramHashState over the synthetic token map: stateful, its cache carries the history."""
    layout = REF.engram.EngramLayout.from_args(args)
    with harness._synthetic_token_map():
        return REF.engram.NgramHashState(args, layout, None)


# ---------------------------------------------------------------------------------------------- the hash
@pytest.mark.parametrize("which", ["small", "released"])
def test_bucket_layout_and_multipliers_match_the_reference(which):
    """Primes (drawn in order, never reused) and multipliers, for the small configuration and the released one (24 primes
    per layer, searched upward from 16,000,000)."""
    args = small_args() if which == "small" else released_args()
    layout = REF.engram.EngramLayout.from_args(args)
    ours = E.bucket_primes(
        args.engram_layer_ids, args.engram_max_ngram_size, args.engram_n_heads, args.engram_vocab_size
    )
    assert ours == [[list(h) for h in g] for g in layout.primes]
    want = REF.engram.compute_hash_multipliers(
        layout.layer_ids, layout.max_ngram_size, args.engram_compressed_vocab_size
    )
    got = E.hash_multipliers(args.engram_layer_ids, args.engram_max_ngram_size, args.engram_compressed_vocab_size)
    assert np.array_equal(got, want.numpy()) and (got % 2 == 1).all()
    assert all(sum(p for per in g for p in per) <= r for g, r in zip(ours, args.engram_num_embeddings)), (
        "the buckets must fit the tables"
    )


def test_hashed_rows_match_the_references_stateful_hash_across_chunks_and_decode():
    """The reference hashes with a cache carried between calls; the host hasher is stateless. A prompt in odd chunks, then
    single-token steps, then a restart in the middle of the sequence (a prefix-cache hit: only the tokens before it are
    known): every row equals the reference's, bitwise, with look-back across each boundary."""
    args = small_args()
    h = hasher(args)
    state = reference_state(args)
    seq = torch.randint(0, VOCAB, (1, 40), generator=torch.Generator().manual_seed(2))
    toks = seq[0].tolist()
    start = 0
    for end in (7, 8, 19, 20, 21, 22, 23, 40):  # includes single-token steps and chunks shorter than the look-back
        want = state(seq[:, start:end], start)[0].numpy()  # [T, layers, cols]
        assert np.array_equal(h(toks, start, end), want), (start, end)
        start = end
    assert np.array_equal(h(toks, 25, 33), state(seq[:, 25:33], 25)[0].numpy())  # a restart at 25 from the tokens alone


def test_the_start_of_the_sequence_stops_a_look_back_and_nothing_else_does():
    """Positions below max_ngram_size - 1 hash their missing history as the pad id; the pad's compressed id enters every
    row of such a position, so the first token of two different sequences gets the same first-token row."""
    args = small_args()
    h = hasher(args)
    a, b = h([5, 6, 7, 8, 9], 0, 5), h([5, 11, 12, 13, 14], 0, 5)
    assert np.array_equal(a[0], b[0])  # position 0 sees only itself
    assert not np.array_equal(a[1], b[1])  # position 1 sees a different token before it
    assert np.array_equal(h([5, 6, 7, 8, 9], 3, 5), a[3:])  # stateless: a row needs only the tokens before it
    assert a.shape == (5, 2, 6)  # [rows, engram layers, (ngram - 1) * heads]


def test_a_step_of_many_requests_is_hashed_in_one_call_bitwise():
    """`many` over spans of different requests, positions and lengths (a prompt chunk, decode steps, a start inside the
    look-back) equals each span hashed alone."""
    h = hasher(small_args())
    g = torch.Generator().manual_seed(4)
    spans = []
    for start, end in ((0, 13), (13, 14), (30, 31), (2, 9), (5, 6)):
        spans.append((torch.randint(0, VOCAB, (max(end, 40),), generator=g).tolist(), start, end))
    got = h.many(spans)
    assert np.array_equal(got, np.concatenate([h(t, s, e) for t, s, e in spans]))
    with pytest.raises(ValueError, match="needs"):
        h.many([([1, 2, 3], 0, 9)])  # fewer tokens than the span ends at


def test_the_hasher_refuses_a_pending_token_and_a_wrong_vocabulary():
    args = small_args()
    h = hasher(args)
    with pytest.raises(ValueError, match="negative"):
        h([1, 2, -1, 4], 0, 4)
    with pytest.raises(ValueError, match="negative"):
        h.many([([1, 2, -1, 4], 0, 4)])
    with pytest.raises(ValueError, match="compressed vocab"):
        E.EngramHasher(args, TOKEN_MAP, CV + 1)
    with pytest.raises(ValueError, match="buckets need"):
        E.EngramHasher(small_args(engram_num_embeddings=(10, 600)), TOKEN_MAP, CV)


def test_host_ids_split_into_a_rank_and_a_row_exactly_at_the_released_scale():
    """A released-size table has about 384M rows: row = shard * rows_per_rank + local, local inside the rank's rows, for
    any tp, from the hashed rows of random tokens."""
    args = released_args()
    h = E.EngramHasher(args, list(range(99092)) + [0] * 30000, 99092)
    toks = torch.randint(0, 99092, (60,), generator=torch.Generator().manual_seed(7)).tolist()
    g = h(toks, 0, 60)  # [60, 2, 24]
    assert g.max() < max(args.engram_num_embeddings) and (g >= 0).all()
    for tp in (1, 8, 32, 64):
        ids = E.EngramHostIds(args, tp, hasher=h).rows(toks, 0, 60).reshape(60, 2, 2, 24)
        per = np.array([E.rows_per_rank(r, tp) for r in args.engram_num_embeddings])[None, :, None]
        shard, local = ids[:, :, 0], ids[:, :, 1]
        assert (shard >= 0).all() and (shard < tp).all() and (local >= 0).all() and (local < per).all()
        assert np.array_equal(shard * per + local, g)
        if tp == 64:
            assert local.max() < 2**23  # a row index small enough to stay exact if carried through fp32


def test_the_compressed_token_map_matches_the_references_on_a_toy_tokenizer():
    """build_compressed_token_map of the reference and `compressed_token_map` agree on the same tokenizer, and collapse the
    variants a normalising tokenizer should (case, accents, whitespace runs)."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    words = ["The", "the", "THE", "cafe", "café", "CAFÉ", "a", " ", "  ", "\t", "x", "X", "é", "e", "[UNK]"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
    want, n_want = REF.engram.build_compressed_token_map(fast)
    got, n_got = E.compressed_token_map(fast)
    assert (got, n_got) == (want, n_want)
    ids = {w: got[i] for i, w in enumerate(words)}
    assert ids["The"] == ids["the"] == ids["THE"] and ids["cafe"] == ids["café"] == ids["CAFÉ"]
    assert ids["x"] == ids["X"] and ids["é"] == ids["e"] and ids["a"] != ids["x"]
    assert n_got < len(words)


# --------------------------------------------------------------------------------------- the lookup tables
def ocp_e4m3fn(b):
    """The OCP float8 e4m3fn value of byte b, from the bit layout (so the check does not rest on torch's conversion)."""
    sign, exp, man = -1.0 if b & 0x80 else 1.0, (b >> 3) & 0xF, b & 7
    if exp == 0xF and man == 7:
        return float("nan")
    return sign * (man / 8 * 2**-6 if exp == 0 else (1 + man / 8) * 2.0 ** (exp - 7))


def ocp_e8m0(b):
    return float("nan") if b == 255 else 2.0 ** (b - 127)


def test_byte_decode_equals_the_reference_for_all_256_values():
    """Every e4m3 byte at every column and every e8m0 byte as a scale, through the reference's ParallelEngramEmbedding (fp8
    storage, `.float()`) and through the uint8 tables: bitwise equal, NaN for NaN, and the tables themselves equal the OCP
    bit formulas, so the agreement does not rest only on torch's fp8 conversion."""
    e4m3, e8m0 = E.byte_tables()
    torch.testing.assert_close(e4m3, torch.tensor([ocp_e4m3fn(b) for b in range(256)]), rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(e8m0, torch.tensor([ocp_e8m0(b) for b in range(256)]), rtol=0, atol=0, equal_nan=True)
    D = 256
    r = torch.arange(256)
    w = ((r[:, None] + torch.arange(D)[None]) % 256).to(torch.uint8)  # row r: bytes r, r + 1, ..
    s = ((r[:, None] + 37 * torch.arange(D // 32)[None]) % 256).to(torch.uint8)  # every byte is a scale somewhere
    ref = REF.model.ParallelEngramEmbedding(256, D)
    ref.weight.data.copy_(w.view(torch.float8_e4m3fn))
    ref.scale.data.copy_(s.view(torch.float8_e8m0fnu))
    ids = torch.randperm(256, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = ref(ids)
    emb = E.EngramEmbedding(256, D)
    emb.load_state_dict({"weight": w, "scale": s})
    got = emb(torch.stack([torch.zeros_like(ids), ids], -1)).view(256, D)  # (shard 0 | local id)
    assert got.dtype == want.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
    assert torch.isnan(got).any() and (got == 0).any()  # the NaN codes and the zeros are in there


def random_table(rows, D, seed):
    """Random e4m3 bytes (NaN codes excluded) and e8m0 scales in 2^-8 .. 2^3."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (rows, D), generator=g, dtype=torch.int64)
    w = torch.where((w & 0x7F) == 0x7F, w - 1, w).to(torch.uint8)
    s = torch.randint(119, 131, (rows, D // 32), generator=g, dtype=torch.int64).to(torch.uint8)
    return w, s


@pytest.mark.parametrize("tp", [3, 4])
def test_the_sharded_lookup_reassembles_the_unsharded_one(tp):
    """Each rank's zero-padded share, summed over tp ranks, equals the unsharded lookup and the reference's, bitwise: at
    most one rank contributes to any element, which is why the sum is exact. tp 3 leaves the last rank rows of zero
    padding. The ids are hashed rows plus every rank boundary and the last row."""
    args = small_args()
    rows, D = args.engram_num_embeddings[0], 128  # 4 scale blocks per row
    w, s = random_table(rows, D, 1)
    seq = torch.randint(0, VOCAB, (64,), generator=torch.Generator().manual_seed(2)).tolist()
    gids = hasher(args)(seq, 0, 64)[:, 0]  # [64, cols] layer 1
    per = E.rows_per_rank(rows, tp)
    edges = np.unique(
        np.clip(np.concatenate([np.arange(1, tp + 1) * per - 1, np.arange(tp) * per, [rows - 1]]), 0, rows - 1)
    )
    cols = gids.shape[1]
    edges = np.resize(edges, (-(-len(edges) // cols)) * cols).reshape(-1, cols)
    gids = np.concatenate([gids, edges])  # [T, cols]

    ref = REF.model.ParallelEngramEmbedding(rows, D)
    ref.weight.data.copy_(w.view(torch.float8_e4m3fn))
    ref.scale.data.copy_(s.view(torch.float8_e8m0fnu))
    with torch.no_grad():
        want = ref(torch.from_numpy(gids)).flatten(-2)  # [T, cols * D] bf16

    def ids_for(t):
        return torch.from_numpy(E.split_ids(gids[:, None, :], [E.rows_per_rank(rows, t)]))

    one = E.EngramEmbedding(rows, D)
    one.load_state_dict({"weight": w, "scale": s})
    unsharded = one(ids_for(1))
    parts = []
    for rank in range(tp):
        emb = E.EngramEmbedding(rows, D, tp, rank)
        emb.load_state_dict({"weight": w, "scale": s})  # all rows in, this rank's kept
        assert emb.weight.shape[0] == per
        parts.append(emb(ids_for(tp)))
    stacked = torch.stack(parts)
    assert int((stacked != 0).sum(0).max()) <= 1, "two ranks contributed to one element"
    torch.testing.assert_close(stacked.sum(0), want, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(unsharded, want, rtol=0, atol=0, equal_nan=True)


def test_loading_refuses_inexact_or_misshaped_tables():
    emb = E.EngramEmbedding(100, 64)
    w, s = random_table(100, 64, 3)
    emb.load_state_dict({"weight": w, "scale": s})  # bytes
    emb.load_state_dict({"weight": w.view(torch.float8_e4m3fn), "scale": s.view(torch.float8_e8m0fnu)})  # fp8 views
    exact = w.view(torch.float8_e4m3fn).float()
    emb.load_state_dict({"weight": torch.nan_to_num(exact), "scale": s})  # exact floats are re-encoded
    with pytest.raises(ValueError, match="not exactly"):
        emb.load_state_dict({"weight": exact + 1e-3, "scale": s})
    with pytest.raises(ValueError, match="rows"):
        emb.load_state_dict({"weight": w[:50], "scale": s[:50]})
    with pytest.raises(ValueError, match="shape"):
        emb.load_state_dict({"weight": w[:, :32], "scale": s})
    with pytest.raises(ValueError, match="multiple of the scale block"):
        E.EngramEmbedding(100, 48)


# ------------------------------------------------------------------------------------------- the layer
@pytest.mark.parametrize("tp", [1, 3])
@pytest.mark.parametrize("head_dim", [32, 64])
def test_an_engram_layer_matches_the_reference(tp, head_dim):
    """One Engram layer on random streams: the reference's `Engram` (its table, `wkv`, q / k weights) and ours from the same
    tensors, for 1 and 3 ranks (the lookups summed by hand, as the all-reduce does) and two head dims. fp32, tolerance 1e-5
    relative."""
    ref_model, args = harness.build(0, n_layers=2, engram=True, engram_head_dim=head_dim)
    ref_layer = ref_model.layers[1].engram
    spec = spec_from_args(args)
    g = torch.Generator().manual_seed(9)
    h = torch.randn(2, 12, spec.hc_mult, spec.dim, generator=g)
    toks = torch.randint(0, VOCAB, (2, 12), generator=g)
    hid = E.EngramHostIds(spec, tp, hasher=hasher(spec))
    state = reference_state(args)
    with torch.no_grad():
        hash_ids = state(toks, 0)  # [2, 12, layers, cols]
        want = ref_layer(h, hash_ids[:, :, ref_layer.layer_hash_index, :])
    ids = torch.from_numpy(np.stack([hid.rows(toks[b].tolist(), 0, 12) for b in range(2)]))
    sd = ref_layer.state_dict()
    ranks = []
    for rank in range(tp):
        ours = E.Engram(spec, 1, tp, rank, all_reduce=lambda x: x)
        ours.load_state_dict(sd, strict=True)
        ranks.append(ours)
    rows = sum(r.embed(r.ids_of(ids)) for r in ranks).to(torch.float32)  # the all-reduce, by hand
    got = ranks[0].add_lookup(h, rows)
    assert ((want - got).abs().max() / want.abs().max()).item() < 1e-5
    assert (got - h).abs().max() > 1e-3  # the layer does something


def test_one_reduction_serves_every_engram_layer():
    """`lookup_rows` stacks each layer's lookup side by side; layer j then takes columns [j * width, (j + 1) * width): the
    same values as each layer's own `lookup`, from one all-reduce instead of one per layer."""
    _, dec, v, hid = pair(engram=True)
    toks = torch.randint(0, VOCAB, (2, 9), generator=torch.Generator().manual_seed(1)).tolist()
    ids = torch.from_numpy(np.stack([hid.rows(t, 0, 9) for t in toks]))
    eng = [dec.layers[i].engram for i in dec.engram_layers]
    calls = []
    rows = E.lookup_rows(eng, ids, all_reduce=lambda x: (calls.append(1), x)[1])
    assert len(calls) == 1 and rows.shape[-1] == sum(e.width for e in eng)
    for j, e in enumerate(eng):
        torch.testing.assert_close(rows[..., j * e.width : (j + 1) * e.width], e.lookup(ids), rtol=0, atol=0)
    with pytest.raises(ValueError, match="in engram_layer_ids order"):
        E.lookup_rows(eng[::-1], ids)
    with pytest.raises(ValueError, match="needs all_reduce"):
        E.Engram(v, 1, 2, 0)  # a table split over ranks without a sum


def test_an_engram_table_is_loaded_only_if_the_input_precision_is_exact():
    """A float64 value of 1 + 2^-30 rounds to 1 in e4m3 (and in float32): the load refuses it, in the input's own precision;
    exactly 1 passes."""
    emb = E.EngramEmbedding(32, 32)
    s = torch.zeros(32, 1, dtype=torch.uint8)
    ok = torch.ones(32, 32, dtype=torch.float64)
    emb.load_state_dict({"weight": ok, "scale": s})
    with pytest.raises(ValueError, match="not exactly"):
        emb.load_state_dict({"weight": ok + 2.0**-30, "scale": s})


def test_a_span_of_no_rows_hashes_to_no_rows_of_the_full_width():
    args = small_args()
    ids = E.EngramHostIds(args, 2, hasher=hasher(args))
    width = len(args.engram_layer_ids) * 2 * (args.engram_max_ngram_size - 1) * args.engram_n_heads
    assert ids.rows([7], 1, 1).shape == (0, width)
    assert ids.rows_many([]).shape == (0, width)
    assert ids.rows([7, 8, 9], 0, 3).shape == (3, width)
