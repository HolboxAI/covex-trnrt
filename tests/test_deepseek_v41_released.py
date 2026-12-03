"""The DeepSeek-V4.1-Flash decoder's RELEASED numerics against DeepSeek's released model code with its own quantization on.

The released inference rounds the input of every FP8 / MXFP4 linear through FP8, the cached window keys through FP8, the
compressed latents and the indexer's keys and queries through FP4 (trnrt/models/dsv41_quant.py). The decoder does the same by
default (`quantize=True`), and this file compares it with the vendored reference built with `dtype="fp8"`,
`expert_dtype="fp4"` and its cached roundings on (harness `exact=False`): its Linears hold FP8 / FP4 weights with e8m0 block
scales, its activations go through the GEMM stand-ins of kernel_cpu. The decoder holds the dequantized values of the same
weights (tests/dsv41_engine_util.py `released_pair`: random weights quantized as the release stores them).

Measured agreement (SMALL, fp32, Engram on, weight seeds 0 to 7, relative to the largest logit): a 32-token prefill in one
chunk and every decode step of 16 to 60 positions are BIT-EQUAL (0.0); the same prefill in chunks (15, 17) or (13, 9, 10) is
within 2.2e-7; greedy tokens are equal at every position. The same weights through the unquantized decoder are 0.4 to 1.0 away
and agree on 60 to 85 percent of the positions. Quantization absorbs the 1e-6 differences of the two implementations'
arithmetic, so what remains can only be a rounding boundary that two slightly different fp32 values fall on opposite sides of,
which moves one activation by a quantum (6 percent) and the logits by far more than 1e-4: it did happen, once in the engine's
chunks of 8 padded rows against the reference's one pass (tests/test_deepseek_v41_engine.py), so the engine's behaviour
tests run the full-precision form and only shapes that agree bit for bit are compared in the released numerics. The tolerance
below (1e-4 relative, as the other model tests) is a ceiling, not the typical error.
"""

from __future__ import annotations

import copy
import threading

import pytest
import torch

from tests import dsv41_engine_util as U
from tests.reference.deepseek_v41 import harness, kernel_cpu
from tests.test_deepseek_v41_model import TOL, Run, World, rel, shard, spec_from_args, tokens
from trnrt.models import dsv41_attn as A
from trnrt.models import dsv41_model as M
from trnrt.models import dsv41_quant as Q
from trnrt.models.dsv41_engram import EngramHasher, EngramHostIds

CACHE: dict = {}


def pair(seed: int = 0, quantize: bool = True, **kw):
    """(released reference, decoder, hasher) over the same quantized random weights."""
    key = (seed, quantize, tuple(sorted(kw.items())))
    if key not in CACHE:
        ref, deq, args = U.released_pair(seed, **kw)
        v = spec_from_args(args)
        dec = M.V41Decoder(v, quantize=quantize)
        dec.load_state_dict(deq, strict=True)
        hid = EngramHostIds(v, 1, hasher=EngramHasher(v, harness.ENGRAM_TOKEN_MAP, harness.ENGRAM_COMPRESSED_VOCAB))
        CACHE[key] = (ref, dec.eval(), hid, deq, v)
    return CACHE[key]


def fresh(seed: int = 0, **kw):
    """A released reference with the same weights as pair(seed, **kw)'s (it keeps per-request state in its caches)."""
    return U.released_pair(seed, **kw)[0]


# ---------------------------------------------------------------------------------------------- the roundings
def test_the_roundings_equal_the_reference_kernels_on_hostile_inputs():
    """fp8_roundtrip / fp4_roundtrip equal act_quant / fp4_act_quant (in place) of the reference's stand-ins, bitwise: random
    values over six decades, a zero block, a block of tiny values, exact powers of two and the round-to-even ties of e2m1."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(7, 128, generator=g) * torch.logspace(-3, 3, 128).flip(0)
    x[:, :32] = 0
    x[0, 32:64] = 2.0**-120
    ties = torch.tensor(
        [448.0, 224.0, 112.0, 1.0, 6.0, 3.0, 1.5, 0.75, 0.25, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -3.5] * 2
    )
    x[1, :32], x[2, :32] = ties, ties * 2.0**-7
    for rt, ref in (
        (lambda t: Q.fp8_roundtrip(t, 32), lambda t: kernel_cpu.act_quant(t, 32, "ue8m0", torch.float8_e8m0fnu, True)),
        (lambda t: Q.fp4_roundtrip(t, 32), lambda t: kernel_cpu.fp4_act_quant(t, 32, True)),
        (
            lambda t: Q.fp4_roundtrip(t, 16, "e4m3"),
            lambda t: kernel_cpu.fp4_act_quant(t, 16, True, torch.float8_e4m3fn),
        ),
    ):
        want = x.clone()
        ref(want)
        assert torch.equal(rt(x), want)


def test_the_roundings_keep_the_dtype_and_refuse_a_ragged_block():
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    assert Q.fp8_roundtrip(x).dtype == Q.fp4_roundtrip(x).dtype == torch.bfloat16
    assert torch.equal(Q.fp8_roundtrip(Q.fp8_roundtrip(x)), Q.fp8_roundtrip(x))  # a rounded value is on the grid
    with pytest.raises(ValueError, match="multiple of the block"):
        Q.fp8_roundtrip(torch.randn(2, 48))


# --------------------------------------------------------------------------------------------- the decoder
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_released_decoder_matches_the_released_reference_on_a_prefill(seed):
    """32 tokens, 6 layers, Engram on, three weight seeds: logits within 1e-4 relative (measured: bit-equal), the greedy token
    equal at every position."""
    ref, dec, hid, _, _ = pair(seed)
    ids = tokens(1, 32, seed=11 + seed)
    want, got = harness.logits(ref, ids), Run(dec, ids, hid).feed(0, 32)
    assert rel(want, got) < TOL
    assert torch.equal(want.argmax(-1), got.argmax(-1))


@pytest.mark.parametrize("n_layers", range(1, 7))
def test_each_layer_kind_matches_in_the_released_numerics(n_layers):
    ref, dec, hid, _, _ = pair(0, n_layers=n_layers)
    ids = tokens(1, 32)
    assert rel(harness.logits(ref, ids), Run(dec, ids, hid).feed(0, 32)) < TOL


def test_the_full_precision_decoder_is_far_from_the_released_numerics():
    """The roundings are the point: the same weights without them are a different function (relative difference of the
    logits over 0.1, and the greedy token differs at over a tenth of the positions), which is what the earlier tests,
    against the reference's exact mode, could not see."""
    ref, _, hid, _, _ = pair(0)
    _, plain, _, _, _ = pair(0, quantize=False)
    ids = tokens(1, 32, seed=11)
    want, got = harness.logits(ref, ids), Run(plain, ids, hid).feed(0, 32)
    assert rel(want, got) > 0.1
    assert (want.argmax(-1) != got.argmax(-1)).float().mean() > 0.1


@pytest.mark.parametrize("prompt", [16, 15, 33])
def test_prefill_then_decode_matches_in_the_released_numerics(prompt):
    """A prompt, then decode to position 60 one token at a time: every step within 1e-4 and the greedy token equal."""
    _, dec, hid, _, _ = pair(0)
    ref = fresh(0)
    ids = tokens(1, 60)
    run = Run(dec, ids, hid)
    assert rel(harness.logits(ref, ids[:, :prompt]), run.feed(0, prompt)) < TOL
    for t in range(prompt, 60):
        want, got = harness.logits(ref, ids[:, t : t + 1], t), run.feed(t, t + 1)
        assert rel(want, got) < TOL, f"step {t}"
        assert want.argmax(-1).item() == got.argmax(-1).item(), f"step {t}"


@pytest.mark.parametrize("chunks", [(15, 17), (13, 9, 10), (1, 31)])
def test_any_chunking_matches_the_released_reference(chunks):
    ref, dec, hid, _, _ = pair(1)
    ids = tokens(1, 32, seed=4)
    want = harness.logits(ref, ids)
    run, parts, s = Run(dec, ids, hid), [], 0
    for c in chunks:
        parts.append(run.feed(s, s + c))
        s += c
    assert rel(want, torch.cat(parts, dim=1)) < TOL


def test_a_batch_of_two_matches_in_the_released_numerics():
    ref, dec, hid, _, _ = pair(0)
    ids = tokens(2, 32, seed=5)
    assert rel(harness.logits(ref, ids), Run(dec, ids, hid).feed(0, 32)) < TOL


@pytest.mark.parametrize("site", ["fp8", "fp4"])
def test_each_rounding_is_needed_to_match(site, monkeypatch):
    """Switching off one of the two rounding functions (every FP8 site, or every FP4 site) moves the logits by more than 10 x
    the tolerance: the comparison sees both."""
    ref, dec, hid, _, _ = pair(0)
    ids = tokens(1, 32, seed=11)
    want = harness.logits(ref, ids)
    monkeypatch.setattr(Q, f"{site}_roundtrip", lambda x, *a, **k: x)
    assert rel(want, Run(dec, ids, hid).feed(0, 32)) > 10 * TOL


def test_the_compressor_rounds_its_pooled_latent_to_the_activation_dtype_before_the_norm(monkeypatch):
    """With bfloat16 activations the pooled latent is cast before the compressor's norm, as the released compressor does: the
    input of THAT norm (not of the layer's other norms) is bfloat16. Run on a copy of the block, so the shared decoder keeps
    its float32 weights."""
    _, dec, _, _, _ = pair(0)
    blk = copy.deepcopy(dec.layers[1]).bfloat16()
    seen = []
    norm = blk.attn.compressor.norm  # this instance's forward only
    real = norm.forward
    monkeypatch.setattr(norm, "forward", lambda x: (seen.append(x.dtype), real(x))[1])
    step = A.Step(pos=torch.arange(6).unsqueeze(0), live=torch.ones(1, 6, dtype=torch.bool), decode=False)
    h = torch.randn(1, 6, 4, 64).bfloat16()
    with torch.no_grad():
        M.attention(
            blk.attn,
            blk.attn_norm(h[:, :, 0]),
            step,
            dec.caches(1, 64),
            {"fresh": {}, "index_owner": {1: 1}, "kv_source": {1: 1}},
        )
    assert seen == [torch.bfloat16]


@pytest.mark.parametrize("tp", [2])
def test_tensor_parallel_ranks_match_in_the_released_numerics(tp):
    """tp=2 ranks (threads), each holding its cut of the same quantized weights, rounding the activations of its own blocks (a
    rank's expert slice and output-projection input are whole blocks of 32): every rank's logits equal the released
    reference's within 1e-4 over a prefill and two decode steps."""
    _, _, _, deq, v = pair(0)
    ref = fresh(0)
    ids = tokens(1, 26, seed=8)
    hid = EngramHostIds(v, tp, hasher=EngramHasher(v, harness.ENGRAM_TOKEN_MAP, harness.ENGRAM_COMPRESSED_VOCAB))
    want = [harness.logits(ref, ids[:, :24])] + [harness.logits(ref, ids[:, t : t + 1], t) for t in (24, 25)]
    world, results, errors = World(tp), [None] * tp, []

    def work(rank):
        try:
            dec = M.V41Decoder(v, tp, rank, world.all_reduce(rank))
            dec.load_state_dict(shard(deq, v, tp, rank), strict=True)
            run = Run(dec.eval(), ids, hid)
            results[rank] = [run.feed(0, 24), run.feed(24, 25), run.feed(25, 26)]
        except Exception as e:  # noqa: BLE001 - reported below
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


def test_quantized_blocks_that_straddle_ranks_are_refused():
    """At tp=4 a rank's expert slice (16 columns) is not a whole block of 32: the released form refuses it, and the
    full-precision form takes it."""
    _, _, _, _, v = pair(0)
    with pytest.raises(NotImplementedError, match="whole blocks"):
        M.Block(v, 1, 4, 0, all_reduce=lambda x: x)
    M.Block(v, 1, 4, 0, all_reduce=lambda x: x, quantize=False)


def test_ranks_that_share_an_output_group_match_in_the_released_numerics():
    """tp=4 on 4 heads and 2 o_groups: each rank holds ONE head, so two ranks share every output group and hold partial
    projections. They are summed (fp32) before the one rounding and the activation quantization, and the first rank of each
    group applies its wo_b: 24 prefill rows and two decode steps equal the released reference's within 1e-4 and in greedy
    token, which the earlier form (no quantization of the partials) did not at weight seed 0 / token seed 8 (7 of 24 rows
    differed). moe_inter_dim 128 makes a rank's expert slice a whole block of 32."""
    tp = 4
    _, _, _, deq, v = pair(0, moe_inter_dim=128)
    ref = fresh(0, moe_inter_dim=128)
    ids = tokens(1, 26, seed=8)
    hid = EngramHostIds(v, tp, hasher=EngramHasher(v, harness.ENGRAM_TOKEN_MAP, harness.ENGRAM_COMPRESSED_VOCAB))
    want = [harness.logits(ref, ids[:, :24])] + [harness.logits(ref, ids[:, t : t + 1], t) for t in (24, 25)]
    world, results, errors = World(tp), [None] * tp, []

    def work(rank):
        try:
            dec = M.V41Decoder(v, tp, rank, world.all_reduce(rank))
            assert dec.layers[1].attn.shared_group and dec.layers[1].attn.quantize
            dec.load_state_dict(shard(deq, v, tp, rank), strict=True)
            run = Run(dec.eval(), ids, hid)
            results[rank] = [run.feed(0, 24), run.feed(24, 25), run.feed(25, 26)]
        except Exception as e:  # noqa: BLE001 - reported below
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
            assert rel(w, g) < TOL, rank
            assert torch.equal(w.argmax(-1), g.argmax(-1)), rank
