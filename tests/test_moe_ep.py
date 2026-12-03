"""The expert-parallel MoE kernel module (trnrt/kernels/moe_ep.py) on the CPU: its packed layout, the arithmetic of
its torch emulation against a dense per-expert reference, the expert layout of a rank, and the kernel bodies traced
under a recording stub of nki.

The stub run executes the kernels' Python (every loop, slice, access pattern and matmul operand shape) with no
hardware and no simulator; it catches names, arities, out-of-range slices and access patterns, operand shapes and PSUM
tile sizes, not arithmetic. The arithmetic of the kernels on a device is checked by tools/check_moe_ep.py against
emulate(); the simulator test below does the same where the NKI package is installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import sys
import types

import pytest
import torch

import trnrt.kernels.shell  # noqa: F401  imported before any stub of nki is installed, so it keeps no stub
from trnrt.kernels import moe_ep
from trnrt.models import quant

FP8 = torch.float8_e4m3fn
needs_nki = pytest.mark.skipif(importlib.util.find_spec("nki") is None, reason="needs the NKI package (Neuron venv)")


def _experts(El, H, Im, seed=0, block=False):
    """El whole experts as the loader holds them: (w_gu [El, 2I, H] fp8, s_gu [El, 2I, H / 128], w_down [El, I, H]
    fp8 stored input dimension first, s_down [El, I / 128, H]). Random e4m3 codes (magnitude below 240) and
    positive scales; block: every 128 x 128 block carries one scale (a block-scaled checkpoint fitted per block),
    else every (row, 128 columns) its own."""
    g = torch.Generator().manual_seed(seed)
    R, M, CT = 2 * Im, Im // 128, H // 128

    def codes(*shape):
        mag = torch.randint(0, 0x78, shape, generator=g, dtype=torch.uint8)
        return (mag | (torch.randint(0, 2, shape, generator=g, dtype=torch.uint8) << 7)).view(FP8)

    def scale(*shape):
        return (0.5 + torch.rand(*shape, generator=g)) * 3e-4

    if block:
        s_gu = scale(El, R // 128, CT).repeat_interleave(128, 1)  # [El, R, CT]
        s_down = scale(El, M, CT).repeat_interleave(128, 2)  # [El, M, H]
    else:
        s_gu, s_down = scale(El, R, CT), scale(El, M, H)
    return codes(El, R, H), s_gu, codes(El, Im, H), s_down


def _routing(T, K, E, seed, force=()):
    """x bf16 [T, 128 H], top-K distinct experts per token and bf16 weights; force: (token, k, expert) overrides
    that keep the K experts of a token distinct."""
    g = torch.Generator().manual_seed(seed)
    topi = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    for t, k, e in force:
        j = (topi[t] == e).nonzero()
        if j.numel():
            topi[t, int(j)] = topi[t, k]
        topi[t, k] = e
    topv = (torch.rand(T, K, generator=g) + 0.1).bfloat16()
    return topi, topv


def _x(T, H, seed=2):
    return torch.randn(T, H, generator=torch.Generator().manual_seed(seed)).bfloat16()


def _dense_reference(x, topv, topi, lmap, ws, act=1, lim=10.0):
    """fp32 reference for the pairs on local experts: per pair, the expert on fp32-dequantized weights with no
    intermediate rounding, weighted and summed per token in fp32. Independent of the kernels' rounding order."""
    w_gu, s_gu, w_down, s_down = ws
    Im = w_gu.shape[1] // 2
    loc = lmap.view(-1)[topi.long()]
    ref = torch.zeros(x.shape[0], x.shape[1])
    for le in range(w_gu.shape[0]):
        t, k = (loc == le).nonzero(as_tuple=True)
        if not t.numel():
            continue
        gu = x[t].float() @ quant.dequant(w_gu[le], s_gu[le], torch.float32).T
        g, u = gu[:, :Im], gu[:, Im:]
        if act == 1:
            g, u = g.clamp(max=lim), u.clamp(min=-lim, max=lim)
        a = torch.nn.functional.silu(g) * u
        y = a @ quant.dequant_t(w_down[le], s_down[le], torch.float32)
        ref.index_add_(0, t, y * topv[t, k].float().unsqueeze(1))
    return ref


def _rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


def _same(a, b):
    return torch.equal(
        a.view(torch.uint8) if a.dtype != torch.float32 else a, b.view(torch.uint8) if b.dtype != torch.float32 else b
    )


# --- layout -----------------------------------------------------------------------------------------------------


def test_pack_unpack_round_trip_and_tile_layout():
    """Dimensions: El 2, H 512, I 256 (M 2 I-chunks, CT 4 h-tiles). pack() then unpack() returns the experts bit for
    bit, and a tile of gu is the [h, i] transpose of its w_gu block."""
    ws = _experts(2, 512, 256)
    assert moe_ep.supports(*ws, True) and not moe_ep.supports(*ws, False)
    blob = moe_ep.pack(*ws)
    assert blob["gu"].shape == (2, 128, 2, 2, 4, 128) and blob["dn"].shape == (2, 128, 2, 512)
    assert blob["dsg"].shape == (2, 2, 2, 128, 4) and blob["dsd"].shape == (2, 128, 4, 2)
    assert blob["sgu"].shape == (2, 2, 2, 1, 3, 512) and blob["sdn"].shape == (2, 1, 2, 3, 512)
    assert not moe_ep.tile_scales(blob)
    assert all(_same(a, b) for a, b in zip(ws, moe_ep.unpack(blob)))
    e, m, g, c = 1, 1, 1, 3  # gate (0) / up (1) tile of I-chunk m, h-tile c: [h, i] = w_gu[g I + m 128 + i, c 128 + h]
    tile = blob["gu"][e, :, m, g, c, :]
    assert torch.equal(
        tile, ws[0].view(torch.uint8)[e, g * 256 + m * 128 : g * 256 + (m + 1) * 128, c * 128 : (c + 1) * 128].T
    )
    h = 300  # a down row of I-chunk m: dn[e, p, m, h] = w_down[e, m 128 + p, h]
    assert torch.equal(blob["dn"][e, :, m, h], ws[2].view(torch.uint8)[e, m * 128 : (m + 1) * 128, h])


def test_pack_tile_scales_and_refusal():
    """Block-constant scales (pack(tiles=True)): one scale per kernel tile (tsg [El, M, 2, CT], tsd [El, M, CT]),
    no per-row split scales, and unpack() still returns the experts. Per-row scales refuse tiles=True."""
    ws = _experts(2, 512, 256, seed=5, block=True)
    blob = moe_ep.pack(*ws, tiles=True)
    assert moe_ep.tile_scales(blob) and "sgu" not in blob and "sdn" not in blob
    assert blob["tsg"].shape == (2, 2, 2, 4) and blob["tsd"].shape == (2, 2, 4)
    e, m, g, c, b = 1, 1, 1, 2, 3
    assert bool((ws[1][e, g * 256 + m * 128 : g * 256 + (m + 1) * 128, c] == blob["tsg"][e, m, g, c]).all())
    assert bool((ws[3][e, m, b * 128 : (b + 1) * 128] == blob["tsd"][e, m, b]).all())
    assert all(_same(a, u) for a, u in zip(ws, moe_ep.unpack(blob)))
    assert not moe_ep.tile_scales(moe_ep.pack(*ws))  # the same experts packed without tiles keep per-row scales
    with pytest.raises(ValueError, match="constant over each 128 x 128 tile"):
        moe_ep.pack(*_experts(2, 512, 256, seed=5), tiles=True)


def test_supports_shapes():
    ws = _experts(1, 512, 256)
    w_gu, s_gu, w_down, s_down = ws
    assert moe_ep.supports(*ws, True)
    assert not moe_ep.supports(w_gu.view(torch.uint8), s_gu, w_down, s_down, True)  # not FP8
    assert not moe_ep.supports(w_gu, s_gu, w_down, s_down, False)  # down not stored input dimension first
    assert not moe_ep.supports(w_gu, None, w_down, s_down, True)
    assert not moe_ep.supports(w_gu, s_gu.bfloat16(), w_down, s_down, True)
    assert not moe_ep.supports(
        w_gu[:, :, :384], s_gu[:, :, :3], w_down[:, :, :384], s_down[:, :, :384], True
    )  # H % 512
    assert not moe_ep.supports(w_gu, s_gu[:, :, :2], w_down, s_down, True)
    # the GLM-5.3 expert shape: H 6144, I 2048 (M 16); the small-lane stacks of 32 I-chunks take no M above 32 that
    # is not a multiple of 32
    z = lambda *s: torch.zeros(*s, dtype=torch.uint8).view(FP8)  # noqa: E731
    assert moe_ep.supports(z(1, 4096, 6144), torch.zeros(1, 4096, 48), z(1, 2048, 6144), torch.zeros(1, 16, 6144), True)
    assert not moe_ep.supports(
        z(1, 2 * 40 * 128, 512), torch.zeros(1, 2 * 40 * 128, 4), z(1, 40 * 128, 512), torch.zeros(1, 40, 512), True
    )
    assert moe_ep.supports(
        z(1, 2 * 64 * 128, 512), torch.zeros(1, 2 * 64 * 128, 4), z(1, 64 * 128, 512), torch.zeros(1, 64, 512), True
    )


def test_split3_is_exact():
    g = torch.Generator().manual_seed(0)
    s = torch.cat(
        [
            torch.rand(100000, generator=g) * 1e-3,
            torch.exp2(torch.randint(-30, 10, (1000,), generator=g).float()),
            torch.rand(1000, generator=g) * 1e6,
            torch.tensor([1.0, 3.0, 1.5e-30, 0.000174386]),
        ]
    )
    p = moe_ep.split3(s)
    assert p.dtype == torch.bfloat16
    assert torch.equal((p[..., 0].float() + p[..., 1].float()) + p[..., 2].float(), s)


def test_local_dequantize_matches_quant_module():
    ws = _experts(1, 512, 256, seed=1)
    for dt in (torch.bfloat16, torch.float32):
        assert torch.equal(moe_ep._dequant(ws[0][0], ws[1][0], dt), quant.dequant(ws[0][0], ws[1][0], dt))
        assert torch.equal(moe_ep._dequant_t(ws[2][0], ws[3][0], dt), quant.dequant_t(ws[2][0], ws[3][0], dt))


# --- the arithmetic ---------------------------------------------------------------------------------------------


def test_small_lane_arithmetic_is_close_to_dequantize_first():
    """expert_out_small (per-tile fp32 dot products times per-row scales) against expert_out (dequantize first):
    H 512, I 256, 16 rows; both are bf16 roundings of the same fp32 expert, so within 2 percent of the largest output."""
    ws = _experts(1, 512, 256, seed=3)
    x = _x(16, 512, seed=4)
    a = moe_ep.expert_out_small(x, *(w[0] for w in ws))
    b = moe_ep.expert_out(x, *(w[0] for w in ws))
    assert _rel(a, b) < 0.02


def test_passes_cover_every_pair_once_in_kernel_order():
    """_passes: for random pair counts, every rank [0, n) of every expert is in exactly one pass, a pass holds at most
    its lane count (first passes and last overflow passes LW, big overflow passes LW2), and the order is the kernel's:
    all first passes, then all big overflow passes, then all last ones (small-lane: experts with 1 .. SMALL_LW pairs,
    then the others)."""
    g = torch.Generator().manual_seed(0)
    LW, LW2 = 128, 512
    for _ in range(50):
        n = [int(v) for v in torch.randint(0, 1400, (6,), generator=g)]
        n[int(torch.randint(0, 6, (1,), generator=g))] = 0
        seen = [[0] * c for c in n]
        passes = moe_ep._passes(n, False, LW, LW2)
        for le, lo, hi in passes:
            assert 0 <= lo < hi <= n[le] and hi - lo <= (LW if lo == 0 else LW2)
            for r in range(lo, hi):
                seen[le][r] += 1
        assert all(v == 1 for row in seen for v in row)
        firsts = [p for p in passes if p[1] == 0]
        assert passes[: len(firsts)] == firsts == [(le, 0, min(c, LW)) for le, c in enumerate(n) if c]
    # order, on a case with all three kinds: expert 0 has 128 + 512 + 600 pairs (rest 1112 = 2 x 512 + 88),
    # expert 1 has 130 (a last pass of 2 ranks)
    assert moe_ep._passes([1240, 130], False, LW, LW2) == [
        (0, 0, 128),
        (1, 0, 128),
        (0, 128, 640),
        (0, 640, 1152),
        (0, 1152, 1240),
        (1, 128, 130),
    ]
    assert moe_ep._passes([3, 0, 40, 16, 1], True, 128, 128) == [(0, 0, 3), (3, 0, 16), (4, 0, 1), (2, 0, 40)]


def _check_emulate(T, H, Im, E, K, El, rank, seed, small, force=(), act=1, block=True):
    ws = _experts(El, H, Im, seed=seed, block=block)
    owner = torch.arange(E) // El
    lmap = moe_ep.local_map(owner, rank)
    topi, topv = _routing(T, K, E, seed + 1, force)
    x = _x(T, H, seed + 2)
    got = moe_ep.emulate(x, topv, topi, lmap, *ws, act=act, lim=10.0, small=small)
    ref = _dense_reference(x, topv, topi, lmap, ws, act=act)
    loc = lmap.view(-1)[topi.long()]
    n = [int((loc == le).sum()) for le in range(El)]
    return got, ref, n, loc


@pytest.mark.parametrize("small", [False, True])
def test_emulate_equals_dense_reference_with_empty_and_overflowing_experts(small):
    """H 512, I 256, E 8, K 2, El 2 per rank, rank 1: 300 tokens (three token tiles; 256 lanes would not matter at
    LW 128), local expert 0 forced onto 200 tokens (more than LW 128 lanes, so an overflow pass) and local expert 1
    onto none (a zero-pair expert). Against the fp32 dense reference within 2 percent of the largest output (bf16
    roundings of g, u, a, y and the pair sums); tokens with no local pair are exactly zero."""
    force = [(t, 0, 2) for t in range(200)]  # expert 2 is rank 1's first (El 2: experts 2 and 3)
    force += [(t, 0, 5) for t in range(200, 300)]  # (expert 5 is rank 2's)
    force += [(t, 1, 0) for t in range(300)]  # the other pair stays off rank 1's experts (expert 0 is rank 0's)
    got, ref, n, loc = _check_emulate(300, 512, 256, 8, 2, 2, 1, seed=11, small=small, force=force)
    assert n[0] >= 200 > 128 and n[1] == 0
    assert _rel(got, ref) < 0.02
    none = (loc >= 2).all(1)
    assert none.any() and bool((got[none] == 0).all())


def test_emulate_with_big_overflow_passes():
    """800 tokens all on one local expert: 128 first ranks, then two overflow passes of up to 512 lanes (ranks 128 ..
    640, 640 .. 800), at H 512, I 256 (so LW2 = 512). Within 2 percent of the fp32 reference."""
    force = [(t, 0, 2) for t in range(800)] + [(t, 1, 0) for t in range(800)]
    got, ref, n, _ = _check_emulate(800, 512, 256, 4, 2, 2, 1, seed=21, small=False, force=force)
    assert n[0] == 800 and moe_ep.overflow_lanes(128, 2, 512) == 512
    assert [p for p in moe_ep._passes(n, False, 128, 512) if p[0] == 0] == [(0, 0, 128), (0, 128, 640), (0, 640, 800)]
    assert _rel(got, ref) < 0.02


def test_emulate_small_lane_kernel_mixes_both_arithmetics():
    """T 48 rows (the small-lane kernel), local expert 0 with more than SMALL_LW pairs (dequantize-first pass of up
    to 128 lanes) and experts 1 .. 3 with 0 .. SMALL_LW pairs (small-lane passes): equal, bit for bit, to composing
    expert_out_small / expert_out by hand in the kernel's order (small experts first)."""
    El, T, H, Im, E, K = 4, 48, 512, 256, 8, 2
    ws = _experts(El, H, Im, seed=5, block=True)
    lmap = moe_ep.local_map(torch.arange(E) // El, 1)
    topi, topv = _routing(T, K, E, 6, force=[(t, 0, 4) for t in range(20)])
    x = _x(T, H, 7)
    loc = lmap.view(-1)[topi.long()]
    n = [int((loc == le).sum()) for le in range(El)]
    assert n[0] > moe_ep.SMALL_LW and any(0 < c <= moe_ep.SMALL_LW for c in n[1:])
    got = moe_ep.emulate(x, topv, topi, lmap, *ws)
    assert moe_ep.uses_small(T)
    out = torch.zeros(T, H, dtype=torch.bfloat16)
    for le in [i for i in range(El) if n[i] <= moe_ep.SMALL_LW] + [i for i in range(El) if n[i] > moe_ep.SMALL_LW]:
        t, k = (loc == le).nonzero(as_tuple=True)
        if not t.numel():
            continue
        args = (x[t], ws[0][le], ws[1][le], ws[2][le], ws[3][le], 1, 10.0)
        y = moe_ep.expert_out(*args, rounded=False) if n[le] > moe_ep.SMALL_LW else moe_ep.expert_out_small(*args)
        out[t] = (out[t].float() + (y * topv[t, k].float().unsqueeze(1)).bfloat16().float()).bfloat16()
    assert torch.equal(got, out)
    dense = moe_ep.emulate(x, topv, topi, lmap, *ws, small=False)
    assert _rel(got, dense) < 0.02


def test_emulate_one_pair_per_token_is_the_rounded_product():
    """With at most one local pair per token there is no accumulation order: the output row is exactly
    bf16(w y) with y the expert's fp32 output (dequantize-first form)."""
    El, T, H, Im, E = 2, 40, 512, 256, 4
    ws = _experts(El, H, Im, seed=8)
    lmap = moe_ep.local_map(torch.arange(E) // El, 0)
    topi = (torch.arange(T) % 2).view(T, 1)  # experts 0 and 1, both on rank 0
    topv = (torch.rand(T, 1, generator=torch.Generator().manual_seed(1)) + 0.5).bfloat16()
    x = _x(T, H, 9)
    got = moe_ep.emulate(x, topv, topi, lmap, *ws, small=False)
    for le in range(El):
        t = (topi[:, 0] == le).nonzero(as_tuple=True)[0]
        y = moe_ep.expert_out(x[t], *(w[le] for w in ws), rounded=False)
        assert torch.equal(got[t], (y * topv[t].float()).bfloat16())


def test_act_zero_is_plain_silu():
    got, ref, _, _ = _check_emulate(64, 512, 256, 4, 2, 2, 0, seed=31, small=False, act=0)
    assert _rel(got, ref) < 0.02
    with pytest.raises(ValueError, match="activation 3"):
        moe_ep.glu(torch.zeros(2), torch.zeros(2), 3, 1.0)


# --- which experts a rank holds -----------------------------------------------------------------------------------


def test_local_map_partitions_the_experts():
    owner = torch.arange(8) // 2  # 4 ranks, 2 experts each
    assert moe_ep.local_map(owner, 1).tolist() == [[2, 2, 0, 1, 2, 2, 2, 2, 2]]
    assert moe_ep.local_map(owner, 3).tolist() == [[2, 2, 2, 2, 2, 2, 0, 1, 2]]
    for E, tp in ((8, 4), (256, 64), (256, 32)):
        per = E // tp
        seen = torch.zeros(E, dtype=torch.int64)
        for r in range(tp):
            lm = moe_ep.rank_map(E, tp, r)
            assert lm.shape == (1, E + 1) and lm.dtype == torch.int32 and int(lm[0, E]) == per
            mine = (lm[0, :E] < per).nonzero().flatten()
            assert mine.tolist() == list(moe_ep.rank_experts(E, tp, r))
            assert lm[0, mine].tolist() == list(range(per))  # local indices in expert order
            seen[mine] += 1
        assert bool((seen == 1).all())
    with pytest.raises(ValueError, match="does not divide"):
        moe_ep.expert_owner(256, 48)


def test_ranks_sum_to_the_all_experts_result():
    """E 8 experts over tp 4 ranks (El 2): the four ranks' emulate() outputs added in fp32 against emulate() of one
    rank holding all 8 experts (tp 1), at H 512, I 256, 40 rows of 2 pairs (small-lane kernel), and 300 rows
    (dequantize-first): within 2 percent of the largest output (the ranks' bf16 pair sums add in another order)."""
    E, tp, H, Im, K = 8, 4, 512, 256, 2
    ws = _experts(E, H, Im, seed=41, block=True)
    for T in (40, 300):
        topi, topv = _routing(T, K, E, 42 + T)
        x = _x(T, H, 43)
        total = torch.zeros(T, H)
        for r in range(tp):
            sub = tuple(w[r * 2 : (r + 1) * 2] for w in ws)
            total += moe_ep.emulate(x, topv, topi, moe_ep.rank_map(E, tp, r), *sub).float()
        every = moe_ep.emulate(x, topv, topi, moe_ep.rank_map(E, 1, 0), *ws)
        assert _rel(total, every) < 0.02
        assert _rel(total, _dense_reference(x, topv, topi, moe_ep.rank_map(E, 1, 0), ws)) < 0.02


def test_route_ep_on_the_cpu_is_emulate_of_the_blob():
    El, T, H, Im, E = 2, 24, 512, 256, 8
    ws = _experts(El, H, Im, seed=51, block=True)
    blob = moe_ep.pack(*ws, tiles=True)
    lmap = moe_ep.rank_map(E, E // El, 1)
    topi, topv = _routing(T, 2, E, 52)
    x = _x(T, H, 53)
    assert torch.equal(
        moe_ep.route_ep(x, topv, topi, blob, lmap, 1, 10.0), moe_ep.emulate(x, topv, topi, lmap, *ws, act=1, lim=10.0)
    )


# --- GLM-5.3's rank shape -----------------------------------------------------------------------------------------


def test_glm53_rank_shape_h6144():
    """tp 64 over E 256 (El 4 whole experts a rank), H 6144, I 2048 (M 16 I-chunks, CT 48 h-tiles), top-8, rank 5
    (experts 20 .. 23), 20 rows: expert 20 gets 18 pairs (more than SMALL_LW: the dequantize-first pass of the
    small-lane kernel) and expert 21 two, 22 and 23 none. pack/unpack round trip, and emulate() in both forms within
    2 percent of the fp32 dense reference."""
    El, T, H, Im, E, K, rank = 4, 20, 6144, 2048, 256, 8, 5
    ws = _experts(El, H, Im, seed=61, block=True)
    assert moe_ep.supports(*ws, True)
    blob = moe_ep.pack(*ws, tiles=True)
    assert blob["gu"].shape == (4, 128, 16, 2, 48, 128) and blob["tsg"].shape == (4, 16, 2, 48)
    assert blob["dsd"].shape == (4, 128, 48, 16)
    assert all(_same(a, b) for a, b in zip(ws, moe_ep.unpack(blob)))
    lmap = moe_ep.rank_map(E, 64, rank)
    assert list(moe_ep.rank_experts(E, 64, rank)) == [20, 21, 22, 23]
    force = [(t, 0, 20) for t in range(18)] + [(t, 1, 21) for t in range(2)]
    topi, topv = _routing(T, K, E, 62, force)
    for t in range(T):  # no pair on experts 22, 23
        for k in range(K):
            if int(topi[t, k]) in (22, 23):
                topi[t, k] = 100 + k
    x = _x(T, H, 63)
    loc = lmap.view(-1)[topi.long()]
    n = [int((loc == le).sum()) for le in range(El)]
    assert n[0] >= 18 > moe_ep.SMALL_LW and 0 < n[1] <= moe_ep.SMALL_LW and n[2] == n[3] == 0
    ref = _dense_reference(x, topv, topi, lmap, ws)
    for small in (True, False):
        assert _rel(moe_ep.emulate(x, topv, topi, lmap, *ws, small=small), ref) < 0.02


# --- the kernels' bodies under a recording stub of nki ---------------------------------------------------------------


class _Tile:
    """A tensor or tile with a shape: indexing and access patterns are bounds-checked against it."""

    def __init__(self, shape, dtype="bf16", name="tile"):
        self.shape, self.dtype, self.name = tuple(shape), dtype, name

    @property
    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def to(self, dtype):
        return self

    def view(self, dtype):
        return _Tile(self.shape, dtype, self.name)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if len(key) > len(self.shape):
            raise IndexError(f"{self.name}{self.shape}: {len(key)} indices")
        shape = []
        for i, k in enumerate(key):
            n = self.shape[i]
            if isinstance(k, int):
                if not 0 <= k < n:
                    raise IndexError(f"{self.name}{self.shape}: index {k} on dimension {i}")
            elif isinstance(k, slice):
                a, b = 0 if k.start is None else k.start, n if k.stop is None else k.stop
                if k.step not in (None, 1) or not 0 <= a <= b <= n:
                    raise IndexError(f"{self.name}{self.shape}: slice {k} on dimension {i}")
                shape.append(b - a)
            else:
                raise TypeError(f"{self.name}: index {k!r}")
        return _Tile(shape + list(self.shape[len(key) :]), self.dtype, self.name)

    def ap(self, pattern, offset=0, vector_offset=None, scalar_offset=None, indirect_dim=None):
        """The elements an access pattern [[stride, count], ...] at an element offset reaches. With a dynamic index
        on dimension 0 (vector_offset: per-lane rows; scalar_offset: one expert or row) the index picks a slab of
        numel / shape[0] elements and the pattern is checked inside one slab."""
        if (vector_offset is None and scalar_offset is None) != (indirect_dim is None):
            raise AssertionError(f"{self.name}: a dynamic offset needs indirect_dim, and the reverse")
        dims = pattern[1:] if vector_offset is not None else pattern  # per-lane rows: dimension 0 is the lane index
        limit = self.numel // self.shape[0] if indirect_dim is not None else self.numel
        last = offset + sum((n - 1) * s for s, n in dims)
        if offset < 0 or last >= limit:
            raise IndexError(
                f"{self.name}{self.shape}: access pattern {pattern} at {offset} reaches element {last} of {limit}"
            )
        return _Tile([n for _, n in pattern], self.dtype, self.name + ".ap")


class _Stub:
    """A stub of the nki modules the kernels use, recording what they emit."""

    def __init__(self, npg, pid):
        self.npg, self.pid = npg, pid
        self.calls: dict[str, int] = {}
        self.sendrecv = 0
        self.psum_widths: list[tuple] = []

    def _count(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1

    def modules(self):
        stub = self
        nki = types.ModuleType("nki")
        nki.jit = lambda f: f
        nisa = types.ModuleType("nki.isa")
        nl = types.ModuleType("nki.language")
        consts = types.ModuleType("nki.isa.constants")
        consts.oob_mode = types.SimpleNamespace(skip="skip", error="error")
        nki.isa, nki.language, nisa.constants = nisa, nl, consts

        for n in (
            "float32",
            "bfloat16",
            "int32",
            "uint32",
            "uint8",
            "float8_e4m3",
            "sbuf",
            "psum",
            "private_hbm",
            "shared_hbm",
            "equal",
            "multiply",
            "add",
            "subtract",
            "minimum",
            "maximum",
            "greater",
            "greater_equal",
            "right_shift",
            "copy",
            "silu",
            "sign",
        ):
            setattr(nl, n, n)
        for n in ("vector_engine", "tensor_engine", "gpsimd_engine"):
            setattr(nisa, n, n)
        nisa.dge_mode = types.SimpleNamespace(unknown="unknown")
        nisa.nc_version = types.SimpleNamespace(gen2="gen2", gen3="gen3")
        nisa.get_nc_version = lambda: "gen3"

        itemsize = {"float32": 4, "bfloat16": 2, "int32": 4, "uint32": 4, "uint8": 1}

        def ndarray(shape, dtype, buffer):
            shape = tuple(shape)
            assert all(isinstance(d, int) and d > 0 for d in shape), shape
            if buffer in ("sbuf", "psum"):
                assert shape[0] <= 128, f"{buffer} tile {shape}: more than 128 partitions"
            if buffer == "psum":
                free = itemsize.get(dtype, 2) * _Tile(shape[1:]).numel
                assert free <= 2048, f"psum tile {shape} {dtype}: {free} bytes a partition (one bank is 2048)"
                stub.psum_widths.append(shape)
            return _Tile(shape, dtype, buffer)

        nl.ndarray = ndarray
        nl.num_programs = lambda axes: stub.npg
        nl.program_id = lambda axis: stub.pid
        nl.program_ndim = lambda: 0 if stub.npg == 1 else 1
        nl.fori_loop = lambda lo, hi, body: body(object())

        def record(name, check=None):
            def call(*args, **kw):
                assert not args or name == "register_load", f"nisa.{name}: positional arguments"
                stub._count(name)
                if check:
                    check(**kw)
                return types.SimpleNamespace() if name == "register_alloc" else None

            return call

        def matmul(dst, stationary, moving, accumulate):
            assert len(stationary.shape) == len(moving.shape) == len(dst.shape) == 2, (
                dst.shape,
                stationary.shape,
                moving.shape,
            )
            assert stationary.shape[0] == moving.shape[0], (stationary.shape, moving.shape)
            assert dst.shape == (stationary.shape[1], moving.shape[1]), (dst.shape, stationary.shape, moving.shape)

        def transpose(dst, data, engine):
            assert dst.shape == data.shape[::-1], (dst.shape, data.shape)

        def same_numel(dst, src, **kw):
            assert dst.numel == src.numel, (dst.shape, src.shape)

        def dma_compute(dst, srcs, reduce_op, oob_mode):
            assert all(s.numel == dst.numel for s in srcs), (dst.shape, [s.shape for s in srcs])

        def elementwise(dst, data1=None, data2=None, op=None, engine=None):
            assert dst.shape == data1.shape == data2.shape, (dst.shape, data1.shape, data2.shape)

        def sendrecv(src, dst, send_to_rank, recv_from_rank, pipe_id):
            stub.sendrecv += 1
            assert dst.shape == src.shape, (dst.shape, src.shape)

        for n in (
            "memset",
            "iota",
            "tensor_copy",
            "tensor_scalar",
            "tensor_reduce",
            "scalar_tensor_tensor",
            "activation",
            "nc_n_gather",
            "register_load",
            "core_barrier",
        ):
            setattr(nisa, n, record(n))
        nisa.register_alloc = record("register_alloc")
        nisa.nc_matmul = record("nc_matmul", matmul)
        nisa.nc_transpose = record("nc_transpose", transpose)
        nisa.dma_copy = record("dma_copy", same_numel)
        nisa.dma_compute = record("dma_compute", dma_compute)
        nisa.tensor_tensor = record("tensor_tensor", elementwise)
        nisa.sendrecv = record("sendrecv", sendrecv)
        return {"nki": nki, "nki.isa": nisa, "nki.language": nl, "nki.isa.constants": consts}


def _shapes(El, H, Im, tiles):
    M, CT = Im // 128, H // 128
    blob = {"gu": (El, 128, M, 2, CT, 128), "dn": (El, 128, M, H), "dsg": (El, 2, M, 128, CT), "dsd": (El, 128, CT, M)}
    if tiles:
        blob.update(tsg=(El, M, 2, CT), tsd=(El, M, CT))
    else:
        blob.update(sgu=(El, M, 2, CT // 4, 3, 512), sdn=(El, H // 512, M, 3, 512))
    return blob


def test_stub_blob_shapes_are_the_packed_ones():
    ws = _experts(2, 1024, 256, block=True)
    for tiles in (False, True):
        blob = moe_ep.pack(*ws, tiles=tiles)
        assert {k: tuple(v.shape) for k, v in blob.items()} == _shapes(2, 1024, 256, tiles)


def _trace(monkeypatch, which, El, H, Im, E, K, C, tiles, npg=1, pid=0, spl=0, LW=None, LW2=None):
    """Load a copy of moe_ep.py under the stub of nki and run one kernel body on shape-only inputs; returns the stub
    and the output tile."""
    stub = _Stub(npg, pid)
    for name, mod in stub.modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("trnrt.kernels._moe_ep_traced", moe_ep.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.moe_ep_kernel is not None and mod.REV == moe_ep.REV
    blob = {k: _Tile(s, "uint8" if k in ("gu", "dn") else "float32", k) for k, s in _shapes(El, H, Im, tiles).items()}
    x, topv, topi, lmap = (
        _Tile((C, H), "bfloat16", "x"),
        _Tile((C, K), "bfloat16", "topv"),
        _Tile((C, K), "int32", "topi"),
        _Tile((1, E + 1), "int32", "lmap"),
    )
    if which == "large":
        args = mod.kernel_inputs(x, topv, topi, blob, lmap, 1, 10.0, LW=LW, LW2=LW2)
        args["spl"] = spl
        out = mod.moe_ep_kernel(**args)
    else:
        args = mod.small_inputs(x, topv, topi, blob, lmap, 1, 10.0)
        args["spl"] = spl
        out = mod.moe_ep_small_kernel(**args)
    return stub, out


GRIDS = [(1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 0, 1), (2, 1, 1)]  # (programs, program id, split)
SHAPES = [(2, 1024, 256, 8, 2), (4, 6144, 2048, 256, 8)]  # (El, H, I, E, K): a tiny shape, GLM-5.3's rank shape


@pytest.mark.parametrize("tiles", [True, False])
@pytest.mark.parametrize(("npg", "pid", "spl"), GRIDS)
@pytest.mark.parametrize(("El", "H", "Im", "E", "K"), SHAPES)
@pytest.mark.parametrize("which", ["small", "large"])
def test_kernel_bodies_trace_under_the_stub(monkeypatch, which, El, H, Im, E, K, npg, pid, spl, tiles):
    """Every kernel body runs to its end for the tiny shape and for H 6144 / I 2048 / 4 experts, at grid 1 and at grid 2
    (both program ids; unsplit and split), with tile scales and with per-row scales; each slice and access pattern is
    inside its tile, each matmul's operands agree in shape, each PSUM tile fits a bank. The output is [C, H] (C + 128
    rows with two programs, for the dummy rows)."""
    C = 128 if which == "small" else 256
    stub, out = _trace(monkeypatch, which, El, H, Im, E, K, C, tiles, npg, pid, spl)
    assert out.shape == (C + 128 * (npg == 2), H)
    assert stub.calls["nc_matmul"] > 20
    assert (stub.calls.get("dma_compute", 0) > 0) == bool(npg == 1 or pid == 0 or spl)  # who writes the output
    assert (stub.sendrecv > 0) == bool(npg == 2 and spl)
    assert (stub.calls.get("core_barrier", 0) > 0) == (npg == 2)


@pytest.mark.parametrize(
    ("El", "H", "Im", "E", "K", "LW", "LW2"), [(2, 1024, 256, 8, 2, 256, 512), (4, 6144, 2048, 256, 8, 256, 256)]
)
def test_dequantize_first_kernel_with_wide_passes(monkeypatch, El, H, Im, E, K, LW, LW2):
    """Passes of 256 lanes (two 128-lane sub-blocks) and overflow passes of 512 (four) or 256, at grid 2 split."""
    _, out = _trace(monkeypatch, "large", El, H, Im, E, K, 512, True, npg=2, pid=1, spl=1, LW=LW, LW2=LW2)
    assert out.shape == (512 + 128, H)


def test_small_lane_stacks_end_at_the_last_h_tile(monkeypatch):
    """At H 6144 a 16-lane pass stacks 512 / 16 = 32 h-tiles in PSUM, and CT = 48 is
    32 + 16, so the second stack is 16 wide and ends at CT (a stack of 32 would read tiles 48 .. 63, past H). The
    traced PSUM tiles of the small-lane pass hold stacks of exactly those widths and no other."""
    stub, _ = _trace(monkeypatch, "small", 4, 6144, 2048, 256, 8, 128, True)
    widths = {w[1] for w in stub.psum_widths if len(w) == 3 and w[2] == 16 and w[0] == 128}
    assert {32, 16} <= widths  # gate_up stacks 32 + 16 of 48 h-tiles; the down stack (I-chunks) is 16
    assert max(widths) <= 32


# --- the module's own constants --------------------------------------------------------------------------------------


def test_lanes_rows_and_pass_bounds():
    assert [moe_ep.lanes(c) for c in (128, 1024, 2048, 4096)] == [128, 128, 256, 256]
    assert moe_ep.overflow_lanes(128, 16, 4096) == 512 and moe_ep.overflow_lanes(128, 16, 6144) == 128
    assert moe_ep.overflow_lanes(256, 32, 4096) == 256
    assert moe_ep.uses_small(1) and moe_ep.uses_small(128) and not moe_ep.uses_small(129)
    g = torch.Generator().manual_seed(0)
    E, K, tp = 256, 8, 64
    El = E // tp
    for C in (128, 1024, 4096):
        for LW in (128, 256):
            bound = moe_ep.max_passes(C, K, El, LW)
            for ti in (
                torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(C)]),
                torch.arange(K).repeat(C, 1),
            ):
                n = torch.bincount(ti.flatten(), minlength=E)[:El]
                assert int((-(-n // LW)).sum()) <= bound


def test_kernel_revision_is_the_source_revision():
    from trnrt.kernels.shell import kernel_rev

    assert kernel_rev(moe_ep.__file__, "if nki is not None:\n    DGU = ", "# -- end of the kernels") == moe_ep.REV
    src = pathlib.Path(moe_ep.__file__).read_text()
    a = src.index("if nki is not None:\n    DGU = ")
    assert "@nki.jit" in src[a : src.index("# -- end of the kernels", a)]
    if moe_ep.moe_ep_kernel is None:  # no NKI package: the module imports, and asking for a kernel says why
        for get in (moe_ep.kernel, moe_ep.small_kernel):
            with pytest.raises(RuntimeError, match="needs the nki package"):
                get()


def test_module_is_not_imported_by_the_package():
    code = (
        "import sys, trnrt, trnrt.kernels, trnrt.models, trnrt.engine; sys.exit('trnrt.kernels.moe_ep' in sys.modules)"
    )
    import subprocess

    assert subprocess.run([sys.executable, "-I", "-c", code], check=False).returncode == 0


# --- tools/check_moe_ep.py (the device check), host side --------------------------------------------------------------


def _load_tool():
    import os

    spec = importlib.util.spec_from_file_location(
        "check_moe_ep", os.path.join(os.path.dirname(__file__), "..", "tools", "check_moe_ep.py")
    )
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_device_check_builds_its_case_and_compares():
    """Its generated experts are ones moe_ep takes (block scales pack with tiles, per-row scales do not), its routing
    is distinct per token and skewed onto one local expert, and compare() passes an output against itself, fails a
    difference above the tolerance and a NaN."""
    tool = _load_tool()
    ws = tool.build_experts(2, 512, 256, 0, per_row=False)
    assert moe_ep.supports(*ws, True) and moe_ep.tile_scales(moe_ep.pack(*ws, tiles=True))
    with pytest.raises(ValueError, match="constant over each"):
        moe_ep.pack(*tool.build_experts(2, 512, 256, 0, per_row=True), tiles=True)
    topi, topv = tool.build_routing(60, 4, 16, 4, True, 1)
    assert all(len(set(r.tolist())) == 4 for r in topi) and bool((topi[::3] == 4).any(1).all())
    got = moe_ep.emulate(_x(8, 512), topv[:8], topi[:8], moe_ep.rank_map(16, 8, 2), *ws)
    assert tool.compare(got, got) == (0.0, 0, True)
    share, differ, finite = tool.compare(got * 1.5, got)
    assert 0.4 < share < 0.6 and differ > 0 and finite
    bad = got.clone()
    bad[0, 0] = float("nan")
    assert tool.compare(bad, got)[2] is False


# --- the kernels in the NKI simulator (where the package is installed) -------------------------------------------------


@needs_nki
@pytest.mark.parametrize("which", ["small", "large"])
@pytest.mark.parametrize("tiles", [True, False])
def test_nki_simulator_matches_emulation(which, tiles, monkeypatch):
    """H 1024, I 256, El 2 of E 8 experts, rank 1; 48 rows through the small-lane kernel, 200 rows through the
    dequantize-first kernel (one expert past 128 pairs: an overflow pass). Within 2 percent of the largest output
    of emulate(). (Written against the simulator's API as the other kernel tests use it; run it where nki is
    installed.)"""
    import nki

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    El, H, Im, E, K = 2, 1024, 256, 8, 2
    T = 48 if which == "small" else 200
    ws = _experts(El, H, Im, seed=71, block=tiles)
    blob = moe_ep.pack(*ws, tiles=tiles)
    lmap = moe_ep.rank_map(E, E // El, 1)
    force = [(t, 0, 2) for t in range(20 if which == "small" else 160)] + [(t, 1, 0) for t in range(T)]
    topi, topv = _routing(T, K, E, 72, force)
    x = _x(T, H, 73)
    pad = -T % 128
    xp = torch.cat([x, x.new_zeros(pad, H)])
    tip = torch.cat([topi, topi.new_full((pad, K), E)])
    tvp = torch.cat([topv, topv.new_zeros(pad, K)])
    if which == "small":
        out = nki.simulate(moe_ep.small_kernel())(**moe_ep.small_inputs(xp, tvp, tip, blob, lmap, 1, 10.0))
    else:
        out = nki.simulate(moe_ep.kernel())(**moe_ep.kernel_inputs(xp, tvp, tip, blob, lmap, 1, 10.0))
    got = torch.as_tensor(out).float()[:T]
    want = moe_ep.emulate(x, topv, topi, lmap, *ws, act=1, lim=10.0, small=(which == "small")).float()
    assert _rel(got, want) < 0.02
