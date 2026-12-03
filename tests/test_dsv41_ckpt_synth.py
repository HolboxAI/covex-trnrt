"""DeepSeek-V4.1-Flash's checkpoint reader (trnrt/models/dsv41_ckpt.py) on a synthetic checkpoint in the released
naming, against DeepSeek's own converter.

The checkpoint (tests/dsv41_synth.py) is written with the release's names, dtypes and shapes at small sizes (dim 128,
five layers, 64 heads in 8 o_groups, 64 routed experts of width 192, two Engram layers), FP8 weights in 32 x 32 blocks
with ue8m0 scales and MXFP4 experts. Its structure is pinned to every header of the release by
tests/test_dsv41_ckpt.py.

The independent side of every value test is `inference/convert.py` of the release (tests/fixtures/deepseek_v41/
convert.py.txt, unmodified), run as shipped: at model-parallel 1 it dequantizes `wo_a` (its own 32 x 32 block code,
which this file feeds every other FP8 weight to, renamed `*.wo_a`) and casts the MXFP4 experts to e4m3 with 32 x 32
scales; at model-parallel 8 it cuts the vocabulary, the heads, the o_groups and the Engram rows its own way. Shard
placement is re-derived in this file from the layout's statement (`expected_span`), not read from the module.

Tolerance: zero. Every dequantized value is exact in bf16 and fp32, so every comparison is `torch.equal`, except the
output-projection sums (fp64, relative 1e-13: only the summation order differs). The reader is CPU-only and reads no
network.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch
from safetensors.torch import save_file

from tests.dsv41_synth import (
    FP8,
    LAYOUTS,
    SMALL,
    alias,
    block_dequant,
    hf_config,
    make_checkpoint,
    ref_full,
    run_convert,
)
from trnrt.models import dsv41_ckpt as C


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("dsv41_synth")
    return d, make_checkpoint(d)


@pytest.fixture(scope="module")
def ck(synth):
    with C.V41Checkpoint(synth[0]) as c:
        yield c


@pytest.fixture(scope="module")
def ref1(synth, tmp_path_factory):
    """convert.py at model-parallel 1, with every FP8 weight also fed in under a `*.wo_a` name so that convert.py's own
    block dequantization covers all of them."""
    d, tensors = synth
    src = tmp_path_factory.mktemp("convert_in1")
    for f in d.glob("*.safetensors"):
        (src / f.name).symlink_to(f)
    aliases = {}
    for n, t in tensors.items():
        if t.dtype == FP8 and n.endswith(".weight") and ".engram.embed." not in n and not n.endswith("wo_a.weight"):
            a = alias(n)
            aliases[a], aliases[a.removesuffix("weight") + "scale"] = t, tensors[n.removesuffix("weight") + "scale"]
    save_file(aliases, str(src / "aliases.safetensors"))
    index = json.loads((d / C.INDEX_FILE).read_text())  # the checkpoint's index plus the aliases
    index["weight_map"].update(dict.fromkeys(aliases, "aliases.safetensors"))
    (src / C.INDEX_FILE).write_text(json.dumps(index))
    return run_convert(src, tmp_path_factory.mktemp("convert_out1"), 1)[0]


@pytest.fixture(scope="module")
def ref8(synth, tmp_path_factory):
    """convert.py at model-parallel 8: DeepSeek's own cut of the same checkpoint."""
    return run_convert(synth[0], tmp_path_factory.mktemp("convert_out8"), 8)


# ------------------------------------------------------------------------------------------ plan
def test_the_synthetic_checkpoint_is_read_whole(ck, synth):
    """Every text tensor is emitted or a scale; the vision, aligner, image-span and draft-stage extras are skipped by
    name and their reading refuses."""
    _, tensors = synth
    skipped = {n for n, e in ck.plan.entries.items() if e.action == C.DROP}
    assert {n for n in tensors if n.startswith(("vision.", "aligner.", "image_", "mtp."))} <= skipped
    assert len(ck.plan.entries) == len(tensors)
    for n in (
        "mtp.0.ffn.gate.bias_vl",
        "mtp.0.attn.wq_a.weight",
        "vision.blocks.0.attn.wqkv.weight",
        "image_start",
        "layers.0.ffn.gate.bias_vl",
    ):
        with pytest.raises(KeyError, match="dropped"):
            ck.get(n)


def test_plan_refuses_a_synthetic_checkpoint_that_is_wrong(synth):
    names = list(json.loads((synth[0] / C.INDEX_FILE).read_text())["weight_map"])
    geom = C.V41Geometry.from_hf(hf_config(SMALL))
    C.build_plan(names, geom)
    with pytest.raises(ValueError, match="unrecognised"):
        C.build_plan([*names, "layers.0.attn.wq_c.weight"], geom)
    with pytest.raises(ValueError, match="not in the checkpoint"):
        C.build_plan([n for n in names if not n.startswith("layers.3.ffn.experts.7.w2.")], geom)
    with pytest.raises(ValueError, match=r"scale.*missing"):
        C.build_plan([n for n in names if n != "layers.0.attn.wq_a.scale"], geom)


# ----------------------------------------------------------------------------------- dequantization
def test_fp8_dequant_equals_convert(ck, synth, ref1):
    """Every FP8 weight equals convert.py's own 32 x 32 block dequantization, bit for bit, as bf16."""
    _, tensors = synth
    names = [e.name for e in ck.plan.emitted() if e.action == C.DEQUANT_FP8]
    assert len(names) == 5 * 8 + 3 + 2  # 5 attention and 3 shared per layer; 3 indexers; 2 Engram wkv
    for n in names:
        want = ref_full(ref1, n)
        got = ck.get(n)
        assert got.dtype == torch.bfloat16 and torch.equal(got.float(), want), n
        assert torch.equal(ck.get(n, torch.float32), want), n
        assert torch.equal(block_dequant(tensors[n], tensors[n.removesuffix("weight") + "scale"]), want), n


def test_fp8_sub_blocks_equal_the_full_tensor(ck):
    """rows / cols read only the covering blocks; misaligned sub-blocks must still cut exactly."""
    g = torch.Generator().manual_seed(1)
    for n in ("layers.2.attn.wo_b.weight", "layers.0.attn.wq_b.weight", "layers.2.engram.wkv.weight"):
        full = ck.get(n, torch.float32)
        for _ in range(20):
            r0, r1 = sorted(torch.randint(0, full.shape[0] + 1, (2,), generator=g).tolist())
            c0, c1 = sorted(torch.randint(0, full.shape[1] + 1, (2,), generator=g).tolist())
            if r1 == r0 or c1 == c0:
                continue
            assert torch.equal(ck.get(n, torch.float32, rows=(r0, r1), cols=(c0, c1)), full[r0:r1, c0:c1])


def test_mxfp4_dequant_equals_convert(ck, ref1):
    """Every routed expert of two layers equals convert.py's MXFP4 -> e4m3 cast, dequantized; also any sub-block,
    including odd column starts that split a packed byte and 32-wide scale blocks."""
    for i in (0, 2):
        for e in range(SMALL["n_routed_experts"]):
            for w in ("w1", "w2", "w3"):
                n = f"layers.{i}.ffn.experts.{e}.{w}.weight"
                assert torch.equal(ck.get(n, torch.float32), ref_full(ref1, n)), n
    n = "layers.2.ffn.experts.5.w2.weight"
    full = ck.get(n, torch.float32)
    for c0, c1 in ((0, 3), (1, 4), (3, 36), (31, 33), (33, 190), (189, 192)):
        assert torch.equal(ck.get(n, torch.float32, rows=(5, 70), cols=(c0, c1)), full[5:70, c0:c1])


def test_dtypes_are_the_references(ck):
    """head, ratio>1 compressor, attn_sink, ffn.gate.bias and all six hc_* are fp32 in the reference and stay fp32;
    asking for bf16 raises rather than downcasting. The ratio-1 compressor stays bf16."""
    fp32 = [
        "head.weight",
        "layers.2.attn.compressor.wkv.weight",
        "layers.2.attn.compressor.wgate.weight",
        "layers.0.attn.attn_sink",
        "layers.0.ffn.gate.bias",
        *[f"layers.0.hc_{s}_{k}" for s in ("attn", "ffn") for k in ("fn", "base", "scale")],
    ]
    for n in fp32:
        assert ck.get(n).dtype == torch.float32, n
        with pytest.raises(ValueError, match="fp32 in the reference"):
            ck.get(n, torch.bfloat16)
    for n in (
        "layers.3.attn.compressor.wkv.weight",
        "embed.weight",
        "layers.0.attn.wq_a.weight",
        "layers.0.ffn.gate.weight",
        "norm.weight",
    ):
        assert ck.get(n).dtype == torch.bfloat16, n
    t = ck.tensors(C.RankLayout.plan(3), 2, dtype=torch.float16)
    fp32_l2 = [n.replace("layers.0.", "layers.2.") for n in fp32 if n.startswith("layers.")]  # the layer read here
    assert len(fp32_l2) == 10 and len(set(fp32_l2)) == 10
    assert all(n in t and t[n].dtype == torch.float32 for n in fp32_l2)
    assert t["layers.2.attn.wq_a.weight"].dtype == torch.float16


# ------------------------------------------------------------------- the `.scale` must be applied
def undequantized(ck: C.V41Checkpoint, layouts) -> list[str]:
    """Names whose `get` / `shard` result is stored bytes rather than dequantized values: a raw dtype, or values equal
    to the raw codes (never true when applied, since no FP8 block scale is 1.0)."""
    bad = []
    for e in ck.plan.emitted():
        if e.scale is None or e.action == C.ENGRAM_TABLE:
            continue
        raw = ck.raw(e.name)
        outs: list[tuple[str, torch.Tensor, tuple | None]] = [("get", ck.get(e.name), None)]
        if e.action == C.DEQUANT_FP8:
            for lay in layouts:
                sp = C.shard_span(e.name, tuple(raw.shape), ck.geom, lay)
                outs.append((f"shard r{lay.rank}", ck.shard(e.name, lay), sp or (None, None)))
        for how, out, sp in outs:
            if out.dtype in (FP8, torch.float8_e8m0fnu, torch.int8, torch.uint8):
                bad.append(f"{e.name} {how}: {out.dtype}")
                continue
            if e.action == C.EXPERT_MXFP4:
                codes = C.unpack_e2m1(raw)  # the e2m1 values without their scales
                if out.shape != codes.shape or torch.equal(out.float(), codes):
                    bad.append(f"{e.name} {how}: e2m1 codes")
                continue
            r = raw
            if sp is not None:
                (r0, r1), (c0, c1) = sp[0] or (0, raw.shape[0]), sp[1] or (0, raw.shape[1])
                r = raw[r0:r1, c0:c1]
            if torch.equal(out.float(), r.float()):
                bad.append(f"{e.name} {how}: e4m3 codes")
    return bad


GUARD_LAYOUTS = [C.RankLayout.plan(9), C.RankLayout(64, 9), C.RankLayout(4, 2)]


def test_no_scale_bearing_tensor_is_returned_undequantized(ck):
    assert undequantized(ck, GUARD_LAYOUTS) == []


def test_the_guard_catches_a_reader_that_skips_the_scale(ck, monkeypatch):
    """The detector above, pinned: with dequantization replaced by a plain cast it must name every quantized weight."""
    monkeypatch.setattr(C, "dequant_fp8", lambda w, s, name="", row0=0, col0=0: w.float())
    monkeypatch.setattr(C, "dequant_mxfp4", lambda p, s, name="", col0=0: C.unpack_e2m1(p))
    bad = undequantized(ck, GUARD_LAYOUTS[:1])
    quantized = [e.name for e in ck.plan.emitted() if e.scale is not None and e.action != C.ENGRAM_TABLE]
    assert {b.split(" ")[0] for b in bad} == set(quantized)


def test_a_misclassified_quantized_weight_cannot_get_through(synth, monkeypatch):
    """If a rule ever classified an FP8 weight as plain, its `.scale` is left unconsumed and the plan refuses; and an
    entry that still has a scale is never returned raw."""
    names = list(json.loads((synth[0] / C.INDEX_FILE).read_text())["weight_map"])
    geom = C.V41Geometry.from_hf(hf_config(SMALL))
    real_classify = C.classify

    def wrong(name, g):
        e = real_classify(name, g)
        return C.Entry(name, C.KEEP, e.stored_dtype) if name == "layers.0.attn.wq_a.weight" else e

    monkeypatch.setattr(C, "classify", wrong)
    with pytest.raises(ValueError, match="scales with no quantized weight"):
        C.build_plan(names, geom)
    monkeypatch.undo()
    with C.V41Checkpoint(synth[0]) as c:
        n = "layers.0.attn.wq_a.weight"
        c.plan.entries[n] = dataclasses.replace(c.plan.entries[n], action=C.KEEP, scale="layers.0.attn.wq_a.scale")
        with pytest.raises(AssertionError, match=r"has a \.scale"):
            c.get(n)


def test_the_shared_loader_would_misread_these_names(synth):
    """Why V4.1 has its own reader: models/loader.py's `_Checkpoint.linear` looks for .weight_scale_inv, finds none,
    and returns the FP8 codes as an unquantized weight."""
    from trnrt.models.loader import _Checkpoint

    w, scale = _Checkpoint(str(synth[0])).linear("layers.0.attn.wq_a")
    assert scale is None and w.dtype == FP8


# --------------------------------------------------------------------------------- dense shards
def _layout(name: str, rank: int) -> C.RankLayout:
    tp, dp, atp = LAYOUTS[name]
    return C.RankLayout(tp, rank, dp_attention=dp, attn_tp=atp)


def expected_span(name: str, shape, lay: C.RankLayout):
    """Where rank `lay` sits in `name`, re-derived from the layout's statement (not from the module): (rows, cols), or
    None for a replicated tensor."""
    c, H, Dh, G, Rk = SMALL, SMALL["n_heads"], SMALL["head_dim"], SMALL["o_groups"], SMALL["o_lora_rank"]
    rest = name.split(".", 2)[-1] if name.startswith("layers.") else name
    hpr, per_group = H // lay.attn_tp, H // G
    h0 = (lay.rank % lay.attn_tp) * hpr
    if rest in ("embed.weight", "head.weight"):
        k = shape[0] // lay.tp
        return (lay.rank * k, (lay.rank + 1) * k), None
    if rest.startswith("ffn.shared_experts."):
        k = c["moe_inter_dim"] // lay.tp
        span = (lay.rank * k, (lay.rank + 1) * k)
        return (None, span) if ".w2." in rest else (span, None)
    if rest == "attn.wq_b.weight":
        return (h0 * Dh, (h0 + hpr) * Dh), None
    if rest == "attn.attn_sink":
        return (h0, h0 + hpr), None
    g0, ng = h0 // per_group, max(hpr // per_group, 1)
    if rest == "attn.wo_a.weight":
        cols = None if hpr >= per_group else ((h0 % per_group) * Dh, (h0 % per_group + hpr) * Dh)
        return (g0 * Rk, (g0 + ng) * Rk), cols
    if rest == "attn.wo_b.weight":
        return None, (g0 * Rk, (g0 + ng) * Rk)
    return None


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_dense_shards_reassemble(ck, layout):
    """Every non-expert tensor: each rank's shard is exactly its re-derived block of the full tensor, the blocks cover
    the tensor, ranks that share a block agree, and DP groups hold the same attention."""
    tp = LAYOUTS[layout][0]
    lays = [_layout(layout, r) for r in range(tp)]
    names = [e.name for e in ck.plan.emitted() if e.action not in (C.EXPERT_MXFP4, C.ENGRAM_TABLE)]
    for n in names:
        full = ck.get(n)
        seen = torch.zeros(full.shape, dtype=torch.bool)
        for lay in lays:
            part = ck.shard(n, lay)
            sp = expected_span(n, tuple(full.shape), lay)
            if sp is None:
                assert torch.equal(part, full), (n, lay.rank)
                seen[...] = True
                continue
            idx = tuple(slice(*s) if s else slice(None) for s in sp)[: full.ndim]
            assert part.dtype == full.dtype and torch.equal(part, full[idx]), (n, lay.rank)
            seen[idx] = True
        assert bool(seen.all()), n
    a = lays[0].attn_tp
    if a < tp:
        for n in names:
            if ".attn." in n:
                assert torch.equal(ck.shard(n, lays[1]), ck.shard(n, lays[1 + a])), n


def test_shard_along_an_explicit_dim_normalises_negative_dims_and_refuses_bad_ones(ck):
    """`dim` splits evenly over the ranks along that axis: -1 of a 1-D tensor is its rows (not columns), -1 of a matrix its
    columns, -2 its rows; a dim outside the tensor's axes is an error."""
    lay = [C.RankLayout(2, r) for r in (0, 1)]
    vec, mat = "layers.0.attn.attn_sink", "embed.weight"
    whole_vec, whole_mat = ck.get(vec), ck.get(mat)
    assert torch.equal(torch.cat([ck.shard(vec, lo, dim=-1) for lo in lay]), whole_vec)
    assert torch.equal(torch.cat([ck.shard(vec, lo, dim=0) for lo in lay]), whole_vec)
    assert torch.equal(torch.cat([ck.shard(mat, lo, dim=-1) for lo in lay], dim=1), whole_mat)
    assert torch.equal(torch.cat([ck.shard(mat, lo, dim=-2) for lo in lay], dim=0), whole_mat)
    for name, bad in ((vec, 1), (vec, -2), (mat, 2), (mat, -3)):
        with pytest.raises(ValueError, match="dim"):
            ck.shard(name, lay[0], dim=bad)


def test_tp2_shards_concatenate_to_tp1(ck):
    """At tp=2 (attention TP 2 too) the two ranks' shards of each cut tensor are the halves of the tp=1 tensor, along
    the axis the layout cuts: vocabulary and shared-expert w1 / w3 rows, w2 and wo_b columns, heads, o_groups."""
    one = C.RankLayout(1, 0)
    cut = {  # name suffix -> the axis its tp=2 shards concatenate along
        "embed.weight": 0,
        "head.weight": 0,
        "attn.wq_b.weight": 0,
        "attn.attn_sink": 0,
        "attn.wo_a.weight": 0,
        "attn.wo_b.weight": 1,
        "ffn.shared_experts.w1.weight": 0,
        "ffn.shared_experts.w3.weight": 0,
        "ffn.shared_experts.w2.weight": 1,
    }
    n_cut = 0
    for e in ck.plan.emitted():
        suffix = e.name.split(".", 2)[-1] if e.name.startswith("layers.") else e.name
        if suffix not in cut:
            continue
        whole = ck.shard(e.name, one)
        assert torch.equal(whole, ck.get(e.name))
        halves = [ck.shard(e.name, C.RankLayout(2, r)) for r in (0, 1)]
        assert torch.equal(torch.cat(halves, dim=cut[suffix]), whole), e.name
        n_cut += 1
    assert n_cut == 2 + 5 * 7  # embed, head; seven cut tensors per layer


def test_rank9_at_attention_tp64_holds_g0_1_head_in_group_1(ck):
    """At attention TP 64, rank 9 is o_group 1, head 1 inside it. Its wo_a is group 1's rows and columns [Dh, 2 Dh),
    not [0, Dh), which has the same shape, and its wo_b is group 1's columns."""
    lay = C.RankLayout(64, 9)
    a = lay.attention(ck.geom)
    assert (a.g0, a.head_in_group, a.n_heads, a.n_groups, a.group_heads) == (1, 1, 1, 1, 1)
    Dh, Rk = SMALL["head_dim"], SMALL["o_lora_rank"]
    wo_a, wo_b = ck.get("layers.0.attn.wo_a.weight"), ck.get("layers.0.attn.wo_b.weight")
    got = ck.shard("layers.0.attn.wo_a.weight", lay)
    assert torch.equal(got, wo_a[Rk : 2 * Rk, Dh : 2 * Dh])
    assert not torch.equal(got, wo_a[Rk : 2 * Rk, 0:Dh])
    assert torch.equal(ck.shard("layers.0.attn.wo_b.weight", lay), wo_b[:, Rk : 2 * Rk])


def _rank_output(ck, lay, layer: int, o: torch.Tensor) -> torch.Tensor:
    """One rank's partial output projection of attention output `o` [T, H, Dh], from its shards only."""
    a = lay.attention(ck.geom)
    wo_a = ck.shard(f"layers.{layer}.attn.wo_a.weight", lay).double()
    wo_b = ck.shard(f"layers.{layer}.attn.wo_b.weight", lay).double()
    mine = o[:, a.h0 : a.h0 + a.n_heads].reshape(o.shape[0], a.n_groups, -1)
    z = torch.einsum("tgd,grd->tgr", mine, wo_a.view(a.n_groups, SMALL["o_lora_rank"], -1))
    return z.flatten(1) @ wo_b.T


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_output_projection_sums_to_the_reference(ck, layout):
    """The two-stage output projection, computed as the reference does over the full weights (wo_a block-diagonal:
    einsum over wo_a.view(G, R, -1), then wo_b), equals the sum over one attention group of each rank's partial from
    its shards. This is what g0 and head_in_group must get right. fp64, relative 1e-13."""
    g = torch.Generator().manual_seed(2)
    H, Dh, G = SMALL["n_heads"], SMALL["head_dim"], SMALL["o_groups"]
    o = torch.randn(3, H, Dh, generator=g, dtype=torch.float64)
    wo_a, wo_b = ck.get("layers.4.attn.wo_a.weight").double(), ck.get("layers.4.attn.wo_b.weight").double()
    z = torch.einsum("tgd,grd->tgr", o.reshape(3, G, -1), wo_a.view(G, SMALL["o_lora_rank"], -1))
    want = z.flatten(1) @ wo_b.T
    lays = [_layout(layout, r) for r in range(LAYOUTS[layout][0])]
    got = sum(_rank_output(ck, lay, 4, o) for lay in lays[: lays[0].attn_tp])
    assert float((got - want).norm() / want.norm()) < 1e-13


def test_output_projection_check_catches_a_wrong_head_in_group(ck, monkeypatch):
    """Pins the test above: load every rank as head 0 of its group (right shapes, wrong weights)."""
    real = C.attention_part
    monkeypatch.setattr(C, "attention_part", lambda g, lay: dataclasses.replace(real(g, lay), head_in_group=0))
    with pytest.raises(AssertionError):
        test_output_projection_sums_to_the_reference(ck, "tp64 attn64")


def test_shards_equal_convert_at_mp8(ck, ref8):
    """DeepSeek's own cut at model-parallel 8 equals ours at attention TP 8 for the heads, sink and o_groups; at tp=8
    for the vocabulary; and our replicated indexer is its 8 pieces."""
    for r in (0, 3, 9, 63):
        lay = C.RankLayout.plan(r)
        part = ref8[lay.attn_rank]
        for i in range(SMALL["n_layers"]):
            p = f"layers.{i}.attn."
            wq = block_dequant(part[p + "wq_b.weight"], part[p + "wq_b.scale"])
            assert torch.equal(ck.shard(p + "wq_b.weight", lay).float(), wq), (r, i)
            assert torch.equal(ck.shard(p + "attn_sink", lay), part[p + "attn_sink"]), (r, i)
            assert torch.equal(ck.shard(p + "wo_a.weight", lay), part[p + "wo_a.weight"]), (r, i)
            wo_b = block_dequant(part[p + "wo_b.weight"], part[p + "wo_b.scale"])
            assert torch.equal(ck.shard(p + "wo_b.weight", lay).float(), wo_b), (r, i)
    for r in range(8):
        lay = C.RankLayout(8, r)
        assert torch.equal(ck.shard("embed.weight", lay), ref8[r]["embed.weight"])
        assert torch.equal(ck.shard("head.weight", lay), ref8[r]["head.weight"].float())
    for i in SMALL["index_source_layers"]:
        p = f"layers.{i}.attn.indexer."
        wq = torch.cat([block_dequant(ref8[r][p + "wq_b.weight"], ref8[r][p + "wq_b.scale"]) for r in range(8)])
        assert torch.equal(ck.shard(p + "wq_b.weight", C.RankLayout.plan(5)).float(), wq)
        wp = torch.cat([ref8[r][p + "weights_proj.weight"] for r in range(8)])
        assert torch.equal(ck.shard(p + "weights_proj.weight", C.RankLayout.plan(5)), wp)


# ------------------------------------------------------------------------------- routed experts
EXPERT_LAYOUTS = [(1, "tp"), (2, "tp"), (4, "tp"), (4, "slice_major"), (64, "slice_major")]


@pytest.mark.parametrize(("tp", "experts"), EXPERT_LAYOUTS)
def test_experts_fp8_are_exact_and_reassemble(ck, ref1, tp, experts):
    """For every rank: FP8 e4m3 with power-of-two per-output-channel scales, |values| <= 240, values times scales equal
    to convert.py's dequantized expert at the slot's columns; over all ranks every (expert, intermediate column) is held
    exactly once."""
    layer, E, inter, D = 2, SMALL["n_routed_experts"], SMALL["moe_inter_dim"], SMALL["dim"]
    full = {
        (e, w): ref_full(ref1, f"layers.{layer}.ffn.experts.{e}.{w}.weight")
        for e in range(E)
        for w in ("w1", "w2", "w3")
    }
    held = torch.zeros(E, inter, dtype=torch.int64)
    for r in range(tp):
        lay = C.RankLayout(tp, r, experts=experts)
        es = ck.experts_fp8(layer, lay)
        n, Im = len(es.expert_ids), es.width
        assert Im == (inter // tp if experts == "tp" else 64)
        assert es.w1.shape == es.w3.shape == (n, Im, D) and es.w2.shape == (n, D, Im)
        assert es.w1_scale.shape == es.w3_scale.shape == (n, Im, 1) and es.w2_scale.shape == (n, D, 1)
        for w in ("w1", "w2", "w3"):
            q, s = getattr(es, w), getattr(es, w + "_scale")
            assert q.dtype == FP8 and s.dtype == torch.float32
            assert bool((torch.frexp(s).mantissa == 0.5).all()), "scales must be powers of two"
            assert q.float().abs().max() <= 240.0
        for j, (e, c0) in enumerate(zip(es.expert_ids.tolist(), es.col_start.tolist())):
            cols = slice(c0, c0 + Im)
            assert torch.equal(es.w1[j].float() * es.w1_scale[j], full[e, "w1"][cols]), (r, e)
            assert torch.equal(es.w3[j].float() * es.w3_scale[j], full[e, "w3"][cols]), (r, e)
            assert torch.equal(es.w2[j].float() * es.w2_scale[j], full[e, "w2"][:, cols]), (r, e)
            held[e, cols] += 1
        slot = es.slot_of(E)
        assert all(slot[e] == j for j, e in enumerate(es.expert_ids.tolist()))
        if experts == "slice_major" and tp == 64:
            assert n == E * (inter // 64) // 64 and (slot >= 0).sum() == n  # at most one slice per expert
    assert bool((held == 1).all())


def test_tp2_expert_shards_concatenate_to_tp1(ck):
    """The two ranks' expert slots at tp=2 are the two halves of tp=1's: w1 / w3 rows and w2 columns, as values."""
    lay1, halves = C.RankLayout(1, 0), [C.RankLayout(2, r) for r in (0, 1)]
    for layer in (0, 3):
        whole = ck.experts_fp8(layer, lay1)
        a, b = (ck.experts_fp8(layer, lay) for lay in halves)
        assert torch.equal(a.expert_ids, whole.expert_ids) and a.width == b.width == whole.width // 2
        for w, axis in (("w1", 1), ("w3", 1), ("w2", 2)):

            def val(es, w=w):
                return getattr(es, w).float() * getattr(es, w + "_scale")

            assert torch.equal(torch.cat([val(a), val(b)], dim=axis), val(whole)), (layer, w)


def test_inexact_fp8_conversion_raises(ck, monkeypatch):
    """A row whose block exponents span more binades than FP8 can hold must refuse, not round. One w1 row of expert 0
    gets block exponents 2^-27 and 2^0."""
    n = "layers.0.ffn.experts.0.w1.scale"
    bad = ck.raw(n).view(torch.uint8).clone()
    bad[0] = torch.tensor([100, 127, 127, 127], dtype=torch.uint8)
    real_raw = ck.raw
    monkeypatch.setattr(ck, "raw", lambda name: bad.view(torch.float8_e8m0fnu) if name == n else real_raw(name))
    with pytest.raises(ValueError, match="not exact"):
        ck.experts_fp8(0, C.RankLayout(4, 0))
    ck.experts_fp8(0, C.RankLayout(4, 1))  # rank 1 does not hold row 0


def test_the_expert_dedupe_layout_is_exact_and_accepted_by_the_kernel_contract():
    """`dedupe_layout` broadcasts each row's one scale over 128-wide blocks (a no-op in value) and transposes w2; the
    result satisfies kernels/moe_dedupe.supports, which the per-row form does not."""
    from trnrt.kernels import moe_dedupe

    g = torch.Generator().manual_seed(3)
    n, w, D = 3, 64, 256

    def fp8(*shape):
        return (torch.randn(shape, generator=g) * 8).to(FP8)

    def pow2(*shape):
        return torch.exp2(torch.randint(-12, -4, shape, generator=g).float())

    es = C.ExpertShard(
        0, fp8(n, w, D), pow2(n, w, 1), fp8(n, w, D), pow2(n, w, 1), fp8(n, D, w), pow2(n, D, 1),
        torch.arange(n), torch.zeros(n, dtype=torch.int64), w,
    )  # fmt: skip
    w_gu, s_gu, w_down, s_down = es.dedupe_layout()
    assert w_gu.shape == (n, 2 * w, D) and s_gu.shape == (n, 2 * w, D // 128)
    assert w_down.shape == (n, w, D) and s_down.shape == (n, 1, D)
    assert moe_dedupe.supports(w_gu, s_gu, w_down, s_down, down_t=True)
    assert not moe_dedupe.supports(w_gu, torch.cat([es.w1_scale, es.w3_scale], 1), w_down, s_down, down_t=True)
    # the broadcast scales times the values are the per-row dequantization
    full = w_gu.float() * s_gu.repeat_interleave(128, dim=-1)
    assert torch.equal(full[:, :w], es.w1.float() * es.w1_scale)
    assert torch.equal(full[:, w:], es.w3.float() * es.w3_scale)
    assert torch.equal(w_down.float() * s_down, (es.w2.float() * es.w2_scale).transpose(1, 2))
    padded = C.with_null_slots((w_gu, s_gu, w_down, s_down), 2)
    assert [t.shape[0] for t in padded] == [n + 2] * 4
    assert float(padded[0][n:].float().abs().max()) == 0.0 and bool((padded[1][n:] == 1.0).all())
    assert moe_dedupe.supports(*padded, down_t=True)
    with pytest.raises(ValueError, match="128"):
        dataclasses.replace(es, w1=fp8(n, w, 192), w3=fp8(n, w, 192)).dedupe_layout()


# ------------------------------------------------------------------------------------------ Engram
@pytest.mark.parametrize("tp", [64, 8, 1])
def test_engram_rows_reassemble_with_convert_padding(ck, synth, tp):
    _, tensors = synth
    for k, layer in enumerate(SMALL["engram_layer_ids"]):
        w = tensors[f"layers.{layer}.engram.embed.weight"].view(torch.uint8)
        s = tensors[f"layers.{layer}.engram.embed.scale"].view(torch.uint8)
        rows = SMALL["engram_num_embeddings"][k]
        per = -(-rows // tp)
        parts = [ck.engram_rows(layer, C.RankLayout(tp, r)) for r in range(tp)]
        assert all(p.rows == per and p.start == r * per and p.weight.dtype == torch.uint8 for r, p in enumerate(parts))
        allw, alls = torch.cat([p.weight for p in parts]), torch.cat([p.scale for p in parts])
        assert torch.equal(allw[:rows], w) and torch.equal(alls[:rows], s)
        assert bool((allw[rows:] == 0).all()) and bool((alls[rows:] == 127).all())
    with pytest.raises(ValueError, match="engram_rows"):
        ck.get("layers.1.engram.embed.weight")
    with pytest.raises(KeyError, match="is a scale"):
        ck.get("layers.1.engram.embed.scale")


def test_engram_rows_equal_convert_at_mp8(ck, ref8):
    """DeepSeek's row cut at model-parallel 8, padding included (weight 0, scale 1.0)."""
    for layer in SMALL["engram_layer_ids"]:
        for r in range(8):
            got = ck.engram_rows(layer, C.RankLayout(8, r))
            want = ref8[r][f"layers.{layer}.engram.embed.weight"].view(torch.uint8)
            want_s = ref8[r][f"layers.{layer}.engram.embed.scale"].view(torch.uint8)
            assert torch.equal(got.weight, want) and torch.equal(got.scale, want_s), (layer, r)


def test_engram_table_is_checked_against_the_config(ck, synth):
    w, s = ck.engram_table(1)
    assert tuple(w.shape) == (1000, 64) and tuple(s.shape) == (1000, 2)
    with pytest.raises(KeyError, match="not in the checkpoint"):
        ck.engram_table(0)  # layer 0 has no Engram
    geom = dataclasses.replace(ck.geom, engram_num_embeddings=(999, 1003))
    with C.V41Checkpoint(synth[0], geometry=geom) as bad, pytest.raises(ValueError, match="config says"):
        bad.engram_table(1)


# ----------------------------------------------------------------------------------------- misc
def test_tensors_covers_every_dense_name(ck):
    lay = C.RankLayout.plan(0)
    got = set(ck.tensors(lay))
    for i in range(SMALL["n_layers"]):
        got |= set(ck.tensors(lay, i))
    want = {e.name for e in ck.plan.emitted() if e.action not in (C.EXPERT_MXFP4, C.ENGRAM_TABLE)}
    assert got == want


def test_a_stored_dtype_that_is_not_the_rules_raises(synth, tmp_path):
    """A shard whose tensor is stored in another dtype than the rule expects is refused when it is opened."""
    d, tensors = synth
    for f in d.glob("*"):
        (tmp_path / f.name).symlink_to(f)
    name = "layers.0.attn_norm.weight"
    index = json.loads((d / C.INDEX_FILE).read_text())["weight_map"]
    other = tmp_path / "other.safetensors"
    save_file({name: tensors[name].float()}, str(other))
    (tmp_path / C.INDEX_FILE).unlink()
    (tmp_path / C.INDEX_FILE).write_text(json.dumps({"weight_map": {**index, name: "other.safetensors"}}))
    with C.V41Checkpoint(tmp_path) as bad:
        for _ in range(
            2
        ):  # a refused shard is not kept: the second read refuses it again instead of returning the tensor
            with pytest.raises(ValueError, match="unexpected dtype"):
                bad.get(name)
        assert "other.safetensors" not in bad._shards


def test_an_index_that_names_a_tensor_twice_is_refused(synth, tmp_path):
    """json keeps the last of two assignments of one name silently; the reader refuses the index."""
    d, _ = synth
    for f in d.glob("*.safetensors"):
        (tmp_path / f.name).symlink_to(f)
    (tmp_path / "config.json").write_text((d / "config.json").read_text())
    text = (d / C.INDEX_FILE).read_text()
    first = text.index('"weight_map": {') + len('"weight_map": {')
    name = text[first : text.index(":", first)]
    (tmp_path / C.INDEX_FILE).write_text(text[:first] + f'{name}: "model-00002-of-00003.safetensors", ' + text[first:])
    with pytest.raises(ValueError, match=r"names .* twice"):
        C.V41Checkpoint(tmp_path)


def test_rank_nbytes_from_headers_matches_what_is_returned(ck):
    """rank_nbytes is computed from headers alone; it must equal the bytes the calls actually return."""
    lay = C.RankLayout.plan(9)
    est = ck.rank_nbytes(lay)
    got: dict[str, int] = {}
    for layer in [None, *range(SMALL["n_layers"])]:
        for n, t in ck.tensors(lay, layer).items():
            got[C.family(n)] = got.get(C.family(n), 0) + t.numel() * t.element_size()
    for layer in range(SMALL["n_layers"]):
        es = ck.experts_fp8(layer, lay)
        got["experts"] = got.get("experts", 0) + sum(getattr(es, w).numel() for w in ("w1", "w2", "w3"))
        got["expert_scales"] = got.get("expert_scales", 0) + 4 * sum(
            getattr(es, w + "_scale").numel() for w in ("w1", "w2", "w3")
        )
    for layer in SMALL["engram_layer_ids"]:
        er = ck.engram_rows(layer, lay)
        got["engram_table"] = got.get("engram_table", 0) + er.weight.numel() + er.scale.numel()
    assert est == got


def test_a_rank_with_no_expert_slice_gets_the_empty_layout(ck):
    """More ranks than expert slices (64 experts x 3 slices of 64 columns = 192): rank 200 of 256 holds none, and its experts
    are empty tensors of the usual shapes, not an error."""
    lay = C.RankLayout(tp=256, rank=200, experts="slice_major")
    es = ck.experts_fp8(0, lay)
    D, W = ck.geom.dim, es.width
    assert es.expert_ids.numel() == 0 and es.w1.shape == (0, W, D) and es.w2.shape == (0, D, W)
    assert es.w1_scale.shape == (0, W, 1) and es.w2_scale.shape == (0, D, 1)
    busy = ck.experts_fp8(0, C.RankLayout(tp=256, rank=100, experts="slice_major"))
    assert busy.expert_ids.numel() == 1 and busy.w1.dtype == es.w1.dtype and busy.w1_scale.dtype == es.w1_scale.dtype


def test_a_valid_shard_is_opened_once_for_many_reads(synth, monkeypatch):
    """A shard that passed its dtype check is kept: several reads of tensors of one shard open it once."""
    d, _ = synth
    opened = []
    real = C._Shard.__init__
    monkeypatch.setattr(C._Shard, "__init__", lambda self, path: (opened.append(path.name), real(self, path))[1])
    with C.V41Checkpoint(d) as ck:
        ck.get("embed.weight")
        ck.get("embed.weight")
        ck.stored("embed.weight")
        assert opened == [ck.weight_map["embed.weight"]]
