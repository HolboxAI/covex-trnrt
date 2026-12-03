"""DeepSeek-V4.1-Flash's checkpoint reader (trnrt/models/dsv41_ckpt.py) against the released checkpoint's headers.

Fixtures (MIT, THIRD_PARTY_NOTICES.md):

- `tests/fixtures/DeepSeek-V4.1-Flash-config.json`: `config.json` of deepseek-ai/DeepSeek-V4.1-Flash at revision
  2cba9e42aa026125f3ed06c6d98c1db82f7ca027, byte for byte.
- `tests/fixtures/deepseek_v41/release_headers.json.gz`: for each of the 96,085 tensors of that revision, `[dtype, shape,
  shard number]`. Derived by reading the header of each of the 48 `model-0000k-of-00048.safetensors` files with an HTTP
  range request (the first 8 bytes give the header's length, the next bytes are its JSON) and keeping each entry's
  dtype and shape. The names and shard numbers equal the revision's
  `model.safetensors.index.json`, which is not in this repository: the test below pins the sha256 of the full name ->
  shard mapping of that index. No tensor data is in it.

What is checked here: the name map covers every tensor of the release (counts by kind; the vision, aligner, image and
draft-stage tensors are listed as skipped), the synthetic checkpoints of the other test file have exactly the release's
structure (`predict` against every header), the geometry parses the released config, per-rank byte counts from the
headers alone, and a compile farm shape directory read as a checkpoint of zeros. CPU only, no network.
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json

import pytest
import torch

from tests.dsv41_synth import FIXTURES, predict, release_args
from trnrt.models import dsv41_ckpt as C

SKIPPED = ("vision.", "aligner.", "image_", "mtp.")


@pytest.fixture(scope="module")
def headers() -> dict[str, list]:
    return json.loads(gzip.decompress((FIXTURES / "release_headers.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads((FIXTURES.parent / "DeepSeek-V4.1-Flash-config.json").read_text())


@pytest.fixture(scope="module")
def geom(config) -> C.V41Geometry:
    return C.V41Geometry.from_hf(config)


@pytest.fixture(scope="module")
def shapes(headers) -> dict[str, tuple[str, tuple[int, ...]]]:
    return {n: (d, tuple(s)) for n, (d, s, _) in headers.items()}


@pytest.fixture(scope="module")
def plan(headers, geom) -> C.WeightPlan:
    return C.build_plan(headers, geom, {n: v[0] for n, v in headers.items()})


# ------------------------------------------------------------------------------------------ geometry
def test_geometry_parses_the_released_config(geom, config):
    assert (geom.vocab_size, geom.dim, geom.n_layers, geom.n_heads, geom.head_dim) == (129280, 5120, 40, 64, 512)
    assert (geom.o_groups, geom.o_lora_rank, geom.n_routed_experts, geom.moe_inter_dim) == (8, 1024, 384, 2304)
    assert geom.n_shared_experts == 1
    assert len(geom.compress_ratios) == 43  # 40 layers, then the three draft stages the reader leaves out
    assert [geom.ratio(i) for i in (0, 1, 2, 19, 20, 39)] == [0, 0, 2, 2, 1, 1]
    assert geom.kv_source_layers == (2, 8, 14, 20)
    assert geom.index_source_layers == (2, 8, 14, 20, 24, 28, 32, 36)
    assert geom.engram_layer_ids == (1, 14) and geom.engram_num_embeddings == (384006168, 384016682)
    assert geom.engram_head_dim == 256
    # the text config alone parses to the same geometry
    assert C.V41Geometry.from_hf(config["text_config"]) == geom


def test_geometry_refuses_what_it_does_not_read(config):
    bad = json.loads(json.dumps(config))
    del bad["text_config"]["o_groups"]
    with pytest.raises(ValueError, match="o_groups"):
        C.V41Geometry.from_hf(bad)
    bad = json.loads(json.dumps(config))
    bad["text_config"]["n_shared_experts"] = 2
    with pytest.raises(NotImplementedError, match="n_shared_experts"):
        C.V41Geometry.from_hf(bad)
    bad = json.loads(json.dumps(config))
    bad["quantization_config"]["weight_block_size"] = [128, 128]
    with pytest.raises(NotImplementedError, match="weight_block_size"):
        C.V41Geometry.from_hf(bad)
    bad = json.loads(json.dumps(config))
    bad["text_config"]["compress_ratios"] = [0] * 10
    with pytest.raises(ValueError, match="compress_ratios"):
        C.V41Geometry.from_hf(bad)
    bad = json.loads(json.dumps(config))
    bad["text_config"]["engram_num_embeddings"] = [1]
    with pytest.raises(ValueError, match="differ in length"):
        C.V41Geometry.from_hf(bad)


# ----------------------------------------------------------------------------------- the name map
# sha256 of "<tensor name>\t<shard number>\n" for every tensor of the release's `model.safetensors.index.json`, sorted by
# name (the shard number being the one in `model-0000k-of-00048.safetensors`)
INDEX_MAPPING_SHA256 = "4dd9fedee7e62f00d938c5772ec649565d547d3e479c631afb23cba189d9be4f"


def test_headers_name_exactly_the_releases_tensors_and_their_shards(headers):
    """96,085 tensors; shard numbers 1 to 48 all occur and the draft stages' tensors (2,401) sit in shards 44 to 46, as the
    release's index has them. The whole name -> shard mapping of the fixture has the digest of the release's index, so a
    tensor moved to another shard, or a name changed, fails here."""
    lines = "".join(f"{n}\t{v[2]}\n" for n, v in sorted(headers.items()))
    assert hashlib.sha256(lines.encode()).hexdigest() == INDEX_MAPPING_SHA256
    assert len(headers) == 96085
    assert {v[2] for v in headers.values()} == set(range(1, 49))
    assert sum(1 for n in headers if n.startswith("mtp.")) == 2401  # the draft stages, shards 44 to 46
    assert {headers[n][2] for n in headers if n.startswith("mtp.")} == {44, 45, 46}


def test_predict_equals_every_real_header(headers, config):
    """The synthetic checkpoints are built by `predict`: its names, dtypes and shapes are those of every text tensor of
    the release (the only extra it makes is the per-layer image-span bias, which the release has too)."""
    pred = predict(release_args(config))
    real = {n: (d, s) for n, (d, s, _) in headers.items() if not n.startswith(SKIPPED)}
    assert len(real) == 96085 - 259 - 4 - 3 - 2401
    assert {n: (d, list(s)) for n, (d, s) in pred.items()} == {n: (d, list(s)) for n, (d, s) in real.items()}


def test_every_name_of_the_release_is_handled_or_skipped(plan, headers):
    """Nothing falls through: each of the 96,085 names has one entry, the counts by kind are pinned, and exactly the
    vision, aligner, image-span and draft-stage tensors (and the image-span routing bias) are dropped."""
    counts = plan.counts()
    fp8 = 40 * (5 + 3) + 8 + 2  # attention 5 and shared expert 3 per layer, 8 indexer wq_b, 2 Engram wkv
    keep = 2 + 40 * 13 + 4 + 1 + 8 + 4 + 4 + 4
    # embed, norm; 13 per layer (2 norms, 6 hc, sink, q_norm, kv_norm, gate weight, gate bias); 4 compressor norms,
    # the ratio-1 compressor wkv; 8 weights_proj, 4 indexer wk, 4 k_norm; 4 Engram q / k weights
    assert dict(counts) == {
        C.EXPERT_MXFP4: 40 * 384 * 3,
        C.SCALE: 40 * 384 * 3 + fp8 + 2,  # an expert's, an FP8 weight's, and the two Engram tables'
        C.DEQUANT_FP8: fp8,
        C.KEEP: keep,
        C.TO_FP32: 1 + 3 + 3,  # head, the three ratio-2 compressor wkv, their three wgate
        C.ENGRAM_TABLE: 2,
        C.DROP: 259 + 4 + 3 + 40 + 2401,
    }
    assert sum(counts.values()) == len(headers) == 96085
    assert dict(plan.drop_reasons()) == {
        "vision tower: text-only scope": 259,
        "vision-to-text aligner: text-only scope": 4,
        "image span delimiters: text-only scope": 3,
        "routing bias for image-span tokens: text-only scope": 40,
        "draft stages (speculative decoding): not loaded": 2401,
    }
    skipped = {n for n, e in plan.entries.items() if e.action == C.DROP}
    assert {n.split(".")[0] for n in skipped} == {
        "mtp",
        "vision",
        "aligner",
        "image_start",
        "image_end",
        "image_newline",
        "layers",
    }
    assert all(n.endswith(".ffn.gate.bias_vl") for n in skipped if n.startswith("layers."))


def test_every_quantized_weight_has_its_scale_and_every_scale_a_weight(plan):
    for n, e in plan.entries.items():
        if e.action in (C.DEQUANT_FP8, C.EXPERT_MXFP4, C.ENGRAM_TABLE):
            assert e.scale == n.removesuffix(".weight") + ".scale" and plan.entries[e.scale].action == C.SCALE
    consumed = {e.scale for e in plan.entries.values() if e.scale}
    assert {n for n, e in plan.entries.items() if e.action == C.SCALE} == consumed


def test_classes_of_a_few_names(plan):
    want = {
        "head.weight": C.TO_FP32,
        "embed.weight": C.KEEP,
        "layers.0.attn.wq_a.weight": C.DEQUANT_FP8,
        "layers.3.ffn.experts.383.w2.weight": C.EXPERT_MXFP4,
        "layers.14.engram.embed.weight": C.ENGRAM_TABLE,
        "layers.2.attn.compressor.wkv.weight": C.TO_FP32,  # ratio 2 pools in fp32
        "layers.20.attn.compressor.wkv.weight": C.KEEP,  # ratio 1 stays bf16
        "layers.2.attn.compressor.wgate.weight": C.TO_FP32,
        "layers.0.hc_attn_fn": C.KEEP,
        "layers.0.attn.wq_a.scale": C.SCALE,
        "mtp.0.main_proj.weight": C.DROP,
    }
    assert {n: plan.entries[n].action for n in want} == want


def test_the_plan_refuses_what_it_does_not_understand(headers, geom):
    names = list(headers)
    for extra, match in (
        (["layers.0.attn.wq_c.weight"], "unrecognised"),
        (["layers.40.attn_norm.weight"], "layer 40"),
        (["layers.0.attn.compressor.wkv.weight"], "no kv_source"),
        (["layers.2.ffn.experts.384.w1.weight"], "n_routed_experts"),
        (["layers.0.attn.wo_c.scale"], "scales with no"),
    ):
        with pytest.raises(ValueError, match=match):
            C.build_plan([*names, *extra], geom)
    with pytest.raises(ValueError, match="duplicate"):
        C.build_plan([*names, "embed.weight"], geom)
    gone = {"layers.3.ffn.experts.7.w2.weight", "layers.3.ffn.experts.7.w2.scale"}
    with pytest.raises(ValueError, match="not in the checkpoint"):
        C.build_plan([n for n in names if n not in gone], geom)
    with pytest.raises(ValueError, match=r"scale.*missing"):
        C.build_plan([n for n in names if n != "layers.0.attn.wq_a.scale"], geom)
    with pytest.raises(ValueError, match="unexpected dtype"):
        C.build_plan(names, geom, {"layers.0.attn.wq_a.weight": "BF16"})


# ------------------------------------------------------------------------------------ the layout
def test_slice_major_at_the_released_shape(geom):
    """2,304 / 64 = 36 slices of 64 columns per expert, 216 per rank at tp=64, at most one per expert."""
    for r in range(64):
        ids, starts, width = C.expert_slots(geom, C.RankLayout.plan(r, experts="slice_major"))
        assert width == 64 and len(ids) == 216 and len(set(ids)) == len(ids)
    assert C.max_slots_per_expert(geom, C.RankLayout.plan(0, experts="slice_major")) == 1
    assert C.max_slots_per_expert(geom, C.RankLayout(32, 0, experts="slice_major")) == 2
    ids, starts, width = C.expert_slots(geom, C.RankLayout.plan(9))
    assert width == 36 and ids == list(range(384)) and set(starts) == {9 * 36}


def test_rank_layout_is_validated():
    lay = C.RankLayout.plan(13)
    assert (lay.tp, lay.attn_tp, lay.attn_rank, lay.dp_group) == (64, 8, 5, 1)
    for bad, match in (
        ({"tp": 64, "rank": 64}, "rank 64"),
        ({"tp": 64, "rank": 0, "dp_attention": 3}, "dp_attention=3"),
        ({"tp": 64, "rank": 0, "dp_attention": 8, "attn_tp": 16}, "attention TP 8"),
        ({"tp": 64, "rank": 0, "experts": "ep"}, "slice_major"),
    ):
        with pytest.raises(ValueError, match=match):
            C.RankLayout(**bad)


def test_attention_part_of_a_rank_holding_one_head_of_an_o_group(geom):
    """At attention TP 64, rank 9 is o_group 1, head 1 inside it."""
    a = C.RankLayout(64, 9).attention(geom)
    assert (a.h0, a.n_heads, a.g0, a.n_groups, a.group_heads, a.head_in_group) == (9, 1, 1, 1, 1, 1)
    a = C.RankLayout.plan(9).attention(geom)  # attention TP 8: one whole o_group
    assert (a.h0, a.n_heads, a.g0, a.n_groups, a.group_heads, a.head_in_group) == (8, 8, 1, 1, 8, 0)


# --------------------------------------------------------------------------------- bytes per rank
def test_rank_nbytes_at_the_released_shapes(shapes, geom):
    """Per-rank bytes at tp=64, DP attention 8 x attention TP 8, from the headers alone."""
    tables = {x: C.rank_nbytes(shapes, geom, C.RankLayout.plan(0, experts=x)) for x in ("tp", "slice_major")}
    tp = tables["tp"]
    assert tp["experts"] == 40 * 384 * 3 * 5120 * 36 == 8_493_465_600
    assert tp["expert_scales"] == 40 * 384 * (2 * 36 + 5120) * 4
    assert tables["slice_major"]["experts"] == tp["experts"]
    assert tp["engram_table"] == 6000097 * 264 + 6000261 * 264
    assert tp["attention"] == 40 * 2 * (1280 * 5120 + 512 * 5120 + 4096 * 1280 + 1024 * 4096 + 5120 * 1024) + 40 * (
        8 * 4 + 2 * 1280 + 2 * 512
    )
    assert tp["embed"] == 2020 * 5120 * 2 and tp["head"] == 2020 * 5120 * 4  # 129,280 / 64 rows; head in fp32
    for r in (1, 9, 63):  # every rank holds the same amount
        assert C.rank_nbytes(shapes, geom, C.RankLayout.plan(r)) == tp
    # the same total on one rank as on 64, apart from what is replicated or padded: no byte is counted twice
    one = C.rank_nbytes(shapes, geom, C.RankLayout(1, 0))
    assert one["experts"] == 64 * tp["experts"] and one["embed"] == 64 * tp["embed"]


# ------------------------------------------------------------------------------ a shape directory
def test_a_shape_directory_reads_as_a_checkpoint_of_zeros(tmp_path, headers, config, geom):
    """compile/capture.py's shape directory (config.json plus the headers file): the reader serves the real names,
    dtypes and shapes, and cuts a rank's part out of zero-stride zeros."""
    from trnrt.compile.capture import HEADERS

    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / HEADERS).write_text(json.dumps({n: [d, s] for n, (d, s, _) in headers.items()}))
    with C.V41Checkpoint(tmp_path) as ck:
        assert ck.stored("layers.14.ffn.experts.0.w1.weight") == ("I8", (2304, 2560))
        lay = C.RankLayout.plan(9)
        t = ck.tensors(lay, 14)
        assert t["layers.14.attn.wq_b.weight"].shape == (4096, 1280)
        assert t["layers.14.attn.wo_a.weight"].shape == (1024, 4096)
        assert t["layers.14.attn.wo_b.weight"].shape == (5120, 1024)
        assert t["layers.14.attn.attn_sink"].shape == (8,) and t["layers.14.attn.attn_sink"].dtype == torch.float32
        assert t["layers.14.ffn.shared_experts.w1.weight"].shape == (36, 5120)
        assert t["layers.14.ffn.shared_experts.w2.weight"].shape == (5120, 36)
        assert t["layers.14.attn.compressor.wkv.weight"].dtype == torch.float32
        assert t["layers.14.engram.wkv.weight"].dtype == torch.bfloat16
        assert all(float(v.float().abs().max()) == 0.0 for v in t.values())
        top = ck.tensors(lay)
        assert top["embed.weight"].shape == (2020, 5120) and top["head.weight"].dtype == torch.float32
        w, s = ck.engram_table(14)  # the whole 98 GB table, as zero-stride views
        assert w.shape == (384016682, 256) and s.shape == (384016682, 8) and w.stride() == (0, 0)
        assert len(ck.headers()) == 96085
    with pytest.raises(FileNotFoundError, match="neither"):
        C.V41Checkpoint(tmp_path / "missing")
    counts = collections.Counter(e.action for e in ck.plan.entries.values())
    assert counts[C.EXPERT_MXFP4] == 40 * 384 * 3
