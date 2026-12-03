"""The whole GLM-5.3 model (models/glm_moe_dsa.py) through the real dispatch (ModelConfig.from_pretrained, then
loader.load_model) against transformers 5.17.0 glm_moe_dsa, and driven through tests/family_harness.py's paged caches.

Reference: the reduced random fp32 model of tests/glm_moe_dsa_ref.py (6 layers, hidden 128, 4 heads, 8 experts top 2,
index_topk 8, indexer types full, full, shared, shared, full, shared), saved with save_pretrained and loaded back.
Prompt of 26 tokens in chunks of 7 (padded to 8), then 8 teacher-forced decode steps. Every position's logits must match
the reference within 1e-4 absolute (logits are of order 1 to 6; measured errors are ~1e-5), and greedy generation must
equal the reference's greedy token for token. tp=2 and tp=4 run the ranks as threads of this process with an in-process
all-reduce (tests/glm_moe_dsa_ref.py Ranks): attention heads, the experts' intermediate dimension and the dense MLP are
split over the ranks; the indexer and the latent are replicated."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.family_harness import Harness
from tests.glm_moe_dsa_ref import Ranks, quantize_checkpoint, reference_model
from trnrt.models.config import ModelConfig
from trnrt.models.loader import load_model

ATOL = 1e-4
PROMPT, DECODE = 26, 8


@pytest.fixture(scope="module")
def ref_dir(tmp_path_factory):
    ref = reference_model(seed=5)
    path = str(tmp_path_factory.mktemp("glm_moe_dsa_model"))
    ref.save_pretrained(path)
    return ref, path


def _ids(seed: int = 9) -> list[int]:
    return torch.randint(0, 95, (PROMPT + DECODE,), generator=torch.Generator().manual_seed(seed)).tolist()


def _logits(ref, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return ref(torch.tensor([ids])).logits[0]


def _run(model, ids: list[int]) -> torch.Tensor:
    """fp32 logits [len(ids), V] of every position: the prompt in padded chunks, then teacher-forced decode steps."""
    h = Harness(model, page_size=4, num_pages=64, seqs=2)
    parts = [h.prefill(ids[a : min(a + 7, PROMPT)], start=a, seq=1, bucket=8) for a in range(0, PROMPT, 7)]
    parts += [h.decode([ids[p]], [p], seqs=[1]) for p in range(PROMPT, len(ids))]
    return torch.cat(parts)


def _load(path: str, **kw):
    return load_model(path, ModelConfig.from_pretrained(path), torch.float32, torch.device("cpu"), 256, **kw)


def test_dispatch_builds_the_family_model(ref_dir):
    from trnrt.models.glm_moe_dsa import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    _, path = ref_dir
    cfg = ModelConfig.from_pretrained(path)
    assert isinstance(cfg, GlmMoeDsaConfig)
    model = _load(path)
    assert isinstance(model, GlmMoeDsaForCausalLM)
    assert not model.state_layers() and len(model.kv_layers()) == 6
    # K is the 32-wide latent; V the 16-wide rope key plus the 32-wide indexer key on the full layers
    assert [(k, v) for (k, v) in model.kv_shapes()] == [((1, 32), (1, 48))] * 2 + [((1, 32), (1, 16))] * 2 + [
        ((1, 32), (1, 48)),
        ((1, 32), (1, 16)),
    ]
    assert model.token_state_shapes() == [{}] * 6 and model.aux_kv_shapes() == []


def test_every_position_matches_at_tp1_and_greedy_is_identical(ref_dir):
    ref, path = ref_dir
    ids = _ids()
    want = _logits(ref, ids)
    got = _run(_load(path), ids)
    assert got.shape == want.shape == (PROMPT + DECODE, 96)
    torch.testing.assert_close(got, want, atol=ATOL, rtol=0)
    # greedy: the next token after every position, and a free-running greedy decode of 8 tokens
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    model = _load(path)
    h = Harness(model, page_size=4, num_pages=64, seqs=1)
    seq = ids[:PROMPT]
    logits = h.prefill(seq, start=0, seq=0, bucket=32)[-1]
    out, expect = [], list(seq)
    for _ in range(DECODE):
        nxt = int(logits.argmax())
        assert nxt == int(_logits(ref, expect)[-1].argmax())
        out.append(nxt)
        expect.append(nxt)
        logits = h.decode([nxt], [len(expect) - 1], seqs=[0])[0]
    assert len(out) == DECODE


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_ranks_match_the_reference(ref_dir, tp):
    """tp ranks in threads, each its own shard and caches: attention heads 4 / tp per rank, expert intermediate 32 / tp,
    dense intermediate 192 / tp. Every rank's logits (the all-reduced ones) match the reference within 1e-4."""
    ref, path = ref_dir
    ids = _ids(10)
    want = _logits(ref, ids)
    ranks = Ranks(tp)
    models = [_load(path, tp_rank=r, tp_size=tp) for r in range(tp)]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
        assert m.layers[0].nh == 4 // tp
    outs = ranks.run(lambda r: _run(models[r], ids))
    for o in outs:
        torch.testing.assert_close(o, want, atol=ATOL, rtol=0)
    assert torch.equal(outs[0].argmax(-1), want.argmax(-1))


def test_vocab_parallel_head_at_tp2(ref_dir):
    ref, path = ref_dir
    ids = _ids(11)
    want = _logits(ref, ids)
    ranks = Ranks(2)
    models = [_load(path, tp_rank=r, tp_size=2, vocab_parallel=True) for r in range(2)]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
    for o in ranks.run(lambda r: _run(models[r], ids)):
        torch.testing.assert_close(o, want, atol=ATOL, rtol=0)


def test_experts_saved_fused_load_the_same(ref_dir, tmp_path):
    """transformers 5 can save the experts fused (mlp.experts.gate_up_proj [E, 2I, H], gate rows first, and
    mlp.experts.down_proj [E, H, I]); the loader takes that form as well as one tensor per expert."""
    ref, path = ref_dir
    w = load_file(os.path.join(path, "model.safetensors"))
    for i in (2, 3, 4, 5):
        p = f"model.layers.{i}.mlp.experts."
        gu = [torch.cat([w.pop(f"{p}{e}.gate_proj.weight"), w.pop(f"{p}{e}.up_proj.weight")]) for e in range(8)]
        w[p + "gate_up_proj"] = torch.stack(gu).contiguous()
        w[p + "down_proj"] = torch.stack([w.pop(f"{p}{e}.down_proj.weight") for e in range(8)]).contiguous()
    save_file(w, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(path, "config.json")) as f:
        (tmp_path / "config.json").write_text(f.read())
    ids = _ids(12)
    torch.testing.assert_close(_run(_load(str(tmp_path)), ids), _logits(ref, ids), atol=ATOL, rtol=0)


@pytest.mark.parametrize(
    ("block", "tp", "keep_fp8"),
    [
        (32, 1, False),  # dequantized when loaded: the same arithmetic as the reference's dequantized weights
        (128, 1, False),  # 128 x 128 tiles, every weight smaller than one tile in some dimension
        (32, 4, False),  # shards inside one tile or across tile edges
        (32, 1, True),  # FP8 kept, dequantized in the graph; values past e4m3's 240 are halved with their scale doubled
        (32, 2, True),
    ],
)
def test_fp8_block_scaled_checkpoint(ref_dir, tmp_path, block, tp, keep_fp8):
    """A tiny checkpoint quantized to FP8 e4m3 with block x block scales (as the released one is, block 128) loads and
    matches the transformers model holding the dequantized weights: fp32 logits of every position within 1e-4 (measured
    1e-5), greedy tokens equal."""
    _, path = ref_dir
    fp8, deq = str(tmp_path / "fp8"), str(tmp_path / "deq")
    assert quantize_checkpoint(path, fp8, deq, block) == 6 * 5 + 3 * 2 + 2 * 3 + 4 * (
        8 * 3 + 3
    )  # attention, indexers, dense MLPs, experts
    from transformers import GlmMoeDsaForCausalLM

    ref = GlmMoeDsaForCausalLM.from_pretrained(deq, dtype=torch.float32).eval()
    ids = _ids(13)
    want = _logits(ref, ids)
    cfg = ModelConfig.from_pretrained(fp8)
    assert (cfg.quant_block, cfg.quant_blockwise) == (block, True)
    ranks = Ranks(tp)
    models = [_load(fp8, tp_rank=r, tp_size=tp, keep_fp8=keep_fp8) for r in range(tp)]
    m0 = models[0].layers[2]
    assert (m0.w_gu.dtype == torch.float8_e4m3fn) == keep_fp8 and (m0.w_gu_scale is not None) == keep_fp8
    assert (models[0].layers[0].q_b.dtype == torch.float8_e4m3fn) == keep_fp8
    assert models[0].layers[0].idx_wproj.dtype == torch.float32  # weights_proj is never quantized
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
    outs = ranks.run(lambda r: _run(models[r], ids))
    torch.testing.assert_close(outs[0], want, atol=ATOL, rtol=0)
    assert torch.equal(outs[0].argmax(-1), want.argmax(-1))


def test_mtp_is_refused(ref_dir):
    _, path = ref_dir
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        _load(path, mtp=True)


def test_a_missing_tensor_is_named(ref_dir, tmp_path):
    _, path = ref_dir
    w = load_file(os.path.join(path, "model.safetensors"))
    del w["model.layers.3.self_attn.kv_b_proj.weight"]
    save_file(w, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    (tmp_path / "config.json").write_text((Path(path) / "config.json").read_text())
    with pytest.raises(KeyError, match="layer 3"):
        _load(str(tmp_path))


def test_tp_that_does_not_divide_is_refused(ref_dir):
    _, path = ref_dir
    with pytest.raises(ValueError, match="does not divide"):
        _load(path, tp_rank=0, tp_size=3)


def test_dequant_blocks_with_a_partial_last_block():
    """K = 48 in blocks of 32: two scale columns, the second covering 16 columns (quant.dequant would read the block as
    24 wide)."""
    from trnrt.models.glm_moe_dsa import dequant_blocks

    w = torch.arange(2 * 48, dtype=torch.float32).view(2, 48)
    s = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    got = dequant_blocks(w, s, torch.float32, 32)
    want = w * torch.cat([s[:, :1].expand(2, 32), s[:, 1:].expand(2, 16)], dim=1)
    assert torch.equal(got, want)
    assert torch.equal(dequant_blocks(w, None, torch.float32, 32), w)


def test_dequant_blocks_mixed_pieces_of_a_fused_weight():
    """concat_parts with one piece FP8 and one not: all dequantized, with the configured block width."""
    from trnrt.models.glm_moe_dsa import concat_parts

    w = torch.arange(2 * 48, dtype=torch.float32).view(2, 48).to(torch.float8_e4m3fn)
    s = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    plain = torch.ones(3, 48)
    full = torch.cat([s[:, :1].expand(2, 32), s[:, 1:].expand(2, 16)], dim=1)
    for parts in ([(w, s), (plain, None)], [(plain, None), (w, s)]):
        got, scale = concat_parts(parts, 32)
        assert scale is None and got.shape == (5, 48)
        quantized = got[:2] if parts[0][1] is not None else got[3:]
        assert torch.equal(quantized, w.float() * full)
    both, scale = concat_parts([(w, s), (w, s)], 32)
    assert both.dtype == torch.float8_e4m3fn and scale.shape == (4, 2)


def test_a_fused_weight_with_one_unquantized_piece_loads(ref_dir, tmp_path):
    """A checkpoint that leaves one projection of a fused pair unquantized (an expert's up_proj, another expert's
    gate_proj, an attention layer's kv_a_proj_with_mqa beside an FP8 q_a_proj) loads, and matches the transformers model
    holding the dequantized weights (block 32, fp32, atol 1e-4)."""
    from transformers import GlmMoeDsaForCausalLM

    _, path = ref_dir
    fp8, deq = str(tmp_path / "fp8"), str(tmp_path / "deq")
    quantize_checkpoint(path, fp8, deq, 32)
    w, d = load_file(os.path.join(fp8, "model.safetensors")), load_file(os.path.join(deq, "model.safetensors"))
    for name in (
        "model.layers.2.mlp.experts.0.up_proj",
        "model.layers.2.mlp.experts.1.gate_proj",
        "model.layers.0.self_attn.kv_a_proj_with_mqa",
        "model.layers.1.mlp.up_proj",
    ):
        w[name + ".weight"] = d[name + ".weight"]
        del w[name + ".weight_scale_inv"]
    save_file(w, os.path.join(fp8, "model.safetensors"), metadata={"format": "pt"})
    ref = GlmMoeDsaForCausalLM.from_pretrained(deq, dtype=torch.float32).eval()
    ids = _ids(14)
    torch.testing.assert_close(_run(_load(fp8), ids), _logits(ref, ids), atol=ATOL, rtol=0)


def _fuse_fp8_experts(src: str, dst: str) -> None:
    """Rewrite the per-expert FP8 tensors of the MoE layers of the checkpoint at src as transformers' fused form:
    mlp.experts.gate_up_proj [E, 2I, H] (gate rows first) with gate_up_proj_scale_inv [E, 2I / bk, H / bk], and
    mlp.experts.down_proj [E, H, I] with down_proj_scale_inv [E, H / bk, I / bk]."""
    import shutil

    w = load_file(os.path.join(src, "model.safetensors"))
    for i in (2, 3, 4, 5):
        p = f"model.layers.{i}.mlp.experts."
        get = lambda e, n, suffix, p=p: w.pop(f"{p}{e}.{n}_proj.{suffix}")  # noqa: E731
        w[p + "gate_up_proj"] = torch.stack(
            [torch.cat([get(e, "gate", "weight"), get(e, "up", "weight")]) for e in range(8)]
        )
        w[p + "gate_up_proj_scale_inv"] = torch.stack(
            [torch.cat([get(e, "gate", "weight_scale_inv"), get(e, "up", "weight_scale_inv")]) for e in range(8)]
        )
        w[p + "down_proj"] = torch.stack([get(e, "down", "weight") for e in range(8)])
        w[p + "down_proj_scale_inv"] = torch.stack([get(e, "down", "weight_scale_inv") for e in range(8)])
    os.makedirs(dst, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in w.items()}, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"}
    )
    shutil.copy(os.path.join(src, "config.json"), os.path.join(dst, "config.json"))


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("keep_fp8", [False, True])
def test_fused_fp8_experts_load_like_per_expert_ones(ref_dir, tmp_path, tp, keep_fp8):
    """The fused FP8 form of the experts (what a transformers save writes: *_scale_inv beside the fused weights) gives
    the logits of the per-expert FP8 checkpoint it was made from: fp32, block 32, tp 1 and 2, every position, 1e-4."""
    _, path = ref_dir
    per, fused, deq = str(tmp_path / "per"), str(tmp_path / "fused"), str(tmp_path / "deq")
    quantize_checkpoint(path, per, deq, 32)
    _fuse_fp8_experts(per, fused)
    ids = _ids(15)
    ranks = Ranks(tp)

    def logits(d):
        ms = [_load(d, tp_rank=r, tp_size=tp, keep_fp8=keep_fp8) for r in range(tp)]
        for r, m in enumerate(ms):
            m._all_reduce = ranks.reducer(r)
        return ranks.run(lambda r: _run(ms[r], ids))[0]

    want = logits(per)
    torch.testing.assert_close(logits(fused), want, atol=ATOL, rtol=0)
    assert (want - _run(_load(path), ids)).abs().max() > 1e-3  # the FP8 values matter: not the originals


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("keep_fp8", [False, True])
@pytest.mark.parametrize("quantized", ["both", "gate_up", "down"])
def test_fused_fp8_expert_scales_are_applied_on_every_tp_shard(ref_dir, tmp_path, tp, keep_fp8, quantized):
    """FP8 weights of 1 with distinct scales: the gate rows' scales 0.25 (c + 1) and the up rows' 0.5 (c + 1) for input
    block c, the down weight's 0.125 (rb + 1) (e + 1) for output row block rb of expert e. Each tp shard's expert
    tensors, dequantized, hold those values for its rows (gate and up halves) and columns (down). quantized: which
    fused tensors are FP8 with scales; the other is stored plain (all values 1.0) and must load with every value 1.0."""
    from trnrt.models.glm_moe_dsa import dequant_blocks

    _, path = ref_dir
    w = load_file(os.path.join(path, "model.safetensors"))
    for i in (2, 3, 4, 5):
        p = f"model.layers.{i}.mlp.experts."
        for e in range(8):
            for n in ("gate", "up", "down"):
                del w[f"{p}{e}.{n}_proj.weight"]
        w[p + "gate_up_proj"] = torch.ones(8, 64, 128)
        w[p + "down_proj"] = torch.ones(8, 128, 32)
        if quantized in ("both", "gate_up"):
            w[p + "gate_up_proj"] = w[p + "gate_up_proj"].to(torch.float8_e4m3fn)
            gate = 0.25 * (1 + torch.arange(4.0))
            w[p + "gate_up_proj_scale_inv"] = torch.stack([gate, 2 * gate]).expand(8, 2, 4).contiguous()
        if quantized in ("both", "down"):
            w[p + "down_proj"] = w[p + "down_proj"].to(torch.float8_e4m3fn)
            rb = 0.125 * (1 + torch.arange(4.0))
            w[p + "down_proj_scale_inv"] = (rb.view(1, 4, 1) * (1 + torch.arange(8.0)).view(8, 1, 1)).contiguous()
    d = tmp_path / "fused_ones"
    d.mkdir()
    save_file(w, str(d / "model.safetensors"), metadata={"format": "pt"})
    c = json.loads((Path(path) / "config.json").read_text())
    c["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [32, 32]}
    (d / "config.json").write_text(json.dumps(c))
    gate_full = (0.25 * (1 + torch.arange(4.0))).repeat_interleave(32).expand(32, 128)  # [I rows, H cols]
    want_gu = torch.cat([gate_full, 2 * gate_full])  # [2 I, H] for every expert
    want_dn = (0.125 * (1 + torch.arange(4.0))).repeat_interleave(32).view(128, 1).expand(128, 32)  # [H, I] * (e + 1)
    for r in range(tp):
        layer = _load(str(d), tp_rank=r, tp_size=tp, keep_fp8=keep_fp8).layers[2]
        sl = slice(r * 32 // tp, (r + 1) * 32 // tp)
        for e in range(8):
            gu = dequant_blocks(
                layer.w_gu[e], None if layer.w_gu_scale is None else layer.w_gu_scale[e], torch.float32, 32
            )
            dn = dequant_blocks(
                layer.w_down[e], None if layer.w_down_scale is None else layer.w_down_scale[e], torch.float32, 32
            )
            want_g = torch.cat([want_gu[:32][sl], want_gu[32:][sl]]) if quantized != "down" else torch.ones_like(gu)
            want_d = want_dn[:, sl] * (e + 1) if quantized != "gate_up" else torch.ones_like(dn)
            # an unquantized tensor is quantized again when the model keeps FP8: ones to within one rounding
            torch.testing.assert_close(gu, want_g, atol=0, rtol=1e-6)
            torch.testing.assert_close(dn, want_d, atol=0, rtol=1e-6)


def test_fused_expert_scale_rows():
    from trnrt.models.glm_moe_dsa import _fused_row_scales

    # 2 I = 64 rows in blocks of 32: one block row per half
    s = torch.tensor([[1.0], [2.0]])
    assert _fused_row_scales(s, 32, 32).flatten().tolist() == [1.0] * 32 + [2.0] * 32
    # 2 I = 64 fits one block of 128: transformers keeps two scale rows, one per half
    assert _fused_row_scales(s, 32, 128).flatten().tolist() == [1.0] * 32 + [2.0] * 32
    # I = 48 in blocks of 32: three block rows over 96 rows, the middle one straddling gate and up
    s3 = torch.tensor([[1.0], [2.0], [3.0]])
    rows = _fused_row_scales(s3, 48, 32).flatten().tolist()
    assert rows == [1.0] * 32 + [2.0] * 32 + [3.0] * 32 and rows[47:49] == [2.0, 2.0]
    with pytest.raises(ValueError, match="block rows"):
        _fused_row_scales(torch.ones(5, 1), 32, 32)


def test_a_fused_fp8_weight_without_its_scale_is_refused(ref_dir, tmp_path):
    _, path = ref_dir
    w = load_file(os.path.join(path, "model.safetensors"))
    p = "model.layers.2.mlp.experts."
    for e in range(8):
        for n in ("gate", "up", "down"):
            del w[f"{p}{e}.{n}_proj.weight"]
    w[p + "gate_up_proj"] = torch.ones(8, 64, 128).to(torch.float8_e4m3fn)  # FP8, no gate_up_proj_scale_inv
    w[p + "down_proj"] = torch.ones(8, 128, 32)
    save_file(w, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    (tmp_path / "config.json").write_text((Path(path) / "config.json").read_text())
    with pytest.raises(KeyError, match="gate_up_proj: an FP8 weight needs its _scale_inv"):
        _load(str(tmp_path))
