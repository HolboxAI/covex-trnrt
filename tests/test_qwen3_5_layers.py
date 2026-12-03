"""The Qwen3.5 token mixers, one layer at a time, against transformers 5.17.0 `qwen3_5`: Gated DeltaNet
(trnrt.models.gdn) against Qwen3_5GatedDeltaNet and gated grouped-query attention (trnrt.models.gqa) against
Qwen3_5Attention, on the same weights and inputs, fp32.

Tiny shape: hidden 64; Gated DeltaNet 2 key / 4 value heads, dk 16, dv 24, conv kernel 4; attention 4 query / 2 KV heads,
head_dim 32, rotary dim 8. The real-geometry cases run one layer at Qwen3.8-27B's head counts with hidden 256.
MIXER_TOL bounds the max abs error against transformers, relative to max(1, the reference's largest magnitude) (outputs
are of order 1 to 10; two summation orders in fp32).
Forms covered: chunked prefill with padded chunks, token-by-token decode, prefill then decode, an in-chunk checkpoint
and its resume, and tp shards that sum to the unsharded layer. Rotary: the released config's multimodal rotary against
plain rotary on equal position streams.
"""

from __future__ import annotations

import pytest
import torch

from tests.qwen3_5_util import LayerDriver, load_mixer, one_layer_model, randomize, text_config
from trnrt.models import gqa

MIXER_TOL = 2e-5


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


def gdn_case(hidden=64, nk=2, nv=4, dk=16, dv=24, seed=0):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = text_config(["linear_attention"], hidden_size=hidden, linear_num_key_heads=nk, linear_num_value_heads=nv,
                      linear_key_head_dim=dk, linear_value_head_dim=dv)  # fmt: skip
    hf = Qwen3_5GatedDeltaNet(cfg, 0).eval()
    randomize(hf, seed)
    return cfg, hf


def attn_case(hidden=64, heads=4, kv=2, hd=32, rope=None, seed=0):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    over = {} if rope is None else {"rope_parameters": rope}
    cfg = text_config(["full_attention"], hidden_size=hidden, num_attention_heads=heads, num_key_value_heads=kv,
                      head_dim=hd, **over)  # fmt: skip
    hf = Qwen3_5Attention(cfg, 0).eval()
    randomize(hf, seed)
    return cfg, hf


def hf_attn(cfg, hf, x):
    """Qwen3_5Attention on x [T, H] from position 0 with the causal mask: [T, H]."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    T = x.shape[0]
    pos = torch.arange(T).view(1, 1, T).expand(3, 1, T)
    cos, sin = Qwen3_5TextRotaryEmbedding(cfg)(x[None], pos)
    mask = torch.triu(torch.full((T, T), -1e30), 1).view(1, 1, T, T)
    return hf(x[None], (cos, sin), mask)[0][0]


def build(case, tp=1, rank=0, **kw):
    cfg, hf = case
    model, layer = one_layer_model(cfg, tp, rank)
    load_mixer(model, layer, hf, rank, tp)
    return LayerDriver(model, layer, **kw)


def xs(cfg, T, seed=1):
    return torch.randn(T, cfg.hidden_size, generator=torch.Generator().manual_seed(seed))


def err(a, b):
    """Max abs difference, relative to the larger of 1 and the reference's largest magnitude."""
    return ((a - b).abs().max() / b.abs().max().clamp(min=1.0)).item()


MIXERS = {"gdn": (gdn_case, lambda cfg, hf, x: hf(x[None])[0]), "gqa": (attn_case, hf_attn)}


@pytest.fixture(params=["gdn", "gqa"])
def mixer(request):
    make, ref = MIXERS[request.param]
    case = make()
    return request.param, case, lambda x: ref(*case, x)


@pytest.mark.parametrize("with_ckpt_slot", [False, True], ids=["slot1", "slot3"])
def test_chunked_prefill_with_padded_chunks(mixer, with_ckpt_slot):
    """70 tokens as chunks of 32, 32 and 6 rows padded to 32 (garbage in the padding), the state carried between them."""
    _, case, ref = mixer
    x = xs(case[0], 70)
    d = build(case)
    got = torch.cat([d.chunk(x[s : s + 32], s, bucket=32, ckpt=(32, 0) if with_ckpt_slot else None)
                     for s in (0, 32, 64)])  # fmt: skip
    assert err(got, ref(x)) < MIXER_TOL


def test_token_by_token_decode_of_two_sequences(mixer):
    """Two sequences decoded together, one token per step from position 0 (zero state), at different positions: the
    second starts 3 steps later."""
    _, case, ref = mixer
    xa, xb = xs(case[0], 24, seed=1), xs(case[0], 24, seed=2)
    want_a, want_b = ref(xa), ref(xb)
    d = build(case)
    for t in range(3):
        assert err(d.step(xa[t : t + 1], [t], [0])[0], want_a[t]) < MIXER_TOL
    worst = 0.0
    for t in range(21):
        got = d.step(torch.stack([xa[3 + t], xb[t]]), [3 + t, t], [0, 1])
        worst = max(worst, err(got[0], want_a[3 + t]), err(got[1], want_b[t]))
    assert worst < MIXER_TOL


def test_prefill_then_decode(mixer):
    _, case, ref = mixer
    x = xs(case[0], 50)
    want = ref(x)
    d = build(case)
    got = torch.cat([d.chunk(x[:30], 0, bucket=32)] + [d.step(x[t : t + 1], [t], [0]) for t in range(30, 50)])
    assert err(got, want) < MIXER_TOL


def test_a_reused_row_starts_from_zero_state(mixer):
    """A sequence whose first position is 0 ignores whatever its state row holds (a request admitted into a used row)."""
    _, case, ref = mixer
    x = xs(case[0], 20)
    d = build(case)
    d.chunk(xs(case[0], 40, seed=5), 0, seq=0, bucket=48)  # fills row 1
    assert err(d.chunk(x, 0, seq=0, bucket=24), ref(x)) < MIXER_TOL


def test_in_chunk_checkpoint_and_resume(mixer):
    """A chunk of 40 rows saves its state after the first 24 into row 5; a second sequence resumes there (KV pages shared
    where the layer has them) and produces the same rows as the whole sequence."""
    kind, case, ref = mixer
    x = xs(case[0], 60)
    want = ref(x)
    d = build(case, ckpt_rows=4)
    first = d.chunk(x[:40], 0, seq=0, bucket=40, ckpt=(24, 5))
    ps = d.h.ps
    if kind == "gqa":
        for cache in (d.layer.k_cache, d.layer.v_cache):
            for j in range(2):  # pages 0 and 1 hold positions 0 .. 31
                src, dst = d.h.pages(0)[j] * ps, d.h.pages(1)[j] * ps
                cache[dst : dst + ps] = cache[src : src + ps]
    else:
        d.h.copy_state(5, 2)
    resumed = d.chunk(x[24:], 24, seq=1) if kind == "gqa" else d.chunk(x[24:], 24, seq=1, row=2)
    assert err(first, want[:40]) < MIXER_TOL
    assert err(resumed, want[24:]) < MIXER_TOL


def test_padding_rows_do_not_touch_the_state():
    """The state after a chunk padded to 48 rows equals the state after the same rows unpadded."""
    case = gdn_case()
    x = xs(case[0], 20)
    a, b = build(case), build(case)
    a.chunk(x, 0, bucket=48)
    b.chunk(x, 0)
    for pa, pb in zip(a.h.conv + a.h.rec, b.h.conv + b.h.rec):
        assert err(pa[1], pb[1]) < 1e-6


# -- tensor parallelism --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [2, 4])
def test_gdn_shards_sum_to_the_unsharded_layer(tp):
    """tp ranks of 2 key / 4 value heads: head-split projections, the output projection a partial sum. Prefill, then
    decode, summed over ranks, equal transformers' layer (tp=2: 1 key / 2 value heads per rank; tp=4 does not divide
    the 2 key heads and is refused)."""
    case = gdn_case()
    x = xs(case[0], 40)
    want = case[1](x[None])[0]
    if tp == 4:
        with pytest.raises(ValueError, match="does not divide"):
            build(case, tp=4)
        return
    ds = [build(case, tp=tp, rank=r) for r in range(tp)]
    got = sum(d.chunk(x[:30], 0, bucket=32) for d in ds)
    assert err(got, want[:30]) < MIXER_TOL
    for t in range(30, 40):
        assert err(sum(d.step(x[t : t + 1], [t], [0]) for d in ds)[0], want[t]) < MIXER_TOL


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_attention_shards_sum_to_the_unsharded_layer(tp):
    """8 query / 2 KV heads of 32: tp=2 splits the KV heads, tp=4 and 8 replicate the one KV head each rank's query
    heads attend to."""
    case = attn_case(heads=8, kv=2)
    x = xs(case[0], 40)
    want = hf_attn(*case, x)
    ds = [build(case, tp=tp, rank=r) for r in range(tp)]
    assert [d.layer.nkv for d in ds] == [2 // tp if tp <= 2 else 1] * tp
    got = sum(d.chunk(x[:30], 0, bucket=32) for d in ds)
    assert err(got, want[:30]) < MIXER_TOL
    for t in range(30, 40):
        assert err(sum(d.step(x[t : t + 1], [t], [0]) for d in ds)[0], want[t]) < MIXER_TOL


def test_attention_tp_that_fits_neither_the_heads_nor_the_kv_heads_is_refused():
    case = attn_case(heads=8, kv=2)
    with pytest.raises(ValueError, match="does not divide 8 attention heads"):
        build(case, tp=3)
    case = attn_case(heads=6, kv=3)
    with pytest.raises(ValueError, match="does not fit 3 KV heads"):
        build(case, tp=2)


# -- rotary ----------------------------------------------------------------------------------------------------------


def test_released_multimodal_rotary_is_plain_rotary_on_text_positions():
    """Qwen3.8-27B's rope_parameters (head_dim 256, partial_rotary_factor 0.25, theta 1e7, mrope_section [11, 11, 10],
    interleaved): transformers' Qwen3_5TextRotaryEmbedding with three equal position streams gives the cos / sin that
    gqa.rope_cos_sin computes for plain rotary over the 64 rotary dims. Positions 0 .. 99 and some far ones."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    rope = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10], "mrope_interleaved": True}  # fmt: skip
    cfg = text_config(["full_attention"], head_dim=256, rope_parameters=rope)
    positions = torch.cat([torch.arange(100), torch.tensor([1000, 4095, 65535, 200000])])
    cos, sin = Qwen3_5TextRotaryEmbedding(cfg)(torch.zeros(1, 1, 1), positions.view(1, 1, -1).expand(3, 1, -1))
    mine = gqa.rope_cos_sin(positions, 64, 1e7, torch.float32)
    assert cos.shape == (1, 104, 64) and mine[0].shape == (104, 64)
    assert err(cos[0], mine[0]) < 1e-6 and err(sin[0], mine[1]) < 1e-6  # 1 ulp: transformers multiplies by matmul


def test_attention_with_the_released_rotary_settings():
    """The attention layer under mrope_section [11, 11, 10] equals transformers' (tiny: 4 / 2 heads of 64, rotary dim 16,
    sections sum 8)."""
    rope = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2], "mrope_interleaved": True}  # fmt: skip
    case = attn_case(hd=64, rope=rope)
    x = xs(case[0], 45)
    d = build(case)
    got = torch.cat([d.chunk(x[s : s + 16], s, bucket=16) for s in (0, 16, 32)])
    assert err(got, hf_attn(*case, x)) < MIXER_TOL


# -- the real head geometry --------------------------------------------------------------------------------------------


def test_gdn_at_the_27b_head_geometry():
    """16 key / 48 value heads, dk = dv = 128, conv kernel 4, hidden reduced to 256 (the checkpoint's 5120): chunked
    prefill of 70 rows (32 + 32 + 6 padded), then 3 decode steps."""
    case = gdn_case(hidden=256, nk=16, nv=48, dk=128, dv=128)
    x = xs(case[0], 73)
    want = case[1](x[None])[0]
    d = build(case)
    got = torch.cat([d.chunk(x[s : min(s + 32, 70)], s, bucket=32) for s in (0, 32, 64)])
    assert err(got, want[:70]) < MIXER_TOL
    for t in range(70, 73):
        assert err(d.step(x[t : t + 1], [t], [0])[0], want[t]) < MIXER_TOL


def test_attention_at_the_27b_head_geometry():
    """24 query / 4 KV heads of 256, rotary dim 64, theta 1e7, hidden reduced to 256: chunked prefill of 70 rows, then 3
    decode steps; and 8 ranks (3 query heads and the one KV head each) summing to the same."""
    rope = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10], "mrope_interleaved": True}  # fmt: skip
    case = attn_case(hidden=256, heads=24, kv=4, hd=256, rope=rope)
    x = xs(case[0], 73)
    want = hf_attn(*case, x)
    d = build(case)
    got = torch.cat([d.chunk(x[s : min(s + 32, 70)], s, bucket=32) for s in (0, 32, 64)])
    assert err(got, want[:70]) < MIXER_TOL
    for t in range(70, 73):
        assert err(d.step(x[t : t + 1], [t], [0])[0], want[t]) < MIXER_TOL
    ds = [build(case, tp=8, rank=r) for r in range(8)]
    assert err(sum(r.chunk(x[:40], 0, bucket=40) for r in ds), want[:40]) < MIXER_TOL
