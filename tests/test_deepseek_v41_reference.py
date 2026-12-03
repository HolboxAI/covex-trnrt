"""The CPU harness around DeepSeek's released DeepSeek-V4.1-Flash code (tests/reference/deepseek_v41/).

Checks that the vendored files are the released ones, that the pure-torch stand-ins for the six GPU kernels compute what
their definitions say (against separately written dense or dequantised formulations), and that the released model runs
on them: finite logits, prefill then decode, with and without Engram, with and without the quantisation it simulates.
Everything here is the reference side; the decoder under test is compared with it in test_deepseek_v41_model.py.
"""

import hashlib
from pathlib import Path

import pytest
import torch

from tests.reference.deepseek_v41 import harness, kernel_cpu

REF_DIR = Path(harness.HERE)
# The vendored files at deepseek-ai/DeepSeek-V4.1-Flash revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027,
# inference/model.py and inference/engram.py.
RELEASED_SHA256 = {
    "model.py": "4e9ae23620edc8028ccc5d5fef552ab7fdc7dcd6f79608754fe9f67644056f65",
    "engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
}


def ids(n, T, seed=1, vocab=512):
    return torch.randint(0, vocab, (n, T), generator=torch.Generator().manual_seed(seed))


# ---- the vendored files ----------------------------------------------------------------------------------------


def test_the_vendored_files_are_the_released_ones():
    for name, want in RELEASED_SHA256.items():
        assert hashlib.sha256((REF_DIR / name).read_bytes()).hexdigest() == want, f"{name} was edited"


def test_the_vendored_licence_is_the_mit_licence_of_the_release():
    text = (REF_DIR / "LICENSE").read_text()
    assert text.startswith("MIT License") and "DeepSeek" in text and "Permission is hereby granted" in text


# ---- kernel stand-ins ------------------------------------------------------------------------------------------


def dense_sparse_attention(q, kv, sink, idxs, scale):
    """softmax over all n keys with the keys no index names masked out, and the sink as an extra logit column."""
    b, m, h, _ = q.shape
    n = kv.shape[1]
    named = torch.zeros(b, m, n + 1, dtype=torch.bool)
    named.scatter_(2, torch.where(idxs >= 0, idxs, n).long(), True)  # -1 goes to a spill column
    named = named[..., :n]
    s = torch.einsum("bmhd,bnd->bmhn", q, kv) * scale
    s = s.masked_fill(~named.unsqueeze(2), float("-inf"))
    s = torch.cat([s, sink.view(1, 1, h, 1).expand(b, m, h, 1)], dim=-1)
    p = torch.softmax(s, dim=-1)[..., :n]
    return torch.einsum("bmhn,bnd->bmhd", p, kv)


@pytest.mark.parametrize(("b", "m", "h", "d", "n", "k"), [(1, 5, 4, 16, 12, 6), (2, 3, 8, 32, 20, 20)])
def test_sparse_attn_equals_a_dense_masked_attention(b, m, h, d, n, k):
    """q [b, m, h, d], one shared kv [b, n, d], k distinct keys per query (some -1), fp32, tolerance 1e-5."""
    g = torch.Generator().manual_seed(3)
    q, kv = torch.randn(b, m, h, d, generator=g), torch.randn(b, n, d, generator=g)
    sink = torch.randn(h, generator=g)
    idxs = torch.stack([torch.randperm(n, generator=g)[:k] for _ in range(b * m)]).view(b, m, k).int()
    idxs[0, 0, : k // 2] = -1  # a query with fewer keys
    idxs[0, 1, :] = -1  # a query with none at all
    got = kernel_cpu.sparse_attn(q, kv, sink, idxs, d**-0.5)
    want = dense_sparse_attention(q, kv, sink, idxs, d**-0.5)
    torch.testing.assert_close(got[0, 1], torch.zeros(h, d))  # no key: zeros, not NaN
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_hc_split_sinkhorn_normalises_rows_and_columns():
    """pre, post are the two sigmoid forms; comb is doubly stochastic up to the iterations run: columns are exact after
    the last column step, rows converge with the iteration count (1e-5 at 200 iterations)."""
    hc, n = 4, 6
    g = torch.Generator().manual_seed(5)
    mixes = torch.randn(1, n, (2 + hc) * hc, generator=g)
    scale, base = torch.rand(3, generator=g) + 0.5, torch.randn((2 + hc) * hc, generator=g)
    pre, post, comb = kernel_cpu.hc_split_sinkhorn(mixes, scale, base, hc, 20, 1e-6)
    assert pre.shape == post.shape == (1, n, hc) and comb.shape == (1, n, hc, hc)
    torch.testing.assert_close(pre, torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + 1e-6)
    torch.testing.assert_close(post, 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc]))
    torch.testing.assert_close(comb.sum(-2), torch.ones(1, n, hc), atol=1e-5, rtol=0)
    _, _, long = kernel_cpu.hc_split_sinkhorn(mixes, scale, base, hc, 200, 1e-6)
    torch.testing.assert_close(long.sum(-1), torch.ones(1, n, hc), atol=1e-5, rtol=0)
    torch.testing.assert_close(long.sum(-2), torch.ones(1, n, hc), atol=1e-5, rtol=0)


@pytest.mark.parametrize("scale_fmt", [None, "ue8m0"])
def test_act_quant_round_trip_error_is_within_fp8_resolution(scale_fmt):
    """Block scales are absmax / 448 (a power of two with ue8m0); an e4m3 value is within 2^-4 of itself relative to
    its block's largest, so the dequantised block is within 2^-4 * amax of the input (2^-3 with the power-of-two
    rounding, which can shrink the usable range by up to half)."""
    g = torch.Generator().manual_seed(7)
    x = torch.randn(5, 64, generator=g) * torch.tensor([0.01, 1.0, 30.0, 1.0, 0.5]).unsqueeze(-1)
    q, s = kernel_cpu.act_quant(x, 32, scale_fmt, torch.float8_e8m0fnu if scale_fmt else torch.float32)
    assert q.dtype == torch.float8_e4m3fn and s.shape == (5, 2)
    deq = (q.float().unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(-2)
    amax = x.abs().unflatten(-1, (-1, 32)).amax(-1, keepdim=True)
    bound = amax * (2**-3 if scale_fmt else 2**-4)
    assert ((deq - x).abs().unflatten(-1, (-1, 32)) <= bound).all()
    if scale_fmt:
        assert (torch.log2(s.float()) % 1 == 0).all()  # powers of two
    y = x.clone()
    assert kernel_cpu.act_quant(y, 32, scale_fmt, torch.float8_e8m0fnu if scale_fmt else torch.float32, True) is y
    torch.testing.assert_close(y, deq)


def test_in_place_quantisation_is_idempotent_and_switchable():
    x = torch.randn(3, 64, generator=torch.Generator().manual_seed(8))
    once = x.clone()
    kernel_cpu.fp4_act_quant(once, 32, True)
    twice = once.clone()
    kernel_cpu.fp4_act_quant(twice, 32, True)
    torch.testing.assert_close(twice, once)  # a value already on the grid stays on it
    assert (once != x).any()
    off = x.clone()
    with kernel_cpu.activation_quant(False):
        kernel_cpu.act_quant(off, 32, "ue8m0", torch.float8_e8m0fnu, True)
        kernel_cpu.fp4_act_quant(off, 32, True)
    assert torch.equal(off, x)
    assert kernel_cpu.SIMULATE_ACTIVATION_QUANT is True  # restored


def test_fp4_rounding_is_nearest_with_ties_to_even():
    values = torch.tensor([0.0, 0.1, 0.25, 0.3, 0.75, 1.1, 1.25, 1.75, 2.4, 2.5, 3.5, 4.9, 5.0, 5.1, 7.0, -0.25, -1.75])
    got = kernel_cpu.fp4_decode(kernel_cpu.fp4_round(values.clamp(-6, 6)))
    want = torch.tensor([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 6.0, 6.0, -0.0, -2.0])
    torch.testing.assert_close(got, want)


def test_fp4_act_quant_packs_two_codes_per_byte_low_nibble_first():
    x = torch.tensor([[0.5, -1.0, 6.0, 0.0] * 8])  # amax 6 -> scale 1 (a power of two), exact codes
    q, s = kernel_cpu.fp4_act_quant(x, 32)
    assert q.dtype == torch.float4_e2m1fn_x2 and q.shape == (1, 16) and s.float().item() == 1.0
    assert q.view(torch.uint8)[0, :2].tolist() == [0x01 | (0x0A << 4), 0x07 | (0 << 4)]
    _, s_kv = kernel_cpu.fp4_act_quant(torch.zeros(1, 32), 32, False, torch.float8_e4m3fn)
    assert s_kv.float().item() > 0  # an all-zero group keeps a nonzero scale (the compressed-KV form)


@pytest.mark.parametrize("block", [32, 128])
def test_fp8_gemm_equals_the_dequantised_matmul(block):
    """A [3, 256] x B [96, 256] with per-block scales; fp32, tolerance 1e-4 (a different summation order)."""
    g = torch.Generator().manual_seed(9)
    a_f, b_f = torch.randn(3, 256, generator=g), torch.randn(96, 256, generator=g)
    a, a_s = kernel_cpu.act_quant(a_f, block, "ue8m0", torch.float8_e8m0fnu)
    b_s = torch.randint(120, 128, (-(-96 // block), 256 // block), generator=g, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    b = (b_f * 0.2).to(torch.float8_e4m3fn)
    got = kernel_cpu.fp8_gemm(a, a_s, b, b_s, torch.float8_e8m0fnu, block)
    a_d = (a.float().unflatten(-1, (-1, block)) * a_s.float().unsqueeze(-1)).flatten(-2)
    b_d = b.float() * b_s.float().repeat_interleave(block, 0)[:96].repeat_interleave(block, 1)
    torch.testing.assert_close(got, a_d @ b_d.t(), rtol=1e-4, atol=1e-4)


def test_fp4_gemm_equals_the_dequantised_matmul():
    """A [2, 128] fp8 x B [64, 128] fp4 (packed [64, 64]) with one scale per 32 weights; fp32, tolerance 1e-4."""
    g = torch.Generator().manual_seed(10)
    a_f = torch.randn(2, 128, generator=g)
    a, a_s = kernel_cpu.act_quant(a_f, 32, "ue8m0", torch.float8_e8m0fnu)
    codes = torch.randint(0, 256, (64, 64), generator=g, dtype=torch.uint8)
    b_s = torch.randint(122, 128, (64, 4), generator=g, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    got = kernel_cpu.fp4_gemm(a, a_s, codes.view(torch.float4_e2m1fn_x2), b_s, torch.float8_e8m0fnu, 32)
    table = torch.tensor(kernel_cpu.FP4_VALUES + tuple(-v for v in kernel_cpu.FP4_VALUES))
    w = torch.stack([table[(codes & 15).long()], table[(codes >> 4).long()]], -1).flatten(-2)
    w = w * b_s.float().repeat_interleave(32, 1)
    a_d = (a.float().unflatten(-1, (-1, 32)) * a_s.float().unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(got, a_d @ w.t(), rtol=1e-4, atol=1e-4)


# ---- the released model on the stand-ins -------------------------------------------------------------------------


@pytest.mark.parametrize("engram", [False, True])
@pytest.mark.parametrize("exact", [True, False])
def test_the_released_model_runs_prefill_then_decode(engram, exact):
    """SMALL (6 layers, dim 64): a 32-token prefill gives finite logits at every position, then four decode steps."""
    model, args = harness.build(0, exact=exact, engram=engram)
    x = ids(1, 32)
    out = harness.logits(model, x)
    assert out.shape == (1, 32, args.vocab_size) and out.isfinite().all()
    assert out.std() > 1.0  # not a degenerate model: the logits spread
    for t in range(32, 36):
        step = harness.logits(model, ids(1, 1, seed=t), t)
        assert step.shape == (1, 1, args.vocab_size) and step.isfinite().all()


def test_the_released_model_runs_with_fp8_and_fp4_weights_through_the_gemm_stand_ins():
    """dtype fp8 and expert_dtype fp4 route every Linear through act_quant and fp8_gemm / fp4_gemm."""
    model, _ = harness.build(0, exact=False, engram=True, dtype="fp8", expert_dtype="fp4")
    assert {p.dtype for p in model.parameters()} >= {torch.float8_e4m3fn, torch.float4_e2m1fn_x2}
    out = harness.logits(model, ids(1, 24))
    assert out.isfinite().all()
    assert harness.logits(model, ids(1, 1, seed=5), 24).isfinite().all()


def test_simulated_quantisation_moves_the_logits_but_not_the_model():
    """The same weights with the cached-activation round trip on or off: different (the simulation is live: the largest
    logit moves by over 1e-3 of itself) yet the same model (rounding, not a different function: the logit vectors of the
    two runs have cosine similarity over 0.9; a random model is chaotic enough that the largest difference alone is not
    a stable measure)."""
    exact, _ = harness.build(0, exact=True)
    x = ids(1, 32)
    want = harness.logits(exact, x)
    faithful, _ = harness.build(0, exact=False)
    got = harness.logits(faithful, x)
    assert (got - want).abs().max() > 1e-3 * want.abs().max()
    cosine = torch.nn.functional.cosine_similarity(got.flatten(-2), want.flatten(-2), dim=-1)
    assert cosine.min() > 0.9, cosine


def test_the_reference_is_deterministic_and_sensitive_to_its_weights():
    a, _ = harness.build(0)
    b, _ = harness.build(0)
    c, _ = harness.build(1)
    x = ids(1, 20)
    torch.testing.assert_close(harness.logits(a, x), harness.logits(b, x), rtol=0, atol=0)
    assert (harness.logits(a, x) - harness.logits(c, x)).abs().max() > 1.0


def rel(want, got):
    return ((want - got).abs().max() / want.abs().max()).item()


def decode_vs_prefill(pin):
    """Relative error of each decode step 16 .. 25 (after a 16-token prefill) against the same position computed by a
    prefill of the whole prefix; SMALL, fp32, exact mode."""
    x = ids(1, 26, seed=11)
    model, _ = harness.build(0, pin_index_keys=pin)
    harness.logits(model, x[:, :16])
    errs = []
    for t in range(16, 26):
        prefill, _ = harness.build(0, pin_index_keys=pin)
        errs.append(rel(harness.logits(prefill, x[:, : t + 1])[:, -1:], harness.logits(model, x[:, t : t + 1], t)))
    return errs


def test_the_released_decode_reads_stale_index_keys_in_steps_that_leave_a_group_open():
    """A property of DeepSeek's released code, which harness.build pins away by default. A layer that compresses its own
    keys publishes them to the layers after it only in the steps where its compressor closes a group (`shared_attn.index_k`
    is assigned inside `if self.owns_k and latent is not None`), so in a step that leaves a group open the ratio-2 indexers
    score against the keys last published by the ratio-1 layer at the end of the stack. The result is observable without
    any second implementation: a decode step disagrees with the prefill of the same prefix. It matters only once
    selection is live (more reachable entries than index_topk = 8 here: from step 18, whose prefix has 9 ratio-2 entries),
    and only on the steps that leave a group open: step 18 is the first of them with live selection, and it is where the
    released decode first leaves its prefill (later steps inherit the keys it cached, so they are not asserted one by one).
    Pinned, every step agrees to 1e-4 (observed 1e-6)."""
    released = decode_vs_prefill(pin=False)
    pinned = decode_vs_prefill(pin=True)
    assert max(released[:2]) < 1e-4  # steps 16 and 17: dense regime, nothing to select
    assert released[2] > 1e-2, released  # step 18: an open group, selection live
    assert max(pinned) < 1e-4, pinned
