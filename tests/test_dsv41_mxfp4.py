"""MXFP4 decode and the exact FP8 refit of DeepSeek-V4.1-Flash's routed experts (trnrt/models/dsv41_mxfp4.py).

What is checked, and against what:

- The decode against a hand-built reference: a plain Python loop over nibbles that rebuilds each e2m1 value from its
  bits (sign, exponent, mantissa) and each e8m0 byte as 2^(b - 127); and against DeepSeek's own `cast_e2m1fn_to_e4m3fn`
  from `inference/convert.py` (the vendored fixture, run as shipped), whose output dequantizes to the same values.
- The refit: values == dequantized FP8 bit for bit, where it loads. The condition is the span of a row's block
  exponents: exact at 13 binades with the largest value at e2m1's 6, refused at 14 (e4m3's finest step is 2^-9).
- The quantization_config helper accepts the released scheme and refuses every other one.
- Mutants: swapped nibbles and scales shifted by one block decode to different values.

CPU only, no network, well under a second. Tolerance everywhere is zero: every decoded value is two significant bits
times a power of two, exact in fp32.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from tests.dsv41_synth import FIXTURES, convert_module
from trnrt.models import dsv41_mxfp4 as MX


def hand_decode(packed: list[list[int]], scale: list[list[int]]) -> list[list[float]]:
    """The format's definition, value by value: two codes per byte (LOW nibble first), a code's sign in bit 3, exponent
    in bits 2..1, mantissa in bit 0; one e8m0 byte per 32 values, 2^(b - 127)."""
    out = []
    for prow, srow in zip(packed, scale):
        vals = []
        for byte in prow:
            for code in (byte & 15, byte >> 4):
                sign, e, m = -1.0 if code >> 3 else 1.0, (code >> 1) & 3, code & 1
                mag = 0.5 * m if e == 0 else (1 + 0.5 * m) * 2.0 ** (e - 1)
                j = len(vals)
                vals.append(sign * mag * 2.0 ** (srow[j // 32] - 127))
        out.append(vals)
    return out


def random_mx(n: int, k: int, lo: int, hi: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.int32).to(torch.uint8)
    scale = torch.randint(lo, hi, (n, k // 32), generator=g, dtype=torch.int32).to(torch.uint8)
    return packed, scale


# ------------------------------------------------------------------------------------------- format
def test_tables_are_the_formula():
    assert MX.E2M1[:8].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    assert MX.E2M1[8:].tolist() == [-v for v in MX.E2M1[:8].tolist()]
    assert bool(torch.signbit(MX.E2M1[8]))  # code 8 is negative zero
    assert math.isnan(MX.E8M0[255]) and MX.E8M0[127] == 1.0 and MX.E8M0[0] == 2.0**-127 and MX.E8M0[254] == 2.0**127
    # torch's own e8m0 dtype agrees on every byte
    torch_e8m0 = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e8m0fnu).float()
    assert torch.equal(torch.isnan(torch_e8m0), torch.isnan(MX.E8M0))
    assert torch.equal(torch_e8m0[:255], MX.E8M0[:255])
    assert torch.equal(MX.e8m0_values(torch.arange(256, dtype=torch.int32).to(torch.uint8))[:255], MX.E8M0[:255])


def test_low_nibble_comes_first():
    v = MX.unpack_e2m1(torch.tensor([[0x21, 0xF7]], dtype=torch.uint8))
    assert v.tolist() == [[0.5, 1.0, 6.0, -6.0]]


def test_decode_equals_the_hand_built_reference():
    packed, scale = random_mx(8, 96, 120, 134, seed=0)
    want = torch.tensor(hand_decode(packed.tolist(), scale.tolist()))
    assert torch.equal(MX.dequant_mxfp4(packed, scale), want)
    assert torch.equal(MX.dequant_mxfp4(packed.view(torch.int8), scale.view(torch.float8_e8m0fnu)), want)  # as stored


def test_decode_of_a_sub_block_equals_the_cut_of_the_whole():
    packed, scale = random_mx(6, 128, 118, 130, seed=1)
    full = MX.dequant_mxfp4(packed, scale)
    for c0, c1 in ((0, 32), (32, 96), (64, 128), (2, 34)):  # even starts; a start off a scale block keeps its block
        cb0, cb1 = c0 // 32, -(-c1 // 32)
        part = MX.dequant_mxfp4(packed[:, c0 // 2 : c1 // 2], scale[:, cb0:cb1], col0=c0)
        assert torch.equal(part, full[:, c0:c1]), (c0, c1)


def test_a_nan_scale_raises():
    packed, scale = random_mx(2, 64, 120, 130, seed=2)
    scale[1, 1] = 255
    with pytest.raises(ValueError, match="non-finite"):
        MX.dequant_mxfp4(packed, scale, "w")


def test_decode_agrees_with_deepseeks_convert():
    """convert.py's cast_e2m1fn_to_e4m3fn (e4m3 values, one e8m0 scale per 32 x 32 block) dequantizes to our decode.
    Scales stay in the band where its own cast is exact (its 6-bit offset limit)."""
    conv = convert_module()
    packed, scale = random_mx(64, 128, 117, 128, seed=3)
    q8, s8 = conv.cast_e2m1fn_to_e4m3fn(packed.view(torch.int8), scale.view(torch.float8_e8m0fnu))
    got = q8.float() * s8.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert torch.equal(got, MX.dequant_mxfp4(packed, scale))
    assert conv.FP4_TABLE.tolist() == [v if v != 0 else 0.0 for v in MX.E2M1.tolist()]  # equal as values


@pytest.mark.parametrize("mutant", ["nibbles", "scale_block"])
def test_a_wrong_decode_is_caught(mutant):
    packed, scale = random_mx(8, 128, 118, 130, seed=4)
    want = torch.tensor(hand_decode(packed.tolist(), scale.tolist()))
    if mutant == "nibbles":
        got = MX.dequant_mxfp4(((packed << 4) | (packed >> 4)).to(torch.uint8), scale)
    else:
        got = MX.dequant_mxfp4(packed, torch.roll(scale, 1, dims=-1))
    assert not torch.equal(got, want)
    assert float((got - want).norm() / want.norm()) > 0.1


# ------------------------------------------------------------------------------------- quantize_exact
def test_quantize_exact_inverts_the_decode():
    packed, scale = random_mx(16, 96, 110, 134, seed=5)
    w = MX.dequant_mxfp4(packed, scale)
    p2, s2 = MX.quantize_exact(w)
    assert p2.dtype == s2.dtype == torch.uint8 and p2.shape == packed.shape and s2.shape == scale.shape
    assert torch.equal(MX.dequant_mxfp4(p2, s2), w)  # codes may differ at zero blocks; the values do not


def test_quantize_exact_refuses_values_that_are_not_mxfp4():
    packed, scale = random_mx(2, 64, 120, 130, seed=6)
    w = MX.dequant_mxfp4(packed, scale)
    w[0, 5] = w[0, 5] * 1.1 + 1e-3
    with pytest.raises(ValueError, match="not MXFP4"):
        MX.quantize_exact(w)
    with pytest.raises(ValueError, match="multiple of 32"):
        MX.quantize_exact(torch.zeros(2, 40))


# ----------------------------------------------------------------------------------------- the refit
def row_with_span(span: int, top: int = 127, small_code: int = 1, top_code: int = 7) -> torch.Tensor:
    """One row of 4 blocks (128 values) as MXFP4 bytes decoded to fp32: block 0 holds `top_code` (7 is 6.0) at e8m0 byte
    `top`, block 3 holds `small_code` at byte `top - span`, the others sit in between. Returns fp32 [1, 128]."""
    codes = torch.full((1, 4, 32), 2, dtype=torch.uint8)  # 1.0 everywhere else
    codes[0, 0, 0], codes[0, 3, 0] = top_code, small_code
    flat = codes.flatten(-2)
    packed = (flat[:, 0::2] | (flat[:, 1::2] << 4)).to(torch.uint8)
    scale = torch.tensor([[top, top - span // 3, top - 2 * span // 3, top - span]], dtype=torch.uint8)
    return MX.dequant_mxfp4(packed, scale)


@pytest.mark.parametrize("span", [0, 1, 7, 12, 13])
@pytest.mark.parametrize("small_code", [1, 2, 3, 5])  # 0.5, 1, 1.5 and 3 times the lowest block's scale
def test_refit_is_exact_up_to_13_binades(span, small_code):
    w = row_with_span(span, small_code=small_code)
    q, s = MX.refit_fp8(w, -1, name="row")
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32 and s.shape == (1, 1)
    assert torch.equal(q.float() * s, w)  # bit for bit
    assert bool((torch.frexp(s).mantissa == 0.5).all()) and float(q.float().abs().max()) <= 192.0


def test_refit_refuses_at_14_binades_instead_of_rounding():
    w = row_with_span(14, small_code=1)  # the lowest value lands at 2^-10, between e4m3's steps of 2^-9
    with pytest.raises(ValueError, match="not exact"):
        MX.refit_fp8(w, -1, name="row")


def test_refit_of_random_mxfp4_rows_is_bit_exact():
    """Rows drawn as the released experts are: random codes, block exponents in a band of at most 13 binades."""
    for seed in range(8):
        packed, scale = random_mx(64, 256, 114, 127, seed=seed)  # a 13-binade band: 114 .. 126
        w = MX.dequant_mxfp4(packed, scale)
        q, s = MX.refit_fp8(w, -1)
        assert torch.equal(q.float() * s, w), seed


def test_refit_keeps_zero_rows_and_a_chosen_dimension():
    z = torch.zeros(3, 64)
    q, s = MX.refit_fp8(z)
    assert torch.equal(q.float() * s, z)
    w = row_with_span(5).reshape(4, 32).T.contiguous()  # [32, 4]: reduce over dim 0
    q, s = MX.refit_fp8(w, 0)
    assert s.shape == (1, 4) and torch.equal(q.float() * s, w)


def test_refit_matches_deepseeks_own_dequantization():
    """Our FP8 per-row refit and convert.py's e4m3 cast with 32 x 32 scales describe the same values."""
    conv = convert_module()
    packed, scale = random_mx(32, 128, 117, 128, seed=9)
    q8, s8 = conv.cast_e2m1fn_to_e4m3fn(packed.view(torch.int8), scale.view(torch.float8_e8m0fnu))
    theirs = q8.float() * s8.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    q, s = MX.refit_fp8(MX.dequant_mxfp4(packed, scale))
    assert torch.equal(q.float() * s, theirs)


# ------------------------------------------------------------------------------------ quant_from_hf
def released_quant() -> dict:
    return json.loads((FIXTURES.parent / "DeepSeek-V4.1-Flash-config.json").read_text())


def test_quant_from_hf_reads_the_released_scheme():
    cfg = released_quant()
    want = MX.V41Quant(fp8_block=32, expert_dtype="fp4")
    assert MX.quant_from_hf(cfg) == want
    assert MX.quant_from_hf({"text_config": {"quantization_config": cfg["quantization_config"]}}) == want
    assert MX.quant_from_hf({"text_config": {}}) is None  # an unquantized export has none
    assert MX.quant_from_hf({"quantization_config": None}) is None
    for empty in ({"quantization_config": {}}, {"text_config": {"quantization_config": {}}}):
        with pytest.raises(
            NotImplementedError, match="quantization None"
        ):  # declared, but no scheme: not "unquantized"
            MX.quant_from_hf(empty)


@pytest.mark.parametrize(
    "change",
    [
        {"quant_method": "gptq"},
        {"weight_block_size": [128, 128]},
        {"weight_block_size": None},
        {"scale_fmt": "fp32"},
        {"expert_dtype": "fp8"},
        {"expert_dtype": None},
    ],
)
def test_quant_from_hf_refuses_every_other_scheme(change):
    cfg = released_quant()
    cfg["quantization_config"].update(change)
    with pytest.raises(NotImplementedError):
        MX.quant_from_hf(cfg)


def test_refit_of_a_row_at_the_bottom_of_the_scale_range_is_exact():
    """A row of +1 values under the e8m0 byte 9 is 2^-118 throughout: the scale must follow the row (2^-125, values 128),
    not a floor for all-zero rows, which would round the values to zero in e4m3 and refuse a valid row. A zero row gets a
    nonzero scale and zero values."""
    w = torch.full((2, 32), 2.0**-118)
    w[1] = 0.0
    q, s = MX.refit_fp8(w)
    assert s[0].item() == 2.0**-125 and (q[0].float() == 128).all() and (q.float() * s == w).all()
    assert s[1].item() > 0 and (q[1].float() == 0).all()
    tiny = torch.full((1, 32), 2.0**-127)  # a constant row at the bottom of fp32's range: its scale is subnormal
    q, s = MX.refit_fp8(tiny)
    assert (q.float() * s == tiny).all()


def test_the_decode_tables_do_not_depend_on_the_default_dtype():
    """Built as float32 whatever torch.set_default_dtype says when the module is imported: in float16 byte 97 (2^-30) would
    be zero. Checked in a fresh process."""
    import subprocess
    import sys

    code = (
        "import torch; torch.set_default_dtype(torch.float16); "
        "from trnrt.models import dsv41_mxfp4 as M; "
        "assert M.E8M0.dtype == M.E2M1.dtype == torch.float32 and M.E8M0[97].item() == 2.0 ** -30"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
