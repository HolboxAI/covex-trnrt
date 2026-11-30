"""Tests for EP=32 block-128 FP8 MoE kernel (`trnrt/kernels/moe_ep32.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tools import check_sdk233_compat as C233
from trnrt.kernels import moe_ep32 as EP
from trnrt.models.quant import dequant, fit_e4m3_max, quantize_fp8_rows


def _make_block128_experts(E: int, H: int, I_full: int, seed: int = 0):
    P = 128
    C = H // P
    M_full = I_full // P
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_gu = torch.empty((E, 2 * I_full, H), dtype=torch.float8_e4m3fn)
    s_gu = torch.empty((E, 2 * M_full, C), dtype=torch.float32)
    w_dn = torch.empty((E, H, I_full), dtype=torch.float8_e4m3fn)
    s_dn = torch.empty((E, C, M_full), dtype=torch.float32)
    for e in range(E):
        q_gu, sg = quantize_fp8_rows(torch.randn((2 * I_full, H), generator=g) * 0.2, P)
        bs_g = sg.view(2 * M_full, P, C).amax(dim=1).clamp(min=1e-6)
        wg_e, sg_e = fit_e4m3_max(q_gu, bs_g.unsqueeze(1).expand(2 * M_full, P, C).reshape(2 * I_full, C), 240.0, row_group=P)
        w_gu[e].copy_(wg_e)
        s_gu[e].copy_(sg_e.view(2 * M_full, P, C)[:, 0, :])

        q_dn, sd = quantize_fp8_rows(torch.randn((H, I_full), generator=g) * 0.2, P)
        bs_d = sd.view(C, P, M_full).amax(dim=1).clamp(min=1e-6)
        wd_e, sd_e = fit_e4m3_max(q_dn, bs_d.unsqueeze(1).expand(C, P, M_full).reshape(H, M_full), 240.0, row_group=P)
        w_dn[e].copy_(wd_e)
        s_dn[e].copy_(sd_e.view(C, P, M_full)[:, 0, :])
    return w_gu, s_gu, w_dn, s_dn


def test_ep_sharding_matches_full_moe_and_transposed_pack():
    E_total, ep_ranks, H, I_full, T = 288, 32, 256, 256, 16
    E_loc = E_total // ep_ranks
    assert E_loc == 9
    w_gu, s_gu, w_dn, s_dn = _make_block128_experts(E_total, H, I_full, seed=7)

    torch.manual_seed(9)
    x = torch.randn((T, H), dtype=torch.bfloat16) * 0.3
    topi = torch.randint(0, E_total, (T, 8))
    topv = torch.softmax(torch.randn((T, 8)), dim=-1).to(torch.bfloat16) * 2.5

    # Full dense FP8 MoE reference over all 288 experts
    mw_all = EP.build_local_mask(topi, topv, 0, E_total)
    full_ref = EP.emulate_ep32(x, mw_all, w_gu, s_gu, w_dn, s_dn, limit=10.0)

    # Sum of EP=32 local shards must equal full_ref cleanly
    ep_sum = torch.zeros((T, H), dtype=torch.float32)
    for r in range(ep_ranks):
        s0, s1 = r * E_loc, (r + 1) * E_loc
        mw_r = EP.build_local_mask(topi, topv, s0, E_loc)
        ep_sum = ep_sum + EP.emulate_ep32(x, mw_r, w_gu[s0:s1], s_gu[s0:s1], w_dn[s0:s1], s_dn[s0:s1], limit=10.0).float()

    rel = float((full_ref.float() - ep_sum).pow(2).sum().sqrt() / full_ref.float().pow(2).sum().sqrt())
    # Summing 32 ranks' bf16 outputs differs from one fp32 sum by ~0.5-1 bf16 ULP (~0.0023 rel_l2).
    assert rel < 5e-3

    # Verify transposed down packing matches non-transposed packing bit-for-bit.
    p_std = EP.pack_ep32(w_gu[:E_loc], s_gu[:E_loc], w_dn[:E_loc], s_dn[:E_loc], npg=2, down_t=False)
    w_dn_t = w_dn[:E_loc].permute(0, 2, 1).contiguous()
    s_dn_t = s_dn[:E_loc].permute(0, 2, 1).contiguous()
    p_tr = EP.pack_ep32(w_gu[:E_loc], s_gu[:E_loc], w_dn_t, s_dn_t, npg=2, down_t=True)
    for k in p_std:
        assert torch.equal(p_std[k], p_tr[k])


@pytest.mark.parametrize("T", [24, 32, 160])
def test_moe_ep32_nki_simulate_parity(T: int):
    if EP.moe_ep32_kernel is None:
        pytest.skip("nki package not installed")
    E_loc, H, I_full = 3, 256, 256
    w_gu, s_gu, w_dn, s_dn = _make_block128_experts(E_loc, H, I_full, seed=100 + T)
    torch.manual_seed(200 + T)
    x = torch.randn((T, H), dtype=torch.bfloat16) * 0.35
    topi = torch.randint(0, E_loc, (T, 4))
    topv = torch.softmax(torch.randn((T, 4)), dim=-1).to(torch.bfloat16) * 2.5
    mw = EP.build_local_mask(topi, topv, 0, E_loc)

    ref = EP.emulate_ep32(x, mw, w_gu, s_gu, w_dn, s_dn, limit=10.0)
    packed = EP.pack_ep32(w_gu, s_gu, w_dn, s_dn, npg=2)
    sim = EP.run_ep32(x, mw, packed, limit=10.0, simulate=True, grid=2)

    rel = float((ref.float() - sim.float()).pow(2).sum().sqrt() / ref.float().pow(2).sum().sqrt())
    assert rel < 0.01, f"T={T} rel_l2={rel}"


def test_moe_ep32_passes_sdk233_compat_audit():
    path = Path(__file__).resolve().parents[1] / "trnrt" / "kernels" / "moe_ep32.py"
    assert "moe_ep32.py" in C233.COVEX_KERNELS
    assert C233.scan_file(path) == []
