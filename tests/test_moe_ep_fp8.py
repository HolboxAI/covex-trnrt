"""Unit + NKI simulator parity tests for `trnrt/kernels/moe_ep_fp8.py`, Gate A harness, and AgentX plotter."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch

from tools import check_sdk233_compat as C233
from trnrt.kernels import moe_ep_fp8 as EP
from trnrt.models.quant import fit_e4m3_max, quantize_fp8_rows


def _make_experts(E: int, H: int, I_rank: int, seed: int):
    P = 128
    C = H // P
    M_full = I_rank // P
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_gu = torch.empty((E, 2 * I_rank, H), dtype=torch.float8_e4m3fn)
    s_gu = torch.empty((E, 2 * M_full, C), dtype=torch.float32)
    w_dn = torch.empty((E, H, I_rank), dtype=torch.float8_e4m3fn)
    s_dn = torch.empty((E, C, M_full), dtype=torch.float32)
    for e in range(E):
        qg, sg = quantize_fp8_rows(torch.randn((2 * I_rank, H), generator=g) * 0.2, P)
        bsg = sg.view(2 * M_full, P, C).amax(dim=1).clamp(min=1e-6)
        wg_e, sg_e = fit_e4m3_max(qg, bsg.unsqueeze(1).expand(2 * M_full, P, C).reshape(2 * I_rank, C), 240.0, row_group=P)
        w_gu[e].copy_(wg_e)
        s_gu[e].copy_(sg_e.view(2 * M_full, P, C)[:, 0, :])

        qd, sd = quantize_fp8_rows(torch.randn((H, I_rank), generator=g) * 0.2, P)
        bsd = sd.view(C, P, M_full).amax(dim=1).clamp(min=1e-6)
        wd_e, sd_e = fit_e4m3_max(qd, bsd.unsqueeze(1).expand(C, P, M_full).reshape(H, M_full), 240.0, row_group=P)
        w_dn[e].copy_(wd_e)
        s_dn[e].copy_(sd_e.view(C, P, M_full)[:, 0, :])
    return w_gu, s_gu, w_dn, s_dn


@pytest.mark.parametrize(
    ("E_loc", "T", "skip_mode"),
    [
        (36, 24, 1),
        (36, 32, 0),
        (9, 24, 1),
        (9, 160, 1),
        (36, 256, 1),
    ],
)
def test_trnrt_moe_ep_fp8_nki_simulate_parity(E_loc: int, T: int, skip_mode: int):
    if EP.moe_ep_fp8_kernel is None:
        pytest.skip("nki package not installed")
    H, I_rank = 256, 256
    w_gu, s_gu, w_dn, s_dn = _make_experts(E_loc, H, I_rank, seed=400 + E_loc + T)
    packed = EP.pack_ep_fp8(w_gu, s_gu, w_dn, s_dn, npg=2)

    torch.manual_seed(500 + T + skip_mode)
    x = torch.randn((T, H), dtype=torch.bfloat16) * 0.35
    n_tok = max(2, T // 3)
    topi = torch.full((T, 4), 287, dtype=torch.int64)
    topi[:n_tok] = torch.randint(0, max(1, E_loc // 2), (n_tok, 4))
    topv = torch.softmax(torch.randn((T, 4)), dim=-1).to(torch.bfloat16) * 2.5

    slot_e, slot_w = EP.build_active_slots(topi, topv, 0, E_loc)
    assert int((slot_e == E_loc).sum()) > 0
    # Verify active slots are compacted contiguously at the front.
    n_act = int((slot_e < E_loc).sum())
    assert all(e < E_loc for e in slot_e[:n_act].tolist())
    assert all(e == E_loc for e in slot_e[n_act:].tolist())

    ref = EP.emulate_ep_fp8(x, slot_e, slot_w, w_gu, s_gu, w_dn, s_dn, limit=10.0)
    sim = EP.run_ep_fp8(x, slot_e, slot_w, packed, limit=10.0, skip_mode=skip_mode, simulate=True, grid=2)
    assert not bool(torch.isnan(sim).any())
    rel = float((ref.float() - sim.float()).pow(2).sum().sqrt() / ref.float().pow(2).sum().sqrt().clamp(min=1e-12))
    assert rel < 0.01, f"rel_l2={rel}"


def test_moe_ep_fp8_passes_sdk233_compat_and_tools_cli():
    root = Path(__file__).resolve().parents[1]
    assert "moe_ep_fp8.py" in C233.COVEX_KERNELS
    assert C233.scan_file(root / "trnrt" / "kernels" / "moe_ep_fp8.py") == []
    subprocess.run([sys.executable, str(root / "tools" / "bench_gate_a_world32_trn2.py"), "--help"], check=True)
    subprocess.run([sys.executable, str(root / "tools" / "plot_agentx_curve.py"), "--help"], check=True)
