"""Unit and NKI `grid=2` LNC2 simulator tests for Lever 2 (`kda_verify_q3`) & Lever 3 (`dsa_verify_union_q3`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from trnrt.kernels import dsa_slots
from trnrt.kernels import dsa_verify_union_q3 as DVU
from trnrt.kernels import kda_verify_q3 as KVQ
from trnrt.models.linear_attn import verify_scan


def _rel_l2(ref: torch.Tensor, got: torch.Tensor) -> float:
    rf = ref.float()
    gf = got.float()
    return float((rf - gf).pow(2).sum().sqrt() / rf.pow(2).sum().sqrt().clamp(min=1e-12))


@pytest.mark.parametrize(("B", "Q", "nv"), [(4, 3, 2), (8, 3, 2), (16, 3, 2), (7, 3, 2)])
def test_kda_verify_q3_matches_linear_attn_verify_scan(B: int, Q: int, nv: int):
    """`kda_verify_q3` must match `trnrt.models.linear_attn.verify_scan` on outputs and all Q rollback states."""
    torch.manual_seed(500 + B * 7 + Q)
    R_pool = B * (1 + Q) + 6
    pool_ref = torch.randn((R_pool, nv, 128, 128), dtype=torch.float32) * 0.15
    pool_emul = pool_ref.clone()

    state_slot = torch.arange(B * (1 + Q), dtype=torch.int64).view(B, 1 + Q)
    keep = torch.ones((B,), dtype=torch.bool)
    keep[min(1, B - 1)] = False  # exercises zero-state reset via oob_mode=skip
    slots = KVQ.build_verify_slots(state_slot, keep, R_pool)

    q = torch.nn.functional.normalize(torch.randn((B, Q, nv, 128), dtype=torch.float32), dim=-1) * (128**-0.5)
    k = torch.nn.functional.normalize(torch.randn((B, Q, nv, 128), dtype=torch.float32), dim=-1)
    v = torch.randn((B, Q, nv, 128), dtype=torch.float32) * 0.5
    g = -torch.sigmoid(torch.randn((B, Q, nv, 128), dtype=torch.float32)) * 2.0
    beta = torch.sigmoid(torch.randn((B, Q, nv), dtype=torch.float32))

    S0 = torch.where(keep.view(B, 1, 1, 1), pool_ref[state_slot[:, 0]], torch.zeros((B, nv, 128, 128)))
    o_ref, st_ref = verify_scan(q, k, v, g, beta, S0)
    pool_ref[state_slot[:, 1:].reshape(-1)] = st_ref.reshape(B * Q, nv, 128, 128)

    o_emul, pool_after = KVQ.emulate_kda_verify_q3(pool_emul, slots, q, k, v, g, beta)
    assert _rel_l2(o_ref, o_emul) < 1e-6
    assert _rel_l2(pool_ref, pool_after) < 1e-6

    if KVQ.kda_verify_q3_kernel is not None:
        pool_sim = pool_emul.clone()
        o_sim = KVQ.verify_step(pool_sim, state_slot, keep, q, k, v, g, beta, simulate=True, grid=2)
        assert not bool(torch.isnan(o_sim).any())
        assert not bool(torch.isnan(pool_sim).any())
        assert _rel_l2(o_ref, o_sim) < 2e-4
        assert _rel_l2(pool_ref, pool_sim) < 2e-4


def test_build_union_slots_q3_static_exactness():
    """`build_union_slots_q3` compacts unique pools in ascending order with OOB sentinels and exact per-q bias."""
    B, Q, NS_in, KP = 2, 3, 12, 4
    N_pools = 100
    sel_rows = torch.tensor(
        [
            [
                [15, 3, 22, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                [15, 3, 22, 40, 99, 99, 99, 99, 99, 99, 99, 99],
                [3, 22, 40, 51, 99, 99, 99, 99, 99, 99, 99, 99],
            ],
            [
                [7, 8, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                [7, 8, 9, 99, 99, 99, 99, 99, 99, 99, 99, 99],
                [8, 9, 10, 99, 99, 99, 99, 99, 99, 99, 99, 99],
            ],
        ],
        dtype=torch.int32,
    )
    sel_bias = torch.full((B, Q, NS_in, KP), DVU.NEG_INF, dtype=torch.float32)
    sel_bias[0, 0, :3, :] = 0.0
    sel_bias[0, 1, :4, :] = 0.0
    sel_bias[0, 2, :4, :] = 0.0
    sel_bias[1, 0, :2, :] = 0.0
    sel_bias[1, 1, :3, :] = 0.0
    sel_bias[1, 2, :3, :] = 0.0

    u_rows, _, fits = DVU.build_union_slots_q3(sel_rows, sel_bias, N_pools, K_union=128)
    assert bool(fits.item())
    assert u_rows[0, :5].tolist() == [15, 3, 22, 40, 51]
    assert (u_rows[0, 5:] == N_pools).all()
    assert u_rows[1, :4].tolist() == [7, 8, 9, 10]
    assert (u_rows[1, 4:] == N_pools).all()


@pytest.mark.parametrize(("fp8_kv", "H_q"), [(True, 16), (False, 32)])
def test_dsa_verify_union_q3_matches_upstream_dsa_slots(fp8_kv: bool, H_q: int):
    """`dsa_verify_union_q3` must match upstream `trnrt.kernels.dsa_slots.emulate` at full `NS_in=640` width."""
    torch.manual_seed(900 + H_q + int(fp8_kv))
    B, Q, R, KP = 4, 3, 512, 4
    N_pools_cache = 640
    NS_in = 640

    q_lat = (torch.randn((B, Q, H_q, R), dtype=torch.bfloat16) * 0.25).contiguous()
    if fp8_kv:
        kc = (torch.randn((N_pools_cache * KP, R), dtype=torch.float32) * 0.3).clamp(-240.0, 240.0).to(
            torch.float8_e4m3fn
        )
    else:
        kc = (torch.randn((N_pools_cache * KP, R), dtype=torch.bfloat16) * 0.3).contiguous()

    sel_rows = torch.zeros((B, Q, NS_in), dtype=torch.int32)
    sel_bias = torch.full((B, Q, NS_in, KP), DVU.NEG_INF, dtype=torch.float32)
    for b in range(B):
        perm = torch.randperm(N_pools_cache - 16).to(torch.int32)
        shared = perm[:56]
        tail_p = int(N_pools_cache - 6 + b)
        for qi in range(Q):
            extra = perm[56 + qi * 6 : 56 + (qi + 1) * 6]
            sel_rows[b, qi, :56] = shared
            sel_rows[b, qi, 56:62] = extra
            sel_rows[b, qi, 512] = tail_p
            sel_bias[b, qi, :62, :] = 0.0
            sel_bias[b, qi, 512, : qi + 1] = 0.0

    scale = 128**-0.5
    kc_for_upstream = kc.to(torch.bfloat16) if fp8_kv else kc
    ref_o, ref_lse = dsa_slots.emulate(
        q_lat.reshape(B * Q, H_q, R),
        kc_for_upstream,
        sel_rows.reshape(B * Q, NS_in),
        sel_bias.reshape(B * Q, NS_in, KP),
        scale=scale,
        lse=True,
    )

    u_rows, u_bias, fits = DVU.build_union_slots_q3(sel_rows, sel_bias, N_pools_cache, K_union=128)
    assert bool(fits.item())
    emul_o, emul_lse = DVU.emulate_dsa_attend_union_q3(q_lat, kc, u_rows, u_bias, scale=scale, want_lse=True)
    # Union pool order reorders FP32 exp summation by <= 1 FP32 ULP, which can flip <= 1 BF16 ULP in `rnd(softmax)`.
    assert _rel_l2(ref_o, emul_o.reshape(B * Q, H_q, R)) < 5e-5
    assert _rel_l2(ref_lse, emul_lse.reshape(B * Q, H_q)) < 1e-5

    if DVU.dsa_attend_union_q3_kernel is not None:
        sim_o, sim_lse = DVU.attend_verify_union(
            q_lat.reshape(B * Q, H_q, R),
            kc,
            sel_rows.reshape(B * Q, NS_in),
            sel_bias.reshape(B * Q, NS_in, KP),
            scale=scale,
            B=B,
            Q=Q,
            K_union=128,
            fallback_K_union=384,
            lse=True,
            simulate=True,
            grid=2,
        )
        assert _rel_l2(ref_o, sim_o) < 3e-3
        assert _rel_l2(ref_lse, sim_lse) < 1e-3


def test_dsa_verify_union_q3_overflow_and_sdk232_guards():
    """Verify >128-pool overflow fallback and AST guards against SDK 2.32 trace hazards."""
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    for kname in ("kda_verify_q3.py", "dsa_verify_union_q3.py"):
        src = (repo_root / "trnrt" / "kernels" / kname).read_text()
        tree = ast.parse(src, filename=kname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in ("topk", "argsort"), f"{kname}:{node.lineno} must stay sort-free"
                    if node.func.attr == "view" and node.args:
                        arg_s = ast.unparse(node.args[0])
                        assert "uint8" not in arg_s and arg_s != "U8", f"{kname}:{node.lineno} must not view as uint8"
                if isinstance(node.func, ast.Subscript):
                    sub_val = node.func.value
                    if isinstance(sub_val, ast.Call) and isinstance(sub_val.func, ast.Name) and sub_val.func.id == "wrap_nki":
                        assert len(node.args) == 0, f"{kname}:{node.lineno}: wrap_nki call must use **kwargs only"

    if DVU.dsa_attend_union_q3_kernel is None:
        pytest.skip("nki package not installed")

    torch.manual_seed(4444)
    B, Q, H_q, R, KP = 2, 3, 16, 512, 4
    N_pools_cache = 640
    NS_in = 640
    q_lat = (torch.randn((B, Q, H_q, R), dtype=torch.bfloat16) * 0.25).contiguous()
    kc = (torch.randn((N_pools_cache * KP, R), dtype=torch.float32) * 0.3).clamp(-240.0, 240.0).to(
        torch.float8_e4m3fn
    )
    sel_rows = torch.zeros((B, Q, NS_in), dtype=torch.int32)
    sel_bias = torch.full((B, Q, NS_in, KP), DVU.NEG_INF, dtype=torch.float32)
    for b in range(B):
        # 60 disjoint pools per query => 180 unique pools > K_union=128
        perm = torch.randperm(N_pools_cache)[: 180].to(torch.int32).view(Q, 60)
        sel_rows[b, :, :60] = perm
        sel_bias[b, :, :60, :] = 0.0

    _, _, fits_128 = DVU.build_union_slots_q3(sel_rows, sel_bias, N_pools_cache, K_union=128)
    assert not bool(fits_128.item())

    scale = 128**-0.5
    ref_o, ref_lse = dsa_slots.emulate(
        q_lat.reshape(B * Q, H_q, R),
        kc.to(torch.bfloat16),
        sel_rows.reshape(B * Q, NS_in),
        sel_bias.reshape(B * Q, NS_in, KP),
        scale=scale,
        lse=True,
    )
    sim_o, sim_lse = DVU.attend_verify_union(
        q_lat.reshape(B * Q, H_q, R),
        kc,
        sel_rows.reshape(B * Q, NS_in),
        sel_bias.reshape(B * Q, NS_in, KP),
        scale=scale,
        B=B,
        Q=Q,
        K_union=128,
        fallback_K_union=384,
        lse=True,
        simulate=True,
        grid=2,
    )
    assert _rel_l2(ref_o, sim_o) < 3e-3
    assert _rel_l2(ref_lse, sim_lse) < 1e-3

    # Also verify Gate B benchmark passes identical NS=640 tensors + fallback_K_union>0 + LNL runtime init
    bench_src = (repo_root / "tools" / "bench_gate_b_verify_q3_trn2.py").read_text()
    assert "fallback_K_union=0" not in bench_src
    assert "srows_128_d" not in bench_src
    assert "import torch_neuronx" not in bench_src
    assert "xla_device" not in bench_src
    assert "all_gather_tensor" not in bench_src
    assert "libtorch_neuronx_lite" in bench_src

    # Verify `test_host_sim_seam.py::test_every_guard_is_classified` stays clean across all `dsa_*.py` files
    import importlib.util

    spec = importlib.util.spec_from_file_location("test_host_sim_seam", Path(__file__).with_name("test_host_sim_seam.py"))
    assert spec is not None and spec.loader is not None
    seam_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seam_mod)
    seam_mod.test_every_guard_is_classified()


def test_gate_b_bench_simulate_cli(tmp_path: Path):
    """`tools/bench_gate_b_verify_q3_trn2.py --mode simulate` exits 0 when NKI simulator is available."""
    if KVQ.kda_verify_q3_kernel is None:
        pytest.skip("nki package not installed")
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "tools" / "bench_gate_b_verify_q3_trn2.py"
    out_dir = tmp_path / "gate_b_sim"
    proc = subprocess.run(
        [sys.executable, str(script), "--mode", "simulate", "--B", "4", "--out", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert (out_dir / "summary.json").exists()
