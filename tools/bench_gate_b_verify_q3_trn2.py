#!/usr/bin/env python3
"""Gate B: Parity + Trn2 world=32 benchmark for Lever 2 (`kda_verify_q3`) & Lever 3 (`dsa_verify_union_q3`).

Modes:
  --mode simulate
      Run local NKI `grid=2` LNC2 simulation parity for both `kda_verify_q3` (vs `linear_attn.verify_scan`)
      and `dsa_verify_union_q3` (`dsa_index_q3` + `dsa_attend_union_q3` vs ungrouped `3B` `dsa_index` +
      `dsa_slots_c` emulation).

  --mode device --world 32 --B 8,16,24,32
      Run 8-chip `world=32` (LNC2) head-to-head hardware timing & numerical parity across `B = 8, 16, 24, 32`
      (`Q = 3`, `T = 24, 48, 72, 96`):
        1. KDA speculative verify: ungrouped `verify_scan` + pool write vs `kda_verify_q3`
        2. DSA speculative verify (`CP=8`, `A=8` ranks/group, `4` row-groups):
           ungrouped `3B` (`dsa_index.scores` + `dsa_slots_c.attend` + `CP=8` LSE combine + `o_proj` +
           `world=32` `all_reduce`) vs sequence-grouped (`dsa_index_q3` + `dsa_verify_union_q3` + `CP=8`
           LSE combine + `o_proj` + `world=32` `all_reduce`).
      Writes explicit `neff_manifest.json` so `neuron-explorer` audits every compiled `.neff` by name
      (`0` `software_dynamic_dma`, `0` SBUF `spill_bytes`) and enforces `>= 1.9x` DSA verify speedup at
      `B = 16..32` with strict numerical parity on all 32 ranks.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch


def _parse_int_list(raw: str) -> list[int]:
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def _rel_l2(ref: torch.Tensor, got: torch.Tensor) -> float:
    rf = ref.float()
    gf = got.float()
    denom = float(rf.pow(2).sum().sqrt().clamp(min=1e-12))
    return float((rf - gf).pow(2).sum().sqrt() / denom)


def _sync_outs(outs) -> None:
    if isinstance(outs, (list, tuple)):
        for o in outs:
            _sync_outs(o)
    elif isinstance(outs, torch.Tensor):
        _ = outs.reshape(-1)[0].cpu().item()


def _discover_new_neff(cache_dir: Path, before: set[str]) -> tuple[str | None, int | None]:
    if not cache_dir.exists():
        return None, None
    after = {p.name for p in cache_dir.iterdir() if p.is_dir()}
    for name in sorted(after - before):
        neffs = sorted((cache_dir / name).glob("graph_*.neff"))
        if neffs:
            return str(neffs[0]), int(neffs[0].stat().st_size)
    return None, None


def _time_arm(arm_name: str, compiled, inputs: tuple, cache_dir: Path, *, warmup: int, iterations: int):
    torch._dynamo.reset()
    before = {p.name for p in cache_dir.iterdir() if p.is_dir()} if cache_dir.exists() else set()
    t0 = time.perf_counter()
    with torch.no_grad():
        outs = compiled(*inputs)
        _sync_outs(outs)
    compile_s = time.perf_counter() - t0
    neff_path, neff_bytes = _discover_new_neff(cache_dir, before)

    with torch.no_grad():
        if warmup > 0:
            prev = compiled(*inputs)
            for _ in range(warmup - 1):
                curr = compiled(*inputs)
                _sync_outs(prev)
                prev = curr
            _sync_outs(prev)

        windows_us = []
        last_outs = None
        for _ in range(3):
            t1 = time.perf_counter()
            prev = compiled(*inputs)
            for _ in range(max(iterations - 1, 0)):
                curr = compiled(*inputs)
                _sync_outs(prev)
                prev = curr
            _sync_outs(prev)
            windows_us.append((time.perf_counter() - t1) * 1e6 / float(iterations))
            last_outs = prev

    return {
        "arm": arm_name,
        "compile_seconds": round(compile_s, 3),
        "neff_path": neff_path,
        "neff_bytes": neff_bytes,
        "windows_us": [round(w, 3) for w in windows_us],
        "median_us": round(statistics.median(windows_us), 3),
    }, last_outs


def _make_dsa_test_inputs(B: int, Q: int, H_q: int, R: int, N_pools_cache: int, NS_in: int, seed: int):
    from trnrt.kernels.dsa_verify_union_q3 import KP, NEG_INF

    g = torch.Generator(device="cpu").manual_seed(seed)
    q_lat = (torch.randn((B, Q, H_q, R), generator=g, dtype=torch.bfloat16) * 0.25).contiguous()
    kc_fp8 = (torch.randn((N_pools_cache * KP, R), generator=g, dtype=torch.float32) * 0.3).clamp(-240.0, 240.0).to(
        torch.float8_e4m3fn
    )

    sel_rows = torch.empty((B, Q, NS_in), dtype=torch.int32)
    sel_bias = torch.full((B, Q, NS_in, KP), NEG_INF, dtype=torch.float32)
    for b in range(B):
        perm = torch.randperm(N_pools_cache - 16, generator=g).to(torch.int32)
        shared = perm[:60]
        tail_p = int(N_pools_cache - 8 + (b % 8))
        for qi in range(Q):
            extra = perm[60 + qi * 6 : 60 + (qi + 1) * 6]
            rq = torch.full((NS_in,), N_pools_cache - 1, dtype=torch.int32)
            rq[:60] = shared
            rq[60:66] = extra
            rq[66] = tail_p
            sel_rows[b, qi] = rq
            sel_bias[b, qi, :66, :] = 0.0
            sel_bias[b, qi, 66, : min(KP, qi + 1)] = 0.0
    return q_lat, kc_fp8, sel_rows, sel_bias


def _run_simulate(args: argparse.Namespace, out_dir: Path) -> int:
    from trnrt.kernels import dsa_verify_union_q3 as DVU
    from trnrt.kernels import kda_verify_q3 as KVQ
    from trnrt.models.linear_attn import verify_scan

    b_list = _parse_int_list(args.B) if args.B else [4, 8]
    Q = int(args.Q)
    nv = 2
    rows = []
    all_pass = True

    for B in b_list:
        torch.manual_seed(1200 + B)
        R_pool = B * (1 + Q) + 8
        pool_ref = torch.randn((R_pool, nv, 128, 128), dtype=torch.float32) * 0.15
        pool_sim = pool_ref.clone()
        state_slot = torch.arange(B * (1 + Q), dtype=torch.int64).view(B, 1 + Q)
        keep = torch.ones((B,), dtype=torch.bool)
        keep[0] = False

        q = torch.nn.functional.normalize(torch.randn((B, Q, nv, 128), dtype=torch.float32), dim=-1) * (128**-0.5)
        k = torch.nn.functional.normalize(torch.randn((B, Q, nv, 128), dtype=torch.float32), dim=-1)
        v = torch.randn((B, Q, nv, 128), dtype=torch.float32) * 0.5
        g_dec = -torch.sigmoid(torch.randn((B, Q, nv, 128), dtype=torch.float32)) * 2.0
        beta = torch.sigmoid(torch.randn((B, Q, nv), dtype=torch.float32))

        S0 = torch.where(keep.view(B, 1, 1, 1), pool_ref[state_slot[:, 0]], torch.zeros((B, nv, 128, 128)))
        o_ref, st_ref = verify_scan(q, k, v, g_dec, beta, S0)
        pool_ref[state_slot[:, 1:].reshape(-1)] = st_ref.reshape(B * Q, nv, 128, 128)

        o_sim = KVQ.verify_step(pool_sim, state_slot, keep, q, k, v, g_dec, beta, simulate=True, grid=2)
        kda_o_rel = _rel_l2(o_ref, o_sim)
        kda_p_rel = _rel_l2(pool_ref, pool_sim)

        # DSA exact-union shared-KV simulation parity at full CP=8 slot width (`NS_in=640`, `fallback_K_union=384`)
        q_lat, kc_fp8, sel_rows, sel_bias = _make_dsa_test_inputs(
            B, Q, H_q=16, R=512, N_pools_cache=640, NS_in=640, seed=2200 + B
        )
        scale = 128**-0.5
        dsa_ref_o, dsa_ref_lse = DVU.emulate_dsa_verify_ungrouped(
            q_lat, kc_fp8, sel_rows, sel_bias, scale=scale, want_lse=True
        )
        dsa_sim_o, dsa_sim_lse = DVU.attend_verify_union(
            q_lat.reshape(B * Q, 16, 512),
            kc_fp8,
            sel_rows.reshape(B * Q, 640),
            sel_bias.reshape(B * Q, 640, 4),
            scale=scale,
            B=B,
            Q=Q,
            K_union=128,
            fallback_K_union=384,
            lse=True,
            simulate=True,
            grid=2,
        )
        dsa_o_rel = _rel_l2(dsa_ref_o.reshape(B * Q, 16, 512), dsa_sim_o)
        dsa_lse_rel = _rel_l2(dsa_ref_lse.reshape(B * Q, 16), dsa_sim_lse)

        # DSA Q=3 shared-page indexer simulation parity at Hi=32 (GLM-5.3-Flash index_n_heads=32)
        Hi_s, Dk_s, NG_s, PPP_s, N_pg_s = 32, 128, 2, 8, 256
        P_pools_s = 128 * NG_s * PPP_s
        q_ix_s = (torch.randn((B, Q, Hi_s, Dk_s), dtype=torch.bfloat16) * 0.25).contiguous()
        w_ix_s = (torch.rand((B, Q, Hi_s), dtype=torch.float32) * scale).contiguous()
        pkc_s = (torch.randn((N_pg_s, PPP_s * Dk_s), dtype=torch.bfloat16) * 0.25).contiguous()
        ppg_s = torch.randint(0, N_pg_s, (128, B, NG_s), dtype=torch.int32)
        prow_s = (
            ppg_s.permute(1, 0, 2).long().unsqueeze(-1) * PPP_s + torch.arange(PPP_s, dtype=torch.int64)
        ).reshape(B, P_pools_s)
        cand_s = torch.zeros((B, Q, P_pools_s), dtype=torch.float32)
        cand_s[:, 0, -32:] = DVU.NEG_INF
        idx_ref = DVU.emulate_dsa_index_q3(q_ix_s, w_ix_s, pkc_s.view(N_pg_s * PPP_s, Dk_s), prow_s, cand_s)
        idx_sim = DVU.run_dsa_index_q3(q_ix_s, w_ix_s, pkc_s, ppg_s, cand_s, simulate=True, grid=2)
        dsa_idx_rel = _rel_l2(idx_ref, idx_sim)

        ok = (
            not bool(torch.isnan(o_sim).any())
            and not bool(torch.isnan(dsa_sim_o).any())
            and not bool(torch.isnan(idx_sim).any())
            and kda_o_rel < 5e-4
            and kda_p_rel < 5e-4
            and dsa_o_rel < 3e-3
            and dsa_lse_rel < 1e-3
            and dsa_idx_rel < 1e-3
        )
        all_pass = all_pass and ok
        row = {
            "B": B,
            "Q": Q,
            "T": B * Q,
            "mode": "simulate",
            "kda_o_rel_l2": round(kda_o_rel, 6),
            "kda_pool_rel_l2": round(kda_p_rel, 6),
            "dsa_o_rel_l2": round(dsa_o_rel, 6),
            "dsa_lse_rel_l2": round(dsa_lse_rel, 6),
            "dsa_idx_rel_l2": round(dsa_idx_rel, 6),
            "status": "pass" if ok else "parity_failed",
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    summary = {"mode": "simulate", "all_pass": all_pass, "rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all_pass else 1


def _world_worker(local_rank: int, world: int, port: int, args: argparse.Namespace, out_dir: Path) -> None:
    tmp_r = out_dir / f"tmp_r{local_rank}"
    lnl_r = out_dir / f"lnl_cache_r{local_rank}"
    tmp_r.mkdir(parents=True, exist_ok=True)
    lnl_r.mkdir(parents=True, exist_ok=True)
    prepop = os.environ.get("COVEX_PREPOPULATED_CACHE_DIR", "").strip()
    if prepop and Path(prepop).is_dir() and not (lnl_r / "neuron").exists():
        src_neuron = Path(prepop) / "neuron"
        if src_neuron.is_dir():
            shutil.copytree(src_neuron, lnl_r / "neuron", dirs_exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_r)
    os.environ["TRNRT_NUMA_PIN_OPTIONAL"] = "1"
    os.environ.setdefault("TRNRT_DMA_HW", "1")
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
    os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(lnl_r)

    from trnrt import platform
    from trnrt.engine import tp

    if world >= 2:
        tp.neuron_env(local_rank, port, core_base=0, world=world if local_rank == 0 else None)
        tp.init_rank(local_rank, world, port)
    else:
        os.environ.setdefault("NEURON_RT_VISIBLE_CORES", "0")
    platform.configure_runtime_env()
    import libtorch_neuronx_lite  # noqa: F401 - registers "neuron" device & backend

    import torch.distributed as dist
    import torch.distributed._functional_collectives as funcol
    from trnrt.compile import cache as CC
    from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args
    from trnrt.kernels import dsa_index as DI
    from trnrt.kernels import dsa_slots_c as DSC
    from trnrt.kernels import dsa_verify_union_q3 as DVU
    from trnrt.kernels import kda_verify_q3 as KVQ
    from trnrt.models.linear_attn import _write_rows, verify_scan

    dev = torch.device("neuron:0")
    cc_r = Path(CC.local_root())
    pg_world = dist.group.WORLD if world >= 2 else None

    b_list = _parse_int_list(args.B) if args.B else [8, 16, 24, 32]
    Q = int(args.Q)
    nv = 2
    H_model = 4096

    # CP=8 group structure on world=32 (or world=1 single-rank mode), created in identical order on all ranks
    A = 8 if (world >= 8 and world % 8 == 0) else world
    cp_grp_idx = local_rank // A
    if world >= 2 and A > 1:
        cp_groups = [dist.new_group(list(range(g * A, (g + 1) * A))) for g in range(world // A)]
        cp_pg = cp_groups[cp_grp_idx]
    else:
        cp_pg = pg_world
    cp_onehot = (torch.arange(A) == (local_rank % A)).to(torch.float32).view(A, 1, 1).to(dev)
    nh_rank = 64 // max(world, 1) if world >= 2 else 2
    H_q = A * nh_rank  # 16 query heads per CP group on world=32
    R_lat = 512
    dv = 256
    Hi_idx = 32
    Dk_idx = 128
    NG_pages = 2
    PPP = 8
    N_pages = 512
    N_pools_cache = N_pages * PPP  # 4096 local pools (= 16K local tokens = 128K global context across CP=8!)
    NS_slots = 640                 # 5 x 128 slots matching mla.py / dsa_decode.NCH * 128
    scale = Dk_idx**-0.5

    g_w = torch.Generator(device="cpu").manual_seed(4100 + local_rank)
    w_uv_d = (torch.randn((nh_rank, dv, R_lat), generator=g_w, dtype=torch.bfloat16) * 0.08).to(dev)
    w_o_d = (torch.randn((H_model, nh_rank * dv), generator=g_w, dtype=torch.bfloat16) * 0.08).to(dev)
    pkc_d = (torch.randn((N_pages, PPP * Dk_idx), generator=g_w, dtype=torch.bfloat16) * 0.25).to(dev)
    kc_cpu, kc_fp8_cpu = None, None
    _, kc_fp8_cpu, _, _ = _make_dsa_test_inputs(2, Q, H_q, R_lat, N_pools_cache, 128, seed=4200 + local_rank)
    kc_d = kc_fp8_cpu.to(dev)
    del kc_cpu

    rank_rows = []
    neff_manifest: list[dict[str, Any]] = []

    def _record_manifest(res: dict[str, Any] | None) -> None:
        if local_rank == 0 and res is not None:
            neff_manifest.append({"arm": res["arm"], "neff_path": res["neff_path"], "neff_bytes": res["neff_bytes"]})

    def _flush() -> None:
        (out_dir / f"rank_{local_rank}.json").write_text(json.dumps({"rows": rank_rows}, indent=2) + "\n")
        if local_rank == 0:
            (out_dir / "neff_manifest.json").write_text(json.dumps(neff_manifest, indent=2) + "\n")

    for B in b_list:
        T = B * Q
        row_rec: dict[str, Any] = {
            "B": B,
            "Q": Q,
            "T": T,
            "kda_ungrouped": None,
            "kda_verify_q3": None,
            "kda_o_rel_l2": None,
            "kda_pool_rel_l2": None,
            "kda_nan": False,
            "dsa_ungrouped": None,
            "dsa_ungrouped_3B_kernel_only": None,
            "dsa_union_q3": None,
            "dsa_union_q3_kernel_only": None,
            "dsa_rel_l2": None,
            "dsa_nan": False,
        }
        rank_rows.append(row_rec)
        # --- 1. KDA Speculative Verify: Ungrouped verify_scan vs kda_verify_q3 ---
        g_kda = torch.Generator(device="cpu").manual_seed(5000 + B * 100 + local_rank)
        R_pool = B * (1 + Q) + 8
        pool_base_cpu = torch.randn((R_pool, nv, 128, 128), generator=g_kda, dtype=torch.float32) * 0.12
        pool_ung_d = pool_base_cpu.clone().to(dev)
        pool_q3_d = pool_base_cpu.clone().to(dev)

        state_slot_cpu = torch.arange(B * (1 + Q), dtype=torch.int64).view(B, 1 + Q)
        keep_cpu = torch.ones((B,), dtype=torch.bool)
        state_slot_d = state_slot_cpu.to(dev)
        keep_d = keep_cpu.to(dev)

        q_cpu = torch.nn.functional.normalize(torch.randn((B, Q, nv, 128), generator=g_kda, dtype=torch.float32), dim=-1) * (128**-0.5)
        k_cpu = torch.nn.functional.normalize(torch.randn((B, Q, nv, 128), generator=g_kda, dtype=torch.float32), dim=-1)
        v_cpu = torch.randn((B, Q, nv, 128), generator=g_kda, dtype=torch.float32) * 0.4
        g_cpu = -torch.sigmoid(torch.randn((B, Q, nv, 128), generator=g_kda, dtype=torch.float32)) * 2.0
        b_cpu = torch.sigmoid(torch.randn((B, Q, nv), generator=g_kda, dtype=torch.float32))

        q_d, k_d, v_d, g_d, b_d = q_cpu.to(dev), k_cpu.to(dev), v_cpu.to(dev), g_cpu.to(dev), b_cpu.to(dev)

        def kda_ungrouped_fn(pool_, ss_, kp_, q_, k_, v_, g_, bt_):
            rd = ss_[:, 0]
            wr = ss_[:, 1:].reshape(B * Q)
            S = torch.where(kp_.view(B, 1, 1, 1), pool_[rd], torch.zeros_like(pool_[rd]))
            o_, st_ = verify_scan(q_, k_, v_, g_, bt_, S)
            _write_rows(pool_, wr, st_.reshape(B * Q, nv, 128, 128))
            return o_

        def kda_q3_fn(pool_, ss_, kp_, q_, k_, v_, g_, bt_):
            return KVQ.verify_step(pool_, ss_, kp_, q_, k_, v_, g_, bt_, simulate=False)

        kda_ung_comp = torch.compile(
            kda_ungrouped_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        kda_q3_comp = torch.compile(
            kda_q3_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )

        kda_ung_res, kda_ung_out = _time_arm(
            f"kda_ungrouped_B{B}", kda_ung_comp,
            (pool_ung_d, state_slot_d, keep_d, q_d, k_d, v_d, g_d, b_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )
        kda_q3_res, kda_q3_out = _time_arm(
            f"kda_verify_q3_B{B}", kda_q3_comp,
            (pool_q3_d, state_slot_d, keep_d, q_d, k_d, v_d, g_d, b_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )

        # Compute exact single-step parity on fresh pools so multi-iteration in-place state drift doesn't skew check
        pool_chk_ung = pool_base_cpu.clone().to(dev)
        pool_chk_q3 = pool_base_cpu.clone().to(dev)
        with torch.no_grad():
            o_chk_ung = kda_ung_comp(pool_chk_ung, state_slot_d, keep_d, q_d, k_d, v_d, g_d, b_d).cpu()
            o_chk_q3 = kda_q3_comp(pool_chk_q3, state_slot_d, keep_d, q_d, k_d, v_d, g_d, b_d).cpu()
        kda_o_rel = _rel_l2(o_chk_ung, o_chk_q3)
        kda_pool_rel = _rel_l2(pool_chk_ung.cpu(), pool_chk_q3.cpu())
        kda_nan = bool(torch.isnan(o_chk_q3).any() or torch.isnan(pool_chk_q3.cpu()).any())
        row_rec["kda_ungrouped"] = kda_ung_res
        row_rec["kda_verify_q3"] = kda_q3_res
        row_rec["kda_o_rel_l2"] = round(kda_o_rel, 6)
        row_rec["kda_pool_rel_l2"] = round(kda_pool_rel, 6)
        row_rec["kda_nan"] = kda_nan
        _record_manifest(kda_ung_res)
        _record_manifest(kda_q3_res)
        _flush()

        # --- 2. DSA Speculative Verify: Apples-to-apples NS=640 Ungrouped 3B vs Q=3 Exact-Union Shared-KV ---
        q_lat_cpu, _, sel_rows_640, sel_bias_640 = _make_dsa_test_inputs(
            B, Q, H_q, R_lat, N_pools_cache, NS_slots, seed=6000 + B * 100 + local_rank
        )
        srows_640_d = sel_rows_640.reshape(T, NS_slots).to(dev)
        sbias_640_d = sel_bias_640.reshape(T, NS_slots, 4).to(dev)
        q_lat_d = q_lat_cpu.reshape(T, H_q, R_lat).to(dev)

        g_ix = torch.Generator(device="cpu").manual_seed(7000 + B * 100 + local_rank)
        q_idx_cpu = (torch.randn((B, Q, Hi_idx, Dk_idx), generator=g_ix, dtype=torch.bfloat16) * 0.25).contiguous()
        w_idx_cpu = (torch.rand((B, Q, Hi_idx), generator=g_ix, dtype=torch.float32) * scale).contiguous()
        ppg_seq_cpu = torch.randint(0, N_pages, (128, B, NG_pages), generator=g_ix, dtype=torch.int32)
        ppg_3b_cpu = ppg_seq_cpu.unsqueeze(2).expand(128, B, Q, NG_pages).reshape(128, T, NG_pages).contiguous()
        cand_cpu = torch.zeros((B, Q, 128 * NG_pages * PPP), dtype=torch.float32)

        q_idx_3b_d = q_idx_cpu.reshape(T, Hi_idx, Dk_idx).to(dev)
        w_idx_3b_d = w_idx_cpu.reshape(T, Hi_idx).to(dev)
        ppg_3b_d = ppg_3b_cpu.to(dev)
        cand_3b_d = cand_cpu.reshape(T, -1).to(dev)

        q_idx_q3_d = q_idx_cpu.to(dev)
        w_idx_q3_d = w_idx_cpu.to(dev)
        ppg_seq_d = ppg_seq_cpu.to(dev)
        cand_q3_d = cand_cpu.to(dev)

        def _cp_tail(o_r, lse_r):
            if A > 1:
                # Zero-padded group all-reduce (`mla.py:_cp_gather` pattern: avoids LNL all_gather reload issue)
                lse_full = lse_r.float().unsqueeze(0) * cp_onehot
                lse_all = funcol.all_reduce(lse_full.contiguous(), "sum", cp_pg)
                LSE = torch.logsumexp(lse_all, dim=0)
                part = o_r * torch.exp(lse_r - LSE).unsqueeze(-1)
                part = part.view(T, A, nh_rank, R_lat).permute(1, 0, 2, 3).reshape(A * T, nh_rank, R_lat).contiguous()
                o_loc = funcol.reduce_scatter_tensor(part, "sum", 0, cp_pg)
            else:
                o_loc = o_r[:, :nh_rank, :]
            out_v = torch.einsum("thr,hvr->thv", o_loc.to(torch.bfloat16), w_uv_d).reshape(T, nh_rank * dv)
            proj = torch.nn.functional.linear(out_v, w_o_d)
            return funcol.all_reduce(proj, "sum", pg_world) if world >= 2 else proj

        def dsa_ungrouped_fn(qi_, wi_, pkc_, ppg_, cd_, ql_, kc_, sr_, sb_):
            # Match served `mla.py` `CP_INDEX_ROWS = 8` chunking so baseline avoids the >=16-row XLA transpose cliff.
            sc_ = torch.cat(
                [DI.scores(qi_[i : i + 8], wi_[i : i + 8], pkc_, ppg_[:, i : i + 8, :].contiguous(), cd_[i : i + 8]) for i in range(0, T, 8)],
                dim=0,
            )
            o_r, lse_r = DSC.attend(ql_, kc_, sr_, sb_, scale, lse=True)
            # Keep indexer scores live in graph without altering attention output
            z_ = sc_.amax(dim=-1, keepdim=True) * 0.0
            return _cp_tail(o_r, lse_r) + z_.to(torch.bfloat16)

        def dsa_union_q3_fn(qi_, wi_, pkc_, ppg_, cd_, ql_, kc_, sr_, sb_):
            sc_ = DVU.run_dsa_index_q3(qi_, wi_, pkc_, ppg_, cd_, simulate=False)
            o_r, lse_r = DVU.attend_verify_union(
                ql_, kc_, sr_, sb_, scale, B=B, Q=Q, K_union=128, fallback_K_union=384, lse=True, simulate=False
            )
            z_ = sc_.reshape(T, -1).amax(dim=-1, keepdim=True) * 0.0
            return _cp_tail(o_r, lse_r) + z_.to(torch.bfloat16)

        dsa_ung_comp = torch.compile(
            dsa_ungrouped_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        dsa_q3_comp = torch.compile(
            dsa_union_q3_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )

        dsa_ung_res, dsa_ung_out = _time_arm(
            f"dsa_ungrouped_3B_B{B}", dsa_ung_comp,
            (q_idx_3b_d, w_idx_3b_d, pkc_d, ppg_3b_d, cand_3b_d, q_lat_d, kc_d, srows_640_d, sbias_640_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )
        dsa_q3_res, dsa_q3_out = _time_arm(
            f"dsa_union_q3_B{B}", dsa_q3_comp,
            (q_idx_q3_d, w_idx_q3_d, pkc_d, ppg_seq_d, cand_q3_d, q_lat_d, kc_d, srows_640_d, sbias_640_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )

        # Isolated non-collective `dsa_ungrouped_3B_kernel_only` & `dsa_union_q3_kernel_only` arms
        # so single-core `neuron-explorer capture` can replay both baseline and COVEX head-to-head without collectives.
        def dsa_ung_kern_only_fn(qi_, wi_, pkc_, ppg_, cd_, ql_, kc_, sr_, sb_):
            sc_ = torch.cat(
                [DI.scores(qi_[i : i + 8], wi_[i : i + 8], pkc_, ppg_[:, i : i + 8, :].contiguous(), cd_[i : i + 8]) for i in range(0, T, 8)],
                dim=0,
            )
            o_r, lse_r = DSC.attend(ql_, kc_, sr_, sb_, scale, lse=True)
            z_ = sc_.amax(dim=-1, keepdim=True) * 0.0
            return o_r + z_.unsqueeze(-1), lse_r

        def dsa_union_kern_only_fn(qi_, wi_, pkc_, ppg_, cd_, ql_, kc_, sr_, sb_):
            sc_ = DVU.run_dsa_index_q3(qi_, wi_, pkc_, ppg_, cd_, simulate=False)
            o_r, lse_r = DVU.attend_verify_union(
                ql_, kc_, sr_, sb_, scale, B=B, Q=Q, K_union=128, fallback_K_union=384, lse=True, simulate=False
            )
            z_ = sc_.reshape(T, -1).amax(dim=-1, keepdim=True) * 0.0
            return o_r + z_.unsqueeze(-1), lse_r

        dsa_ung_kern_comp = torch.compile(
            dsa_ung_kern_only_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        dsa_ung_kern_res, _ = _time_arm(
            f"dsa_ungrouped_3B_kernel_only_B{B}", dsa_ung_kern_comp,
            (q_idx_3b_d, w_idx_3b_d, pkc_d, ppg_3b_d, cand_3b_d, q_lat_d, kc_d, srows_640_d, sbias_640_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )

        dsa_kern_comp = torch.compile(
            dsa_union_kern_only_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        dsa_kern_res, _ = _time_arm(
            f"dsa_union_q3_kernel_only_B{B}", dsa_kern_comp,
            (q_idx_q3_d, w_idx_q3_d, pkc_d, ppg_seq_d, cand_q3_d, q_lat_d, kc_d, srows_640_d, sbias_640_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )

        dsa_ung_cpu = dsa_ung_out.cpu()
        dsa_q3_cpu = dsa_q3_out.cpu()
        dsa_rel = _rel_l2(dsa_ung_cpu, dsa_q3_cpu)
        dsa_nan = bool(torch.isnan(dsa_q3_cpu).any())
        row_rec["dsa_ungrouped"] = dsa_ung_res
        row_rec["dsa_ungrouped_3B_kernel_only"] = dsa_ung_kern_res
        row_rec["dsa_union_q3"] = dsa_q3_res
        row_rec["dsa_union_q3_kernel_only"] = dsa_kern_res
        row_rec["dsa_rel_l2"] = round(dsa_rel, 6)
        row_rec["dsa_nan"] = dsa_nan
        for res in (dsa_ung_res, dsa_ung_kern_res, dsa_q3_res, dsa_kern_res):
            _record_manifest(res)
        _flush()

    if world >= 2:
        dist.destroy_process_group()


def _run_device(args: argparse.Namespace, out_dir: Path) -> int:
    import torch.multiprocessing as mp
    from trnrt.engine import tp

    world = int(args.world)
    port = tp.free_port(core_base=0) if world >= 2 else 0
    if world >= 2:
        mp.start_processes(_world_worker, args=(world, port, args, out_dir), nprocs=world, join=True, start_method="spawn")
    else:
        _world_worker(0, 1, 0, args, out_dir)

    per_rank = [json.loads((out_dir / f"rank_{r}.json").read_text()) for r in range(world)]
    rows = []
    for idx in range(len(per_rank[0]["rows"])):
        r0 = per_rank[0]["rows"][idx]
        kda_ung_crit = max(float(per_rank[r]["rows"][idx]["kda_ungrouped"]["median_us"]) for r in range(world))
        kda_q3_crit = max(float(per_rank[r]["rows"][idx]["kda_verify_q3"]["median_us"]) for r in range(world))
        dsa_ung_crit = max(float(per_rank[r]["rows"][idx]["dsa_ungrouped"]["median_us"]) for r in range(world))
        dsa_ung_kern_crit = max(
            float(per_rank[r]["rows"][idx]["dsa_ungrouped_3B_kernel_only"]["median_us"]) for r in range(world)
        )
        dsa_q3_crit = max(float(per_rank[r]["rows"][idx]["dsa_union_q3"]["median_us"]) for r in range(world))
        dsa_kern_crit = max(float(per_rank[r]["rows"][idx]["dsa_union_q3_kernel_only"]["median_us"]) for r in range(world))

        max_kda_rel = max(float(per_rank[r]["rows"][idx]["kda_o_rel_l2"]) for r in range(world))
        max_pool_rel = max(float(per_rank[r]["rows"][idx]["kda_pool_rel_l2"]) for r in range(world))
        max_dsa_rel = max(float(per_rank[r]["rows"][idx]["dsa_rel_l2"]) for r in range(world))
        any_nan = any(
            per_rank[r]["rows"][idx]["kda_nan"] or per_rank[r]["rows"][idx]["dsa_nan"] for r in range(world)
        )

        rows.append({
            "B": r0["B"],
            "Q": r0["Q"],
            "T": r0["T"],
            "kda_ungrouped_critical_us": round(kda_ung_crit, 3),
            "kda_verify_q3_critical_us": round(kda_q3_crit, 3),
            "speedup_kda_verify_q3": round(kda_ung_crit / kda_q3_crit, 4),
            "max_kda_o_rel_l2": round(max_kda_rel, 6),
            "max_kda_pool_rel_l2": round(max_pool_rel, 6),
            "dsa_ungrouped_critical_us": round(dsa_ung_crit, 3),
            "dsa_ungrouped_kernel_only_critical_us": round(dsa_ung_kern_crit, 3),
            "dsa_union_q3_critical_us": round(dsa_q3_crit, 3),
            "dsa_union_q3_kernel_only_critical_us": round(dsa_kern_crit, 3),
            "dsa_union_q3_cp_plus_proj_ar_us": round(dsa_q3_crit - dsa_kern_crit, 3),
            "speedup_dsa_union_q3": round(dsa_ung_crit / dsa_q3_crit, 4),
            "speedup_dsa_union_q3_kernel_only": round(dsa_ung_kern_crit / dsa_kern_crit, 4),
            "max_dsa_rel_l2": round(max_dsa_rel, 6),
            "any_nan": any_nan,
            "parity_pass": (not any_nan) and max_kda_rel < 0.005 and max_pool_rel < 0.005 and max_dsa_rel < 0.015,
        })

    parity_all_pass = all(r["parity_pass"] for r in rows)
    hi_b = [r for r in rows if r["B"] >= 16]
    dsa_speed_pass = bool(hi_b) and all(r["speedup_dsa_union_q3"] >= 1.9 for r in hi_b)
    gate_pass = bool(parity_all_pass and dsa_speed_pass)

    summary = {
        "mode": "device",
        "world": world,
        "parity_all_pass": parity_all_pass,
        "dsa_speed_pass_b16_32": dsa_speed_pass,
        "gate_pass": gate_pass,
        "thresholds": {"dsa_speedup_b16_32_min": 1.9, "kda_rel_l2_max": 0.005, "dsa_rel_l2_max": 0.015},
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if gate_pass else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=["simulate", "device"], default="simulate")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--B", default="")
    parser.add_argument("--Q", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--out", default="/tmp/gate_b_verify_q3")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "simulate":
        return _run_simulate(args, out_dir)

    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("TRNRT_DMA_HW", "1")
    return _run_device(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
