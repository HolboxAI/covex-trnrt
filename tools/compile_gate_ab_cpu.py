#!/usr/bin/env python3
"""Offline x86 CPU bisect + full Gate A/B FX->HLO lowering and `.neff` compiler (no Trainium hardware required).

Isolates `xla/shape.h:848` (`Check failed: buffer != nullptr`) in `build_active_slots` / `moe_ep_fp8` and
verifies 100% FX->HLO + `neuronx-cc` `.neff` compilation for all Gate A (decode + 4K prefill) and Gate B
(`Hi_idx=32`, `NS=640`) graphs on a cheap x86 CPU host before spinning up `trn2.48xlarge`.

Each case executes in an isolated subprocess so a C++ `SIGABRT` never aborts remaining cases, saving
captured `fxgraph.txt`, `graph.hlo`, `compile.log`, and `.neff` sizes into `--out`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


BISECT_CASES = [
    "bisect_ep_kernel_only_T48",
    "bisect_ep_prefill_kernel_only_T4096",
    "bisect_slots_int_nocompact",
    "bisect_slots_0d_nocompact",
    "bisect_slots_1d_nocompact",
    "bisect_slots_int_compact",
    "bisect_slots_2d_topk_compact",
    "bisect_ep_full_T48",
    "bisect_ep_prefill_full_T4096",
]

DECODE_TS = [12, 24, 32, 48, 72, 96]
VERIFY_BS = [8, 16, 24, 32]

GATE_CASES = (
    [f"tp32_pb_T{T}" for T in DECODE_TS]
    + ["tp32_pb_kernel_only_T48", "tp32_pb_kernel_only_T96"]
    + [f"ep8_tp4_kernel_only_T{T}" for T in DECODE_TS]
    + [f"ep8_tp4_skip_T{T}" for T in DECODE_TS]
    + [
        "prefill_tp32_tsb_T4096",
        "prefill_tp32_tsb_kernel_only_T4096",
        "prefill_ep8_tp4_kernel_only_T4096",
        "prefill_ep8_tp4_T4096",
    ]
    + [f"kda_ungrouped_B{B}" for B in VERIFY_BS]
    + [f"kda_verify_q3_B{B}" for B in VERIFY_BS]
    + [f"dsa_ungrouped_3B_B{B}" for B in VERIFY_BS]
    + ["dsa_ungrouped_3B_kernel_only_B16"]
    + [f"dsa_union_q3_B{B}" for B in VERIFY_BS]
    + ["dsa_union_q3_kernel_only_B16"]
)


def _all_cases_for_phase(phase: str) -> list[str]:
    if phase == "bisect":
        return list(BISECT_CASES)
    if phase == "gates":
        return list(GATE_CASES)
    if phase == "all":
        return list(BISECT_CASES) + list(GATE_CASES)
    raise ValueError(f"unknown phase: {phase}")


def _to_meta(t):
    import torch

    return torch.empty(t.shape, dtype=t.dtype, device="meta")


def _run_single_case(case_name: str, cache_dir: Path, out_dir: Path, compile_neff: bool) -> dict[str, Any]:
    """Execute one FX->HLO capture (and optional neuronx-cc compile) in the current clean process."""
    from trnrt.compile import capture as CAP

    CAP.configure_env("trn2", cache_root=str(cache_dir))
    CAP.init_fake_world(rank=0, world=32)

    from trnrt import platform

    platform.configure_runtime_env()

    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as funcol
    import libtorch_neuronx_lite  # noqa: F401 - registers passes/collectives on meta

    from trnrt.engine.model_runner import neuronx_cc_args
    from trnrt.kernels import dsa_index as DI
    from trnrt.kernels import dsa_slots_c as DSC
    from trnrt.kernels import dsa_verify_union_q3 as DVU
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import kda_verify_q3 as KVQ
    from trnrt.kernels import mhc_mix as MM
    from trnrt.kernels import mhc_pre as MP
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import moe_ep_fp8 as EP
    from trnrt.kernels import moe_prefill as MP_PF
    from trnrt.kernels import moe_prefill_mdr as MDR
    from trnrt.kernels import moe_prefill_tsb as TSB
    from trnrt.kernels import shell as SH
    from trnrt.models.decoder import rms_norm
    from trnrt.models.linear_attn import _write_rows, verify_scan

    dev = torch.device("meta")
    pg = dist.group.WORLD
    opts = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
    backend = CAP.backend()

    H = 4096
    E_total = 288
    Is_tp = 64
    E_loc_8 = 36

    # Shared meta weights for EP=8xTP=4 (rank 0, npg=2 -> M=2, C=32 -> wg/wu/wd [36,128,16384], scales [36,128,128])
    def _ep8_meta_pk():
        return {
            "wg": torch.empty((E_loc_8, 128, 16384), dtype=torch.uint8, device=dev),
            "wu": torch.empty((E_loc_8, 128, 16384), dtype=torch.uint8, device=dev),
            "wd": torch.empty((E_loc_8, 128, 16384), dtype=torch.uint8, device=dev),
            "sg": torch.empty((E_loc_8, 128, 128), dtype=torch.float32, device=dev),
            "su": torch.empty((E_loc_8, 128, 128), dtype=torch.float32, device=dev),
            "sd": torch.empty((E_loc_8, 128, 128), dtype=torch.float32, device=dev),
        }

    def _ep8_shared_meta_inputs(T: int):
        hc = 4
        return (
            torch.empty((T, hc * H), dtype=torch.bfloat16, device=dev),
            torch.empty((T, hc), dtype=torch.float32, device=dev),
            torch.empty((T, hc, hc), dtype=torch.float32, device=dev),
            torch.empty((T, H), dtype=torch.bfloat16, device=dev),
            torch.empty((2 * hc + hc * hc, hc * H), dtype=torch.bfloat16, device=dev),
            torch.empty((2 * hc + hc * hc,), dtype=torch.float32, device=dev),
            torch.empty((3,), dtype=torch.float32, device=dev),
            torch.empty((H,), dtype=torch.bfloat16, device=dev),
            torch.empty((E_total, H), dtype=torch.bfloat16, device=dev),
            torch.empty((E_total,), dtype=torch.float32, device=dev),
            torch.empty((2 * Is_tp, H), dtype=torch.bfloat16, device=dev),
            torch.empty((H, Is_tp), dtype=torch.bfloat16, device=dev),
        )

    def _tp32_pb_meta_inputs(T: int):
        from tools.bench_gate_a_world32_trn2 import _build_shared_ffn_inputs, _make_expert_block_slice

        tp_wgu, tp_sgu, tp_wdn, tp_sdn = _make_expert_block_slice(0, E_total, H, 0, Is_tp)
        tp_in, pb_kw, _, w_blob = _build_shared_ffn_inputs(
            T, H, E_total, Is_tp, 0, tp_wgu, tp_sgu, tp_wdn, tp_sdn, seed=2000 + T, dev="cpu"
        )
        return tuple(_to_meta(t) for t in tp_in), pb_kw, w_blob

    fn = None
    inputs: tuple = ()

    if case_name == "bisect_ep_kernel_only_T48":
        T = 48
        pk = _ep8_meta_pk()
        inputs = (
            torch.empty((T, H), dtype=torch.bfloat16, device=dev),
            torch.empty((E_loc_8,), dtype=torch.int32, device=dev),
            torch.empty((E_loc_8, T), dtype=torch.bfloat16, device=dev),
            pk["wg"], pk["wu"], pk["wd"], pk["sg"], pk["su"], pk["sd"],
        )

        def fn(x_, se_, sw_, wg_, wu_, wd_, sg_, su_, sd_):
            return EP.run_ep_fp8(
                x_, se_, sw_, {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_},
                limit=10.0, skip_mode=1, simulate=False, grid=2,
            )

    elif case_name == "bisect_ep_prefill_kernel_only_T4096":
        Tp = 4096
        pf_max_blk = min(E_loc_8 * ((Tp + 127) // 128), ((Tp * 8 + 127) // 128) + E_loc_8)
        NB_p = ((pf_max_blk + 3) // 4) * 4
        pk = _ep8_meta_pk()
        inputs = (
            torch.empty((Tp, H), dtype=torch.bfloat16, device=dev),
            torch.empty((NB_p,), dtype=torch.int32, device=dev),
            torch.empty((NB_p,), dtype=torch.int32, device=dev),
            torch.empty((NB_p, 128), dtype=torch.int32, device=dev),
            torch.empty((NB_p, 128), dtype=torch.bfloat16, device=dev),
            pk["wg"], pk["wu"], pk["wd"], pk["sg"], pk["su"], pk["sd"],
        )

        def fn(x_, be_, ble_, bt_, bw_, wg_, wu_, wd_, sg_, su_, sd_):
            return EP._call_nki(
                EP.moe_ep_fp8_prefill_kernel,
                2,
                False,
                x=x_.contiguous(),
                blk_e=be_,
                blk_load_e=ble_,
                blk_tok=bt_,
                blk_w=bw_,
                wg=wg_,
                wu=wu_,
                wd=wd_,
                sg=sg_,
                su=su_,
                sd=sd_,
                limit=10.0,
                rev=int(EP.REV),
            )

    elif case_name == "bisect_slots_int_nocompact":
        inputs = (
            torch.empty((48, 8), dtype=torch.int64, device=dev),
            torch.empty((48, 8), dtype=torch.bfloat16, device=dev),
        )

        def fn(ti_, tv_):
            return EP.build_active_slots(ti_, tv_, 0, E_loc_8, compact=False)

    elif case_name == "bisect_slots_0d_nocompact":
        inputs = (
            torch.empty((48, 8), dtype=torch.int64, device=dev),
            torch.empty((48, 8), dtype=torch.bfloat16, device=dev),
            torch.empty((), dtype=torch.int64, device=dev),
        )

        def fn(ti_, tv_, est_):
            base = est_.to(device=ti_.device, dtype=ti_.dtype).reshape(())
            local_ids = base + torch.arange(E_loc_8, device=ti_.device, dtype=ti_.dtype)
            matches = ti_.unsqueeze(0) == local_ids[:, None, None]
            mask_w = (matches.to(torch.float32) * tv_.to(torch.float32).unsqueeze(0)).sum(dim=-1).to(torch.bfloat16)
            has_tok = mask_w.abs().sum(dim=-1) > 0
            ids_i32 = torch.arange(E_loc_8, device=ti_.device, dtype=torch.int32)
            oob_i32 = torch.full((E_loc_8,), E_loc_8, device=ti_.device, dtype=torch.int32)
            return torch.where(has_tok, ids_i32, oob_i32).contiguous(), mask_w.contiguous()

    elif case_name == "bisect_slots_1d_nocompact":
        inputs = (
            torch.empty((48, 8), dtype=torch.int64, device=dev),
            torch.empty((48, 8), dtype=torch.bfloat16, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
        )

        def fn(ti_, tv_, est_):
            return EP.build_active_slots(ti_, tv_, est_, E_loc_8, compact=False)

    elif case_name == "bisect_slots_int_compact":
        inputs = (
            torch.empty((48, 8), dtype=torch.int64, device=dev),
            torch.empty((48, 8), dtype=torch.bfloat16, device=dev),
        )

        def fn(ti_, tv_):
            return EP.build_active_slots(ti_, tv_, 0, E_loc_8, compact=True)

    elif case_name == "bisect_slots_2d_topk_compact":
        inputs = (
            torch.empty((48, 8), dtype=torch.int64, device=dev),
            torch.empty((48, 8), dtype=torch.bfloat16, device=dev),
        )

        def fn(ti_, tv_):
            local_ids = torch.arange(E_loc_8, device=ti_.device, dtype=ti_.dtype)
            matches = ti_.unsqueeze(0) == local_ids[:, None, None]
            mask_w = (matches.to(torch.float32) * tv_.to(torch.float32).unsqueeze(0)).sum(dim=-1).to(torch.bfloat16)
            has_tok = mask_w.abs().sum(dim=-1) > 0
            ids_i32 = torch.arange(E_loc_8, device=ti_.device, dtype=torch.int32)
            oob_i32 = torch.full((E_loc_8,), E_loc_8, device=ti_.device, dtype=torch.int32)
            slot_e = torch.where(has_tok, ids_i32, oob_i32)
            key = has_tok.to(torch.float32) * float(2 * E_loc_8) - torch.arange(E_loc_8, device=ti_.device, dtype=torch.float32)
            order = torch.topk(key.unsqueeze(0), k=E_loc_8, dim=-1, largest=True, sorted=True).indices.squeeze(0)
            return slot_e.index_select(0, order).contiguous(), mask_w.index_select(0, order).contiguous()

    elif case_name == "bisect_ep_full_T48":
        case_name = "ep8_tp4_skip_T48"

    elif case_name == "bisect_ep_prefill_full_T4096":
        case_name = "prefill_ep8_tp4_T4096"

    if fn is None:
        if case_name.startswith("tp32_pb_kernel_only_T") or case_name.startswith("tp32_pb_T"):
            kern_only = case_name.startswith("tp32_pb_kernel_only_T")
            T = int(case_name.rsplit("T", 1)[1])
            if T <= 64:
                inputs, pb_kw, _ = _tp32_pb_meta_inputs(T)

                def fn(s_, p0_, p1_, p2_, fn_, ba_, sc_, pn_, bb_, bf_, wb_):
                    b = {"fn": fn_, "base": ba_, "scale": sc_, "post_norm": pn_, torch.bfloat16: bb_, torch.float32: bf_}
                    Sn, post_f, comb_f, rp, sp = FH.run(s_.view(T, 4, H), (p0_, p1_, p2_), b, wb_, grid=2, **pb_kw)
                    y = SH.add_partials(rp, torch.bfloat16) + SH.add_partials(sp, torch.bfloat16)
                    return y if kern_only else funcol.all_reduce(y, "sum", pg)
            else:
                _, _, w_blob = _tp32_pb_meta_inputs(24)
                if kern_only:
                    inputs = (
                        torch.empty((T, H), dtype=torch.bfloat16, device=dev),
                        torch.empty((T, 8), dtype=torch.bfloat16, device=dev),
                        torch.empty((T, 8), dtype=torch.int32, device=dev),
                        _to_meta(w_blob),
                    )

                    def fn(x_, tv_, ti_, wb_):
                        return mdd.moe_dedupe(x_, tv_, ti_, wb_, act=mdd.ACTS["silu_clamp"], limit=10.0)
                else:
                    inputs = _ep8_shared_meta_inputs(T) + (_to_meta(w_blob),)

                    def fn(S_, p0_, p1_, y_in_, fn_, ba_, sc_, pn_, rw_, rb_, shgu_, shdn_, wb_):
                        S_mixed = MM.mix(p0_, p1_, y_in_, S_.view(T, 4, H)).view(T, 4, H)
                        x_pre, _, _ = MP.pre(S_mixed, fn_, ba_, sc_, 20, 1e-4, 1e-6)
                        xn = rms_norm(x_pre, pn_, 1e-6)
                        logits = torch.nn.functional.linear(xn, rw_)
                        scores = torch.sigmoid(logits.float())
                        _, topi = torch.topk(scores + rb_, 8, dim=-1)
                        sel_s = scores.gather(-1, topi)
                        topv = ((sel_s / (sel_s.sum(-1, keepdim=True) + 1e-20)) * 2.5).to(torch.bfloat16)
                        routed = mdd.moe_dedupe(xn, topv, topi, wb_, act=mdd.ACTS["silu_clamp"], limit=10.0)
                        gu = torch.nn.functional.linear(xn, shgu_)
                        g_s, u_s = gu[..., :Is_tp], gu[..., Is_tp:]
                        sh_y = torch.nn.functional.linear(torch.nn.functional.silu(g_s.clamp(max=10.0)) * u_s.clamp(-10.0, 10.0), shdn_)
                        return funcol.all_reduce(routed + sh_y, "sum", pg)

        elif case_name.startswith("ep8_tp4_kernel_only_T"):
            T = int(case_name.rsplit("T", 1)[1])
            pk = _ep8_meta_pk()
            inputs = (
                torch.empty((T, H), dtype=torch.bfloat16, device=dev),
                torch.empty((E_loc_8,), dtype=torch.int32, device=dev),
                torch.empty((E_loc_8, T), dtype=torch.bfloat16, device=dev),
                pk["wg"], pk["wu"], pk["wd"], pk["sg"], pk["su"], pk["sd"],
            )

            def fn(x_, se_, sw_, wg_, wu_, wd_, sg_, su_, sd_):
                return EP.run_ep_fp8(
                    x_, se_, sw_, {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_},
                    limit=10.0, skip_mode=1, simulate=False, grid=2,
                )

        elif case_name.startswith("ep8_tp4_skip_T"):
            T = int(case_name.rsplit("T", 1)[1])
            pk = _ep8_meta_pk()
            inputs = _ep8_shared_meta_inputs(T) + (
                torch.empty((1,), dtype=torch.int64, device=dev),
                pk["wg"], pk["wu"], pk["wd"], pk["sg"], pk["su"], pk["sd"],
            )

            def fn(S_, p0_, p1_, y_in_, fn_, ba_, sc_, pn_, rw_, rb_, shgu_, shdn_, est_, wg_, wu_, wd_, sg_, su_, sd_):
                S_mixed = MM.mix(p0_, p1_, y_in_, S_.view(T, 4, H)).view(T, 4, H)
                x_pre, _, _ = MP.pre(S_mixed, fn_, ba_, sc_, 20, 1e-4, 1e-6)
                xn = rms_norm(x_pre, pn_, 1e-6)
                logits = torch.nn.functional.linear(xn, rw_)
                scores = torch.sigmoid(logits.float())
                _, topi = torch.topk(scores + rb_, 8, dim=-1)
                sel_s = scores.gather(-1, topi)
                topv = ((sel_s / (sel_s.sum(-1, keepdim=True) + 1e-20)) * 2.5).to(torch.bfloat16)
                slot_e, slot_w = EP.build_active_slots(topi, topv, est_, E_loc_8)
                pk_d = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
                routed = EP.run_ep_fp8(xn, slot_e, slot_w, pk_d, limit=10.0, skip_mode=1, simulate=False, grid=2)
                gu = torch.nn.functional.linear(xn, shgu_)
                g_s, u_s = gu[..., :Is_tp], gu[..., Is_tp:]
                sh_y = torch.nn.functional.linear(torch.nn.functional.silu(g_s.clamp(max=10.0)) * u_s.clamp(-10.0, 10.0), shdn_)
                return funcol.all_reduce(routed + sh_y, "sum", pg)

        elif case_name in ("prefill_tp32_tsb_T4096", "prefill_tp32_tsb_kernel_only_T4096"):
            Tp = 4096
            kern_only = "kernel_only" in case_name
            inputs_d, _, w_blob = _tp32_pb_meta_inputs(24)
            dsc_cpu, dfr_cpu = MP_PF.down_factors(w_blob, H, force=True)
            tab_cpu = MDR.fused_drain_table(dsc_cpu, dfr_cpu, H)
            inputs = (
                torch.empty((Tp, H), dtype=torch.bfloat16, device=dev),
                torch.empty((Tp, 8), dtype=torch.bfloat16, device=dev),
                torch.empty((Tp, 8), dtype=torch.int32, device=dev),
                inputs_d[10],
                _to_meta(dsc_cpu),
                _to_meta(tab_cpu),
            )

            def fn(x_, tv_, ti_, wb_, dsc_, tab_):
                y = TSB.moe_prefill_tsb(x_, tv_, ti_, wb_, act=1, limit=10.0, down=(dsc_, tab_))
                return y if kern_only else funcol.all_reduce(y, "sum", pg)

        elif case_name == "prefill_ep8_tp4_kernel_only_T4096":
            Tp = 4096
            pf_max_blk = min(E_loc_8 * ((Tp + 127) // 128), ((Tp * 8 + 127) // 128) + E_loc_8)
            NB_p = ((pf_max_blk + 3) // 4) * 4
            pk = _ep8_meta_pk()
            inputs = (
                torch.empty((Tp, H), dtype=torch.bfloat16, device=dev),
                torch.empty((NB_p,), dtype=torch.int32, device=dev),
                torch.empty((NB_p,), dtype=torch.int32, device=dev),
                torch.empty((NB_p, 128), dtype=torch.int32, device=dev),
                torch.empty((NB_p, 128), dtype=torch.bfloat16, device=dev),
                pk["wg"], pk["wu"], pk["wd"], pk["sg"], pk["su"], pk["sd"],
            )

            def fn(x_, be_, ble_, bt_, bw_, wg_, wu_, wd_, sg_, su_, sd_):
                return EP._call_nki(
                    EP.moe_ep_fp8_prefill_kernel,
                    2,
                    False,
                    x=x_.contiguous(),
                    blk_e=be_,
                    blk_load_e=ble_,
                    blk_tok=bt_,
                    blk_w=bw_,
                    wg=wg_,
                    wu=wu_,
                    wd=wd_,
                    sg=sg_,
                    su=su_,
                    sd=sd_,
                    limit=10.0,
                    rev=int(EP.REV),
                )

        elif case_name == "prefill_ep8_tp4_T4096":
            Tp = 4096
            pf_max_blk = min(E_loc_8 * ((Tp + 127) // 128), ((Tp * 8 + 127) // 128) + E_loc_8)
            pk = _ep8_meta_pk()
            inputs = (
                torch.empty((Tp, H), dtype=torch.bfloat16, device=dev),
                torch.empty((Tp, 8), dtype=torch.bfloat16, device=dev),
                torch.empty((Tp, 8), dtype=torch.int32, device=dev),
                torch.empty((1,), dtype=torch.int64, device=dev),
                pk["wg"], pk["wu"], pk["wd"], pk["sg"], pk["su"], pk["sd"],
            )

            def fn(x_, tv_, ti_, est_, wg_, wu_, wd_, sg_, su_, sd_):
                slot_e, slot_w = EP.build_active_slots(ti_, tv_, est_, E_loc_8)
                pk_d = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
                y = EP.run_ep_fp8(x_, slot_e, slot_w, pk_d, limit=10.0, skip_mode=1, simulate=False, grid=2, max_blocks=pf_max_blk)
                return funcol.all_reduce(y, "sum", pg)

        elif case_name.startswith("kda_ungrouped_B") or case_name.startswith("kda_verify_q3_B"):
            B = int(case_name.rsplit("B", 1)[1])
            Q, nv = 3, 2
            R_pool = B * (1 + Q) + 8
            inputs = (
                torch.empty((R_pool, nv, 128, 128), dtype=torch.float32, device=dev),
                torch.empty((B, 1 + Q), dtype=torch.int64, device=dev),
                torch.empty((B,), dtype=torch.bool, device=dev),
                torch.empty((B, Q, nv, 128), dtype=torch.float32, device=dev),
                torch.empty((B, Q, nv, 128), dtype=torch.float32, device=dev),
                torch.empty((B, Q, nv, 128), dtype=torch.float32, device=dev),
                torch.empty((B, Q, nv, 128), dtype=torch.float32, device=dev),
                torch.empty((B, Q, nv), dtype=torch.float32, device=dev),
            )
            if case_name.startswith("kda_ungrouped_B"):
                def fn(pool_, ss_, kp_, q_, k_, v_, g_, bt_):
                    rd = ss_[:, 0]
                    wr = ss_[:, 1:].reshape(B * Q)
                    S = torch.where(kp_.view(B, 1, 1, 1), pool_[rd], torch.zeros_like(pool_[rd]))
                    o_, st_ = verify_scan(q_, k_, v_, g_, bt_, S)
                    _write_rows(pool_, wr, st_.reshape(B * Q, nv, 128, 128))
                    return o_
            else:
                def fn(pool_, ss_, kp_, q_, k_, v_, g_, bt_):
                    return KVQ.verify_step(pool_, ss_, kp_, q_, k_, v_, g_, bt_, simulate=False)

        elif case_name.startswith("dsa_ungrouped_3B_") or case_name.startswith("dsa_union_q3_"):
            B = int(case_name.rsplit("B", 1)[1])
            Q, T = 3, 3 * int(case_name.rsplit("B", 1)[1])
            A, nh_rank, H_q, R_lat, dv = 8, 2, 16, 512, 256
            Hi_idx, Dk_idx, NG_pages, PPP, N_pages, NS_slots = 32, 128, 2, 8, 512, 640
            N_pools_cache = N_pages * PPP
            scale = Dk_idx**-0.5

            cp_groups = [dist.new_group(list(range(g * A, (g + 1) * A))) for g in range(32 // A)]
            cp_pg = cp_groups[0]
            cp_onehot = torch.empty((A, 1, 1), dtype=torch.float32, device=dev)
            w_uv_d = torch.empty((nh_rank, dv, R_lat), dtype=torch.bfloat16, device=dev)
            w_o_d = torch.empty((H, nh_rank * dv), dtype=torch.bfloat16, device=dev)

            def _cp_tail(o_r, lse_r):
                lse_full = lse_r.float().unsqueeze(0) * cp_onehot
                lse_all = funcol.all_reduce(lse_full.contiguous(), "sum", cp_pg)
                LSE = torch.logsumexp(lse_all, dim=0)
                part = o_r * torch.exp(lse_r - LSE).unsqueeze(-1)
                part = part.view(T, A, nh_rank, R_lat).permute(1, 0, 2, 3).reshape(A * T, nh_rank, R_lat).contiguous()
                o_loc = funcol.reduce_scatter_tensor(part, "sum", 0, cp_pg)
                out_v = torch.einsum("thr,hvr->thv", o_loc.to(torch.bfloat16), w_uv_d).reshape(T, nh_rank * dv)
                return funcol.all_reduce(torch.nn.functional.linear(out_v, w_o_d), "sum", pg)

            is_ung = case_name.startswith("dsa_ungrouped_3B_")
            kern_only = "kernel_only" in case_name
            ppg_shape = (128, T, NG_pages) if is_ung else (128, B, NG_pages)
            qi_shape = (T, Hi_idx, Dk_idx) if is_ung else (B, Q, Hi_idx, Dk_idx)
            wi_shape = (T, Hi_idx) if is_ung else (B, Q, Hi_idx)
            cd_shape = (T, 128 * NG_pages * PPP) if is_ung else (B, Q, 128 * NG_pages * PPP)

            inputs = (
                torch.empty(qi_shape, dtype=torch.bfloat16, device=dev),
                torch.empty(wi_shape, dtype=torch.float32, device=dev),
                torch.empty((N_pages, PPP * Dk_idx), dtype=torch.bfloat16, device=dev),
                torch.empty(ppg_shape, dtype=torch.int32, device=dev),
                torch.empty(cd_shape, dtype=torch.float32, device=dev),
                torch.empty((T, H_q, R_lat), dtype=torch.bfloat16, device=dev),
                torch.empty((N_pools_cache, R_lat), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((T, NS_slots), dtype=torch.int32, device=dev),
                torch.empty((T, NS_slots, 4), dtype=torch.float32, device=dev),
            )
            if is_ung:
                def fn(qi_, wi_, pkc_, ppg_, cd_, ql_, kc_, sr_, sb_):
                    sc_ = torch.cat(
                        [DI.scores(qi_[i : i + 8], wi_[i : i + 8], pkc_, ppg_[:, i : i + 8, :].contiguous(), cd_[i : i + 8]) for i in range(0, T, 8)],
                        dim=0,
                    )
                    o_r, lse_r = DSC.attend(ql_, kc_, sr_, sb_, scale, lse=True)
                    z_ = sc_.amax(dim=-1, keepdim=True) * 0.0
                    if kern_only:
                        return o_r + z_.unsqueeze(-1), lse_r
                    return _cp_tail(o_r, lse_r) + z_.to(torch.bfloat16)
            else:
                def fn(qi_, wi_, pkc_, ppg_, cd_, ql_, kc_, sr_, sb_):
                    sc_ = DVU.run_dsa_index_q3(qi_, wi_, pkc_, ppg_, cd_, simulate=False)
                    o_r, lse_r = DVU.attend_verify_union(
                        ql_, kc_, sr_, sb_, scale, B=B, Q=Q, K_union=128, fallback_K_union=384, lse=True, simulate=False
                    )
                    z_ = sc_.reshape(T, -1).amax(dim=-1, keepdim=True) * 0.0
                    if kern_only:
                        return o_r + z_.unsqueeze(-1), lse_r
                    return _cp_tail(o_r, lse_r) + z_.to(torch.bfloat16)

        else:
            raise ValueError(f"unknown case: {case_name}")

    cc_dir = cache_dir / "neuron" / "compile_cache"
    before = {p.name for p in cc_dir.glob("*") if p.is_dir() and ".capture." not in p.name} if cc_dir.exists() else set()

    t0 = time.perf_counter()
    comp = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False, options=opts)
    with torch.no_grad():
        _ = comp(*inputs)
    hlo_s = round(time.perf_counter() - t0, 3)

    after = {p.name for p in cc_dir.glob("*") if p.is_dir() and ".capture." not in p.name} if cc_dir.exists() else set()
    new_keys = sorted(after - before)
    key = new_keys[0] if new_keys else (sorted(after)[-1] if after else None)
    workdir = cc_dir / key if key else None

    rec: dict[str, Any] = {
        "case": case_name,
        "key": key,
        "fx_to_hlo_s": hlo_s,
        "hlo_ok": bool(workdir and (workdir / "graph.hlo").exists()),
        "neff_ok": False,
        "neff_bytes": 0,
        "compile_s": None,
        "status": "hlo_ok" if not compile_neff else "compile_pending",
    }

    if workdir and (workdir / "fxgraph.txt").exists():
        fx_dst = out_dir / "fxgraphs" / f"{case_name}.txt"
        fx_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(workdir / "fxgraph.txt", fx_dst)

    if compile_neff and workdir and (workdir / "command.txt").exists():
        cmd = shlex.split((workdir / "command.txt").read_text())
        tc0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, check=False)
        rec["compile_s"] = round(time.perf_counter() - tc0, 3)
        rec["compile_rc"] = proc.returncode
        log_dst = out_dir / "logs" / f"{case_name}_neuronxcc.log"
        log_dst.parent.mkdir(parents=True, exist_ok=True)
        log_dst.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""))
        neffs = list(workdir.glob("*.neff"))
        if proc.returncode == 0 and neffs:
            neff_p = neffs[0]
            rec["neff_ok"] = True
            rec["neff_bytes"] = int(neff_p.stat().st_size)
            rec["status"] = "pass"
        else:
            rec["status"] = "compile_failed"
            rec["error_tail"] = "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines()[-25:])

    dist.destroy_process_group()
    return rec


def _as_text(val: str | bytes | None) -> str:
    if val is None:
        return ""
    return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else val


def _run_parent(args: argparse.Namespace) -> int:
    out_dir = args.out.resolve()
    cache_dir = (args.cache_dir or (out_dir / "lnl_cache")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "fxgraphs").mkdir(parents=True, exist_ok=True)

    cases = args.cases.split(",") if args.cases else _all_cases_for_phase(args.phase)
    rows: list[dict[str, Any]] = []
    cc_dir = cache_dir / "neuron" / "compile_cache"

    for case_name in cases:
        t0 = time.perf_counter()
        cap_before = {p.name for p in cc_dir.glob("*.capture.*")} if cc_dir.exists() else set()
        cmd = [
            sys.executable,
            __file__,
            "--case",
            case_name,
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(out_dir),
        ]
        if args.compile_neff:
            cmd.append("--compile-neff")
        timed_out = False
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=int(args.case_timeout), check=False)
            proc_stdout = _as_text(proc.stdout)
            proc_stderr = _as_text(proc.stderr)
            proc_rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            proc_stdout = _as_text(exc.stdout)
            proc_stderr = _as_text(exc.stderr) + f"\n[TIMEOUT] exceeded {args.case_timeout}s\n"
            proc_rc = -9
        elapsed = round(time.perf_counter() - t0, 3)

        child_log = proc_stdout + "\n" + proc_stderr
        (out_dir / "logs" / f"{case_name}_worker.log").write_text(child_log)

        rec = None
        for line in reversed(proc_stdout.splitlines() if proc_stdout else []):
            if line.startswith("CASE_JSON:"):
                rec = json.loads(line[len("CASE_JSON:") :])
                break
        if rec is None:
            # Salvage orphaned *.capture.*/fxgraph.txt left behind by a C++ SIGABRT or timeout!
            cap_after = {p.name for p in cc_dir.glob("*.capture.*")} if cc_dir.exists() else set()
            for cname in sorted(cap_after - cap_before):
                fxf = cc_dir / cname / "fxgraph.txt"
                if fxf.exists():
                    shutil.copyfile(fxf, out_dir / "fxgraphs" / f"{case_name}.txt")
                    break
            rec = {
                "case": case_name,
                "returncode": proc_rc,
                "wall_s": elapsed,
                "hlo_ok": False,
                "neff_ok": False,
                "status": "timeout" if timed_out else "crashed",
                "error_tail": "\n".join(child_log.splitlines()[-25:]),
            }
        rows.append(rec)

        summary_name = "bisect_summary.json" if args.phase == "bisect" else "compile_summary.json"
        all_ok = all(r["status"] in ("pass", "hlo_ok") for r in rows)
        summary = {
            "phase": args.phase,
            "compile_neff": bool(args.compile_neff),
            "completed": len(rows),
            "total": len(cases),
            "all_ok": all_ok,
            "rows": rows,
        }
        (out_dir / summary_name).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[{len(rows)}/{len(cases)}] {case_name}: {rec['status']} ({elapsed}s)", flush=True)

    return 0 if all(r["status"] in ("pass", "hlo_ok") for r in rows) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", choices=["bisect", "gates", "all"], default="bisect")
    parser.add_argument("--cases", default="", help="Optional comma-separated explicit case names")
    parser.add_argument("--case", default="", help="Internal worker flag: run exactly one case in this process")
    parser.add_argument("--compile-neff", action="store_true", help="Run neuronx-cc from command.txt for each captured HLO")
    parser.add_argument("--case-timeout", type=int, default=300, help="Per-case timeout in seconds before continuing")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("/tmp/cpu_compile_gate_ab"))
    parser.add_argument("--list-cases", action="store_true")
    args = parser.parse_args()

    if args.list_cases:
        print(json.dumps({"bisect": BISECT_CASES, "gates": GATE_CASES}, indent=2))
        return 0
    if args.case:
        rec = _run_single_case(args.case, (args.cache_dir or (args.out / "lnl_cache")).resolve(), args.out.resolve(), args.compile_neff)
        print("CASE_JSON:" + json.dumps(rec), flush=True)
        return 0 if rec["status"] in ("pass", "hlo_ok") else 1
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
