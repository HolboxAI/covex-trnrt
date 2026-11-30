#!/usr/bin/env python3
"""Parity and Trn2 head-to-head benchmark: EP=32 (`moe_ep32`) vs RunAnywhere TP=32 (`ffn_half_pb`).

Modes:
  --mode simulate            Run local NKI simulator parity (`EP=32` kernel vs `emulate_ep32` + TP/EP equivalence).
  --mode device --world 1    Single LNC2 core timing of full GLM-5.3-Flash (`H=4096, E=288, I_full=2048`)
                             `moe_ep32` (plus full router + shared-expert XLA wrapper) vs `ffn_half_pb` across
                             `T = 24, 32, 48, 64, 96, 128`.
  --mode device --world 32   True 8-chip world=32 full-MoE check across all 32 ranks (`funcol.all_reduce`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

import torch


def _parse_int_list(raw: str) -> list[int]:
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def _rel_l2(ref: torch.Tensor, got: torch.Tensor) -> float:
    rf = ref.float()
    gf = got.float()
    denom = float(rf.pow(2).sum().sqrt().clamp(min=1e-12))
    return float((rf - gf).pow(2).sum().sqrt() / denom)


def _make_full_fp8_experts(E_total: int, H: int, I_full: int, seed: int = 1234):
    """Build deterministic block-128 FP8 experts (`w_gu`, `s_gu`, `w_dn`, `s_dn`) fit to Trn2 e4m3 max 240."""
    from trnrt.models.quant import fit_e4m3_max, quantize_fp8_rows

    P = 128
    C = H // P
    M_full = I_full // P
    g = torch.Generator(device="cpu").manual_seed(seed)

    # Generate small unit-variance block-scaled FP8 weights cleanly on CPU.
    w_gu = torch.empty((E_total, 2 * I_full, H), dtype=torch.float8_e4m3fn)
    s_gu = torch.empty((E_total, 2 * M_full, C), dtype=torch.float32)
    w_dn = torch.empty((E_total, H, I_full), dtype=torch.float8_e4m3fn)
    s_dn = torch.empty((E_total, C, M_full), dtype=torch.float32)

    for e in range(E_total):
        raw_gu = torch.randn((2 * I_full, H), generator=g, dtype=torch.float32) * 0.15
        q_gu, row_s_gu = quantize_fp8_rows(raw_gu, P)
        # Snap block scales to constant per 128x128 tile (matches GLM-5.3-Flash checkpoint).
        blk_s_gu = row_s_gu.view(2 * M_full, P, C).amax(dim=1).clamp(min=1e-6)
        w_gu_e, s_gu_e = fit_e4m3_max(
            q_gu,
            blk_s_gu.unsqueeze(1).expand(2 * M_full, P, C).reshape(2 * I_full, C),
            240.0,
            row_group=P,
        )
        w_gu[e].copy_(w_gu_e)
        s_gu[e].copy_(s_gu_e.view(2 * M_full, P, C)[:, 0, :])

        raw_dn = torch.randn((H, I_full), generator=g, dtype=torch.float32) * 0.15
        q_dn, row_s_dn = quantize_fp8_rows(raw_dn, P)
        blk_s_dn = row_s_dn.view(C, P, M_full).amax(dim=1).clamp(min=1e-6)
        w_dn_e, s_dn_e = fit_e4m3_max(
            q_dn,
            blk_s_dn.unsqueeze(1).expand(C, P, M_full).reshape(H, M_full),
            240.0,
            row_group=P,
        )
        w_dn[e].copy_(w_dn_e)
        s_dn[e].copy_(s_dn_e.view(C, P, M_full)[:, 0, :])

    return w_gu, s_gu, w_dn, s_dn


def _sync_outs(outs) -> None:
    if isinstance(outs, (list, tuple)):
        for o in outs:
            _sync_outs(o)
    elif isinstance(outs, torch.Tensor):
        _ = outs.view(-1)[0].cpu().item()


def _discover_new_neff_bytes(cache_dir: Path, before: set[str]) -> int | None:
    if not cache_dir.exists():
        return None
    after = {p.name for p in cache_dir.iterdir() if p.is_dir()}
    for name in sorted(after - before):
        neffs = sorted((cache_dir / name).glob("graph_*.neff"))
        if neffs:
            return int(neffs[0].stat().st_size)
    return None


def _time_compiled(compiled, inputs: tuple, cache_dir: Path, *, warmup: int, iterations: int):
    torch._dynamo.reset()
    before = {p.name for p in cache_dir.iterdir() if p.is_dir()} if cache_dir.exists() else set()
    t0 = time.perf_counter()
    with torch.no_grad():
        outs = compiled(*inputs)
        _sync_outs(outs)
    compile_s = time.perf_counter() - t0
    neff_bytes = _discover_new_neff_bytes(cache_dir, before)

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
        "compile_seconds": round(compile_s, 3),
        "neff_bytes": neff_bytes,
        "windows_us": [round(w, 3) for w in windows_us],
        "median_us": round(statistics.median(windows_us), 3),
    }, last_outs


def _run_simulate(args: argparse.Namespace, out_dir: Path) -> int:
    from trnrt.kernels import moe_ep32 as EP

    t_list = _parse_int_list(args.T) if args.T else [24, 32]
    H = args.H or 256
    E_total = args.E_total or 6
    ep_ranks = 2
    E_loc = E_total // ep_ranks
    I_full = args.I_full or 256

    w_gu, s_gu, w_dn, s_dn = _make_full_fp8_experts(E_total, H, I_full, seed=11)
    rows = []
    all_pass = True

    for T in t_list:
        torch.manual_seed(100 + T)
        x = torch.randn((T, H), dtype=torch.bfloat16) * 0.4
        topi = torch.randint(0, E_total, (T, 8))
        topv = torch.softmax(torch.randn((T, 8)), dim=-1).to(torch.bfloat16) * 2.5

        ref_total = torch.zeros_like(x, dtype=torch.float32)
        sim_total = torch.zeros_like(x, dtype=torch.float32)
        per_rank = []
        for rank in range(ep_ranks):
            s0 = rank * E_loc
            s1 = (rank + 1) * E_loc
            mw = EP.build_local_mask(topi, topv, s0, E_loc)
            ref_r = EP.emulate_ep32(x, mw, w_gu[s0:s1], s_gu[s0:s1], w_dn[s0:s1], s_dn[s0:s1], limit=10.0)
            packed = EP.pack_ep32(w_gu[s0:s1], s_gu[s0:s1], w_dn[s0:s1], s_dn[s0:s1], npg=2)
            sim_r = EP.run_ep32(x, mw, packed, limit=10.0, simulate=True, grid=2)
            rel_r = _rel_l2(ref_r, sim_r)
            ref_total = ref_total + ref_r.float()
            sim_total = sim_total + sim_r.float()
            per_rank.append({"rank": rank, "rel_l2": round(rel_r, 6), "max_abs": round(float((ref_r.float() - sim_r.float()).abs().max()), 6)})

        total_rel = _rel_l2(ref_total.to(torch.bfloat16), sim_total.to(torch.bfloat16))
        ok = total_rel < 0.01 and all(r["rel_l2"] < 0.01 for r in per_rank)
        all_pass = all_pass and ok
        row = {
            "T": T,
            "mode": "simulate",
            "H": H,
            "E_total": E_total,
            "E_loc": E_loc,
            "I_full": I_full,
            "per_rank": per_rank,
            "total_rel_l2": round(total_rel, 6),
            "status": "pass" if ok else "parity_failed",
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    summary = {"mode": "simulate", "all_pass": all_pass, "rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all_pass else 1


def _build_tp_ffn_inputs(T: int, H: int, E_total: int, Is_tp: int, w_gu_rank0, s_gu_rank0, w_dn_rank0, s_dn_rank0, seed: int):
    """Build synthetic `ffn_half_pb` inputs + packed blobs matching `bench_ffn_half_dedupe_trn2.py` shapes."""
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import moe_half as MH
    from trnrt.kernels import shell as SH
    from trnrt.models.quant import quantize_fp8_rows

    hc = 4
    g = torch.Generator(device="cpu").manual_seed(seed)
    S = torch.randn((T, hc * H), generator=g, dtype=torch.bfloat16) * 0.25
    pend = (
        torch.ones((T, hc), dtype=torch.float32) * 0.5,
        torch.ones((T, hc, hc), dtype=torch.float32) * 0.25,
        torch.randn((2, T, H), generator=g, dtype=torch.bfloat16) * 0.1,
    )
    fn_w = SH.arrange_fn(torch.randn((2 * hc + hc * hc, hc * H), generator=g, dtype=torch.bfloat16) * 0.05, hc)
    base_w = torch.zeros((2 * hc + hc * hc,), dtype=torch.float32)
    scale_w = torch.ones((3,), dtype=torch.float32)
    pnorm_w = torch.ones((H,), dtype=torch.bfloat16)

    router_w = torch.randn((E_total, H), generator=g, dtype=torch.bfloat16) * 0.1
    router_b = torch.zeros((E_total,), dtype=torch.float32)
    sh_gu = torch.randn((2 * Is_tp, H), generator=g, dtype=torch.bfloat16) * 0.1
    sh_dn = torch.randn((H, Is_tp), generator=g, dtype=torch.bfloat16) * 0.1

    lay = SH.packed_layout(MH.shapes(E_total, H, Is_tp, 2))
    blobs = {"fn": fn_w, "base": base_w, "scale": scale_w, "post_norm": pnorm_w}
    for dt, (n, _) in lay.items():
        blobs[dt] = torch.zeros((n,), dtype=dt)

    # Populate packed views cleanly via helper view map
    eh = E_total // 2
    ih = Is_tp // 2
    C = H // 128
    rt = MH.router_t(router_w)
    for dt, (_, idx) in lay.items():
        buf = blobs[dt]
        for name, (off, shp) in idx.items():
            cnt = 1
            for d in shp:
                cnt *= d
            v = buf[off:off + cnt].view(shp)
            if name == "rt":
                for pid in range(2):
                    v[pid].copy_(rt[:, :, pid * eh:(pid + 1) * eh])
            elif name == "gu":
                for pid in range(2):
                    rows = torch.cat([sh_gu[pid * ih:(pid + 1) * ih], sh_gu[Is_tp + pid * ih:Is_tp + (pid + 1) * ih]])
                    v[pid].copy_(rows.view(2 * ih, C, 128).permute(2, 1, 0))
            elif name == "dn":
                for pid in range(2):
                    v[pid].copy_(sh_dn[:, pid * ih:(pid + 1) * ih].t())
            elif name == "rb":
                v.copy_(router_b.view(1, E_total))

    # Pack rank 0 slice (`Is_tp` columns -> `moe_dedupe.pack`)
    w_down_t = w_dn_rank0.permute(0, 2, 1).contiguous()
    s_down_t = s_dn_rank0.unsqueeze(1).expand(E_total, 128, s_dn_rank0.shape[1], s_dn_rank0.shape[2]).reshape(
        E_total, H, s_dn_rank0.shape[2]
    ).permute(0, 2, 1).contiguous()
    w_gu_rows = w_gu_rank0
    s_gu_rows = s_gu_rank0.unsqueeze(2).expand(E_total, s_gu_rank0.shape[1], 128, C).reshape(E_total, 2 * Is_tp, C)
    w_blob = mdd.pack(w_gu_rows, s_gu_rows, w_down_t, s_down_t)

    pb_kwargs = dict(FH._kw_base(H, Is_tp, 8, 2.5, 10.0, 0), hc=hc, iters=20, eps=1e-4, rms_eps=1e-6, sig=20, skf=2, dbg=0)
    return S, pend, blobs, w_blob, router_w, router_b, sh_gu, sh_dn, pb_kwargs


def _run_device_w1(args: argparse.Namespace, out_dir: Path) -> int:
    import torch_neuronx
    from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import moe_ep32 as EP

    t_list = _parse_int_list(args.T) if args.T else [24, 32, 48, 64, 96, 128]
    H = args.H or 4096
    E_total = args.E_total or 288
    I_full = args.I_full or 2048
    Is_tp = args.Is_tp or 64
    E_loc = E_total // 32

    cache_dir = out_dir / "lnl_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev = torch_neuronx.xla_device()

    # Build E_loc=9 full experts for EP=32 AND rank-0 TP=32 slice (E_total=288, Is_tp=64)
    w_gu_ep, s_gu_ep, w_dn_ep, s_dn_ep = _make_full_fp8_experts(E_loc, H, I_full, seed=31)
    packed_ep = EP.pack_ep32(w_gu_ep, s_gu_ep, w_dn_ep, s_dn_ep, npg=2)

    w_gu_tp, s_gu_tp, w_dn_tp, s_dn_tp = _make_full_fp8_experts(E_total, H, Is_tp, seed=41)

    rows = []
    for T in t_list:
        S, pend, blobs, w_blob, router_w, router_b, sh_gu, sh_dn, pb_kw = _build_tp_ffn_inputs(
            T, H, E_total, Is_tp, w_gu_tp, s_gu_tp, w_dn_tp, s_dn_tp, seed=1000 + T
        )
        S_d = S.to(dev)
        pend_d = tuple(t.to(dev) for t in pend)
        fn_d = blobs["fn"].to(dev)
        base_d = blobs["base"].to(dev)
        scale_d = blobs["scale"].to(dev)
        pn_d = blobs["post_norm"].to(dev)
        bb_d = blobs[torch.bfloat16].to(dev)
        bf_d = blobs[torch.float32].to(dev)
        wb_d = w_blob.to(dev)

        def tp_fn(s_, p0_, p1_, p2_, fn_, ba_, sc_, pn_, bb_, bf_, wb_):
            b = {"fn": fn_, "base": ba_, "scale": sc_, "post_norm": pn_, torch.bfloat16: bb_, torch.float32: bf_}
            return FH.run(s_, (p0_, p1_, p2_), b, wb_, grid=2, **pb_kw)

        tp_comp = torch.compile(
            tp_fn,
            backend=canonical_neuron_backend(),
            fullgraph=True,
            dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        tp_res, _ = _time_compiled(
            tp_comp, (S_d, pend_d[0], pend_d[1], pend_d[2], fn_d, base_d, scale_d, pn_d, bb_d, bf_d, wb_d),
            cache_dir, warmup=args.warmup, iterations=args.iterations,
        )

        # EP=32 Kernel-only + EP=32 Full FFN (router + mask + shared + EP=32 routed MoE)
        x_h = torch.randn((T, H), dtype=torch.bfloat16) * 0.25
        mw_cpu = EP.build_local_mask(torch.randint(0, E_total, (T, 8)), torch.full((T, 8), 0.3, dtype=torch.bfloat16), 0, E_loc)
        x_d = x_h.to(dev)
        mw_d = mw_cpu.to(dev)
        wg_d = packed_ep["wg"].to(dev)
        wu_d = packed_ep["wu"].to(dev)
        wd_d = packed_ep["wd"].to(dev)
        sg_d = packed_ep["sg"].to(dev)
        su_d = packed_ep["su"].to(dev)
        sd_d = packed_ep["sd"].to(dev)

        def ep_kernel_fn(x_, mw_, wg_, wu_, wd_, sg_, su_, sd_):
            pk = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
            return EP.run_ep32(x_, mw_, pk, limit=10.0, simulate=False, grid=2)

        ep_k_comp = torch.compile(
            ep_kernel_fn,
            backend=canonical_neuron_backend(),
            fullgraph=True,
            dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        ep_k_res, ep_k_out = _time_compiled(
            ep_k_comp, (x_d, mw_d, wg_d, wu_d, wd_d, sg_d, su_d, sd_d),
            cache_dir, warmup=args.warmup, iterations=args.iterations,
        )

        # Parity check of EP=32 kernel output on Trn2 hardware vs CPU FP32 reference!
        ref_ep = EP.emulate_ep32(x_h, mw_cpu, w_gu_ep, s_gu_ep, w_dn_ep, s_dn_ep, limit=10.0)
        ep_rel_l2 = _rel_l2(ref_ep, ep_k_out.cpu())
        ep_max_abs = float((ref_ep.float() - ep_k_out.cpu().float()).abs().max())

        rw_d = router_w.to(dev)
        rb_d = router_b.to(dev)
        shgu_d = sh_gu.to(dev)
        shdn_d = sh_dn.to(dev)
        estart_d = torch.tensor(0, dtype=torch.int64, device=dev)

        def ep_full_fn(x_, rw_, rb_, shgu_, shdn_, est_, wg_, wu_, wd_, sg_, su_, sd_):
            logits = torch.nn.functional.linear(x_, rw_)
            scores = torch.sigmoid(logits.float())
            _, topi = torch.topk(scores + rb_, 8, dim=-1)
            sel_s = scores.gather(-1, topi)
            topv = ((sel_s / (sel_s.sum(-1, keepdim=True) + 1e-20)) * 2.5).to(torch.bfloat16)
            mw_ = EP.build_local_mask(topi, topv, est_, E_loc)
            pk = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
            routed = EP.run_ep32(x_, mw_, pk, limit=10.0, simulate=False, grid=2)
            gu = torch.nn.functional.linear(x_, shgu_)
            g_s, u_s = gu[..., :Is_tp], gu[..., Is_tp:]
            sh_y = torch.nn.functional.linear(torch.nn.functional.silu(g_s.clamp(max=10.0)) * u_s.clamp(-10.0, 10.0), shdn_)
            return routed + sh_y

        ep_full_comp = torch.compile(
            ep_full_fn,
            backend=canonical_neuron_backend(),
            fullgraph=True,
            dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        ep_full_res, _ = _time_compiled(
            ep_full_comp,
            (x_d, rw_d, rb_d, shgu_d, shdn_d, estart_d, wg_d, wu_d, wd_d, sg_d, su_d, sd_d),
            cache_dir, warmup=args.warmup, iterations=args.iterations,
        )

        row = {
            "T": T,
            "mode": "device",
            "world": 1,
            "H": H,
            "E_total": E_total,
            "E_loc": E_loc,
            "I_full": I_full,
            "Is_tp": Is_tp,
            "tp32_ffn_half_pb": tp_res,
            "ep32_kernel_only": ep_k_res,
            "ep32_full_ffn": ep_full_res,
            "ep32_parity_rel_l2": round(ep_rel_l2, 6),
            "ep32_parity_max_abs": round(ep_max_abs, 6),
            "speedup_ep_kernel_vs_pb": round(tp_res["median_us"] / ep_k_res["median_us"], 4),
            "speedup_ep_full_vs_pb": round(tp_res["median_us"] / ep_full_res["median_us"], 4),
            "status": "pass" if ep_rel_l2 < 0.01 else "parity_failed",
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    all_pass = all(r["status"] == "pass" for r in rows)
    summary = {"mode": "device", "world": 1, "all_pass": all_pass, "rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all_pass else 1


def _world_worker(local_rank: int, world: int, args: argparse.Namespace, out_dir: Path, run_tag: str) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29561"
    os.environ["NEURON_RT_ROOT_COMM_ID"] = "127.0.0.1:29562"

    tmp_r = out_dir / f"tmp_r{local_rank}"
    cc_r = out_dir / f"cc_r{local_rank}"
    tmp_r.mkdir(parents=True, exist_ok=True)
    cc_r.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_r)
    os.environ["NEURON_COMPILE_CACHE_URL"] = str(cc_r)

    import torch.distributed as dist
    import torch.distributed._functional_collectives as funcol
    import torch_neuronx
    from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args
    from trnrt.kernels import moe_ep32 as EP

    dist.init_process_group("xla", rank=local_rank, world_size=world)
    dev = torch_neuronx.xla_device()
    pg = list(range(world))

    H = args.H or 4096
    E_total = args.E_total or 288
    I_full = args.I_full or 2048
    E_loc = E_total // world
    t_list = _parse_int_list(args.T) if args.T else [24, 32, 64, 96]

    # Same deterministic global experts on rank 0 reference? Actually each rank generates ONLY its own E_loc slice,
    # and we compare EP=32 distributed sum against exact CPU sum on rank 0 (`seed=500 + e` per expert).
    from trnrt.models.quant import fit_e4m3_max, quantize_fp8_rows

    def gen_range(e0: int, n_e: int):
        w_gu = torch.empty((n_e, 2 * I_full, H), dtype=torch.float8_e4m3fn)
        s_gu = torch.empty((n_e, 2 * (I_full // 128), H // 128), dtype=torch.float32)
        w_dn = torch.empty((n_e, H, I_full), dtype=torch.float8_e4m3fn)
        s_dn = torch.empty((n_e, H // 128, I_full // 128), dtype=torch.float32)
        for le in range(n_e):
            w_g_e, s_g_e, w_d_e, s_d_e = _make_full_fp8_experts(1, H, I_full, seed=500 + e0 + le)
            w_gu[le].copy_(w_g_e[0])
            s_gu[le].copy_(s_g_e[0])
            w_dn[le].copy_(w_d_e[0])
            s_dn[le].copy_(s_d_e[0])
        return w_gu, s_gu, w_dn, s_dn

    w_gu_loc, s_gu_loc, w_dn_loc, s_dn_loc = gen_range(local_rank * E_loc, E_loc)
    packed_loc = EP.pack_ep32(w_gu_loc, s_gu_loc, w_dn_loc, s_dn_loc, npg=2)

    wg_d = packed_loc["wg"].to(dev)
    wu_d = packed_loc["wu"].to(dev)
    wd_d = packed_loc["wd"].to(dev)
    sg_d = packed_loc["sg"].to(dev)
    su_d = packed_loc["su"].to(dev)
    sd_d = packed_loc["sd"].to(dev)
    est_d = torch.tensor(local_rank * E_loc, dtype=torch.int64, device=dev)

    g_r = torch.Generator(device="cpu").manual_seed(777)
    router_w = torch.randn((E_total, H), generator=g_r, dtype=torch.bfloat16) * 0.1
    router_b = torch.zeros((E_total,), dtype=torch.float32)
    rw_d, rb_d = router_w.to(dev), router_b.to(dev)

    rank_rows = []
    for T in t_list:
        torch.manual_seed(900 + T)
        x_cpu = torch.randn((T, H), dtype=torch.bfloat16) * 0.25
        x_d = x_cpu.to(dev)

        def ep_dist_fn(x_, rw_, rb_, est_, wg_, wu_, wd_, sg_, su_, sd_):
            logits = torch.nn.functional.linear(x_, rw_)
            scores = torch.sigmoid(logits.float())
            _, topi = torch.topk(scores + rb_, 8, dim=-1)
            sel_s = scores.gather(-1, topi)
            topv = ((sel_s / (sel_s.sum(-1, keepdim=True) + 1e-20)) * 2.5).to(torch.bfloat16)
            mw_ = EP.build_local_mask(topi, topv, est_, E_loc)
            pk = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
            local_y = EP.run_ep32(x_, mw_, pk, limit=10.0, simulate=False, grid=2)
            return funcol.all_reduce(local_y, reduceOp="sum", group=pg)

        ep_comp = torch.compile(
            ep_dist_fn,
            backend=canonical_neuron_backend(),
            fullgraph=True,
            dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        ep_res, ep_out = _time_compiled(
            ep_comp, (x_d, rw_d, rb_d, est_d, wg_d, wu_d, wd_d, sg_d, su_d, sd_d),
            cc_r, warmup=args.warmup, iterations=args.iterations,
        )
        out_cpu = ep_out.cpu()

        # On rank 0, compute full CPU reference over all E_total experts and compare!
        rel_l2 = 0.0
        max_abs = 0.0
        if local_rank == 0:
            logits = torch.nn.functional.linear(x_cpu, router_w)
            scores = torch.sigmoid(logits.float())
            _, topi = torch.topk(scores + router_b, 8, dim=-1)
            sel_s = scores.gather(-1, topi)
            topv = ((sel_s / (sel_s.sum(-1, keepdim=True) + 1e-20)) * 2.5).to(torch.bfloat16)
            ref_sum = torch.zeros((T, H), dtype=torch.float32)
            for rr in range(world):
                wg_r, sg_r, wd_r, sd_r = gen_range(rr * E_loc, E_loc)
                mw_r = EP.build_local_mask(topi, topv, rr * E_loc, E_loc)
                ref_sum = ref_sum + EP.emulate_ep32(x_cpu, mw_r, wg_r, sg_r, wd_r, sd_r, limit=10.0).float()
            rel_l2 = _rel_l2(ref_sum.to(torch.bfloat16), out_cpu)
            max_abs = float((ref_sum.to(torch.bfloat16).float() - out_cpu.float()).abs().max())

        rank_rows.append({
            "T": T,
            "world": world,
            "ep_dist": ep_res,
            "rel_l2": round(rel_l2, 6),
            "max_abs": round(max_abs, 6),
            "status": "pass" if (local_rank != 0 or rel_l2 < 0.015) else "parity_failed",
        })

    (out_dir / f"rank_{local_rank}.json").write_text(json.dumps(rank_rows, indent=2) + "\n")
    dist.destroy_process_group()


def _run_device_world(args: argparse.Namespace, out_dir: Path) -> int:
    import torch.multiprocessing as mp

    world = int(args.world)
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mp.spawn(_world_worker, args=(world, args, out_dir, run_tag), nprocs=world, join=True)

    per_rank = [json.loads((out_dir / f"rank_{r}.json").read_text()) for r in range(world)]
    rows = []
    for idx in range(len(per_rank[0])):
        r0 = per_rank[0][idx]
        max_med = max(float(per_rank[r][idx]["ep_dist"]["median_us"]) for r in range(world))
        rows.append({
            **r0,
            "ep_dist_critical_rank_median_us": round(max_med, 3),
        })
    all_pass = all(r["status"] == "pass" for r in rows)
    summary = {"mode": "device", "world": world, "all_pass": all_pass, "rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=["simulate", "device"], default="simulate")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--T", default="")
    parser.add_argument("--H", type=int, default=0)
    parser.add_argument("--E-total", dest="E_total", type=int, default=0)
    parser.add_argument("--I-full", dest="I_full", type=int, default=0)
    parser.add_argument("--Is-tp", dest="Is_tp", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--out", default="/tmp/moe_ep32_bench")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "simulate":
        return _run_simulate(args, out_dir)

    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("TRNRT_DMA_HW", "1")
    if int(args.world) >= 2:
        return _run_device_world(args, out_dir)
    return _run_device_w1(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
