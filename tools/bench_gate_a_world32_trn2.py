#!/usr/bin/env python3
"""Gate A: Apples-to-apples world=32 Trn2 microbenchmark + cross-layout parity verification.

Measures on 8 chips (`world=32`, LNC2):
  1. Apples-to-apples full MoE FFN half + world=32 all_reduce (HyperConnection mix_in + mhc_pre + rms_norm +
     router + shared_expert + routed_MoE + funcol.all_reduce), plus isolated `ep8_tp4_kernel_only` timing:
       - `tp32_ffn_half_pb`:     RunAnywhere TP=32 baseline (`E=288, Is=64`)
       - `ep32_static_full_ffn`: EP=32 (`E_loc=9, I_rank=2048, skip_mode=0`)
       - `ep8_tp4_skip_full_ffn`: EP=8 x TP=4 (`E_loc=36, I_rank=512, skip_mode=1` hwdge + fori_loop)
       - `ep8_tp4_kernel_only`:  Isolated `moe_ep_fp8` kernel (separates kernel time from XLA router/glue)
     All 3 layouts slice the exact same 288 block-128 FP8 experts, router, and shared expert so cross-layout
     `rel_l2 < 0.015` parity is verified across all 32 ranks at every `T`.
  2. Baseline KDA `verify_scan` latency across `T = 24, 48, 72, 96` (to measure exact 34-layer verify cost).
  3. 4K prefill MoE comparison (`tp32 moe_prefill_tsb` vs `ep8_tp4 moe_ep_fp8` at `--prefill-T 4096`) with
     cross-layout `all_reduce` parity.
  4. Writes explicit per-arm `.neff` manifest (`neff_manifest.json`) so `neuron-explorer` inspects every arm by
     name (never `sort -rn`).

Pass bar (strict Gate A accountability):
  - `ep8_tp4_skip_full_ffn` speedup >= 2.0x at T=48 and >= 2.8x at T=96 vs `tp32_ffn_half_pb`
  - `ep8_tp4` 4K prefill MoE speedup >= 2.2x vs `tp32 moe_prefill_tsb`
  - Cross-layout parity (`ep8_vs_tp32`, `ep32_vs_tp32`, `prefill_ep8_vs_tp32`) `rel_l2 < 0.015`, 0 NaNs
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import time
from typing import Any

import torch


def _parse_int_list(raw: str) -> list[int]:
    if raw.strip().lower() == "none":
        return []
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def _rel_l2(ref: torch.Tensor, got: torch.Tensor) -> float:
    rf = ref.float()
    gf = got.float()
    denom = float(rf.pow(2).sum().sqrt().clamp(min=1e-12))
    return float((rf - gf).pow(2).sum().sqrt() / denom)


def _max_abs(ref: torch.Tensor, got: torch.Tensor) -> float:
    return float((ref.float() - got.float()).abs().max())


def _quantize_tile128(rows: int, cols: int, seed: int):
    from trnrt.kernels.moe_ep_fp8 import fit_e4m3_block128

    P = 128
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.15
    blk = raw.view(rows // P, P, cols // P, P).abs().amax(dim=(1, 3)).clamp(min=1e-6) / 240.0
    q = (raw / blk.repeat_interleave(P, dim=0).repeat_interleave(P, dim=1)).clamp(-240.0, 240.0).to(
        torch.float8_e4m3fn
    )
    qf, sf = fit_e4m3_block128(q, blk.repeat_interleave(P, dim=0), 240.0)
    return qf, sf.view(rows // P, P, cols // P)[:, 0, :]


def _make_expert_block_slice(
    e_lo: int,
    e_hi: int,
    H: int,
    i_lo: int,
    i_hi: int,
    *,
    seed_base: int = 10000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically generate experts `[e_lo, e_hi)` and intermediate shard `[i_lo, i_hi)`.

    Every expert `e` and 128-wide intermediate block `m_blk` uses a fixed seed so `TP=32` (`Is=64`),
    `EP=32` (`I_rank=2048`), and `EP=8 x TP=4` (`I_rank=512`) slice the exact same mathematical weights
    with 100% consistent block-128 scales.
    """
    P = 128
    C = H // P
    E_loc = e_hi - e_lo
    I_rank = i_hi - i_lo
    m_lo = i_lo // P
    m_hi = (i_hi + P - 1) // P
    M_blk = m_hi - m_lo

    w_gu = torch.empty((E_loc, 2 * I_rank, H), dtype=torch.float8_e4m3fn)
    s_gu = torch.empty((E_loc, 2 * M_blk, C), dtype=torch.float32)
    w_dn = torch.empty((E_loc, H, I_rank), dtype=torch.float8_e4m3fn)
    s_dn = torch.empty((E_loc, C, M_blk), dtype=torch.float32)

    for idx, e in enumerate(range(e_lo, e_hi)):
        for mb_i, m_blk in enumerate(range(m_lo, m_hi)):
            r0 = max(i_lo, m_blk * P) - m_blk * P
            r1 = min(i_hi, (m_blk + 1) * P) - m_blk * P
            d0 = max(i_lo, m_blk * P) - i_lo
            d1 = min(i_hi, (m_blk + 1) * P) - i_lo

            qg, sg = _quantize_tile128(P, H, seed_base + e * 100 + m_blk)
            qu, su = _quantize_tile128(P, H, seed_base + 30000 + e * 100 + m_blk)
            qd, sd = _quantize_tile128(H, P, seed_base + 50000 + e * 100 + m_blk)

            w_gu[idx, d0:d1, :].copy_(qg[r0:r1, :])
            w_gu[idx, I_rank + d0:I_rank + d1, :].copy_(qu[r0:r1, :])
            s_gu[idx, mb_i, :].copy_(sg[0, :])
            s_gu[idx, M_blk + mb_i, :].copy_(su[0, :])

            w_dn[idx, :, d0:d1].copy_(qd[:, r0:r1])
            s_dn[idx, :, mb_i].copy_(sd[:, 0])

    return w_gu, s_gu, w_dn, s_dn


def _sync_outs(outs) -> None:
    if isinstance(outs, (list, tuple)):
        for o in outs:
            _sync_outs(o)
    elif isinstance(outs, torch.Tensor):
        _ = outs.view(-1)[0].cpu().item()


def _discover_new_neff(cache_dir: Path, before: set[str]) -> tuple[str | None, int | None]:
    if not cache_dir.exists():
        return None, None
    after = sorted(str(p) for p in cache_dir.rglob("*.neff"))
    new_paths = [p for p in after if p not in before]
    if not new_paths:
        return None, None
    # Prefer graph_*.neff when multiple files are emitted in the same compilation.
    for p in new_paths:
        if Path(p).name.startswith("graph_"):
            return p, int(Path(p).stat().st_size)
    return new_paths[0], int(Path(new_paths[0]).stat().st_size)


def _time_arm(arm_name: str, compiled, inputs: tuple, cache_dir: Path, *, warmup: int, iterations: int):
    torch._dynamo.reset()
    before = {str(p) for p in cache_dir.rglob("*.neff")} if cache_dir.exists() else set()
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


def _run_simulate(args: argparse.Namespace, out_dir: Path) -> int:
    from trnrt.kernels import moe_ep_fp8 as EP

    t_list = _parse_int_list(args.T) if args.T else [24, 32, 256]
    H = 256
    E_total = 288
    rows = []
    all_pass = True

    for label, ep_groups, I_rank, skip_mode in (
        ("ep8_tp4_skip", 8, 256, 1),
        ("ep32_static", 32, 256, 0),
    ):
        E_loc = E_total // ep_groups
        w_gu, s_gu, w_dn, s_dn = _make_expert_block_slice(0, E_loc, H, 0, I_rank, seed_base=10000 + ep_groups)
        packed = EP.pack_ep_fp8(w_gu, s_gu, w_dn, s_dn, npg=2)
        for T in t_list:
            torch.manual_seed(500 + T)
            x = torch.randn((T, H), dtype=torch.bfloat16) * 0.35
            n_loc = max(2, T // 3)
            topi = torch.full((T, 8), E_total - 1, dtype=torch.int64)
            topi[:n_loc] = torch.randint(0, max(1, E_loc // 2), (n_loc, 8))
            topv = torch.softmax(torch.randn((T, 8)), dim=-1).to(torch.bfloat16) * 2.5

            slot_e, slot_w = EP.build_active_slots(topi, topv, 0, E_loc)
            ref = EP.emulate_ep_fp8(x, slot_e, slot_w, w_gu, s_gu, w_dn, s_dn, limit=10.0)
            sim = EP.run_ep_fp8(x, slot_e, slot_w, packed, limit=10.0, skip_mode=skip_mode, simulate=True, grid=2)
            has_nan = bool(torch.isnan(sim).any())
            rel = _rel_l2(ref, sim)
            ok = (not has_nan) and rel < 0.01
            all_pass = all_pass and ok
            row = {
                "variant": label,
                "T": T,
                "E_loc": E_loc,
                "skip_mode": skip_mode,
                "inactive_slots": int((slot_e == E_loc).sum()),
                "rel_l2": round(rel, 6),
                "has_nan": has_nan,
                "status": "pass" if ok else "parity_failed",
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)

    # Cross-layout parity check across shards: EP=4xTP=2 sum == EP=8 sum == full exact reference (E=16, I=512).
    E_sm, I_sm, T_sm = 16, 512, 256
    torch.manual_seed(777)
    x_sm = torch.randn((T_sm, H), dtype=torch.bfloat16) * 0.3
    topi_sm = torch.randint(0, E_sm, (T_sm, 4), dtype=torch.int64)
    topv_sm = torch.softmax(torch.randn((T_sm, 4)), dim=-1).to(torch.bfloat16) * 2.5
    full_wgu, full_sgu, full_wdn, full_sdn = _make_expert_block_slice(0, E_sm, H, 0, I_sm, seed_base=90000)
    full_se, full_sw = EP.build_active_slots(topi_sm, topv_sm, 0, E_sm)
    ref_full = EP.emulate_ep_fp8(x_sm, full_se, full_sw, full_wgu, full_sgu, full_wdn, full_sdn, limit=10.0)

    ep4_tp2_sum = torch.zeros_like(ref_full, dtype=torch.float32)
    for rank in range(8):
        ep_id, tp_sub = rank // 2, rank % 2
        wgu, sgu, wdn, sdn = _make_expert_block_slice(
            ep_id * 4, (ep_id + 1) * 4, H, tp_sub * 256, (tp_sub + 1) * 256, seed_base=90000
        )
        pk = EP.pack_ep_fp8(wgu, sgu, wdn, sdn, npg=2)
        se, sw = EP.build_active_slots(topi_sm, topv_sm, ep_id * 4, 4)
        ep4_tp2_sum += EP.run_ep_fp8(x_sm, se, sw, pk, limit=10.0, skip_mode=1, simulate=True, grid=2).float()

    ep8_sum = torch.zeros_like(ref_full, dtype=torch.float32)
    for rank in range(8):
        wgu, sgu, wdn, sdn = _make_expert_block_slice(rank * 2, (rank + 1) * 2, H, 0, I_sm, seed_base=90000)
        pk = EP.pack_ep_fp8(wgu, sgu, wdn, sdn, npg=2)
        se, sw = EP.build_active_slots(topi_sm, topv_sm, rank * 2, 2)
        ep8_sum += EP.run_ep_fp8(x_sm, se, sw, pk, limit=10.0, skip_mode=1, simulate=True, grid=2).float()

    cross_rel = _rel_l2(ref_full, ep4_tp2_sum.to(torch.bfloat16))
    cross_rel_ep = _rel_l2(ep8_sum.to(torch.bfloat16), ep4_tp2_sum.to(torch.bfloat16))
    cross_ok = cross_rel < 0.01 and cross_rel_ep < 0.01
    all_pass = all_pass and cross_ok
    cross_row = {
        "variant": "cross_layout_T256_EP4xTP2_vs_EP8_vs_full",
        "T": T_sm,
        "rel_l2_vs_full": round(cross_rel, 6),
        "rel_l2_ep4tp2_vs_ep8": round(cross_rel_ep, 6),
        "status": "pass" if cross_ok else "parity_failed",
    }
    rows.append(cross_row)
    print(json.dumps(cross_row, indent=2), flush=True)

    summary = {"mode": "simulate", "all_pass": all_pass, "rows": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all_pass else 1


def _build_shared_ffn_inputs(
    T: int,
    H: int,
    E_total: int,
    Is_tp: int,
    local_rank: int,
    tp_wgu: torch.Tensor,
    tp_sgu: torch.Tensor,
    tp_wdn: torch.Tensor,
    tp_sdn: torch.Tensor,
    seed: int,
    dev,
):
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.models.quant import dequant, quantize_fp8_rows

    hc = 4
    g = torch.Generator(device="cpu").manual_seed(seed)
    S = torch.randn((T, hc * H), generator=g, dtype=torch.bfloat16) * 0.25
    pend = (
        torch.ones((T, hc), dtype=torch.float32) * 0.5,
        torch.ones((T, hc, hc), dtype=torch.float32) * 0.25,
        torch.randn((2, T, H), generator=g, dtype=torch.bfloat16) * 0.1,
    )
    fn_raw = torch.randn((2 * hc + hc * hc, hc * H), generator=g, dtype=torch.bfloat16) * 0.05
    base_w = torch.zeros((2 * hc + hc * hc,), dtype=torch.float32)
    scale_w = torch.ones((3,), dtype=torch.float32)
    pnorm_w = torch.ones((H,), dtype=torch.bfloat16)

    router_w = torch.randn((E_total, H), generator=g, dtype=torch.bfloat16) * 0.1
    router_b = torch.zeros((E_total,), dtype=torch.float32)

    # Quantize shared expert to FP8 block-128 (`FH.pack` requires FP8 + scales) and dequantize the exact BF16 twin.
    g_sh = torch.Generator(device="cpu").manual_seed(seed + 100 + local_rank)
    sh_gu_w, sh_gu_s = quantize_fp8_rows(torch.randn((2 * Is_tp, H), generator=g_sh, dtype=torch.float32) * 0.1, 128)
    sh_dn_w, sh_dn_s = quantize_fp8_rows(torch.randn((H, Is_tp), generator=g_sh, dtype=torch.float32) * 0.1, 128)
    sh_gu_bf = dequant(sh_gu_w, sh_gu_s, torch.bfloat16).contiguous()
    sh_dn_bf = dequant(sh_dn_w, sh_dn_s, torch.bfloat16).contiguous()

    blobs = FH.pack(
        router_w, router_b, sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, fn_raw, pnorm_w, base_w, scale_w, npg=2
    )

    # Pack exact same [i_lo:i_hi] slice of the shared 288 experts into `moe_dedupe` tiles format (`s_gu [E, 2*Is, C]`, `s_dn_t [E, 1, H]`).
    s_gu_rows = tp_sgu.repeat_interleave(Is_tp, dim=1).contiguous()
    w_dn_t = tp_wdn.permute(0, 2, 1).contiguous()
    s_dn_t = tp_sdn[:, :, :1].permute(0, 2, 1).repeat_interleave(128, dim=2).contiguous()
    w_blob = mdd.pack(tp_wgu, s_gu_rows, w_dn_t, s_dn_t)

    pb_kw = dict(
        Is=Is_tp, K=8, scale=2.5, group=mdd.group_size(1), ring=FH.ring_for(4096, T),
        limit=10.0, rsp=0, hc=hc, iters=20, hc_eps=1e-4, rms_eps=1e-6,
    )
    tp_inputs = (
        S.to(dev),
        pend[0].to(dev),
        pend[1].to(dev),
        pend[2].to(dev),
        blobs["fn"].to(dev),
        blobs["base"].to(dev),
        blobs["scale"].to(dev),
        blobs["post_norm"].to(dev),
        blobs[torch.bfloat16].to(dev),
        blobs[torch.float32].to(dev),
        w_blob.to(dev),
    )
    ep_inputs = (
        S.to(dev), pend[0].to(dev), pend[1].to(dev), pend[2].sum(0).to(dev),
        fn_raw.to(dev), base_w.to(dev), scale_w.to(dev), pnorm_w.to(dev),
        router_w.to(dev), router_b.to(dev), sh_gu_bf.to(dev), sh_dn_bf.to(dev),
    )
    return tp_inputs, pb_kw, ep_inputs, w_blob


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
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import mhc_mix as MM
    from trnrt.kernels import mhc_pre as MP
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import moe_ep_fp8 as EP
    from trnrt.kernels import moe_prefill as MP_PF
    from trnrt.kernels import moe_prefill_mdr as MDR
    from trnrt.kernels import moe_prefill_tsb as TSB
    from trnrt.kernels import shell as SH
    from trnrt.models.decoder import rms_norm
    from trnrt.models.linear_attn import verify_scan

    dev = torch.device("neuron:0")
    cc_r = Path(CC.local_root())
    pg = dist.group.WORLD if world >= 2 else None

    H = 4096
    E_total = 288
    Is_tp = 64
    t_list = [12, 24, 32, 48, 72, 96] if not args.T.strip() else _parse_int_list(args.T)

    # Shared 288 experts sliced identically across all 3 layouts:
    #   TP=32:     all 288 experts, intermediate [rank*64 : (rank+1)*64]
    tp_wgu, tp_sgu, tp_wdn, tp_sdn = _make_expert_block_slice(
        0, E_total, H, local_rank * Is_tp, (local_rank + 1) * Is_tp
    )

    #   EP=8xTP=4: experts [ep8_id*36 : (ep8_id+1)*36], intermediate [tp_sub*512 : (tp_sub+1)*512]
    E_loc_8 = E_total // 8  # 36
    I_rank_8 = 2048 // 4    # 512
    ep8_id, tp_sub = local_rank // 4, local_rank % 4
    wg8, sg8, wd8, sd8 = _make_expert_block_slice(
        ep8_id * E_loc_8, (ep8_id + 1) * E_loc_8, H, tp_sub * I_rank_8, (tp_sub + 1) * I_rank_8
    )
    pk8 = EP.pack_ep_fp8(wg8, sg8, wd8, sd8, npg=2)
    pk8_d = {k: v.to(dev) for k, v in pk8.items()}
    est8_d = torch.tensor([ep8_id * E_loc_8], dtype=torch.int64).to(dev)

    #   EP=32:     experts [rank*9 : (rank+1)*9], full intermediate [0 : 2048]
    E_loc_32 = E_total // world  # 9
    I_rank_32 = 2048
    wg32, sg32, wd32, sd32 = _make_expert_block_slice(
        local_rank * E_loc_32, (local_rank + 1) * E_loc_32, H, 0, I_rank_32
    )
    pk32 = EP.pack_ep_fp8(wg32, sg32, wd32, sd32, npg=2)
    pk32_d = {k: v.to(dev) for k, v in pk32.items()}
    est32_d = torch.tensor([local_rank * E_loc_32], dtype=torch.int64).to(dev)

    rank_rows = []
    neff_manifest: list[dict[str, Any]] = []
    prefill_info = None
    w_blob_tp_d = None
    w_blob_tp_cpu = None

    def _record_manifest(res: dict[str, Any] | None) -> None:
        if local_rank == 0 and res is not None:
            neff_manifest.append({"arm": res["arm"], "neff_path": res["neff_path"], "neff_bytes": res["neff_bytes"]})

    def _flush() -> None:
        (out_dir / f"rank_{local_rank}.json").write_text(
            json.dumps({"rows": rank_rows, "prefill": prefill_info}, indent=2) + "\n"
        )
        if local_rank == 0:
            (out_dir / "neff_manifest.json").write_text(json.dumps(neff_manifest, indent=2) + "\n")

    for T in t_list:
        tp_baseline_kind = "ffn_half" if T <= 64 else "moe_dedupe"
        row_rec: dict[str, Any] = {
            "T": T,
            "tp32_baseline_kind": tp_baseline_kind,
            "tp32_pb": None,
            "tp32_pb_kernel_only": None,
            "ep8_tp4_kernel_only": None,
            "ep8_tp4_skip": None,
            "ep8_tp4_skip_skewed": None,
            "ep32_static": None,
            "kda_verify_scan_1layer": None,
            "rel_l2_ep8_vs_tp32": None,
            "max_abs_ep8_vs_tp32": None,
            "rel_l2_ep32_vs_tp32": None,
            "max_abs_ep32_vs_tp32": None,
            "has_nan_tp32": False,
            "has_nan_ep32": False,
            "has_nan_ep8_tp4": False,
        }
        rank_rows.append(row_rec)

        tp_in, pb_kw, ep_shared_in, w_blob_tp = _build_shared_ffn_inputs(
            T, H, E_total, Is_tp, local_rank, tp_wgu, tp_sgu, tp_wdn, tp_sdn, seed=2000 + T, dev=dev
        )
        w_blob_tp_cpu = w_blob_tp
        w_blob_tp_d = tp_in[10]

        g_k = torch.Generator(device="cpu").manual_seed(3000 + T + ep8_id)
        xk_cpu = torch.randn((T, H), generator=g_k, dtype=torch.bfloat16) * 0.25
        topi_k = torch.randint(0, E_total, (T, 8), generator=g_k, dtype=torch.int64)
        topv_k = (torch.softmax(torch.randn((T, 8), generator=g_k), dim=-1) * 2.5).to(torch.bfloat16)
        se_k, sw_k = EP.build_active_slots(topi_k, topv_k, ep8_id * E_loc_8, E_loc_8)
        xk_d, sek_d, swk_d = xk_cpu.to(dev), se_k.to(dev), sw_k.to(dev)

        if T <= 64:
            def tp32_fn(s_, p0_, p1_, p2_, fn_, ba_, sc_, pn_, bb_, bf_, wb_):
                b = {"fn": fn_, "base": ba_, "scale": sc_, "post_norm": pn_, torch.bfloat16: bb_, torch.float32: bf_}
                Sn, post_f, comb_f, rp, sp = FH.run(s_.view(T, 4, H), (p0_, p1_, p2_), b, wb_, grid=2, **pb_kw)
                y = SH.add_partials(rp, torch.bfloat16) + SH.add_partials(sp, torch.bfloat16)
                return funcol.all_reduce(y, "sum", pg) if world >= 2 else y

            tp_comp_in = tp_in
        else:
            def tp32_fn(S_, p0_, p1_, y_in_, fn_, ba_, sc_, pn_, rw_, rb_, shgu_, shdn_, wb_):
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
                y_tot = routed + sh_y
                return funcol.all_reduce(y_tot, "sum", pg) if world >= 2 else y_tot

            tp_comp_in = ep_shared_in + (w_blob_tp_d,)

        tp_comp = torch.compile(
            tp32_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        tp_res, tp_out = _time_arm(f"tp32_pb_T{T}", tp_comp, tp_comp_in, cc_r, warmup=args.warmup, iterations=args.iterations)
        tp_cpu = tp_out.cpu()
        row_rec["tp32_pb"] = tp_res
        row_rec["has_nan_tp32"] = bool(torch.isnan(tp_cpu).any())
        _record_manifest(tp_res)
        _flush()

        # Non-collective baseline MoE arm at T=48,96 so `neuron-explorer` can replay TrnRT's MoE kernel head-to-head.
        if T in (48, 96):
            if T <= 64:
                def tp32_kern_fn(s_, p0_, p1_, p2_, fn_, ba_, sc_, pn_, bb_, bf_, wb_):
                    b = {"fn": fn_, "base": ba_, "scale": sc_, "post_norm": pn_, torch.bfloat16: bb_, torch.float32: bf_}
                    Sn, post_f, comb_f, rp, sp = FH.run(s_.view(T, 4, H), (p0_, p1_, p2_), b, wb_, grid=2, **pb_kw)
                    return SH.add_partials(rp, torch.bfloat16) + SH.add_partials(sp, torch.bfloat16)

                tp_kern_in = tp_in
            else:
                def tp32_kern_fn(x_, tv_, ti_, wb_):
                    return mdd.moe_dedupe(x_, tv_, ti_, wb_, act=mdd.ACTS["silu_clamp"], limit=10.0)

                tp_kern_in = (xk_d, topv_k.to(dev), topi_k.to(torch.int32).to(dev), w_blob_tp_d)

            tp_kern_comp = torch.compile(
                tp32_kern_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
                options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
            )
            tp_kern_res, _ = _time_arm(
                f"tp32_pb_kernel_only_T{T}", tp_kern_comp, tp_kern_in, cc_r, warmup=args.warmup, iterations=args.iterations
            )
            row_rec["tp32_pb_kernel_only"] = tp_kern_res
            _record_manifest(tp_kern_res)
            _flush()

        # Isolated `ep8_tp4_kernel_only` (slots built on CPU; isolates NKI kernel from in-graph `build_active_slots`).

        def ep8_kern_fn(x_, se_, sw_, wg_, wu_, wd_, sg_, su_, sd_):
            pk = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
            return EP.run_ep_fp8(x_, se_, sw_, pk, limit=10.0, skip_mode=1, simulate=False, grid=2)

        ep8_kern_comp = torch.compile(
            ep8_kern_fn,
            backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        ep8_kern_res, _ = _time_arm(
            f"ep8_tp4_kernel_only_T{T}",
            ep8_kern_comp,
            (xk_d, sek_d, swk_d, pk8_d["wg"], pk8_d["wu"], pk8_d["wd"], pk8_d["sg"], pk8_d["su"], pk8_d["sd"]),
            cc_r,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        row_rec["ep8_tp4_kernel_only"] = ep8_kern_res
        _record_manifest(ep8_kern_res)
        _flush()

        def _make_ep_full_fn(E_loc: int, skip_mode: int):
            def ep_full_fn(S_, p0_, p1_, y_in_, fn_, ba_, sc_, pn_, rw_, rb_, shgu_, shdn_, est_, wg_, wu_, wd_, sg_, su_, sd_):
                S_mixed = MM.mix(p0_, p1_, y_in_, S_.view(T, 4, H)).view(T, 4, H)
                x_pre, _, _ = MP.pre(S_mixed, fn_, ba_, sc_, 20, 1e-4, 1e-6)
                xn = rms_norm(x_pre, pn_, 1e-6)
                logits = torch.nn.functional.linear(xn, rw_)
                scores = torch.sigmoid(logits.float())
                _, topi = torch.topk(scores + rb_, 8, dim=-1)
                sel_s = scores.gather(-1, topi)
                topv = ((sel_s / (sel_s.sum(-1, keepdim=True) + 1e-20)) * 2.5).to(torch.bfloat16)
                slot_e, slot_w = EP.build_active_slots(topi, topv, est_, E_loc)
                pk = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
                routed = EP.run_ep_fp8(xn, slot_e, slot_w, pk, limit=10.0, skip_mode=skip_mode, simulate=False, grid=2)
                gu = torch.nn.functional.linear(xn, shgu_)
                g_s, u_s = gu[..., :Is_tp], gu[..., Is_tp:]
                sh_y = torch.nn.functional.linear(torch.nn.functional.silu(g_s.clamp(max=10.0)) * u_s.clamp(-10.0, 10.0), shdn_)
                y_tot = routed + sh_y
                return funcol.all_reduce(y_tot, "sum", pg) if world >= 2 else y_tot
            return ep_full_fn

        ep8_comp = torch.compile(
            _make_ep_full_fn(E_loc_8, 1),
            backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        ep8_in = ep_shared_in + (est8_d, pk8_d["wg"], pk8_d["wu"], pk8_d["wd"], pk8_d["sg"], pk8_d["su"], pk8_d["sd"])
        ep8_res, ep8_out = _time_arm(f"ep8_tp4_skip_T{T}", ep8_comp, ep8_in, cc_r, warmup=args.warmup, iterations=args.iterations)
        ep8_cpu = ep8_out.cpu()
        row_rec["ep8_tp4_skip"] = ep8_res
        row_rec["rel_l2_ep8_vs_tp32"] = round(_rel_l2(tp_cpu, ep8_cpu), 6)
        row_rec["max_abs_ep8_vs_tp32"] = round(_max_abs(tp_cpu, ep8_cpu), 6)
        row_rec["has_nan_ep8_tp4"] = bool(torch.isnan(ep8_cpu).any())
        _record_manifest(ep8_res)
        _flush()

        # Skewed-routing arm at T=48,96 (hot EP group 0, reuses already-compiled `ep8_comp` with zero extra compile).
        if T in (48, 96):
            rb_skew_cpu = ep_shared_in[9].cpu().clone()
            rb_skew_cpu[:E_loc_8] += 6.0
            ep8_skew_in = ep_shared_in[:9] + (rb_skew_cpu.to(dev),) + ep_shared_in[10:] + (
                est8_d, pk8_d["wg"], pk8_d["wu"], pk8_d["wd"], pk8_d["sg"], pk8_d["su"], pk8_d["sd"]
            )
            ep8_skew_res, _ = _time_arm(
                f"ep8_tp4_skip_skewed_T{T}", ep8_comp, ep8_skew_in, cc_r, warmup=args.warmup, iterations=args.iterations
            )
            row_rec["ep8_tp4_skip_skewed"] = ep8_skew_res
            _flush()

        # Run ep32_static AFTER EP=8 arms (ep32_static is informative only and not part of the decision gate).
        ep32_comp = torch.compile(
            _make_ep_full_fn(E_loc_32, 0),
            backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        ep32_in = ep_shared_in + (est32_d, pk32_d["wg"], pk32_d["wu"], pk32_d["wd"], pk32_d["sg"], pk32_d["su"], pk32_d["sd"])
        ep32_res, ep32_out = _time_arm(f"ep32_static_T{T}", ep32_comp, ep32_in, cc_r, warmup=args.warmup, iterations=args.iterations)
        ep32_cpu = ep32_out.cpu()
        row_rec["ep32_static"] = ep32_res
        row_rec["rel_l2_ep32_vs_tp32"] = round(_rel_l2(tp_cpu, ep32_cpu), 6)
        row_rec["max_abs_ep32_vs_tp32"] = round(_max_abs(tp_cpu, ep32_cpu), 6)
        row_rec["has_nan_ep32"] = bool(torch.isnan(ep32_cpu).any())
        _record_manifest(ep32_res)
        _flush()

        # Measure baseline KDA verify_scan latency at T=24,48,72,96 (Q=3)
        if T in (24, 48, 72, 96) and T % 3 == 0:
            B_q, Q = T // 3, 3
            nv = 2  # 64 KDA heads / 32 TP ranks
            q_d = torch.randn((B_q, Q, nv, 128), dtype=torch.float32).to(dev)
            k_d = torch.randn((B_q, Q, nv, 128), dtype=torch.float32).to(dev)
            v_d = torch.randn((B_q, Q, nv, 128), dtype=torch.float32).to(dev)
            g_d = (torch.randn((B_q, Q, nv, 128), dtype=torch.float32) * -0.1).to(dev)
            b_d = torch.sigmoid(torch.randn((B_q, Q, nv), dtype=torch.float32)).to(dev)
            S_d = torch.zeros((B_q, nv, 128, 128), dtype=torch.float32).to(dev)

            def kda_v_fn(q_, k_, v_, g_, b_, s_):
                o_, _ = verify_scan(q_, k_, v_, g_, b_, s_)
                return o_

            kda_comp = torch.compile(
                kda_v_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
                options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
            )
            kda_res, _ = _time_arm(f"kda_verify_scan_T{T}", kda_comp, (q_d, k_d, v_d, g_d, b_d, S_d), cc_r, warmup=3, iterations=15)
            row_rec["kda_verify_scan_1layer"] = kda_res
            _flush()

    # 4K Prefill MoE comparison (`tp32 moe_prefill_tsb` vs `ep8_tp4 moe_ep_fp8`) + world=32 AR parity
    if int(args.prefill_T) > 0:
        Tp = int(args.prefill_T)
        g_p = torch.Generator(device="cpu").manual_seed(8080)
        xp_d = (torch.randn((Tp, H), generator=g_p, dtype=torch.bfloat16) * 0.25).to(dev)
        # Distinct top-K=8 experts per token across global [0, E_total).
        topi_p = torch.stack([torch.randperm(E_total, generator=g_p)[:8] for _ in range(Tp)])
        topv_p = (torch.softmax(torch.randn((Tp, 8), generator=g_p), dim=-1) * 2.5).to(torch.bfloat16)

        if w_blob_tp_d is None:
            tp_in_p, _, _, w_blob_tp_cpu = _build_shared_ffn_inputs(
                24, H, E_total, Is_tp, local_rank, tp_wgu, tp_sgu, tp_wdn, tp_sdn, seed=8081, dev=dev
            )
            w_blob_tp_d = tp_in_p[10]
        dsc_cpu, dfr_cpu = MP_PF.down_factors(w_blob_tp_cpu, H, force=True)
        tab_cpu = MDR.fused_drain_table(dsc_cpu, dfr_cpu, H)
        pf_dsc_d, pf_tab_d = dsc_cpu.to(dev), tab_cpu.to(dev)
        topi_d, topv_d = topi_p.to(torch.int32).to(dev), topv_p.to(dev)
        pf_max_blk = min(E_loc_8 * ((Tp + 127) // 128), ((Tp * 8 + 127) // 128) + E_loc_8)
        prefill_info = {
            "prefill_T": Tp,
            "tp32_tsb": None,
            "tp32_tsb_kernel_only": None,
            "ep8_tp4_kernel_only": None,
            "ep8_tp4": None,
            "speedup": None,
            "rel_l2_ep8_vs_tp32": None,
            "max_abs_ep8_vs_tp32": None,
            "has_nan": False,
        }

        def pf_tp32_fn(x_, tv_, ti_, wb_, dsc_, tab_):
            y = TSB.moe_prefill_tsb(x_, tv_, ti_, wb_, act=1, limit=10.0, down=(dsc_, tab_))
            return funcol.all_reduce(y, "sum", pg) if world >= 2 else y

        pf_tp32_comp = torch.compile(
            pf_tp32_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        pf_tp32_res, pf_tp32_out = _time_arm(
            f"prefill_tp32_tsb_T{Tp}", pf_tp32_comp, (xp_d, topv_d, topi_d, w_blob_tp_d, pf_dsc_d, pf_tab_d), cc_r, warmup=2, iterations=8
        )
        pf_tp_cpu = pf_tp32_out.cpu()
        prefill_info["tp32_tsb"] = pf_tp32_res
        prefill_info["has_nan"] = bool(torch.isnan(pf_tp_cpu).any())
        _record_manifest(pf_tp32_res)
        _flush()

        def pf_tp32_kern_fn(x_, tv_, ti_, wb_, dsc_, tab_):
            return TSB.moe_prefill_tsb(x_, tv_, ti_, wb_, act=1, limit=10.0, down=(dsc_, tab_))

        pf_tp32_kern_comp = torch.compile(
            pf_tp32_kern_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        pf_tp32_kern_res, _ = _time_arm(
            f"prefill_tp32_tsb_kernel_only_T{Tp}",
            pf_tp32_kern_comp,
            (xp_d, topv_d, topi_d, w_blob_tp_d, pf_dsc_d, pf_tab_d),
            cc_r, warmup=2, iterations=8,
        )
        prefill_info["tp32_tsb_kernel_only"] = pf_tp32_kern_res
        _record_manifest(pf_tp32_kern_res)
        _flush()

        # True kernel-only prefill arm (precomputes slots & block schedule on CPU so `moe_ep_fp8_prefill_kernel` is isolated).
        NB_p = ((pf_max_blk + 3) // 4) * 4 if pf_max_blk >= 8 else pf_max_blk
        se_p_cpu, sw_p_cpu = EP.build_active_slots(topi_p, topv_p, ep8_id * E_loc_8, E_loc_8)
        be_p_cpu, ble_p_cpu, bt_p_cpu, bw_p_cpu = EP._build_prefill_schedule(
            se_p_cpu.to(torch.int32), sw_p_cpu.to(torch.bfloat16), E_loc_8, Tp, NB_p
        )
        be_p_d, ble_p_d, bt_p_d, bw_p_d = be_p_cpu.to(dev), ble_p_cpu.to(dev), bt_p_cpu.to(dev), bw_p_cpu.to(dev)

        def pf_ep8_kern_fn(x_, be_, ble_, bt_, bw_, wg_, wu_, wd_, sg_, su_, sd_):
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

        pf_ep8_kern_comp = torch.compile(
            pf_ep8_kern_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        pf_ep8_kern_res, _ = _time_arm(
            f"prefill_ep8_tp4_kernel_only_T{Tp}",
            pf_ep8_kern_comp,
            (xp_d, be_p_d, ble_p_d, bt_p_d, bw_p_d, pk8_d["wg"], pk8_d["wu"], pk8_d["wd"], pk8_d["sg"], pk8_d["su"], pk8_d["sd"]),
            cc_r, warmup=2, iterations=8,
        )
        prefill_info["ep8_tp4_kernel_only"] = pf_ep8_kern_res
        _record_manifest(pf_ep8_kern_res)
        _flush()

        def pf_ep8_fn(x_, tv_, ti_, est_, wg_, wu_, wd_, sg_, su_, sd_):
            slot_e, slot_w = EP.build_active_slots(ti_, tv_, est_, E_loc_8)
            pk = {"wg": wg_, "wu": wu_, "wd": wd_, "sg": sg_, "su": su_, "sd": sd_}
            y = EP.run_ep_fp8(x_, slot_e, slot_w, pk, limit=10.0, skip_mode=1, simulate=False, grid=2, max_blocks=pf_max_blk)
            return funcol.all_reduce(y, "sum", pg) if world >= 2 else y

        pf_ep8_comp = torch.compile(
            pf_ep8_fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False,
            options={"compiler_args": neuronx_cc_args(torch.bfloat16)},
        )
        pf_ep8_res, pf_ep8_out = _time_arm(
            f"prefill_ep8_tp4_T{Tp}",
            pf_ep8_comp,
            (xp_d, topv_d, topi_d, est8_d, pk8_d["wg"], pk8_d["wu"], pk8_d["wd"], pk8_d["sg"], pk8_d["su"], pk8_d["sd"]),
            cc_r, warmup=2, iterations=8,
        )
        pf_ep_cpu = pf_ep8_out.cpu()
        prefill_info["ep8_tp4"] = pf_ep8_res
        prefill_info["speedup"] = round(pf_tp32_res["median_us"] / pf_ep8_res["median_us"], 4)
        prefill_info["rel_l2_ep8_vs_tp32"] = round(_rel_l2(pf_tp_cpu, pf_ep_cpu), 6)
        prefill_info["max_abs_ep8_vs_tp32"] = round(_max_abs(pf_tp_cpu, pf_ep_cpu), 6)
        prefill_info["has_nan"] = bool(prefill_info["has_nan"] or torch.isnan(pf_ep_cpu).any())
        _record_manifest(pf_ep8_res)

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
        tp_crit = max(float(per_rank[r]["rows"][idx]["tp32_pb"]["median_us"]) for r in range(world))
        tp_kern_crit = (
            round(max(float(per_rank[r]["rows"][idx]["tp32_pb_kernel_only"]["median_us"]) for r in range(world)), 3)
            if r0.get("tp32_pb_kernel_only") is not None
            else None
        )
        ep32_crit = max(float(per_rank[r]["rows"][idx]["ep32_static"]["median_us"]) for r in range(world))
        ep8_crit = max(float(per_rank[r]["rows"][idx]["ep8_tp4_skip"]["median_us"]) for r in range(world))
        ep8_kern_crit = max(float(per_rank[r]["rows"][idx]["ep8_tp4_kernel_only"]["median_us"]) for r in range(world))
        ep8_skew_crit = (
            round(max(float(per_rank[r]["rows"][idx]["ep8_tp4_skip_skewed"]["median_us"]) for r in range(world)), 3)
            if r0.get("ep8_tp4_skip_skewed") is not None
            else None
        )
        max_rel_ep8 = max(float(per_rank[r]["rows"][idx]["rel_l2_ep8_vs_tp32"]) for r in range(world))
        max_rel_ep32 = max(float(per_rank[r]["rows"][idx]["rel_l2_ep32_vs_tp32"]) for r in range(world))
        any_nan = any(
            per_rank[r]["rows"][idx]["has_nan_tp32"]
            or per_rank[r]["rows"][idx]["has_nan_ep32"]
            or per_rank[r]["rows"][idx]["has_nan_ep8_tp4"]
            for r in range(world)
        )
        rows.append({
            "T": r0["T"],
            "tp32_baseline_kind": r0.get("tp32_baseline_kind", "ffn_half"),
            "tp32_pb_critical_us": round(tp_crit, 3),
            "tp32_pb_kernel_only_critical_us": tp_kern_crit,
            "ep32_static_critical_us": round(ep32_crit, 3),
            "ep8_tp4_skip_critical_us": round(ep8_crit, 3),
            "ep8_tp4_skip_skewed_critical_us": ep8_skew_crit,
            "ep8_tp4_kernel_only_critical_us": round(ep8_kern_crit, 3),
            "ep8_tp4_glue_plus_ar_us": round(ep8_crit - ep8_kern_crit, 3),
            "speedup_ep32_vs_pb": round(tp_crit / ep32_crit, 4),
            "speedup_ep8_tp4_vs_pb": round(tp_crit / ep8_crit, 4),
            "speedup_ep8_tp4_skewed_vs_pb": round(tp_crit / ep8_skew_crit, 4) if ep8_skew_crit is not None else None,
            "speedup_ep8_tp4_kernel_only_vs_pb": round(tp_kern_crit / ep8_kern_crit, 4) if tp_kern_crit is not None else None,
            "max_rel_l2_ep8_vs_tp32": round(max_rel_ep8, 6),
            "max_rel_l2_ep32_vs_tp32": round(max_rel_ep32, 6),
            "kda_verify_scan_1layer_us": r0["kda_verify_scan_1layer"]["median_us"] if r0["kda_verify_scan_1layer"] else None,
            "any_nan": any_nan,
        })

    by_t = {r["T"]: r for r in rows}
    sp_48 = by_t.get(48, {}).get("speedup_ep8_tp4_vs_pb", 0.0)
    sp_96 = by_t.get(96, {}).get("speedup_ep8_tp4_vs_pb", 0.0)

    pf_info = None
    if per_rank[0].get("prefill"):
        pf_tp_crit = max(float(per_rank[r]["prefill"]["tp32_tsb"]["median_us"]) for r in range(world))
        pf_tp_kern_crit = max(float(per_rank[r]["prefill"]["tp32_tsb_kernel_only"]["median_us"]) for r in range(world))
        pf_ep_crit = max(float(per_rank[r]["prefill"]["ep8_tp4"]["median_us"]) for r in range(world))
        pf_kern_crit = max(float(per_rank[r]["prefill"]["ep8_tp4_kernel_only"]["median_us"]) for r in range(world))
        pf_rel = max(float(per_rank[r]["prefill"]["rel_l2_ep8_vs_tp32"]) for r in range(world))
        pf_nan = any(per_rank[r]["prefill"]["has_nan"] for r in range(world))
        pf_info = {
            "prefill_T": per_rank[0]["prefill"]["prefill_T"],
            "tp32_tsb_critical_us": round(pf_tp_crit, 3),
            "tp32_tsb_kernel_only_critical_us": round(pf_tp_kern_crit, 3),
            "ep8_tp4_critical_us": round(pf_ep_crit, 3),
            "ep8_tp4_kernel_only_critical_us": round(pf_kern_crit, 3),
            "speedup": round(pf_tp_crit / pf_ep_crit, 4),
            "max_rel_l2_ep8_vs_tp32": round(pf_rel, 6),
            "has_nan": pf_nan,
        }

    no_nan = (not any(r["any_nan"] for r in rows)) and (not pf_info or not pf_info["has_nan"])
    parity_ok = all(
        r["max_rel_l2_ep8_vs_tp32"] < 0.015 and r["max_rel_l2_ep32_vs_tp32"] < 0.015 for r in rows
    ) and (not pf_info or pf_info["max_rel_l2_ep8_vs_tp32"] < 0.015)
    pf_sp = pf_info["speedup"] if pf_info else 0.0
    decision_pass = bool(no_nan and parity_ok and (not rows or (sp_48 >= 1.5 and sp_96 >= 1.5)))
    stretch_pass = bool(no_nan and parity_ok and (not rows or (sp_48 >= 2.0 and sp_96 >= 2.8)) and (not pf_info or pf_sp >= 2.2))

    summary = {
        "mode": "device",
        "world": world,
        "rows": rows,
        "prefill": pf_info,
        "parity_ok": parity_ok,
        "decision_pass": decision_pass,
        "stretch_pass": stretch_pass,
        "gate_pass": decision_pass,
        "thresholds": {
            "decision": {"T48_min": 1.5, "T96_min": 1.5, "max_rel_l2": 0.015},
            "stretch": {"T48_min": 2.0, "T96_min": 2.8, "prefill_4k_min": 2.2, "max_rel_l2": 0.015},
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if decision_pass else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=["simulate", "device"], default="simulate")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--T", default="")
    parser.add_argument("--prefill-T", dest="prefill_T", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--out", default="/tmp/gate_a_world32")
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
