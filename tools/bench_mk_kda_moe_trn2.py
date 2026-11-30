#!/usr/bin/env python3
"""Benchmark & parity gate for whole-layer `mk_kda_moe_layer` (`ffn_mode=0,1`, `cc_mode=0,1,2`) vs split `kda_shell + ffn_half`.

Supports both single-rank compute-only checks (`--world 1`, `cc=0`) and multi-rank collective runs
(`--world 32 --mode device`, `cc=1`, `cc_mode=1` using `split_h=1` SBUF vs `kda_shell + funcol.all_reduce + ffn_half`).

Local simulation ($0):
  python3.12 -B tools/bench_mk_kda_moe_trn2.py --mode simulate --T 16,24 --out /tmp/bench-mk-sim

Trn2 single-core device compute-only check (`world=1, cc=0`):
  TRNRT_DMA_HW=1 python3 -B tools/bench_mk_kda_moe_trn2.py --mode device --world 1 --T 24,32 --out /tmp/bench-mk-w1

Trn2 8-chip full-collective check (`world=32, cc=1`):
  TRNRT_DMA_HW=1 python3 -B tools/bench_mk_kda_moe_trn2.py --mode device --world 32 --T 24,32 --out /tmp/bench-mk-w32
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_fixture(T: int, *, H: int, E: int, Is: int, seed: int = 23, kda_seed: int | None = None):
    import torch

    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import kda_shell as KS
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import shell as SH
    from trnrt.models.quant import quantize_fp8_rows

    nv, D, K_conv, LB, rms_eps = 2, 128, 4, -5.0, 1e-5
    CD = 3 * nv * D
    hc, iters, hc_eps = 4, 20, 1e-6
    npg = 2
    g = torch.Generator().manual_seed(seed + T)
    gk = g if kda_seed is None else torch.Generator().manual_seed(kda_seed)

    def wk(*shape, s=0.02):
        return (torch.randn(*shape, generator=gk) * s).bfloat16()

    wcat = torch.cat([wk(CD, H), wk(D, H), wk(D, H), wk(nv, H)])
    conv_w = wk(CD, K_conv, s=0.3)
    f_b = wk(nv * D, D, s=0.1)
    g_b = wk(nv * D, D, s=0.1)
    dt_bias = torch.randn(nv * D, generator=gk) * 0.5
    A_log = torch.randn(nv, generator=gk) * 0.3
    o_norm = 1 + torch.randn(D, generator=gk) * 0.1
    out_w = wk(H, nv * D)
    in_norm = (1 + torch.randn(H, generator=gk) * 0.1).bfloat16()
    kda_fn = (torch.randn(2 * hc + hc * hc, hc * H, generator=gk) * 0.02).bfloat16()
    kda_base = torch.randn(2 * hc + hc * hc, generator=gk) * 0.5
    kda_scale = torch.rand(3, generator=gk) + 0.5

    kt = KS.arrange(
        wcat, conv_w, f_b, g_b, dt_bias, out_w, kda_fn, in_norm, A_log, o_norm,
        kda_base, kda_scale, nv, npg, hc,
    )
    kda_blobs = KS.pack(kt, H, nv, K_conv, npg, hc)

    R = T + 4
    conv_state = torch.randn(R, K_conv - 1, CD, generator=g).bfloat16()
    rec_state = torch.randn(R, nv, D, D, generator=g) * 0.1
    conv_state[-1] = 0
    rec_state[-1] = 0
    positions = torch.arange(T, dtype=torch.int64) + 3
    slots = SH.slots(torch.arange(1, T + 1, dtype=torch.int64), positions, SH.start_row(R))
    S = (torch.randn(T, hc, H, generator=g) * 0.5).bfloat16()
    pend = (
        torch.rand(T, hc, generator=g) * 2.0,
        torch.softmax(torch.randn(T, hc, hc, generator=g), -1),
        (torch.randn(npg, T, H, generator=g) * 0.3).bfloat16(),
    )

    router = (torch.randn(E, H, generator=g) * (H**-0.5)).bfloat16()
    router_bias = (torch.randn(E, generator=g) * 0.05).float()
    sgu, sgu_s = quantize_fp8_rows(torch.randn(2 * Is, H, generator=g) * 0.05)
    sdn, sdn_s = quantize_fp8_rows(torch.randn(H, Is, generator=g) * 0.05)
    ffn_fn = (torch.randn(2 * hc + hc * hc, hc * H, generator=g) * 0.02).bfloat16()
    ffn_base = torch.randn(2 * hc + hc * hc, generator=g) * 0.5
    ffn_scale = torch.rand(3, generator=g) + 0.5
    post_norm = (1.0 + 0.1 * torch.randn(H, generator=g)).bfloat16()
    ffn_blobs = FH.pack(router, router_bias, sgu, sgu_s, sdn, sdn_s, ffn_fn, post_norm, ffn_base, ffn_scale, npg=npg)

    P = 128
    w_gu = (torch.randn(E, P, H, generator=g) * 0.25).to(torch.float8_e4m3fn)
    s_gu = (0.01 + 0.02 * torch.rand(E, P, H // P, generator=g)).float()
    w_dn = (torch.randn(E, P // 2, H, generator=g) * 0.25).to(torch.float8_e4m3fn)
    s_dn = (0.01 + 0.02 * torch.rand(E, 1, H, generator=g)).float()
    w_blob = mdd.pack(w_gu, s_gu, w_dn, s_dn)

    return dict(
        S=S,
        pend=pend,
        slots=slots,
        conv_state=conv_state,
        rec_state=rec_state,
        kda_blobs=kda_blobs,
        ffn_blobs=ffn_blobs,
        w_blob=w_blob,
        H=H,
        nv=nv,
        hc=hc,
        iters=iters,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        lb=LB,
        Is=Is,
        K=8,
        ffn_scale=2.5,
        limit=10.0,
    )


def _compare(ref, got, *, ffn_mode: int) -> dict[str, Any]:
    """Compare whole-layer outputs `(Sn, post_f, comb_f, y, conv_o, rec_o)` against split `(..., y_double, y_single, conv_o, rec_o)`."""
    import torch

    y_ref = ref[4] if ffn_mode == 0 else ref[3]
    y_tol = 0.005 if ffn_mode == 0 else 0.02
    sn_d = float((ref[0].float() - got[0].float()).abs().max())
    p_d = float((ref[1].float() - got[1].float()).abs().max())
    c_d = float((ref[2].float() - got[2].float()).abs().max())
    y_rel = float(torch.linalg.norm(got[3].float() - y_ref.float()) / torch.linalg.norm(y_ref.float()).clamp(min=1e-12))
    y_max = float((got[3].float() - y_ref.float()).abs().max())
    conv_d = float((ref[5].float() - got[4].float()).abs().max())
    rec_d = float((ref[6].float() - got[5].float()).abs().max())
    ok = (
        sn_d == 0.0
        and p_d <= 1e-4
        and c_d <= 1e-4
        and y_rel <= y_tol
        and conv_d <= 2e-3
        and rec_d <= 1e-4
        and float(got[3].abs().max()) > 0.0
    )
    return {
        "parity_pass": ok,
        "y_ref_kind": "single_rounding" if ffn_mode == 0 else "double_rounding",
        "y_rel_l2_limit": y_tol,
        "sn_max_abs_diff": sn_d,
        "post_max_abs_diff": p_d,
        "comb_max_abs_diff": c_d,
        "y_max_abs_diff": y_max,
        "y_rel_l2": y_rel,
        "conv_max_abs_diff": conv_d,
        "rec_max_abs_diff": rec_d,
    }


def _split_sim(fx: dict[str, Any]) -> tuple:
    import torch

    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import kda_shell as KS
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import rowiso as RI
    from trnrt.kernels import shell as SH

    S1, post_a, comb_a, Pp, conv_o, rec_o = KS.run(
        fx["S"], fx["kda_blobs"], fx["conv_state"].clone(), fx["rec_state"].clone(), fx["slots"],
        H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
        lb=fx["lb"], pend=fx["pend"], simulate=True, grid=2, fin=RI.FIN,
    )
    y_sum = Pp.float().sum(0).to(torch.bfloat16)
    Y_mid = torch.stack([y_sum, torch.zeros_like(y_sum)], dim=0)
    Sn, post_f, comb_f, rp, sp = FH.run(
        S1, (post_a, comb_a, Y_mid), fx["ffn_blobs"], fx["w_blob"],
        Is=fx["Is"], K=fx["K"], scale=fx["ffn_scale"], group=mdd.group_size(1), ring=3, limit=fx["limit"],
        rsp=0, hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
        simulate=True, grid=2, fin=RI.FIN,
    )
    y_double = (SH.add_partials(rp, torch.bfloat16).float() + SH.add_partials(sp, torch.bfloat16).float()).to(torch.bfloat16)
    y_single = (rp.float().sum(0) + sp.float().sum(0)).to(torch.bfloat16)
    return Sn, post_f, comb_f, y_double, y_single, conv_o, rec_o


def _pack_static_dev(fx: dict[str, Any], dev) -> list:
    import torch

    return [
        fx["S"].to(dev),
        fx["pend"][0].float().to(dev),
        fx["pend"][1].float().to(dev),
        fx["pend"][2].to(dev),
        fx["kda_blobs"][torch.bfloat16].to(dev),
        fx["kda_blobs"][torch.float32].to(dev),
        None,
        None,
        fx["slots"].to(dev),
        fx["ffn_blobs"]["fn"].to(dev),
        fx["ffn_blobs"]["base"].to(dev),
        fx["ffn_blobs"]["scale"].to(dev),
        fx["ffn_blobs"]["post_norm"].to(dev),
        fx["ffn_blobs"][torch.bfloat16].to(dev),
        fx["ffn_blobs"][torch.float32].to(dev),
        fx["w_blob"].to(dev),
    ]


def _device_inputs(static_dev: list, fx: dict[str, Any], dev) -> list:
    """Return compiled-fn arguments with freshly cloned `conv_state` and `rec_state` on `dev`."""
    out = list(static_dev)
    out[6] = fx["conv_state"].clone().to(dev)
    out[7] = fx["rec_state"].clone().to(dev)
    return out


def _sync_outs(outs) -> None:
    _ = outs[0][0, 0, 0].cpu().item()


def _time_dev(fn, inputs, *, warmup: int, iterations: int):
    """Run 2-deep pipelined warmup + 3 timed iteration windows on Neuron (stays <= libnrt queue depth 3)."""
    import torch

    with torch.no_grad():
        if warmup > 0:
            prev = fn(*inputs)
            for _ in range(warmup - 1):
                curr = fn(*inputs)
                _sync_outs(prev)
                prev = curr
            _sync_outs(prev)

        wins = []
        last = None
        for _ in range(3):
            t0 = time.perf_counter()
            prev = fn(*inputs)
            for _ in range(max(iterations - 1, 0)):
                curr = fn(*inputs)
                _sync_outs(prev)
                prev = curr
            _sync_outs(prev)
            wins.append((time.perf_counter() - t0) * 1e6 / float(iterations))
            last = prev
    return {"windows_us": [round(w, 3) for w in wins], "median_us": round(statistics.median(wins), 3)}, [o.cpu() for o in last]


def _write_summary(out_dir: Path, *, mode: str, world: int, scope: str, rows: list[dict[str, Any]]) -> bool:
    all_pass = bool(rows) and all(r["status"] == "pass" for r in rows)
    summary = {
        "mode": mode,
        "world": world,
        "scope": scope,
        "rows": rows,
        "all_pass": all_pass,
        "serving_accuracy_note": (
            "Synthetic random-weight kernel parity only; serving promotion requires full GSM8K >= 94% "
            "real-acceptance verification on Trn2."
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return all_pass


def _world_worker(
    rank: int,
    world: int,
    port: int,
    t_list: list[int],
    H: int,
    E: int,
    Is: int,
    warmup: int,
    iterations: int,
    out_dir_str: str,
):
    out_dir = Path(out_dir_str)
    tmp_dir = out_dir / f"tmp_r{rank}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TRNRT_NUMA_PIN_OPTIONAL"] = "1"
    os.environ.setdefault("TRNRT_DMA_HW", "1")
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
    os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(out_dir / f"lnl_cache_r{rank}")

    from trnrt import platform
    from trnrt.engine import tp

    tp.neuron_env(rank, port, core_base=0, world=world if rank == 0 else None)
    tp.init_rank(rank, world, port)
    platform.configure_runtime_env()
    import libtorch_neuronx_lite  # noqa: F401

    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as funcol

    from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import kda_shell as KS
    from trnrt.kernels import mk_kda_moe_layer as MKM
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import rowiso as RI
    from trnrt.kernels import shell as SH

    dev = torch.device("neuron:0")
    be = canonical_neuron_backend()
    opts = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
    scope = f"full world={world} collective (cc=1)"
    rows: list[dict[str, Any]] = []

    for T in t_list:
        fx = _build_fixture(T, H=H, E=E, Is=Is, seed=23, kda_seed=23 + T + 101 * rank)
        static_dev = _pack_static_dev(fx, dev)

        def split_fn(S, p0, c0, y0, kbb, kbf, cs, rs, sl, fnb, fb_b, fb_s, pnorm, fbb, fbf, wb):
            S1, pa, ca, Pp, co, ro = KS.run(
                S, {torch.bfloat16: kbb, torch.float32: kbf}, cs, rs, sl,
                H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
                lb=fx["lb"], pend=(p0, c0, y0), grid=2, fin=RI.FIN,
            )
            y_sum = Pp.float().sum(0).to(torch.bfloat16)
            y_ar = funcol.all_reduce(y_sum, "sum", dist.group.WORLD)
            Ym = torch.stack([y_ar, torch.zeros_like(y_ar)], dim=0)
            Sn, pf, cf, rp, sp = FH.run(
                S1, (pa, ca, Ym), {"fn": fnb, "base": fb_b, "scale": fb_s, "post_norm": pnorm, torch.bfloat16: fbb, torch.float32: fbf},
                wb, Is=fx["Is"], K=fx["K"], scale=fx["ffn_scale"], group=mdd.group_size(1), ring=3, limit=fx["limit"],
                rsp=0, hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"], grid=2, fin=RI.FIN,
            )
            y_double = (SH.add_partials(rp, torch.bfloat16).float() + SH.add_partials(sp, torch.bfloat16).float()).to(torch.bfloat16)
            y_single = (rp.float().sum(0) + sp.float().sum(0)).to(torch.bfloat16)
            return Sn, pf, cf, y_double, y_single, co, ro

        torch._dynamo.reset()
        split_c = torch.compile(split_fn, backend=be, fullgraph=True, dynamic=False, options=opts)
        with torch.no_grad():
            split_parity_out = [o.cpu() for o in split_c(*_device_inputs(static_dev, fx, dev))]
        split_t, _ = _time_dev(split_c, _device_inputs(static_dev, fx, dev), warmup=warmup, iterations=iterations)

        split_med_t = torch.tensor([float(split_t["median_us"])], dtype=torch.float64)
        dist.all_reduce(split_med_t, op=dist.ReduceOp.MAX)
        split_max_us = round(float(split_med_t[0].item()), 3)

        for ffn_mode, cc_mode in ((0, 0), (0, 1), (1, 0), (1, 1)):
            def whole_fn(S, p0, c0, y0, kbb, kbf, cs, rs, sl, fnb, fb_b, fb_s, pnorm, fbb, fbf, wb, fm=ffn_mode, cm=cc_mode):
                return MKM.run(
                    S, {torch.bfloat16: kbb, torch.float32: kbf}, cs, rs, sl,
                    {"fn": fnb, "base": fb_b, "scale": fb_s, "post_norm": pnorm, torch.bfloat16: fbb, torch.float32: fbf},
                    wb, H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
                    lb=fx["lb"], Is=fx["Is"], K=fx["K"], ffn_scale=fx["ffn_scale"], limit=fx["limit"], rsp=0,
                    pend=(p0, c0, y0), vq=1, fin=RI.FIN, world=world, cc=1, cc_mode=cm, ffn_mode=fm, grid=2,
                )

            torch._dynamo.reset()
            whole_c = torch.compile(whole_fn, backend=be, fullgraph=True, dynamic=False, options=opts)
            with torch.no_grad():
                whole_parity_out = [o.cpu() for o in whole_c(*_device_inputs(static_dev, fx, dev))]
            whole_t, _ = _time_dev(whole_c, _device_inputs(static_dev, fx, dev), warmup=warmup, iterations=iterations)
            parity = _compare(split_parity_out, whole_parity_out, ffn_mode=ffn_mode)

            fail_t = torch.tensor([0 if parity["parity_pass"] else 1], dtype=torch.int64)
            max_stats = torch.tensor(
                [float(parity["y_rel_l2"]), float(parity["sn_max_abs_diff"]), float(whole_t["median_us"])],
                dtype=torch.float64,
            )
            dist.all_reduce(fail_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_stats, op=dist.ReduceOp.MAX)
            all_ranks_pass = int(fail_t[0].item()) == 0
            whole_max_us = round(float(max_stats[2].item()), 3)

            row = {
                "T": T,
                "mode": "device",
                "world": world,
                "scope": scope,
                "ffn_mode": ffn_mode,
                "cc_mode": cc_mode,
                "split_rank0": split_t,
                "whole_rank0": whole_t,
                "split_max_rank_median_us": split_max_us,
                "whole_max_rank_median_us": whole_max_us,
                "speedup_rank0": round(split_t["median_us"] / whole_t["median_us"], 4),
                "speedup_critical_rank": round(split_max_us / whole_max_us, 4),
                "parity_rank0": parity,
                "parity_failures_all_ranks": int(fail_t[0].item()),
                "max_y_rel_l2_all_ranks": float(max_stats[0].item()),
                "max_sn_diff_all_ranks": float(max_stats[1].item()),
                "status": "pass" if all_ranks_pass else "parity_failed",
            }
            rows.append(row)
            if rank == 0:
                print(json.dumps(row, indent=2), flush=True)
                _write_summary(out_dir, mode="device", world=world, scope=scope, rows=rows)

    dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("simulate", "device"), default="simulate")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--T", default=None)
    parser.add_argument("--H", type=int, default=None)
    parser.add_argument("--E", type=int, default=None)
    parser.add_argument("--Is", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t_list = [int(x) for x in (args.T or ("24,32" if args.mode == "device" else "16,24")).split(",")]
    H = args.H if args.H is not None else (4096 if args.mode == "device" else 1024)
    E = args.E if args.E is not None else (288 if args.mode == "device" else 24)
    Is = args.Is if args.Is is not None else (64 if args.mode == "device" else 16)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "device" and args.world > 1:
        import torch.multiprocessing as mp

        from trnrt.engine import tp

        port = tp.free_port(0)
        mp.spawn(
            _world_worker,
            args=(args.world, port, t_list, H, E, Is, args.warmup, args.iterations, str(out_dir)),
            nprocs=args.world,
            join=True,
        )
        summary = json.loads((out_dir / "summary.json").read_text())
        return 0 if summary.get("all_pass") else 1

    if args.mode == "simulate":
        os.environ.setdefault("TRNRT_DMA_HW", "1")
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
        os.environ["NKI_PRECISE_FP"] = "1"
    else:
        os.environ.setdefault("TRNRT_DMA_HW", "1")
        os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
        os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(out_dir / "lnl_cache")
        from trnrt import platform

        platform.configure_runtime_env()
        import libtorch_neuronx_lite  # noqa: F401

    import torch

    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import kda_shell as KS
    from trnrt.kernels import mk_kda_moe_layer as MKM
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import rowiso as RI
    from trnrt.kernels import shell as SH

    if args.mode == "simulate":
        SH.programs = lambda: 2

    scope = "compute-only, no collective (world=1, cc=0)"
    rows: list[dict[str, Any]] = []
    for T in t_list:
        fx = _build_fixture(T, H=H, E=E, Is=Is)
        if args.mode == "simulate":
            ref = _split_sim(fx)
            for ffn_mode, cc_mode in ((0, 1), (1, 0), (1, 1), (1, 2)):
                got = MKM.run(
                    fx["S"], fx["kda_blobs"], fx["conv_state"].clone(), fx["rec_state"].clone(), fx["slots"],
                    fx["ffn_blobs"], fx["w_blob"], H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"],
                    hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"], lb=fx["lb"], Is=fx["Is"], K=fx["K"],
                    ffn_scale=fx["ffn_scale"], limit=fx["limit"], rsp=0, pend=fx["pend"], vq=1, fin=RI.FIN,
                    world=1, cc=0, cc_mode=cc_mode, ffn_mode=ffn_mode, grid=2, simulate=True,
                )
                parity = _compare(ref, got, ffn_mode=ffn_mode)
                row = {
                    "T": T,
                    "mode": "simulate",
                    "scope": scope,
                    "ffn_mode": ffn_mode,
                    "cc_mode": cc_mode,
                    "parity": parity,
                    "status": "pass" if parity["parity_pass"] else "parity_failed",
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
                _write_summary(out_dir, mode="simulate", world=1, scope=scope, rows=rows)
        else:
            from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

            dev = torch.device("neuron:0")
            be = canonical_neuron_backend()
            opts = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
            static_dev = _pack_static_dev(fx, dev)

            def split_fn(S, p0, c0, y0, kbb, kbf, cs, rs, sl, fnb, fb_b, fb_s, pnorm, fbb, fbf, wb):
                S1, pa, ca, Pp, co, ro = KS.run(
                    S, {torch.bfloat16: kbb, torch.float32: kbf}, cs, rs, sl,
                    H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
                    lb=fx["lb"], pend=(p0, c0, y0), grid=2, fin=RI.FIN,
                )
                y_sum = Pp.float().sum(0).to(torch.bfloat16)
                Ym = torch.stack([y_sum, torch.zeros_like(y_sum)], dim=0)
                Sn, pf, cf, rp, sp = FH.run(
                    S1, (pa, ca, Ym), {"fn": fnb, "base": fb_b, "scale": fb_s, "post_norm": pnorm, torch.bfloat16: fbb, torch.float32: fbf},
                    wb, Is=fx["Is"], K=fx["K"], scale=fx["ffn_scale"], group=mdd.group_size(1), ring=3, limit=fx["limit"],
                    rsp=0, hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"], grid=2, fin=RI.FIN,
                )
                y_double = (SH.add_partials(rp, torch.bfloat16).float() + SH.add_partials(sp, torch.bfloat16).float()).to(torch.bfloat16)
                y_single = (rp.float().sum(0) + sp.float().sum(0)).to(torch.bfloat16)
                return Sn, pf, cf, y_double, y_single, co, ro

            torch._dynamo.reset()
            split_c = torch.compile(split_fn, backend=be, fullgraph=True, dynamic=False, options=opts)
            with torch.no_grad():
                split_parity_out = [o.cpu() for o in split_c(*_device_inputs(static_dev, fx, dev))]
            split_t, _ = _time_dev(split_c, _device_inputs(static_dev, fx, dev), warmup=args.warmup, iterations=args.iterations)

            for ffn_mode, cc_mode in ((0, 0), (0, 1), (1, 0), (1, 1)):
                def whole_fn(S, p0, c0, y0, kbb, kbf, cs, rs, sl, fnb, fb_b, fb_s, pnorm, fbb, fbf, wb, fm=ffn_mode, cm=cc_mode):
                    return MKM.run(
                        S, {torch.bfloat16: kbb, torch.float32: kbf}, cs, rs, sl,
                        {"fn": fnb, "base": fb_b, "scale": fb_s, "post_norm": pnorm, torch.bfloat16: fbb, torch.float32: fbf},
                        wb, H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
                        lb=fx["lb"], Is=fx["Is"], K=fx["K"], ffn_scale=fx["ffn_scale"], limit=fx["limit"], rsp=0,
                        pend=(p0, c0, y0), vq=1, fin=RI.FIN, world=1, cc=0, cc_mode=cm, ffn_mode=fm, grid=2,
                    )

                torch._dynamo.reset()
                whole_c = torch.compile(whole_fn, backend=be, fullgraph=True, dynamic=False, options=opts)
                with torch.no_grad():
                    whole_parity_out = [o.cpu() for o in whole_c(*_device_inputs(static_dev, fx, dev))]
                whole_t, _ = _time_dev(whole_c, _device_inputs(static_dev, fx, dev), warmup=args.warmup, iterations=args.iterations)
                parity = _compare(split_parity_out, whole_parity_out, ffn_mode=ffn_mode)
                row = {
                    "T": T,
                    "mode": "device",
                    "world": 1,
                    "scope": scope,
                    "ffn_mode": ffn_mode,
                    "cc_mode": cc_mode,
                    "split": split_t,
                    "whole": whole_t,
                    "speedup": round(split_t["median_us"] / whole_t["median_us"], 4),
                    "parity": parity,
                    "status": "pass" if parity["parity_pass"] else "parity_failed",
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
                _write_summary(out_dir, mode="device", world=1, scope=scope, rows=rows)

    all_pass = _write_summary(out_dir, mode=args.mode, world=1, scope=scope, rows=rows)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
