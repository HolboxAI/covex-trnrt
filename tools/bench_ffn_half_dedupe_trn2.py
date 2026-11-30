#!/usr/bin/env python3
"""Standalone Trn2 hardware gate & microbenchmark: ffn_half_dedupe vs ffn_half_pb.

Rehearse locally on CPU simulator ($0 spend):
  python3 -B tools/bench_ffn_half_dedupe_trn2.py --mode simulate --T 24,36 --rsp-list 0,1 --routing uniform,skewed --out /tmp/ffn-sim

Run on Trn2 LNC=2 at real GLM-5.3-Flash TP=32 dimensions (H=4096, E=288, Is=64):
  TRNRT_DMA_HW=1 python3 -B tools/bench_ffn_half_dedupe_trn2.py --mode device --T 24,30,32,36,42 --rsp-list 0,1,2 --routing uniform,skewed --out /tmp/ffn-trn2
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

BREAK_EVEN_TARGETS = (24, 30, 32, 36, 42)
MTP_TARGET_SPEEDUPS = {24: 1.36, 30: 1.46, 32: 1.50, 36: 1.57, 42: 1.68}


def _experts128(seed: int, E: int, H: int):
    """Synthesize deterministic FP8 routed expert tensors compatible with moe_dedupe.pack()."""
    import torch

    g = torch.Generator().manual_seed(seed)
    P = 128
    half = P // 2
    FP8 = torch.float8_e4m3fn
    w_gu = (torch.randn(E, P, H, generator=g) * 0.25).to(FP8)
    s_gu = (0.01 + 0.02 * torch.rand(E, P, H // P, generator=g)).float()
    w_down = (torch.randn(E, half, H, generator=g) * 0.25).to(FP8)
    s_down = (0.01 + 0.02 * torch.rand(E, 1, H, generator=g)).float()
    return w_gu, s_gu, w_down, s_down


def _cpu_unique_experts(
    *,
    S,
    pend,
    fn,
    base,
    scale,
    post_norm,
    router,
    router_bias,
    K: int,
    iters: int,
    hc_eps: float,
    rms_eps: float,
) -> int:
    """Compute exact selected expert count on CPU via the mhc_mix -> mhc_pre -> rms_norm -> router topk path."""
    import torch

    from trnrt.kernels import mhc_mix as MM
    from trnrt.kernels import mhc_pre as MP
    from trnrt.models.decoder import rms_norm

    T, hc, H = S.shape
    Sn = MM.emulate(pend[0].float(), pend[1].float(), pend[2].float().sum(0).to(S.dtype), S).view(T, hc, H)
    x, _post, _comb = MP.emulate(Sn, fn, base, scale, iters, hc_eps, rms_eps)
    xn = rms_norm(x, post_norm, rms_eps)
    xs = torch.where(torch.isfinite(xn), xn, torch.zeros_like(xn))
    choice = torch.sigmoid(xs.float() @ router.float().T) + router_bias.float()
    _, top_idx = torch.topk(choice, K, dim=-1)
    return int(top_idx.unique().numel())


def _build_fixture(
    T: int,
    *,
    H: int,
    E: int,
    Is: int,
    routing: str = "uniform",
    K: int = 8,
    hc: int = 4,
    iters: int = 20,
    seed: int = 17,
) -> dict[str, Any]:
    """Build deterministic FFN-half inputs and CPU routing stats for uniform or skewed expert distribution."""
    import torch

    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import ffn_half_dedupe as FHD
    from trnrt.kernels import moe_dedupe as mdd
    from trnrt.kernels import rowiso as RI
    from trnrt.models.quant import quantize_fp8_rows

    g = torch.Generator().manual_seed(seed + T)
    router = (torch.randn(E, H, generator=g) * (H**-0.5)).bfloat16()
    noise = torch.randn(E, generator=g) * 0.05
    if routing == "uniform":
        router_bias = noise.float()
    elif routing == "skewed":
        router_bias = (-0.08 * torch.log1p(torch.arange(E, dtype=torch.float32)) + noise).float()
    else:
        raise ValueError(f"Unsupported routing mode: {routing!r}")

    shared_gu, shared_gu_scale = quantize_fp8_rows(torch.randn(2 * Is, H, generator=g) * 0.05)
    shared_dn, shared_dn_scale = quantize_fp8_rows(torch.randn(H, Is, generator=g) * 0.05)
    w_blob = mdd.pack(*_experts128(seed=seed, E=E, H=H))

    n_mix = 2 * hc + hc * hc
    fn = (torch.randn(n_mix, hc * H, generator=g) * 0.02).bfloat16()
    base = torch.randn(n_mix, generator=g) * 0.5
    scale = torch.rand(3, generator=g) + 0.5
    post_norm = (1.0 + 0.1 * torch.randn(H, generator=g)).bfloat16()

    npg = 2
    blobs = FH.pack(
        router,
        router_bias,
        shared_gu,
        shared_gu_scale,
        shared_dn,
        shared_dn_scale,
        fn,
        post_norm,
        base,
        scale,
        npg=npg,
    )
    S = (torch.randn(T, hc, H, generator=g) * 0.5).bfloat16()
    pend = (
        torch.rand(T, hc, generator=g) * 2.0,
        torch.softmax(torch.randn(T, hc, hc, generator=g), -1),
        (torch.randn(npg, T, H, generator=g) * 0.3).bfloat16(),
    )

    pb_kwargs = dict(
        Is=Is,
        K=K,
        scale=2.5,
        group=mdd.group_size(1),
        ring=FH.ring_for(2048, T),
        limit=10.0,
        rsp=0,
        hc=hc,
        iters=iters,
        hc_eps=1e-6,
        rms_eps=1e-5,
        dbg=0,
        fin=RI.FIN,
    )
    L = mdd.default_lanes(T)
    slots, block, group = FHD.dedupe_n_slots(T, K, E, L, H)
    dedupe_base_kwargs = dict(
        Is=Is,
        K=K,
        scale=2.5,
        lanes=L,
        ring=FHD.RING,
        limit=10.0,
        hc=hc,
        iters=iters,
        hc_eps=1e-6,
        rms_eps=1e-5,
        dbg=0,
        fin=RI.FIN,
    )
    unique_experts = _cpu_unique_experts(
        S=S,
        pend=pend,
        fn=fn,
        base=base,
        scale=scale,
        post_norm=post_norm,
        router=router,
        router_bias=router_bias,
        K=K,
        iters=iters,
        hc_eps=1e-6,
        rms_eps=1e-5,
    )
    pairs = T * K
    return {
        "S": S,
        "pend": pend,
        "blobs": blobs,
        "w_blob": w_blob,
        "pb_kwargs": pb_kwargs,
        "dedupe_base_kwargs": dedupe_base_kwargs,
        "dedupe_meta": {"lanes": L, "slots": slots, "block": block, "group": group, "ring": FHD.RING},
        "unique_experts": unique_experts,
        "pairs": pairs,
        "expert_load_reduction_pct": round(100.0 * (1.0 - unique_experts / float(pairs)), 2),
        "break_even_per_expert_ratio": round(pairs / float(max(unique_experts, 1)), 4),
    }


def _pack_device_inputs(fx: dict[str, Any], dev):
    """Move fixture tensors to `dev` in positional order expected by `_compile_lnl_arm`."""
    import torch

    post_p, comb_p, Yp = fx["pend"]
    blobs = fx["blobs"]
    tensors = [
        fx["S"],
        post_p.float(),
        comb_p.float(),
        Yp,
        blobs["fn"],
        blobs["base"],
        blobs["scale"],
        blobs["post_norm"],
        blobs[torch.bfloat16],
        blobs[torch.float32],
        fx["w_blob"],
    ]
    return [t.to(dev) for t in tensors]


def _sync_device_outputs(outs) -> None:
    """Block until asynchronous Neuron execution finishes (LNL exposes no explicit synchronize)."""
    _ = outs[0][0, 0, 0].cpu().item()


def _discover_new_neff_bytes(cache_dir: Path, before: set[str]) -> int | None:
    """Return byte size of the newest `.neff` added under `cache_dir`, if present."""
    if not cache_dir.exists():
        return None
    after = {p.name for p in cache_dir.iterdir() if p.is_dir()}
    new_dirs = sorted(after - before)
    for name in new_dirs:
        neffs = sorted((cache_dir / name).glob("graph_*.neff"))
        if neffs:
            return int(neffs[0].stat().st_size)
    return None


def _compile_lnl_arm(module, run_kwargs: dict[str, Any], cache_dir: Path, example_inputs: list):
    """Compile `module.run` once via TrnRT's canonical Neuron backend and measure compile time & NEFF size."""
    import torch

    from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

    def fn(S, post_p, comb_p, Yp, fn_w, base_w, scale_w, pnorm_w, bb_w, bf_w, wb_w):
        blobs = {
            "fn": fn_w,
            "base": base_w,
            "scale": scale_w,
            "post_norm": pnorm_w,
            torch.bfloat16: bb_w,
            torch.float32: bf_w,
        }
        return module.run(S, (post_p, comb_p, Yp), blobs, wb_w, grid=2, **run_kwargs)

    torch._dynamo.reset()
    options: dict[str, Any] = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
    compiled = torch.compile(fn, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False, options=options)

    before = {p.name for p in cache_dir.iterdir() if p.is_dir()} if cache_dir.exists() else set()
    t0 = time.perf_counter()
    with torch.no_grad():
        outs = compiled(*example_inputs)
        _sync_device_outputs(outs)
    compile_s = time.perf_counter() - t0
    neff_bytes = _discover_new_neff_bytes(cache_dir, before)
    return compiled, {"compile_seconds": round(compile_s, 3), "neff_bytes": neff_bytes}


def _time_lnl_arm(compiled, dev_inputs: list, *, warmup: int, iterations: int) -> tuple[dict[str, Any], list]:
    """Run 2-deep pipelined warmup + 3 timed iteration windows on Neuron (stays <= libnrt queue depth 3)."""
    import torch

    with torch.no_grad():
        if warmup > 0:
            prev = compiled(*dev_inputs)
            for _ in range(warmup - 1):
                curr = compiled(*dev_inputs)
                _sync_device_outputs(prev)
                prev = curr
            _sync_device_outputs(prev)

        windows_us = []
        last_outs = None
        for _ in range(3):
            t0 = time.perf_counter()
            prev = compiled(*dev_inputs)
            for _ in range(max(iterations - 1, 0)):
                curr = compiled(*dev_inputs)
                _sync_device_outputs(prev)
                prev = curr
            _sync_device_outputs(prev)
            windows_us.append((time.perf_counter() - t0) * 1e6 / float(iterations))
            last_outs = prev

    host_outs = [o.cpu() for o in last_outs]
    return {
        "status": "pass",
        "windows_us": [round(w, 3) for w in windows_us],
        "median_us": round(statistics.median(windows_us), 3),
    }, host_outs


def _compare_outputs(*, T: int, H: int, hc: int, pb_outs, dedupe_outs) -> dict[str, Any]:
    import torch

    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import shell as SH

    Sn_p, post_p, comb_p, rp_p, sp_p = pb_outs[:5]
    Sn_d, post_d, comb_d, rp_d, sp_d = dedupe_outs[:5]

    rp_p_rows = FH.to_rows(rp_p) if rp_p.dim() == 4 else rp_p
    routed_p = SH.add_partials(rp_p_rows, torch.bfloat16).float()
    routed_d = SH.add_partials(rp_d, torch.bfloat16).float()
    shared_p = SH.add_partials(sp_p, torch.bfloat16).float()
    shared_d = SH.add_partials(sp_d, torch.bfloat16).float()
    total_p = (routed_p + shared_p).to(torch.bfloat16).float()
    total_d = (routed_d + shared_d).to(torch.bfloat16).float()

    sn_diff = float((Sn_d.float() - Sn_p.float()).abs().max())
    post_diff = float((post_d.float() - post_p.float()).abs().max())
    comb_diff = float((comb_d.float() - comb_p.float()).abs().max())
    shared_diff = float((shared_d - shared_p).abs().max())
    routed_rel_l2 = float(torch.linalg.norm(routed_d - routed_p) / torch.linalg.norm(routed_p).clamp(min=1e-12))
    routed_max_diff = float((routed_d - routed_p).abs().max())
    total_rel_l2 = float(torch.linalg.norm(total_d - total_p) / torch.linalg.norm(total_p).clamp(min=1e-12))
    total_max_diff = float((total_d - total_p).abs().max())

    parity_pass = (
        sn_diff == 0.0
        and post_diff <= 1e-4
        and comb_diff <= 1e-4
        and shared_diff <= 1e-2
        and routed_rel_l2 <= 0.02
        and total_rel_l2 <= 0.02
        and float(routed_d.abs().max()) > 0.0
    )
    return {
        "parity_pass": parity_pass,
        "sn_max_abs_diff": sn_diff,
        "post_max_abs_diff": post_diff,
        "comb_max_abs_diff": comb_diff,
        "shared_max_abs_diff": shared_diff,
        "routed_max_abs_diff": routed_max_diff,
        "routed_rel_l2": routed_rel_l2,
        "total_max_abs_diff": total_max_diff,
        "total_rel_l2": total_rel_l2,
    }


def _evaluate_gate(mode: str, t_list: list[int], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize overall parity, >1.0x break-even, and MTP thresholds (1.36x..1.68x across T=24,30,32,36,42)."""
    parity_all_pass = bool(rows) and all(
        r.get("parity", {}).get("parity_pass") is True and r.get("status") in ("pass", "parity_failed")
        for r in rows
    )
    if mode == "simulate":
        return {
            "parity_all_pass": parity_all_pass,
            "break_even_targets": {},
            "mtp_targets_all_pass_uniform": False,
            "mtp_targets_all_pass_skewed": False,
            "gate_pass": parity_all_pass,
        }

    targets: dict[str, Any] = {}
    targets_all_pass = True
    mtp_uniform_all: list[bool] = []
    mtp_skewed_all: list[bool] = []
    for T in BREAK_EVEN_TARGETS:
        if T not in t_list:
            continue
        mtp_thresh = MTP_TARGET_SPEEDUPS[T]
        layer_scope = "kda+dsa (T<=32)" if T <= 32 else "kda_only (DSA caps at T<=32)"
        cands = [r for r in rows if r["T"] == T and r["routing"] == "uniform" and r.get("speedup") is not None]
        if not cands:
            targets[str(T)] = {
                "layer_scope": layer_scope,
                "passed": False,
                "mtp_target_speedup": mtp_thresh,
                "mtp_target_passed": False,
                "reason": "missing_device_timing",
            }
            targets_all_pass = False
            mtp_uniform_all.append(False)
            continue
        best = max(cands, key=lambda r: r["speedup"])
        parity_ok = bool(best.get("parity", {}).get("parity_pass"))
        passed = bool(best["speedup"] > 1.0 and parity_ok)
        mtp_ok = bool(best["speedup"] >= mtp_thresh and parity_ok)
        mtp_uniform_all.append(mtp_ok)
        entry: dict[str, Any] = {
            "layer_scope": layer_scope,
            "best_rsp": best["rsp"],
            "pb_median_us": best["pb"]["median_us"],
            "best_dedupe_median_us": best["dedupe"]["median_us"],
            "speedup": best["speedup"],
            "break_even_per_expert_ratio": best["break_even_per_expert_ratio"],
            "implied_per_expert_ratio": best["implied_per_expert_ratio"],
            "passed": passed,
            "mtp_target_speedup": mtp_thresh,
            "mtp_target_passed": mtp_ok,
        }
        sk_cands = [r for r in rows if r["T"] == T and r["routing"] == "skewed" and r.get("speedup") is not None]
        if sk_cands:
            sk_best = max(sk_cands, key=lambda r: r["speedup"])
            sk_parity_ok = bool(sk_best.get("parity", {}).get("parity_pass"))
            sk_passed = bool(sk_best["speedup"] > 1.0 and sk_parity_ok)
            sk_mtp_ok = bool(sk_best["speedup"] >= mtp_thresh and sk_parity_ok)
            mtp_skewed_all.append(sk_mtp_ok)
            entry["skewed"] = {
                "best_rsp": sk_best["rsp"],
                "pb_median_us": sk_best["pb"]["median_us"],
                "best_dedupe_median_us": sk_best["dedupe"]["median_us"],
                "speedup": sk_best["speedup"],
                "break_even_per_expert_ratio": sk_best["break_even_per_expert_ratio"],
                "implied_per_expert_ratio": sk_best["implied_per_expert_ratio"],
                "passed": sk_passed,
                "mtp_target_speedup": mtp_thresh,
                "mtp_target_passed": sk_mtp_ok,
            }
        targets[str(T)] = entry
        targets_all_pass = targets_all_pass and passed
    return {
        "parity_all_pass": parity_all_pass,
        "break_even_targets": targets,
        "mtp_targets_all_pass_uniform": bool(mtp_uniform_all) and all(mtp_uniform_all),
        "mtp_targets_all_pass_skewed": bool(mtp_skewed_all) and all(mtp_skewed_all),
        "gate_pass": parity_all_pass and targets_all_pass,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("simulate", "device"), default="simulate")
    parser.add_argument("--T", default=None, help="Comma-separated row counts (default: 24,30,32,36,42 on device, 24 on simulate)")
    parser.add_argument("--rsp-list", default=None, help="Comma-separated rsplit modes from {0,1,2} (default: 0,1,2 on device, 0 on simulate)")
    parser.add_argument("--pb-rsp-list", default=None, help="Comma-separated rsplit modes for ffn_half_pb from {0,2} (default: 0,2 on device, 0 on simulate)")
    parser.add_argument("--rsp", type=int, default=None, choices=(0, 1, 2), help="Deprecated alias for --rsp-list")
    parser.add_argument("--routing", default=None, help="Comma-separated routing modes from {uniform,skewed}")
    parser.add_argument("--H", type=int, default=None)
    parser.add_argument("--E", type=int, default=None)
    parser.add_argument("--Is", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("TRNRT_DMA_HW", "1")
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

    t_list = [int(x) for x in (args.T or ("24,30,32,36,42" if args.mode == "device" else "24")).split(",")]
    rsp_str = args.rsp_list if args.rsp_list is not None else (str(args.rsp) if args.rsp is not None else ("0,1,2" if args.mode == "device" else "0"))
    rsp_list = [int(x) for x in rsp_str.split(",")]
    if any(r not in (0, 1, 2) for r in rsp_list):
        raise ValueError(f"--rsp-list values must be in (0, 1, 2), got {rsp_list}")
    pb_rsp_str = args.pb_rsp_list if args.pb_rsp_list is not None else ("0,2" if args.mode == "device" else "0")
    pb_rsp_list = [int(x) for x in pb_rsp_str.split(",")]
    if any(r not in (0, 2) for r in pb_rsp_list):
        raise ValueError(f"--pb-rsp-list values must be in (0, 2), got {pb_rsp_list}")
    pb_primary_rsp = 0 if 0 in pb_rsp_list else pb_rsp_list[0]
    routing_list = [x.strip() for x in (args.routing or ("uniform,skewed" if args.mode == "device" else "uniform")).split(",")]
    if any(r not in ("uniform", "skewed") for r in routing_list):
        raise ValueError(f"--routing values must be in (uniform, skewed), got {routing_list}")

    H = args.H if args.H is not None else (4096 if args.mode == "device" else 1024)
    E = args.E if args.E is not None else (288 if args.mode == "device" else 24)
    Is = args.Is if args.Is is not None else (64 if args.mode == "device" else 16)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    if args.mode == "simulate":
        os.environ["NKI_PRECISE_FP"] = "1"
    else:
        os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(out_dir / "lnl_cache")
        from trnrt import platform

        platform.configure_runtime_env()
        import libtorch_neuronx_lite  # noqa: F401 - registers "neuron" device & backend

    import torch

    from trnrt.compile import cache as CC
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import ffn_half_dedupe as FHD
    from trnrt.kernels import ffn_half_pb as FB
    from trnrt.kernels import shell as SH

    def _pb_kw(base_kw: dict[str, Any], pb_rsp: int) -> dict[str, Any]:
        return {**base_kw, "rsp": int(pb_rsp)}

    def _with_pb_ids1(pb_rsp: int, fn):
        orig_ids1 = FB.IDS1
        try:
            if pb_rsp != 0:
                FB.IDS1 = False
            return fn()
        finally:
            FB.IDS1 = orig_ids1

    if args.mode == "simulate":
        SH.programs = lambda: 2

    rows: list[dict[str, Any]] = []
    dev = torch.device("neuron:0") if args.mode == "device" else None
    cache_dir = Path(CC.local_root()) if args.mode == "device" else None

    for T in t_list:
        fixtures = {rt: _build_fixture(T, H=H, E=E, Is=Is, routing=rt) for rt in routing_list}
        ref_fx = fixtures[routing_list[0]]

        if args.mode == "simulate":
            for rt in routing_list:
                fx = fixtures[rt]
                pb_outs_by_rsp = {}
                for pb_rsp in pb_rsp_list:
                    pb_outs_by_rsp[pb_rsp] = _with_pb_ids1(
                        pb_rsp,
                        lambda pr=pb_rsp: FH.run(
                            fx["S"], fx["pend"], fx["blobs"], fx["w_blob"], simulate=True, grid=2, **{**_pb_kw(fx["pb_kwargs"], pr), "dbg": 1}
                        ),
                    )
                pb_outs = pb_outs_by_rsp[pb_primary_rsp]
                pb2_parity = (
                    _compare_outputs(T=T, H=H, hc=4, pb_outs=pb_outs, dedupe_outs=pb_outs_by_rsp[2])
                    if 2 in pb_outs_by_rsp
                    else None
                )
                for rsp in rsp_list:
                    dd_outs = FHD.run(
                        fx["S"],
                        fx["pend"],
                        fx["blobs"],
                        fx["w_blob"],
                        simulate=True,
                        grid=2,
                        **{**fx["dedupe_base_kwargs"], "rsp": rsp, "dbg": 1},
                    )
                    uniq_sim = int(dd_outs[6].unique().numel())
                    parity = _compare_outputs(T=T, H=H, hc=4, pb_outs=pb_outs, dedupe_outs=dd_outs)
                    all_ok = parity["parity_pass"] and (pb2_parity is None or pb2_parity["parity_pass"])
                    row = {
                        "T": T,
                        "routing": rt,
                        "rsp": rsp,
                        "pb_rsp": pb_primary_rsp,
                        "pairs": fx["pairs"],
                        "H": H,
                        "E": E,
                        "Is": Is,
                        "dedupe_meta": fx["dedupe_meta"],
                        "unique_experts": uniq_sim,
                        "cpu_unique_experts": fx["unique_experts"],
                        "expert_load_reduction_pct": fx["expert_load_reduction_pct"],
                        "break_even_per_expert_ratio": fx["break_even_per_expert_ratio"],
                        "parity": parity,
                        "status": "pass" if all_ok else "parity_failed",
                    }
                    if pb2_parity is not None:
                        row["pb_rsp2_vs_pb0_parity"] = pb2_parity
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)
        else:
            dev_inputs = {rt: _pack_device_inputs(fx, dev) for rt, fx in fixtures.items()}
            pb_results_by_rsp: dict[int, dict[str, tuple[dict[str, Any], list | None]]] = {}
            for pb_rsp in pb_rsp_list:
                def _run_pb_arm(pr=pb_rsp):
                    pb_compile_err = None
                    pb_compiled = None
                    pb_compile_meta: dict[str, Any] = {}
                    try:
                        pb_compiled, pb_compile_meta = _compile_lnl_arm(
                            FH, _pb_kw(ref_fx["pb_kwargs"], pr), cache_dir, dev_inputs[routing_list[0]]
                        )
                    except Exception as exc:  # noqa: BLE001
                        pb_compile_err = f"{type(exc).__name__}: {exc}"

                    per_rt: dict[str, tuple[dict[str, Any], list | None]] = {}
                    for rt in routing_list:
                        if pb_compile_err is not None:
                            per_rt[rt] = ({"status": "error", "error": pb_compile_err}, None)
                        else:
                            try:
                                res, outs = _time_lnl_arm(
                                    pb_compiled, dev_inputs[rt], warmup=args.warmup, iterations=args.iterations
                                )
                                per_rt[rt] = ({**res, **pb_compile_meta}, outs)
                            except Exception as exc:  # noqa: BLE001
                                per_rt[rt] = ({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, None)
                    return per_rt

                pb_results_by_rsp[pb_rsp] = _with_pb_ids1(pb_rsp, _run_pb_arm)

            for rsp in rsp_list:
                dd_kwargs = {**ref_fx["dedupe_base_kwargs"], "rsp": rsp}
                dd_compile_err = None
                dd_compiled = None
                dd_compile_meta: dict[str, Any] = {}
                try:
                    dd_compiled, dd_compile_meta = _compile_lnl_arm(
                        FHD, dd_kwargs, cache_dir, dev_inputs[routing_list[0]]
                    )
                except Exception as exc:  # noqa: BLE001
                    dd_compile_err = f"{type(exc).__name__}: {exc}"

                for rt in routing_list:
                    fx = fixtures[rt]
                    pb_res, pb_outs = pb_results_by_rsp[pb_primary_rsp][rt]
                    if dd_compile_err is not None:
                        dd_res, dd_outs = {"status": "error", "error": dd_compile_err}, None
                    else:
                        try:
                            t_res, dd_outs = _time_lnl_arm(
                                dd_compiled, dev_inputs[rt], warmup=args.warmup, iterations=args.iterations
                            )
                            dd_res = {**t_res, **dd_compile_meta}
                        except Exception as exc:  # noqa: BLE001
                            dd_res, dd_outs = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}, None

                    row: dict[str, Any] = {
                        "T": T,
                        "routing": rt,
                        "rsp": rsp,
                        "pb_rsp": pb_primary_rsp,
                        "pairs": fx["pairs"],
                        "H": H,
                        "E": E,
                        "Is": Is,
                        "dedupe_meta": fx["dedupe_meta"],
                        "unique_experts": fx["unique_experts"],
                        "expert_load_reduction_pct": fx["expert_load_reduction_pct"],
                        "break_even_per_expert_ratio": fx["break_even_per_expert_ratio"],
                        "pb": pb_res,
                        "dedupe": dd_res,
                    }
                    if 2 in pb_results_by_rsp:
                        pb2_res, pb2_outs = pb_results_by_rsp[2][rt]
                        row["pb_rsp2"] = pb2_res
                        if pb2_outs is not None and pb_outs is not None:
                            row["pb_rsp2_vs_pb0_parity"] = _compare_outputs(T=T, H=H, hc=4, pb_outs=pb_outs, dedupe_outs=pb2_outs)
                    if pb_outs is not None and dd_outs is not None:
                        parity = _compare_outputs(T=T, H=H, hc=4, pb_outs=pb_outs, dedupe_outs=dd_outs)
                        speedup = round(pb_res["median_us"] / dd_res["median_us"], 4)
                        implied = round(
                            (dd_res["median_us"] / float(fx["unique_experts"]))
                            / (pb_res["median_us"] / float(fx["pairs"])),
                            4,
                        )
                        row["parity"] = parity
                        row["speedup"] = speedup
                        if 2 in pb_results_by_rsp and pb_results_by_rsp[2][rt][1] is not None:
                            row["speedup_vs_pb_rsp2"] = round(pb_results_by_rsp[2][rt][0]["median_us"] / dd_res["median_us"], 4)
                        row["implied_per_expert_ratio"] = implied
                        row["beats_break_even"] = bool(dd_res["median_us"] < pb_res["median_us"])
                        row["status"] = "pass" if parity["parity_pass"] else "parity_failed"
                    else:
                        row["status"] = "failed"
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)

        payload = {"mode": args.mode, "H": H, "E": E, "Is": Is, "rows": rows, "gate": _evaluate_gate(args.mode, t_list, rows)}
        summary_path.write_text(json.dumps(payload, indent=2) + "\n")

    gate = _evaluate_gate(args.mode, t_list, rows)
    final_payload = {"mode": args.mode, "H": H, "E": E, "Is": Is, "rows": rows, "gate": gate}
    summary_path.write_text(json.dumps(final_payload, indent=2) + "\n")
    print(json.dumps({"gate": gate}, indent=2), flush=True)

    if not gate["parity_all_pass"]:
        return 1
    return 0 if gate["gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
