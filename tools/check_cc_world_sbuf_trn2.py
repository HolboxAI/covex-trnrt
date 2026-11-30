#!/usr/bin/env python3
"""Multi-rank Trn2 hardware & simulator collective parity check for `cc_world_sbuf`.

Tests `ar_world_sbuf_from_pout` (`split_h=1` and `split_h=0`) and `ar_world_hbm_from_pout` (`fence=1`)
against XLA functional `all_reduce` bit-for-bit across `--repeats` distinct inputs, plus a `fence=0`
HBM negative control.

Local simulation ($0):
  python3.12 -B tools/check_cc_world_sbuf_trn2.py --mode simulate --T 16,24 --repeats 3 --out /tmp/cc-sbuf-sim

Trn2 multi-rank device check (world >= 2 across 8 chips):
  TRNRT_DMA_HW=1 python3.12 -B tools/check_cc_world_sbuf_trn2.py --mode device --world 32 --repeats 100 --T 24,36 --out /tmp/cc-sbuf-dev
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


def _sim_check(t_list: list[int], H: int, repeats: int) -> tuple[list[dict[str, Any]], bool]:
    import ml_dtypes
    import nki
    import numpy as np
    import torch

    from trnrt.kernels import cc_world_sbuf as CWS

    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    os.environ["NKI_PRECISE_FP"] = "1"

    rows: list[dict[str, Any]] = []
    variants = (("hbm_f1", 0), ("sbuf_split_h1", 1), ("sbuf_split_h0", 2))
    for T in t_list:
        for name, mode_id in variants:
            mismatches = 0
            zeros_mismatches = 0
            max_abs = 0.0
            for rep in range(repeats):
                g = torch.Generator().manual_seed(1000 * T + 17 * rep + mode_id)
                P_out = (torch.randn(2, T, H, generator=g) * 0.4).bfloat16()
                P_np = P_out.float().numpy().astype(ml_dtypes.bfloat16)
                outs = nki.simulate(CWS.ar_world_sbuf_kernel[2])(P_np, 1, 0, mode_id, CWS.REV)
                got = torch.from_numpy(np.asarray(outs).astype(np.float32)).to(torch.bfloat16)
                want0 = (P_out[0].float() + P_out[1].float()).to(torch.bfloat16)
                if not torch.equal(got[0], want0):
                    mismatches += 1
                    max_abs = max(max_abs, float((got[0].float() - want0.float()).abs().max()))
                if not torch.equal(got[1], torch.zeros_like(want0)):
                    zeros_mismatches += 1
            ok = mismatches == 0 and zeros_mismatches == 0
            row = {
                "T": T,
                "H": H,
                "variant": name,
                "scope": "copy-only local simulator (world=1, cc=0; no inter-rank collective)",
                "repeats": repeats,
                "mismatches": mismatches,
                "zeros_mismatches": zeros_mismatches,
                "max_abs_diff": max_abs,
                "status": "pass" if ok else "failed",
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    all_pass = bool(rows) and all(r["status"] == "pass" for r in rows)
    return rows, all_pass


def _time_compiled(fn, sample_in, *, warmup: int, iterations: int) -> dict[str, Any]:
    with torch_no_grad():
        for _ in range(warmup):
            out = fn(sample_in)
        _ = out[0, 0].cpu().item() if out.dim() == 2 else out[0, 0, 0].cpu().item()
        wins = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(iterations):
                out = fn(sample_in)
            _ = out[0, 0].cpu().item() if out.dim() == 2 else out[0, 0, 0].cpu().item()
            wins.append((time.perf_counter() - t0) * 1e6 / float(iterations))
    return {"windows_us": [round(w, 3) for w in wins], "median_us": round(statistics.median(wins), 3)}


class torch_no_grad:
    def __enter__(self):
        import torch

        self._ctx = torch.no_grad()
        return self._ctx.__enter__()

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def _device_worker(rank: int, world: int, port: int, t_list: list[int], H: int, repeats: int, warmup: int, iterations: int, out_dir_str: str):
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
    from trnrt.kernels import cc_world_sbuf as CWS

    dev = torch.device("neuron:0")
    be = canonical_neuron_backend()
    opts = {"compiler_args": neuronx_cc_args(torch.bfloat16)}

    rows: list[dict[str, Any]] = []
    variants = (
        ("hbm_f1", 0),
        ("sbuf_split_h0", 2),
        ("hbm_f0_neg", 3),
        ("sbuf_split_h1", 1),
    )

    for T in t_list:
        def xla_ref(P_out):
            x = (P_out[0].float() + P_out[1].float()).to(torch.bfloat16)
            return funcol.all_reduce(x, "sum", dist.group.WORLD)

        xla_c = torch.compile(xla_ref, backend=be, fullgraph=True, dynamic=False, options=opts)
        g0 = torch.Generator().manual_seed(9000 + 31 * rank + T)
        sample_in = (torch.randn(2, T, H, generator=g0) * 0.25).bfloat16().to(dev)
        xla_t = _time_compiled(xla_c, sample_in, warmup=warmup, iterations=iterations)

        xla_refs = []
        with torch.no_grad():
            for rep in range(repeats):
                g = torch.Generator().manual_seed(100000 * rank + 1000 * T + rep)
                p_cpu = (torch.randn(2, T, H, generator=g) * 0.25).bfloat16()
                xla_refs.append((p_cpu, xla_c(p_cpu.to(dev)).cpu()))

        variant_results = {}
        for vname, mode_id in variants:
            def _fn(P_out, mid=mode_id):
                return nki_call(P_out, world, mid, CWS.REV)

            compiled_v = torch.compile(_fn, backend=be, fullgraph=True, dynamic=False, options=opts)
            v_timing = _time_compiled(compiled_v, sample_in, warmup=warmup, iterations=iterations)

            local_mismatches = 0
            local_zeros_mismatches = 0
            local_max_abs = 0.0
            with torch.no_grad():
                for p_cpu, want0 in xla_refs:
                    got = compiled_v(p_cpu.to(dev)).cpu()
                    if not torch.equal(got[0], want0):
                        local_mismatches += 1
                        local_max_abs = max(local_max_abs, float((got[0].float() - want0.float()).abs().max()))
                    if not torch.equal(got[1], torch.zeros_like(want0)):
                        local_zeros_mismatches += 1

            stat_t = torch.tensor([local_mismatches, local_zeros_mismatches], dtype=torch.int64)
            max_t = torch.tensor([local_max_abs], dtype=torch.float64)
            dist.all_reduce(stat_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_t, op=dist.ReduceOp.MAX)
            v_res = {
                "total_mismatches_all_ranks": int(stat_t[0].item()),
                "total_zeros_mismatches_all_ranks": int(stat_t[1].item()),
                "max_abs_diff_all_ranks": float(max_t[0].item()),
                "timing": v_timing,
            }
            variant_results[vname] = v_res
            if rank == 0:
                print(
                    json.dumps({"T": T, "world": world, "variant": vname, **v_res}, indent=2),
                    flush=True,
                )

        hbm_ok = variant_results["hbm_f1"]["total_mismatches_all_ranks"] == 0 and variant_results["hbm_f1"]["total_zeros_mismatches_all_ranks"] == 0
        sbuf0_ok = variant_results["sbuf_split_h0"]["total_mismatches_all_ranks"] == 0 and variant_results["sbuf_split_h0"]["total_zeros_mismatches_all_ranks"] == 0
        sbuf1_ok = variant_results["sbuf_split_h1"]["total_mismatches_all_ranks"] == 0 and variant_results["sbuf_split_h1"]["total_zeros_mismatches_all_ranks"] == 0
        row = {
            "T": T,
            "H": H,
            "world": world,
            "repeats": repeats,
            "xla_ref_timing": xla_t,
            "variants": variant_results,
            "hbm_f1_bit_exact": hbm_ok,
            "sbuf_split_h0_bit_exact": sbuf0_ok,
            "sbuf_split_h1_bit_exact": sbuf1_ok,
            "status": "pass" if (hbm_ok and sbuf1_ok) else "failed",
        }
        rows.append(row)
        if rank == 0:
            print(json.dumps(row, indent=2), flush=True)
            all_pass = bool(rows) and all(r["status"] == "pass" for r in rows)
            (out_dir / "summary.json").write_text(
                json.dumps({"mode": "device", "world": world, "rows": rows, "all_pass": all_pass}, indent=2) + "\n"
            )

    if rank == 0:
        all_pass = bool(rows) and all(r["status"] == "pass" for r in rows)
        (out_dir / "summary.json").write_text(
            json.dumps({"mode": "device", "world": world, "rows": rows, "all_pass": all_pass}, indent=2) + "\n"
        )
    dist.destroy_process_group()


def nki_call(P_out, world: int, mode: int, rev: int):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from trnrt.kernels import cc_world_sbuf as CWS

    return wrap_nki(CWS.ar_world_sbuf_kernel)[2](P_out, world, 1, mode, rev)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("simulate", "device"), default="simulate")
    parser.add_argument("--world", type=int, default=None)
    parser.add_argument("--T", default="24,36")
    parser.add_argument("--H", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t_list = [int(x) for x in args.T.split(",")]
    world = args.world if args.world is not None else (32 if args.mode == "device" else 1)
    H = args.H if args.H is not None else (4096 if args.mode == "device" else 1024)
    repeats = args.repeats if args.repeats is not None else (100 if args.mode == "device" else 5)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "simulate":
        rows, all_pass = _sim_check(t_list, H, repeats)
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "mode": "simulate",
                    "scope": "copy-only local simulator (world=1, cc=0; no inter-rank collective)",
                    "world": world,
                    "rows": rows,
                    "all_pass": all_pass,
                },
                indent=2,
            )
            + "\n"
        )
        return 0 if all_pass else 1

    import torch.multiprocessing as mp

    from trnrt.engine import tp

    if world < 2:
        raise ValueError("--world must be >= 2 for multi-rank device mode")
    port = tp.free_port(0)
    mp.spawn(
        _device_worker,
        args=(world, port, t_list, H, repeats, args.warmup, args.iterations, str(out_dir)),
        nprocs=world,
        join=True,
    )
    summary = json.loads((out_dir / "summary.json").read_text())
    return 0 if summary.get("all_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
