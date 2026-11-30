#!/usr/bin/env python3
"""Prepare and (on SDK 2.32) compile `dsa_satwfc_dedupe_kernel` to Trn2 NEFF at real GLM-5.3-Flash TP=32 shapes.

Local shape/arg check ($0):
  python3 -B tools/check_dsa_dedupe_compile_trn2.py --mode prepare --T 24,32,36,42 --out /tmp/dsa-prep

SDK 2.32 NEFF compile gate:
  python -B tools/check_dsa_dedupe_compile_trn2.py --mode compile --T 24,32,36,42 --out /out/dsa_dedupe_compile_gate
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("TRNRT_DMA_HW", "1")
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _on_device(t, device: str):
    import torch

    return t if device == "cpu" else torch.empty(t.shape, dtype=t.dtype, device=device)


def _pack_ffn_blobs(E: int, HID: int, Is: int, hc: int, npg: int, device: str):
    """Build real `ffn_half.pack` blobs (router + shared expert + mHC params) sized for GLM-5.3-Flash TP=32."""
    import torch

    from trnrt.kernels import ffn_half as FH
    from trnrt.models.quant import quantize_fp8_rows

    g = torch.Generator().manual_seed(17)
    router = (torch.randn(E, HID, generator=g) * (HID**-0.5)).bfloat16()
    router_bias = (torch.randn(E, generator=g) * 0.05).float()
    shared_gu, shared_gu_scale = quantize_fp8_rows(torch.randn(2 * Is, HID, generator=g) * 0.05)
    shared_dn, shared_dn_scale = quantize_fp8_rows(torch.randn(HID, Is, generator=g) * 0.05)
    n_mix = 2 * hc + hc * hc
    fn = (torch.randn(n_mix, hc * HID, generator=g) * 0.02).bfloat16()
    base = (torch.randn(n_mix, generator=g) * 0.5).float()
    scale = (torch.rand(3, generator=g) + 0.5).float()
    post_norm = (1.0 + 0.1 * torch.randn(HID, generator=g)).bfloat16()

    packed = FH.pack(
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
    return {
        "bb": _on_device(packed[torch.bfloat16], device),
        "bf": _on_device(packed[torch.float32], device),
        "fn": _on_device(packed["fn"], device),
        "post_norm": _on_device(packed["post_norm"], device),
        "base": _on_device(packed["base"], device),
        "scale": _on_device(packed["scale"], device),
    }


def _make_inputs(T: int, *, device: str):
    """Build real GLM-5.3-Flash TP=32 tensors and scalars for `dsa_satwfc_dedupe`."""
    import torch

    from trnrt.kernels import dsa_decode
    from trnrt.kernels import dsa_shell as DS
    from trnrt.kernels import moe_dedupe as mdd

    A, H_q, nh, HID, keep, R, dv, kp, NPg, E, Is, hc, Hi = 8, 16, 2, 4096, 512, 512, 256, 4, 128, 288, 64, 4, 32
    assert H_q == A * nh
    blobs = _pack_ffn_blobs(E, HID, Is, hc, npg=2, device=device)
    tensors = {
        "q": torch.zeros(T, Hi, DS.D, dtype=torch.float32, device=device),
        "w": torch.ones(T, Hi, dtype=torch.float32, device=device),
        "pkc": torch.zeros(200, DS.PPP * DS.D, dtype=torch.bfloat16, device=device),
        "table": torch.zeros(T, NPg, dtype=torch.int32, device=device),
        "nloc": torch.full((T,), 100, dtype=torch.int32, device=device) if device == "cpu" else torch.empty(T, dtype=torch.int32, device=device),
        "positions": torch.zeros(T, dtype=torch.float32, device=device),
        "q_all": torch.zeros(T, H_q, R, dtype=torch.bfloat16, device=device),
        "kc": torch.zeros(64, R, dtype=torch.float8_e4m3fn, device=device),
        "w_uv_p": torch.zeros(128, nh * (R // 128), dv, dtype=torch.bfloat16, device=device),
        "o_p": torch.zeros(128, (HID // 512) * ((nh * dv) // 128), 512, dtype=torch.bfloat16, device=device),
        "ident": torch.eye(T, dtype=torch.bfloat16, device=device) if device == "cpu" else torch.empty(T, T, dtype=torch.bfloat16, device=device),
        "rank": torch.zeros((), dtype=torch.int32, device=device),
        "S": torch.zeros(T, hc, HID, dtype=torch.bfloat16, device=device),
        "post_a": torch.zeros(T, hc, dtype=torch.float32, device=device),
        "comb_c": torch.zeros(T, hc, hc, dtype=torch.float32, device=device),
        **blobs,
        "w_blob": torch.zeros(E, 128, HID + HID // 2 + (HID // 128) * 8, dtype=torch.uint8, device=device),
    }
    ffn = dict(
        Is=Is,
        K=8,
        scale=2.5,
        lanes=mdd.default_lanes(T),
        ring=3,
        limit=10.0,
        rsp=0,
        hc=hc,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
    )
    meta = dict(
        keep=keep,
        A=A,
        H_q=H_q,
        HID=HID,
        R=R,
        world=32,
        scale=0.125,
        kp=kp,
        ns=dsa_decode.NCH * 128,
        grid=2,
        fz=1,
        ob=1,
        pw=1,
        rp=0,
        yb=1,
        rowgroup=0,
        ffn=ffn,
    )
    return tensors, meta


def _run_prepare(T: int) -> dict[str, Any]:
    from trnrt.kernels import dsa_satwfc_dedupe as DSD
    from trnrt.kernels import mhc_front as MF

    tensors, meta = _make_inputs(T, device="cpu")
    blobs = {
        meta_k: tensors[v_k]
        for meta_k, v_k in (
            (tensors["bb"].dtype, "bb"),
            (tensors["bf"].dtype, "bf"),
            ("fn", "fn"),
            ("post_norm", "post_norm"),
            ("base", "base"),
            ("scale", "scale"),
        )
    }
    kern, grid, call_kw, t_out, h_out, r_out, hc_out, hm_out = DSD.prepare_args(
        tensors["q"],
        tensors["w"],
        tensors["pkc"],
        tensors["table"],
        tensors["nloc"],
        tensors["positions"],
        tensors["q_all"],
        tensors["kc"],
        tensors["w_uv_p"],
        tensors["o_p"],
        tensors["ident"],
        meta["keep"],
        meta["A"],
        tensors["rank"],
        meta["world"],
        meta["scale"],
        S=tensors["S"],
        post_a=tensors["post_a"],
        comb_a=MF.PendingComb(tensors["comb_c"]),
        blobs=blobs,
        w_blob=tensors["w_blob"],
        ffn=meta["ffn"],
        grid=meta["grid"],
        kp=meta["kp"],
        ns=meta["ns"],
        fz=meta["fz"],
        ob=meta["ob"],
        pw=meta["pw"],
        rp=meta["rp"],
        yb=meta["yb"],
        rowgroup=meta["rowgroup"],
    )
    assert kern is not None and grid == 2
    assert (t_out, h_out, r_out, hc_out, hm_out) == (T, meta["H_q"], meta["R"], 4, meta["HID"])
    return {
        "T": T,
        "mode": "prepare",
        "H_q": h_out,
        "HID": hm_out,
        "bb_shape": list(tensors["bb"].shape),
        "bf_shape": list(tensors["bf"].shape),
        "grid": grid,
        "lanes": call_kw["lanes"],
        "group": call_kw["group"],
        "slots": call_kw["slots"],
        "fkeep": call_kw["fkeep"],
        "status": "pass",
    }


def _run_compile(T: int) -> dict[str, Any]:
    import torch

    from trnrt.compile import cache as CC
    from trnrt.compile import capture
    from trnrt.engine.model_runner import neuronx_cc_args
    from trnrt.kernels import dsa_satwfc_dedupe as DSD
    from trnrt.kernels import mhc_front as MF

    tensors, meta = _make_inputs(T, device="meta")

    def fn(q, w, pkc, table, nloc, positions, q_all, kc, w_uv_p, o_p, ident, rank, S, post_a, comb_c, bb, bf, fn_w, post_norm, base, scale, w_blob):
        blobs = {
            torch.bfloat16: bb,
            torch.float32: bf,
            "fn": fn_w,
            "post_norm": post_norm,
            "base": base,
            "scale": scale,
        }
        return DSD.satwf(
            q,
            w,
            pkc,
            table,
            nloc,
            positions,
            q_all,
            kc,
            w_uv_p,
            o_p,
            ident,
            meta["keep"],
            meta["A"],
            rank,
            meta["world"],
            meta["scale"],
            S=S,
            post_a=post_a,
            comb_a=MF.PendingComb(comb_c),
            blobs=blobs,
            w_blob=w_blob,
            ffn=meta["ffn"],
            grid=meta["grid"],
            kp=meta["kp"],
            ns=meta["ns"],
            fz=meta["fz"],
            ob=meta["ob"],
            pw=meta["pw"],
            rp=meta["rp"],
            yb=meta["yb"],
            rowgroup=meta["rowgroup"],
        )

    before_keys = set(capture.CAPTURED)
    options: dict[str, Any] = {"compiler_args": neuronx_cc_args(torch.bfloat16, fp8_weights=True)}
    compiled = torch.compile(fn, backend=capture.backend(), fullgraph=True, dynamic=False, options=options)

    t0 = time.perf_counter()
    compiled(
        tensors["q"],
        tensors["w"],
        tensors["pkc"],
        tensors["table"],
        tensors["nloc"],
        tensors["positions"],
        tensors["q_all"],
        tensors["kc"],
        tensors["w_uv_p"],
        tensors["o_p"],
        tensors["ident"],
        tensors["rank"],
        tensors["S"],
        tensors["post_a"],
        tensors["comb_c"],
        tensors["bb"],
        tensors["bf"],
        tensors["fn"],
        tensors["post_norm"],
        tensors["base"],
        tensors["scale"],
        tensors["w_blob"],
    )
    capture_s = time.perf_counter() - t0
    new_keys = [k for k in capture.CAPTURED if k not in before_keys]
    if not new_keys:
        raise RuntimeError(f"Expected captured graph key for dsa_satwfc_dedupe T={T}, got none")
    key = new_keys[-1]
    workdir = Path(CC.local_root()) / key
    cmd_text = (workdir / "command.txt").read_text().strip()

    t1 = time.perf_counter()
    subprocess.run(shlex.split(cmd_text), check=True)
    compile_s = time.perf_counter() - t1

    neff = Path(CC.neff_path(str(workdir)))
    return {
        "T": T,
        "mode": "compile",
        "cache_key": key,
        "capture_seconds": round(capture_s, 3),
        "compile_seconds": round(compile_s, 3),
        "neff_bytes": int(neff.stat().st_size) if neff.exists() else None,
        "status": "pass" if neff.exists() else "missing_neff",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("prepare", "compile"), default="prepare")
    parser.add_argument("--T", default="24,32", help="Comma-separated row counts (max 32 on gen3)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t_list = [int(x) for x in args.T.split(",")]
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    if args.mode == "compile":
        from trnrt import platform
        from trnrt.compile import capture

        capture.configure_env("trn2", str(out_dir / "lnl_cache"))
        capture.init_fake_world(0, 32)
        platform.configure_runtime_env()
        import libtorch_neuronx_lite  # noqa: F401

    rows: list[dict[str, Any]] = []
    for T in t_list:
        try:
            row = _run_prepare(T) if args.mode == "prepare" else _run_compile(T)
        except Exception as exc:  # noqa: BLE001
            row = {"T": T, "mode": args.mode, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    all_pass = bool(rows) and all(r.get("status") == "pass" for r in rows)
    payload = {"mode": args.mode, "rows": rows, "all_pass": all_pass}
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
