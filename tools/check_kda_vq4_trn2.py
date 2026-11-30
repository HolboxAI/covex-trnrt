#!/usr/bin/env python3
"""Compile and parity-check KDA shell verify (vq=4, spec_k=3) on NKI simulator or Trn2 device.

Local simulation ($0):
  python3 -B tools/check_kda_vq4_trn2.py --mode simulate --B 2 --Q 4 --out /tmp/kda-vq4-sim

Device compile + parity on Trn2 LNC=2 (T=32, 32*3=96 <= 128 partitions):
  TRNRT_DMA_HW=1 python3 -B tools/check_kda_vq4_trn2.py --mode device --B 8 --Q 4 --out /tmp/kda-vq4-dev
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("TRNRT_DMA_HW", "1")
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_layer(*, R: int, seed: int = 13):
    import torch
    from torch import nn

    from trnrt.kernels import kda_half as KH
    from trnrt.kernels import kda_shell as KS
    from trnrt.models import hybrid as HY

    H, NV, D, K, LB, EPS = 4096, 2, 128, 4, -5.0, 1e-5
    CD = 3 * NV * D
    HC = 4
    BF = torch.bfloat16
    g = torch.Generator().manual_seed(seed)

    def w(*shape, s=0.02):
        return (torch.randn(*shape, generator=g) * s).to(BF)

    cfg = SimpleNamespace(
        hidden_size=H,
        rms_norm_eps=EPS,
        hybrid=SimpleNamespace(
            hc=HC,
            sinkhorn_iters=20,
            hc_eps=1e-6,
            kda_conv_kernel=K,
            kda_head_k_dim=D,
            kda_head_v_dim=D,
        ),
    )
    spec = SimpleNamespace(kind="kda", conv_kernel=K, head_k_dim=D, head_v_dim=D, gate_act="sigmoid", lower_bound=LB, gate_rank=128)
    layer = nn.Module()
    layer.spec = spec
    layer.nk = NV
    layer.nv = NV
    layer.pack_moe = False
    layer.conv_w = w(CD, K, s=0.3)
    layer.f_a = w(D, H)
    layer.f_b = w(NV * D, D, s=0.1)
    layer.dt_bias = torch.randn(NV * D, generator=g) * 0.5
    layer.A_log = torch.randn(NV, generator=g) * 0.3
    layer.g_a = w(D, H)
    layer.g_b = w(NV * D, D, s=0.1)
    layer.o_norm = 1 + torch.randn(D, generator=g) * 0.1
    layer.in_qkv = w(CD, H)
    layer.in_b = w(NV, H)
    layer.out = w(H, NV * D)
    layer.in_norm = (1 + torch.randn(H, generator=g) * 0.1).to(BF)
    layer.conv_state = torch.randn(R, K - 1, CD, generator=g).to(BF)
    layer.rec_state = torch.randn(R, NV, D, D, generator=g) * 0.1
    layer.conv_state[-1] = 0
    layer.rec_state[-1] = 0

    orig_shell = HY.KDA_SHELL
    orig_spec = HY.LinearSpec
    orig_hp = KH.half_programs
    try:
        HY.KDA_SHELL = True
        HY.LinearSpec = SimpleNamespace
        KH.half_programs = lambda: 2
        HY.init_layer(layer, cfg, spec, 0, 32, lambda *shape: nn.Parameter(torch.empty(*shape, dtype=BF), requires_grad=False))
    finally:
        HY.KDA_SHELL = orig_shell
        HY.LinearSpec = orig_spec
        KH.half_programs = orig_hp

    layer.hc_attn_fn.data.copy_((torch.randn(2 * HC + HC * HC, HC * H, generator=g) * 0.02).to(BF))
    layer.hc_attn_base.data.copy_(torch.randn(2 * HC + HC * HC, generator=g) * 0.5)
    layer.hc_attn_scale.data.copy_(torch.rand(3, generator=g) + 0.5)
    KS.fill(layer)
    model = SimpleNamespace(cfg=cfg, dtype=BF, page_size=256, _w=getattr, _attn_all_reduce=lambda x: x)
    return model, layer, g


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("simulate", "device"), default="simulate")
    parser.add_argument("--B", type=int, default=2)
    parser.add_argument("--Q", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    T = args.B * args.Q
    if T * 3 > 128:
        raise ValueError(f"CBAT=1 partition limit requires T*3 <= 128, got T={T}")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    if args.mode == "simulate":
        os.environ["NKI_PRECISE_FP"] = "1"
    else:
        os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(out_dir / "lnl_cache")
        from trnrt import platform

        platform.configure_runtime_env()
        import libtorch_neuronx_lite  # noqa: F401

    import torch

    from trnrt.kernels import kda_half as KH
    from trnrt.kernels import kda_shell as KS
    from trnrt.kernels import rowiso as RI
    from trnrt.kernels import shell
    from trnrt.models import hybrid as HY

    H, HC = 4096, 4
    R = args.B * (args.Q + 1) + 4
    model, layer, g = _make_layer(R=R, seed=13)
    state_slot = torch.arange(1, 1 + args.B * (1 + args.Q), dtype=torch.int64).view(args.B, 1 + args.Q)
    positions = (torch.arange(args.B).view(args.B, 1) * 6 + torch.arange(args.Q).view(1, args.Q)).reshape(T)
    streams = (torch.randn(T, HC * H, generator=g) * 0.5).to(torch.bfloat16)
    pend = (
        torch.rand(T, HC, generator=g) * 2.0,
        torch.softmax(torch.randn(T, HC, HC, generator=g), -1),
        (torch.randn(T, H, generator=g) * 0.3).to(torch.bfloat16),
    )

    conv0, rec0 = layer.conv_state.clone(), layer.rec_state.clone()
    orig_shell_host = HY.SHELL_HOST
    orig_recb, orig_cbat = KS.RECB, KS.CBAT
    orig_hp = KH.half_programs
    try:
        HY.SHELL_HOST = True
        S_host, (_post_h, _comb_h, Y_h) = KS.verify(
            model, layer, streams.view(T, HC, H), positions, state_slot, pend=HY._shell_pend(layer, pend)
        )
        conv_want, rec_want = layer.conv_state.clone(), layer.rec_state.clone()
    finally:
        HY.SHELL_HOST = orig_shell_host

    layer.conv_state.copy_(conv0)
    layer.rec_state.copy_(rec0)

    st = torch.full_like(state_slot[:, 0], shell.start_row(R))
    rd = torch.stack([torch.where(positions.view(args.B, args.Q)[:, 0] > 0, state_slot[:, 0], st)] + [st] * (args.Q - 1), 1)
    slots = torch.stack([rd.reshape(T), state_slot[:, 1:].reshape(T)]).to(torch.int32)
    pend_s = HY._shell_pend(layer, pend)

    status = "pass"
    compile_s = None
    err = None
    Sn_out = P_out = conv_out = rec_out = None
    try:
        HY.SHELL_HOST = False
        KS.RECB = 1
        KS.CBAT = 1
        KH.half_programs = lambda: 2
        if args.mode == "simulate":
            blobs = {torch.bfloat16: getattr(layer, KS.PREFIX + "blob_bf16"), torch.float32: getattr(layer, KS.PREFIX + "blob_f32")}
            t0 = time.perf_counter()
            Sn_out, _po, _co, P_out, conv_out, rec_out = KS.run(
                streams.view(T, HC, H),
                blobs,
                layer.conv_state,
                layer.rec_state,
                slots,
                H=H,
                nv=2,
                hc=HC,
                iters=20,
                hc_eps=1e-6,
                rms_eps=1e-5,
                lb=layer.spec.lower_bound,
                pend=pend_s,
                simulate=True,
                grid=2,
                fin=RI.FIN,
                vq=args.Q,
            )
            compile_s = time.perf_counter() - t0
        else:
            from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

            dev = torch.device("neuron:0")

            def kda_step(S_in, p0, c0, y0, bb, bf, conv_s, rec_s, sl):
                return KS.run(
                    S_in,
                    {torch.bfloat16: bb, torch.float32: bf},
                    conv_s,
                    rec_s,
                    sl,
                    H=H,
                    nv=2,
                    hc=HC,
                    iters=20,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                    lb=layer.spec.lower_bound,
                    pend=(p0, c0, y0),
                    grid=2,
                    fin=RI.FIN,
                    vq=args.Q,
                )

            options: dict[str, Any] = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
            compiled = torch.compile(kda_step, backend=canonical_neuron_backend(), fullgraph=True, dynamic=False, options=options)
            inputs = [
                streams.view(T, HC, H).to(dev),
                pend_s[0].to(dev),
                pend_s[1].to(dev),
                pend_s[2].to(dev),
                getattr(layer, KS.PREFIX + "blob_bf16").to(dev),
                getattr(layer, KS.PREFIX + "blob_f32").to(dev),
                layer.conv_state.clone().to(dev),
                layer.rec_state.clone().to(dev),
                slots.to(dev),
            ]
            t0 = time.perf_counter()
            with torch.no_grad():
                outs = compiled(*inputs)
                _ = outs[0][0, 0, 0].cpu().item()
            compile_s = time.perf_counter() - t0
            Sn_out, _po, _co, P_out, conv_out, rec_out = [o.cpu() for o in outs]
    except Exception as exc:  # noqa: BLE001
        status = "error"
        err = f"{type(exc).__name__}: {exc}"
    finally:
        HY.SHELL_HOST = orig_shell_host
        KS.RECB = orig_recb
        KS.CBAT = orig_cbat
        KH.half_programs = orig_hp

    result: dict[str, Any] = {
        "mode": args.mode,
        "B": args.B,
        "Q": args.Q,
        "T": T,
        "partitions": T * 3,
        "compile_or_run_seconds": round(compile_s, 3) if compile_s is not None else None,
        "status": status,
    }
    if err is not None:
        result["error"] = err
        result["parity_pass"] = False
    else:
        sn_eq = bool(torch.equal(Sn_out, S_host))
        p_ok = bool(torch.allclose(P_out.float().sum(0), Y_h.float().sum(0), rtol=2e-2, atol=4e-3))
        rec_diff = (rec_out.float() - rec_want.float()).abs()
        conv_diff = (conv_out.float() - conv_want.float()).abs()
        rec_ok = bool(torch.allclose(rec_out.float(), rec_want.float(), rtol=2e-2, atol=1e-3) and rec_diff.mean() < 1e-4)
        conv_ok = bool(torch.allclose(conv_out.float(), conv_want.float(), rtol=2e-2, atol=1e-2) and conv_diff.mean() < 1e-4)
        parity_pass = sn_eq and p_ok and rec_ok and conv_ok
        result.update(
            {
                "parity_pass": parity_pass,
                "sn_equal": sn_eq,
                "p_max_diff": float((P_out.float().sum(0) - Y_h.float().sum(0)).abs().max()),
                "rec_max_diff": float(rec_diff.max()),
                "rec_mean_diff": float(rec_diff.mean()),
                "conv_max_diff": float(conv_diff.max()),
                "conv_mean_diff": float(conv_diff.mean()),
                "status": "pass" if parity_pass else "parity_failed",
            }
        )

    summary_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["parity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
