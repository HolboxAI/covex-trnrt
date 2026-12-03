"""The expert-parallel MoE kernels (trnrt/kernels/moe_ep.py) against their torch emulation, on one NeuronCore.

    python tools/check_moe_ep.py
    python tools/check_moe_ep.py --hidden 6144 --inter 2048 --experts 4 --total-experts 256 --topk 8 --rows 16 128 512

Builds `--experts` whole FP8 experts of one rank (rank `--rank` of `--total-experts / --experts` ranks) with random
codes and 128 x 128 block scales (`--per-row` gives every row its own scales instead), packs them (moe_ep.pack),
and for each count of `--rows` runs the kernel inside a compiled graph on the NeuronCore against moe_ep.emulate on the
host: the small-lane kernel for up to 128 rows, the dequantize-first kernel above. The routing is random, and half
of the runs (`--skew`) put a third of the tokens on one local expert, so the overflow passes run too. Prints, per
count of rows, the largest difference from the emulation as a share of the emulation's largest output and the number
of output values that differ at all, and exits 1 if a share is above `--tol` or a value is not finite. The first
call of each shape compiles it.

Needs the Neuron SDK image on a trn2 instance. The kernels are opt-in and this check is how a maintainer finds out
whether they run: a compile or runtime failure is printed with its message and counted as a failure.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trnrt.kernels import moe_ep

FP8 = torch.float8_e4m3fn


def build_experts(
    El: int, H: int, Im: int, seed: int, per_row: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """El whole experts as the loader holds them (moe_ep.supports): random e4m3 codes below 240 and positive scales."""
    g = torch.Generator().manual_seed(seed)
    M, CT = Im // 128, H // 128

    def codes(*shape):
        mag = torch.randint(0, 0x78, shape, generator=g, dtype=torch.uint8)
        return (mag | (torch.randint(0, 2, shape, generator=g, dtype=torch.uint8) << 7)).view(FP8)

    def scale(*shape):
        return (0.5 + torch.rand(*shape, generator=g)) * 3e-4

    if per_row:
        s_gu, s_down = scale(El, 2 * Im, CT), scale(El, M, H)
    else:
        s_gu = scale(El, 2 * Im // 128, CT).repeat_interleave(128, 1)
        s_down = scale(El, M, CT).repeat_interleave(128, 2)
    return codes(El, 2 * Im, H), s_gu, codes(El, Im, H), s_down


def build_routing(T: int, K: int, E: int, first_local: int, skew: bool, seed: int):
    """Top-K distinct experts per token (bf16 weights); skew: a third of the tokens also hold expert first_local."""
    g = torch.Generator().manual_seed(seed)
    topi = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    if skew:
        for t in range(0, T, 3):
            row = topi[t]
            hit = (row == first_local).nonzero()
            if not hit.numel():
                row[0] = first_local
    topv = (torch.rand(T, K, generator=g) + 0.1).bfloat16()
    return topi, topv


def compare(got: torch.Tensor, want: torch.Tensor) -> tuple[float, int, bool]:
    """(largest difference as a share of want's largest magnitude, values that differ, all of got finite)."""
    got, want = got.float(), want.float()
    if got.shape != want.shape:  # a short or long output must not broadcast into a passing comparison
        return float("inf"), -1, False
    finite = bool(torch.isfinite(got).all())
    scale = want.abs().max().item() or 1.0
    diff = (got - want).abs()
    return (diff.max().item() / scale if finite else float("inf")), int((got != want).sum()), finite


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="check_moe_ep", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--hidden", type=int, default=6144)
    ap.add_argument("--inter", type=int, default=2048, help="intermediate size of one expert")
    ap.add_argument("--experts", type=int, default=4, help="whole experts a rank holds")
    ap.add_argument("--total-experts", type=int, default=256)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--rows", type=int, nargs="+", default=[16, 128, 512])
    ap.add_argument("--act", type=int, default=1, choices=[0, 1], help="1: SiLU with the clamp at --limit")
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--per-row", action="store_true", help="per-row scales instead of 128 x 128 block scales")
    ap.add_argument("--no-skew", dest="skew", action="store_false")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp8-compiler-flag", action="store_true", help="compile with the FP8 compiler arguments")
    args = ap.parse_args(argv)

    E, El = args.total_experts, args.experts
    if El <= 0 or E <= 0 or E % El or not 0 <= args.rank < E // El or not 0 < args.topk <= E:
        ap.error(
            "--total-experts must be a positive multiple of --experts, --rank in 0 .. total / experts - 1, "
            "and --topk in 1 .. --total-experts"
        )
    if any(r <= 0 for r in args.rows):
        ap.error("every --rows count must be positive")
    tp = E // El
    first = args.rank * El
    ws = build_experts(El, args.hidden, args.inter, args.seed, args.per_row)
    if not moe_ep.supports(*ws, True):
        print("the shape is not one moe_ep.pack takes", file=sys.stderr)
        return 2
    blob = moe_ep.pack(*ws, tiles=not args.per_row)
    lmap = moe_ep.rank_map(E, tp, args.rank)
    experts = moe_ep.unpack(blob)

    from trnrt import platform

    try:  # a runtime or transfer failure is a failed check, reported as one
        platform.configure_runtime_env()  # before the runtime: NEURON_LOGICAL_NC_CONFIG
        import libtorch_neuronx_lite  # noqa: F401  registers the "neuron" device

        from trnrt.engine.model_runner import canonical_neuron_backend, neuronx_cc_args

        dev = torch.device("neuron:0")
        names = list(blob)
        dblob = [blob[n].to(dev) for n in names]
        dlmap = lmap.to(dev)
    except Exception as e:  # noqa: BLE001  any failure to reach the device fails the check, with its reason
        print(f"FAIL: device setup: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    def kernel(x, topv, topi, lm, *tensors):
        return moe_ep.moe_ep(x, topv, topi, dict(zip(names, tensors, strict=True)), lm, args.act, args.limit)

    opts = {
        "backend": canonical_neuron_backend(),
        "fullgraph": True,
        "dynamic": False,
        "options": {"compiler_args": neuronx_cc_args(torch.bfloat16, args.fp8_compiler_flag)},
    }
    failed = False
    for T in args.rows:
        topi, topv = build_routing(T, args.topk, E, first, args.skew, args.seed + T)
        x = torch.randn(T, args.hidden, generator=torch.Generator().manual_seed(args.seed + 1)).bfloat16()
        want = moe_ep.emulate(x, topv, topi, lmap, *experts, act=args.act, lim=args.limit)
        n_local = int((lmap.view(-1)[topi] < El).sum())
        t0 = time.time()
        try:
            fn = torch.compile(kernel, **opts)
            got = fn(x.to(dev), topv.to(dev), topi.to(torch.int32).to(dev), dlmap, *dblob).cpu()
        except Exception as e:  # noqa: BLE001  a compile or runtime failure is the result being looked for
            print(f"rows {T}: FAILED {type(e).__name__}: {str(e)[:800]}")
            failed = True
            continue
        share, differ, finite = compare(got, want)
        ok = finite and share <= args.tol
        failed |= not ok
        print(
            f"rows {T}: {n_local} local pairs, {'small-lane' if moe_ep.uses_small(T) else 'dequantize-first'} kernel, "
            f"first call {time.time() - t0:.0f} s: largest difference {share:.4f} of the largest output, "
            f"{differ} of {got.numel()} values differ, finite {finite} -> {'ok' if ok else 'FAIL'}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
