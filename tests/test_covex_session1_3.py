"""Verification for COVEX Sessions 1-3 (whole-layer KDA+MoE, 1-shot SBUF collectives, SDK 2.33 lint, extreme-mtp)."""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import subprocess
import sys
import types

import pytest
import torch

from trnrt import __main__ as cli
from trnrt.config import EngineConfig
from trnrt.engine import engine as E_mod
from trnrt.engine import model_runner as mr
from trnrt.models import hybrid as HY

HAS_NKI = importlib.util.find_spec("nki") is not None
needs_nki = pytest.mark.skipif(not HAS_NKI, reason="NKI package unavailable")


@pytest.fixture
def routes(decode_routes):
    yield


def test_cc_world_sbuf_has_no_allocations_inside_pid_branch():
    """AST invariant: `ar_world_sbuf_from_pout` uses zero `for` loops and allocates zero `nl.ndarray` inside `pid` branches."""
    cws_path = pathlib.Path(__file__).resolve().parents[1] / "trnrt" / "kernels" / "cc_world_sbuf.py"
    tree = ast.parse(cws_path.read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "ar_world_sbuf_from_pout"
    )
    assert not any(isinstance(n, ast.For) for n in ast.walk(fn)), "512-col loop must be eliminated"

    def _mentions_pid(node: ast.AST) -> bool:
        return any(isinstance(sub, ast.Name) and sub.id == "pid" for sub in ast.walk(node))

    def _is_nl_ndarray(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "nl"
            and node.func.attr == "ndarray"
        )

    for node in ast.walk(fn):
        if isinstance(node, ast.If) and _mentions_pid(node.test):
            for branch in (node.body, node.orelse):
                for stmt in branch:
                    assert not any(_is_nl_ndarray(sub) for sub in ast.walk(stmt)), (
                        f"Found nl.ndarray allocation inside pid branch: {ast.dump(stmt)}"
                    )


@needs_nki
@pytest.mark.parametrize("mode_id", [0, 1, 2, 3])
def test_cc_world_sbuf_matches_fp32_sum_in_simulator(mode_id, monkeypatch):
    """Module-level CWS.ar_world_sbuf_kernel matches exact (P_out[0] + P_out[1]).bf16 for modes 0..3."""
    import ml_dtypes
    import nki
    import numpy as np

    from trnrt.kernels import cc_world_sbuf as CWS

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NKI_PRECISE_FP", "1")
    assert CWS.REV != 0 and CWS.ar_world_sbuf_kernel is not None

    g = torch.Generator().manual_seed(77 + mode_id)
    P_out = (torch.randn(2, 12, 1024, generator=g) * 0.4).bfloat16()
    P_np = P_out.float().numpy().astype(ml_dtypes.bfloat16)
    outs = nki.simulate(CWS.ar_world_sbuf_kernel[2])(P_np, 1, 0, mode_id, CWS.REV)
    got = torch.from_numpy(np.asarray(outs).astype(np.float32)).to(torch.bfloat16)
    want0 = (P_out[0].float() + P_out[1].float()).to(torch.bfloat16)
    assert torch.equal(got[0], want0)
    assert torch.equal(got[1], torch.zeros_like(want0))


def test_no_nested_nki_jit_functions():
    """Ensure zero @nki.jit kernels are nested inside another FunctionDef (avoids SDK 2.32 closure errors)."""
    root = pathlib.Path(__file__).resolve().parents[1]
    targets = [
        root / "trnrt" / "kernels" / "cc_world_sbuf.py",
        root / "trnrt" / "kernels" / "mk_kda_moe_layer.py",
        root / "trnrt" / "kernels" / "ffn_half_dedupe.py",
        root / "trnrt" / "kernels" / "dsa_satwfc_dedupe.py",
        root / "tools" / "check_cc_world_sbuf_trn2.py",
    ]

    def _has_nki_jit(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Call):
            dec = dec.func
        return (
            isinstance(dec, ast.Attribute)
            and isinstance(dec.value, ast.Name)
            and dec.value.id == "nki"
            and dec.attr == "jit"
        )

    for path in targets:
        tree = ast.parse(path.read_text(), filename=str(path))
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef):
                for sub in ast.walk(fn):
                    if sub is not fn and isinstance(sub, ast.FunctionDef) and any(
                        _has_nki_jit(d) for d in sub.decorator_list
                    ):
                        raise AssertionError(f"Nested @nki.jit function {sub.name!r} inside {fn.name!r} in {path}")


@needs_nki
@pytest.mark.parametrize(
    ("ffn_mode", "cc_mode", "T"),
    [(0, 1, 16), (1, 0, 16), (1, 1, 16), (1, 2, 16), (1, 1, 24)],
)
def test_mk_kda_moe_layer_matches_split_in_simulator(ffn_mode, cc_mode, T, monkeypatch):
    """Fused whole-layer KDA+MoE kernel matches split kda_shell + ffn_half in NKI simulator (decode)."""
    from tools import bench_mk_kda_moe_trn2 as BMK
    from trnrt.kernels import mk_kda_moe_layer as MKM
    from trnrt.kernels import rowiso as RI
    from trnrt.kernels import shell as SH

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NKI_PRECISE_FP", "1")
    monkeypatch.setattr(SH, "programs", lambda: 2)

    fx = BMK._build_fixture(T, H=1024, E=24, Is=16, seed=31 + T)
    ref = BMK._split_sim(fx)
    got = MKM.run(
        fx["S"], fx["kda_blobs"], fx["conv_state"].clone(), fx["rec_state"].clone(), fx["slots"],
        fx["ffn_blobs"], fx["w_blob"], H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"],
        hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"], lb=fx["lb"], Is=fx["Is"], K=fx["K"],
        ffn_scale=fx["ffn_scale"], limit=fx["limit"], rsp=0, pend=fx["pend"], vq=1, fin=RI.FIN,
        world=1, cc=0, cc_mode=cc_mode, ffn_mode=ffn_mode, grid=2, simulate=True,
    )
    cmp = BMK._compare(ref, got, ffn_mode=ffn_mode)
    assert cmp["parity_pass"] is True, cmp
    assert torch.allclose(got[4].float(), ref[5].float(), rtol=1e-2, atol=2e-3)
    assert torch.allclose(got[5].float(), ref[6].float(), rtol=2e-3, atol=1e-4)


@needs_nki
def test_mk_kda_moe_layer_verify_vq4_matches_emulation(monkeypatch):
    """Fused whole-layer KDA+MoE kernel supports verify vq=4 (B=2, Q=4, T=8) end-to-end."""
    from tools import bench_mk_kda_moe_trn2 as BMK
    from trnrt.kernels import kda_shell as KS
    from trnrt.kernels import mk_kda_moe_layer as MKM
    from trnrt.kernels import rowiso as RI
    from trnrt.kernels import shell as SH

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NKI_PRECISE_FP", "1")
    monkeypatch.setattr(SH, "programs", lambda: 2)
    monkeypatch.setattr(KS, "RECB", 1)
    monkeypatch.setattr(KS, "CBAT", 1)

    B, Q = 2, 4
    T = B * Q
    fx = BMK._build_fixture(T, H=1024, E=24, Is=16, seed=99)
    R = fx["rec_state"].shape[0]
    state_slot = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.int64)
    st = torch.full((B,), SH.start_row(R), dtype=torch.int64)
    rd = torch.stack([state_slot[:, 0]] + [st] * (Q - 1), 1)
    slots = torch.stack([rd.reshape(T), state_slot[:, 1:].reshape(T)]).to(torch.int32)
    fx["slots"] = slots

    S1, post_a, comb_a, Pp, _, _ = KS.run(
        fx["S"], fx["kda_blobs"], fx["conv_state"].clone(), fx["rec_state"].clone(), slots,
        H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
        lb=fx["lb"], pend=fx["pend"], simulate=True, grid=2, fin=RI.FIN, vq=Q,
    )
    from trnrt.kernels import ffn_half as FH
    from trnrt.kernels import moe_dedupe as mdd

    y_sum = Pp.float().sum(0).to(torch.bfloat16)
    Y_mid = torch.stack([y_sum, torch.zeros_like(y_sum)], dim=0)
    Sn_ref, pf_ref, cf_ref, rp_ref, sp_ref = FH.run(
        S1, (post_a, comb_a, Y_mid), fx["ffn_blobs"], fx["w_blob"],
        Is=fx["Is"], K=fx["K"], scale=fx["ffn_scale"], group=mdd.group_size(1), ring=3, limit=fx["limit"],
        rsp=0, hc=fx["hc"], iters=fx["iters"], hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"],
        simulate=True, grid=2, fin=RI.FIN,
    )
    y_ref = (SH.add_partials(rp_ref, torch.bfloat16).float() + SH.add_partials(sp_ref, torch.bfloat16).float()).to(torch.bfloat16)

    got = MKM.run(
        fx["S"], fx["kda_blobs"], fx["conv_state"].clone(), fx["rec_state"].clone(), slots,
        fx["ffn_blobs"], fx["w_blob"], H=fx["H"], nv=fx["nv"], hc=fx["hc"], iters=fx["iters"],
        hc_eps=fx["hc_eps"], rms_eps=fx["rms_eps"], lb=fx["lb"], Is=fx["Is"], K=fx["K"],
        ffn_scale=fx["ffn_scale"], limit=fx["limit"], rsp=0, pend=fx["pend"], vq=Q, fin=RI.FIN,
        world=1, cc=0, cc_mode=1, ffn_mode=1, grid=2, simulate=True,
    )
    assert torch.equal(got[0], Sn_ref)
    assert torch.equal(got[1], pf_ref)
    assert torch.equal(got[2], cf_ref)
    assert torch.linalg.norm(got[3].float() - y_ref.float()) / torch.linalg.norm(y_ref.float()).clamp(min=1e-12) <= 0.02


@needs_nki
def test_check_cc_world_sbuf_cli_simulate(tmp_path):
    """CLI `check_cc_world_sbuf_trn2.py --mode simulate` verifies HBM & both SBUF variants bit-for-bit."""
    out_dir = tmp_path / "cc_sbuf_sim"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "tools/check_cc_world_sbuf_trn2.py",
            "--mode",
            "simulate",
            "--T",
            "16",
            "--repeats",
            "2",
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["all_pass"] is True
    assert len(summary["rows"]) == 3


def test_extreme_mtp_profile_and_whole_layer_dispatch_and_o3(routes, monkeypatch):
    """Verify extreme-mtp profile, EngineConfig validation, hybrid whole-layer dispatch, and -O3 compiler flag."""
    cfg_default = EngineConfig(model_path="m")
    assert cfg_default.kda_whole_layer is False
    assert cfg_default.kda_whole_cc_sbuf is False
    assert cfg_default.cc_opt_level == 2
    assert not hasattr(cfg_default, "host_cache_shared_tag")

    from trnrt import platform as P_mod

    monkeypatch.setattr(P_mod, "runtime_target", lambda: "trn2")
    args_o2 = mr.neuronx_cc_args(torch.bfloat16)
    args_o3 = mr.neuronx_cc_args(torch.bfloat16, opt_level=3)
    assert "-O2" in args_o2 and "-O3" not in args_o2
    assert "-O3" in args_o3 and "-O2" not in args_o3

    with pytest.raises(ValueError):
        EngineConfig(model_path="m", cc_opt_level=4)

    cfg = cli.engine_config(["--model", "m", "--covex-profile", "extreme-mtp"])
    assert cfg.kda_whole_layer is True
    assert cfg.kda_whole_cc_sbuf is True
    assert cfg.cc_opt_level == 3
    assert cfg.ffn_half_dedupe_from == 16
    assert cfg.ffn_half_dedupe_rsplit == 2
    assert cfg.kda_shell_max_rows == 30
    assert cfg.dsa_layer_max_rows == 30
    assert cfg.max_running == 10
    assert cfg.spec_k == 2
    E_mod.set_decode_routes(cfg)
    assert HY.KDA_WHOLE_LAYER is True and HY.KDA_WHOLE_CC_SBUF is True

    calls = []
    from trnrt.kernels import mk_kda_moe_layer as MKM

    monkeypatch.setattr(HY, "KDA_SHELL_MAXB", 30)
    monkeypatch.setattr(HY, "MOE_HALF_BELOW", 31)
    monkeypatch.setattr(HY, "SHELL_HOST", True)

    def fake_decode_layer(model, layer, S, positions, state_slot, pend=None, pages=None):
        calls.append((S.shape[0], pages))
        return S, torch.zeros(S.shape[0], 4), torch.zeros(S.shape[0], 4, 4), torch.zeros(S.shape[0], 4096, dtype=S.dtype)

    monkeypatch.setattr(MKM, "decode_layer", fake_decode_layer)

    model = types.SimpleNamespace(
        tp_size=32,
        _sp_on=lambda: False,
        cfg=types.SimpleNamespace(hidden_size=4096, hybrid=types.SimpleNamespace(hc=4, swiglu_limit=10.0)),
    )
    layer = types.SimpleNamespace(
        ks_blob_bf16=object(), mh_blob_bf16=object(), ks_dims=(4096, 2, 4, 2, 4), moe=True
    )
    streams = torch.zeros(12, 4 * 4096, dtype=torch.bfloat16)
    pos = torch.zeros(12, dtype=torch.int64)
    slot_map = torch.zeros(12, dtype=torch.int64)
    table = torch.zeros(12, 2048, dtype=torch.int32)
    state_slot = torch.zeros(4, 4, dtype=torch.int64)

    out, defer_pend = HY.layer(
        model, layer, streams, pos, slot_map, table, None, state_slot=state_slot, defer=True
    )
    assert calls == [(12, 2048)]
    assert out.shape == (12, 4 * 4096)
    assert len(defer_pend) == 3


def test_cc_world_sbuf_defaults_and_ffn_mtp_thresholds():
    """Verify split_h=1 default on cc_world_sbuf and 1.36x..1.68x MTP threshold reporting in bench_ffn_half_dedupe."""
    import inspect

    from tools import bench_ffn_half_dedupe_trn2 as BFD
    from trnrt.kernels import cc_world_sbuf as CWS

    if CWS.ar_world_sbuf_from_pout is not None:
        sig = inspect.signature(CWS.ar_world_sbuf_from_pout)
        assert sig.parameters["split_h"].default == 1
    assert BFD.MTP_TARGET_SPEEDUPS[30] == 1.46
    assert BFD.MTP_TARGET_SPEEDUPS[32] == 1.50

    rows = [
        {
            "T": 24,
            "routing": "uniform",
            "rsp": 0,
            "pb": {"median_us": 100.0},
            "dedupe": {"median_us": 90.0},
            "speedup": 1.1111,
            "break_even_per_expert_ratio": 1.36,
            "implied_per_expert_ratio": 1.22,
            "parity": {"parity_pass": True},
            "status": "pass",
        },
        {
            "T": 24,
            "routing": "skewed",
            "rsp": 2,
            "pb": {"median_us": 100.0},
            "dedupe": {"median_us": 70.0},
            "speedup": 1.4286,
            "break_even_per_expert_ratio": 1.36,
            "implied_per_expert_ratio": 1.05,
            "parity": {"parity_pass": True},
            "status": "pass",
        },
        {
            "T": 36,
            "routing": "uniform",
            "rsp": 0,
            "pb": {"median_us": 150.0},
            "dedupe": {"median_us": 95.0},
            "speedup": 1.5789,
            "break_even_per_expert_ratio": 1.57,
            "implied_per_expert_ratio": 0.99,
            "parity": {"parity_pass": True},
            "status": "pass",
        },
        {
            "T": 42,
            "routing": "uniform",
            "rsp": 0,
            "pb": {"median_us": 180.0},
            "dedupe": {"median_us": 105.0},
            "speedup": 1.7143,
            "break_even_per_expert_ratio": 1.68,
            "implied_per_expert_ratio": 0.98,
            "parity": {"parity_pass": True},
            "status": "pass",
        },
    ]
    gate = BFD._evaluate_gate("device", [24, 36, 42], rows)
    assert gate["gate_pass"] is True
    assert gate["mtp_targets_all_pass_uniform"] is False
    assert gate["break_even_targets"]["24"]["passed"] is True
    assert gate["break_even_targets"]["24"]["mtp_target_speedup"] == 1.36
    assert gate["break_even_targets"]["24"]["mtp_target_passed"] is False
    assert gate["break_even_targets"]["24"]["skewed"]["mtp_target_passed"] is True
    assert gate["break_even_targets"]["36"]["mtp_target_speedup"] == 1.57
    assert gate["break_even_targets"]["36"]["mtp_target_passed"] is True
    assert gate["break_even_targets"]["42"]["mtp_target_speedup"] == 1.68
    assert gate["break_even_targets"]["42"]["mtp_target_passed"] is True


def test_sdk233_compat_linter_strict_covex():
    """All COVEX-authored kernels pass SDK 2.33 [NCC_ILMM003] AST lint with zero violations."""
    proc = subprocess.run(
        [sys.executable, "-B", "tools/check_sdk233_compat.py", "--strict-covex", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["covex_violations"] == 0, data["covex_findings"]
