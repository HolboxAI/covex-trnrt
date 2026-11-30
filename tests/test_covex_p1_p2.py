"""COVEX Priority 1 (profiles, scheduling/host-cache, exact DSA) and Priority 2 (ffn_half_dedupe) tests."""

from __future__ import annotations

import importlib.util
import types

import pytest
import torch

from trnrt import __main__ as cli
from trnrt.config import EngineConfig
from trnrt.engine import engine as E_mod
from trnrt.kernels import ffn_half as FH
from trnrt.kernels import ffn_half_dedupe as FHD
from trnrt.kernels import mhc_split as MS
from trnrt.kernels import moe_dedupe as mdd
from trnrt.kernels import moe_half as mh
from trnrt.kernels import shell
from trnrt.models import hybrid as HY
from trnrt.models import mla

NKI = importlib.util.find_spec("nki") is not None
needs_nki = pytest.mark.skipif(not NKI, reason="needs the NKI package (Neuron venv)")


@pytest.fixture
def routes(monkeypatch):
    """Restore decode routes mutated by set_decode_routes."""
    from trnrt.kernels import dense_half, dsa_satwf, sp_gather
    from trnrt.models import decoder

    for mod, name in (
        (HY, "KDA_SHELL_MAXB"),
        (HY, "MOE_HALF_BELOW"),
        (HY, "MOE_HALF_DEDUPE_FROM"),
        (HY, "MOE_HALF_DEDUPE_LANES"),
        (mla, "LAYER_MK_MAXB"),
        (mla, "CP_INDEX_ROWS"),
        (mla, "CP_LOCAL_F"),
        (sp_gather, "MODE"),
        (sp_gather, "TP_EXPERTS"),
        (dsa_satwf, "SEL2G"),
        (dense_half, "SKIP_T"),
        (decoder, "MTP_CHUNK_Q"),
        (decoder, "DYN_MTP_KV"),
    ):
        monkeypatch.setattr(mod, name, getattr(mod, name))


# -- Priority 1: Config, profiles, scheduling, exact DSA ---------------------------------------------------------------


def test_upstream_defaults_unchanged():
    cfg = cli.engine_config(["--model", "m"])
    assert (cfg.dsa_cp_local_f, cfg.ffn_half_dedupe_from, cfg.ffn_half_dedupe_lanes) == (128, 0, 0)
    assert cli.engine_config(["--model", "m", "--preset", "latency"]).host_cache_gb == 4.0


def test_covex_profile_latency_is_host_only_over_latency():
    base = cli.engine_config(["--model", "m", "--preset", "latency"])
    prof = cli.engine_config(["--model", "m", "--covex-profile", "latency"])
    sched = cli.scheduling(["--model", "m", "--covex-profile", "latency"])

    # Graph shapes & routes must stay 100% identical to upstream latency preset (zero recompiles).
    for field in (
        "max_num_seqs",
        "decode_batch_buckets",
        "page_buckets",
        "kv_cache_gb",
        "state_seats",
        "state_checkpoints",
        "kda_shell_max_rows",
        "dsa_layer_max_rows",
        "ffn_half_below",
        "spec_method",
        "spec_k",
        "spec_max_batch",
        "plain_decode",
        "ffn_half_dedupe_from",
        "dsa_cp_local_f",
    ):
        assert getattr(prof, field) == getattr(base, field), field

    # Host-tier + scheduler Priority 1 upgrades.
    assert (prof.host_cache_gb, prof.host_cache_ckpt_frac, prof.host_cache_batch, prof.host_cache_save_once) == (
        16.0,
        0.6,
        True,
        True,
    )
    assert prof.pool_ascending is True
    assert (sched.policy, sched.eviction_policy) == ("lpm", "tlru")
    assert sched.eviction_config == {"threshold": 4096, "next_prompt_estimate": 2048}


@pytest.mark.parametrize(
    ("profile", "spec_k", "max_run", "buckets", "row_cap", "kv_gb", "hc_gb"),
    [
        ("latency-k3", 3, 8, (1, 2, 4, 6, 8), 32, 4.0, 16.0),
        ("balanced-mtp", 2, 10, (4, 8, 10), 30, 4.0, 16.0),
        ("throughput-mtp", 1, 16, (8, 12, 16), 32, 5.25, 24.0),
    ],
)
def test_covex_mtp_profiles_unlock_high_concurrency_mtp(profile, spec_k, max_run, buckets, row_cap, kv_gb, hc_gb):
    cfg = cli.engine_config(["--model", "m", "--covex-profile", profile])
    assert cfg.spec_method == "mtp"
    assert cfg.spec_k == spec_k
    assert cfg.max_running == max_run
    assert cfg.spec_max_batch == max_run
    assert cfg.plain_decode is False
    assert cfg.decode_batch_buckets == buckets
    assert cfg.kv_cache_gb == kv_gb
    assert cfg.host_cache_gb == hc_gb
    assert row_cap <= 32
    assert cfg.kda_shell_max_rows == row_cap
    assert cfg.dsa_layer_max_rows == row_cap
    assert cfg.ffn_half_below == row_cap + 1
    assert cfg.ffn_half_dedupe_from == 16
    assert cfg.dsa_cp_local_f == 512
    assert cfg.kda_shell_verify_max_q == 1 + spec_k
    assert cfg.dsa_row_classes == ""  # compatible with speculative verify graphs
    assert max_run * (1 + spec_k) * 3 <= 128  # fits kda_shell CBAT=1 P=128 partitions


def test_explicit_cli_flags_override_covex_profile():
    cfg = cli.engine_config(
        [
            "--model",
            "m",
            "--covex-profile",
            "balanced-mtp",
            "--dsa-cp-local-f",
            "0",
            "--ffn-half-dedupe-from",
            "24",
            "--ffn-half-dedupe-lanes",
            "4",
            "--host-cache-gb",
            "32",
        ]
    )
    assert cfg.dsa_cp_local_f == 0
    assert cfg.ffn_half_dedupe_from == 24
    assert cfg.ffn_half_dedupe_lanes == 4
    assert cfg.host_cache_gb == 32.0


def test_invalid_covex_config_values_refused():
    with pytest.raises(ValueError, match="dsa_cp_local_f"):
        EngineConfig(model_path="m", dsa_cp_local_f=-1)
    with pytest.raises(ValueError, match="ffn_half_dedupe_from"):
        EngineConfig(model_path="m", ffn_half_dedupe_from=-1)
    with pytest.raises(ValueError, match="ffn_half_dedupe_lanes"):
        EngineConfig(model_path="m", ffn_half_dedupe_lanes=3)
    with pytest.raises(SystemExit):
        cli.parse_engine_args(["--model", "m", "--covex-profile", "latency", "--users", "4"])


def test_set_decode_routes_wires_and_resets_covex_routes(routes):
    E_mod.set_decode_routes(cli.engine_config(["--model", "m", "--covex-profile", "balanced-mtp"]))
    assert (mla.CP_LOCAL_F, HY.MOE_HALF_DEDUPE_FROM, HY.MOE_HALF_DEDUPE_LANES) == (512, 16, 0)

    E_mod.set_decode_routes(cli.engine_config(["--model", "m"]))
    assert (mla.CP_LOCAL_F, HY.MOE_HALF_DEDUPE_FROM, HY.MOE_HALF_DEDUPE_LANES) == (128, 0, 0)


@pytest.mark.parametrize(
    ("profile", "B", "Q"),
    [
        ("latency", 8, 3),
        ("latency-k3", 8, 4),
        ("balanced-mtp", 10, 3),
        ("throughput-mtp", 16, 2),
        ("extreme-mtp", 10, 3),
    ],
)
def test_covex_profiles_keep_all_45_layers_fused_within_kda_partition_cap(profile, B, Q, routes, monkeypatch):
    monkeypatch.setattr(HY, "SHELL_HOST", True)
    cfg = cli.engine_config(["--model", "m", "--covex-profile", profile])
    E_mod.set_decode_routes(cfg)
    T = B * Q
    assert T * 3 <= 128

    model = types.SimpleNamespace(cfg=types.SimpleNamespace(hybrid=types.SimpleNamespace(swiglu_limit=10.0)))
    kda_layer = types.SimpleNamespace(ks_blob_bf16=object(), mh_blob_bf16=object(), moe=True)
    moe_layer = types.SimpleNamespace(mh_blob_bf16=object(), moe=True)
    streams = torch.empty(T, 16)
    state_slot = torch.zeros(B, 1 + Q, dtype=torch.int64)

    assert HY.kda_shell_takes(model, kda_layer, streams, state_slot, True, False) is True
    assert mla._mk_rows_on(T) is True
    assert HY.ffn_half_takes(model, moe_layer, streams, True, False) is True
    assert HY.ffn_half_dedupe_takes(moe_layer, T) is (profile != "latency")


def test_dedupe_group_size_caps_psum_tiles_at_half_bank():
    for H in (1024, 2048, 4096):
        C = H // 128
        for L in (1, 2, 4, 8):
            Q = FHD.dedupe_group_size(L, H)
            assert Q * C * L <= 256
    for T in (16, 24, 32, 36, 42, 48, 72):
        L = mdd.default_lanes(T)
        slots, block, group = FHD.dedupe_n_slots(T, 8, 288, L, 4096)
        assert slots <= 512
        assert slots % group == 0
        assert (slots * L) % block == 0


def test_dsa_satwfc_dedupe_prepare_args_no_clash_and_rev():
    from trnrt.kernels import dsa_satwfc_dedupe as DSD
    from trnrt.kernels import dsa_shell as DS
    from trnrt.kernels import mhc_front as MF

    assert DSD.REV != 0
    T, A, H_q, HID, keep, R, dv, kp = 24, 8, 16, 4096, 512, 512, 256, 4
    nh = H_q // A
    NPg = 128
    S = torch.zeros(T, 4, HID, dtype=torch.bfloat16)
    post_a = torch.zeros(T, 4, dtype=torch.float32)
    comb_a = MF.PendingComb(torch.zeros(T, 4, 4, dtype=torch.float32))
    blobs = {
        torch.bfloat16: torch.zeros(1, dtype=torch.bfloat16),
        torch.float32: torch.zeros(1, dtype=torch.float32),
        "fn": torch.zeros(1, dtype=torch.bfloat16),
        "post_norm": torch.zeros(HID, dtype=torch.bfloat16),
        "base": torch.zeros(24, dtype=torch.float32),
        "scale": torch.zeros(3, dtype=torch.float32),
    }
    w_blob = torch.zeros(288, 128, HID + HID // 2 + (HID // 128) * 8, dtype=torch.uint8)
    ffn_kw = dict(
        Is=64,
        K=8,
        scale=2.5,
        lanes=4,
        ring=3,
        limit=10.0,
        rsp=0,
        hc=4,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
    )
    kern, grid, kw, t_out, h_out, r_out, hc_out, hm_out = DSD.prepare_args(
        torch.zeros(T, 32, DS.D),
        torch.ones(T, 32),
        torch.zeros(200, DS.PPP * DS.D, dtype=torch.bfloat16),
        torch.zeros(T, NPg, dtype=torch.int32),
        torch.full((T,), 100, dtype=torch.int32),
        torch.zeros(T, dtype=torch.float32),
        torch.zeros(T, H_q, R, dtype=torch.bfloat16),
        torch.zeros(64, R, dtype=torch.float8_e4m3fn),
        torch.zeros(128, nh * (R // 128), dv, dtype=torch.bfloat16),
        torch.zeros(128, (HID // 512) * ((nh * dv) // 128), 512, dtype=torch.bfloat16),
        torch.eye(T, dtype=torch.bfloat16),
        keep,
        A,
        torch.zeros((), dtype=torch.int32),
        32,
        0.125,
        S=S,
        post_a=post_a,
        comb_a=comb_a,
        blobs=blobs,
        w_blob=w_blob,
        ffn=ffn_kw,
        grid=2,
        kp=kp,
        rowgroup=0,
    )
    assert kern is not None and grid == 2
    assert (t_out, h_out, r_out, hc_out, hm_out) == (T, H_q, R, 4, HID)
    assert kw["keep"] == keep and kw["fkeep"] == 3 * kw["group"]
    assert kw["lanes"] == 4 and kw["group"] == 2
    import ast
    import pathlib

    src = pathlib.Path(DSD.__file__).read_text()
    mod = ast.parse(src)
    kdef = next(
        n for n in ast.walk(mod) if isinstance(n, ast.FunctionDef) and n.name == "dsa_satwfc_dedupe_kernel"
    )
    kparams = {a.arg for a in (kdef.args.posonlyargs + kdef.args.args + kdef.args.kwonlyargs)}
    assert set(kw) <= kparams
    n_pos = len(kdef.args.posonlyargs) + len(kdef.args.args)
    n_req = n_pos - len(kdef.args.defaults)
    required = {a.arg for a in (kdef.args.posonlyargs + kdef.args.args)[:n_req]}
    required |= {a.arg for a, d in zip(kdef.args.kwonlyargs, kdef.args.kw_defaults, strict=True) if d is None}
    assert required <= set(kw)
    assert (kparams - set(kw)) <= {"cs", "yb", "pq"}


def test_ffn_half_dedupe_takes_threshold(routes):
    E_mod.set_decode_routes(cli.engine_config(["--model", "m", "--covex-profile", "balanced-mtp"]))
    moe_layer = types.SimpleNamespace(moe=True)
    dense_layer = types.SimpleNamespace(moe=False)
    assert HY.ffn_half_dedupe_takes(moe_layer, 8) is False
    assert HY.ffn_half_dedupe_takes(moe_layer, 16) is True
    assert HY.ffn_half_dedupe_takes(moe_layer, 36) is True
    assert HY.ffn_half_dedupe_takes(moe_layer, 48) is True
    assert HY.ffn_half_dedupe_takes(moe_layer, 129) is False
    assert HY.ffn_half_dedupe_takes(dense_layer, 36) is False


# -- Priority 2: Deduplicated FFN-half NKI simulator parity ------------------------------------------------------------


def _make_ffn_case(T: int, npg: int, seed: int = 11, E_override: int | None = None, H_override: int | None = None):
    from tests.test_ffn_half import E as DEF_E
    from tests.test_ffn_half import HC, IS, K
    from tests.test_ffn_half import H as DEF_H
    from tests.test_ffn_half import _Model, fp8_layer
    from tests.test_moe_dedupe import experts128

    E_use = E_override or DEF_E
    H_use = H_override or DEF_H
    g = torch.Generator().manual_seed(seed)
    layer = fp8_layer(E_use, H_use, IS, seed)
    layer.router.data = (torch.randn(E_use, H_use, generator=g) * H_use**-0.5).bfloat16()
    layer.w_blob = mdd.pack(*experts128(seed=seed, e=E_use, h=H_use))
    layer.moe, layer.moe_blob, layer.moe_tiles, layer.down_t = True, True, True, True
    n_mix = 2 * HC + HC * HC
    layer.hc_ffn_fn = (torch.randn(n_mix, HC * H_use, generator=g) * 0.02).bfloat16()
    layer.hc_ffn_base = torch.randn(n_mix, generator=g) * 0.5
    layer.hc_ffn_scale = torch.rand(3, generator=g) + 0.5
    layer.post_norm = (1 + 0.1 * torch.randn(H_use, generator=g)).bfloat16()
    blobs = FH.pack(
        layer.router,
        layer.router_bias,
        layer.shared_gate_up,
        layer.shared_gate_up_scale,
        layer.shared_down,
        layer.shared_down_scale,
        layer.hc_ffn_fn,
        layer.post_norm,
        layer.hc_ffn_base,
        layer.hc_ffn_scale,
        npg=npg,
    )
    S = (torch.randn(T, HC, H_use, generator=g) * 0.5).bfloat16()
    pend = (
        torch.rand(T, HC, generator=g) * 2,
        torch.softmax(torch.randn(T, HC, HC, generator=g), -1),
        (torch.randn(npg, T, H_use, generator=g) * 0.3).bfloat16(),
    )
    model = _Model()
    model.cfg.num_experts = E_use
    model.cfg.hidden_size = H_use
    return model, layer, blobs, S, pend, H_use, IS, K, HC


@needs_nki
@pytest.mark.parametrize(("T", "npg"), [(16, 1), (16, 2), (24, 2), (32, 2), (36, 2), (42, 2)])
def test_ffn_half_dedupe_matches_ffn_half_pb_and_emulation(T, npg, monkeypatch):
    """ffn_half_dedupe_kernel matches ffn_half_pb on front/shared/router and matches moe_dedupe emulation on MoE."""
    model, layer, blobs, S, pend, H, IS, K, HC = _make_ffn_case(T, npg)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", str(npg))
    monkeypatch.setattr(shell, "programs", lambda: npg)

    Sn_d, post_d, comb_d, rp_d, sp_d, xn_d, ids_d, wts_d = FHD.run(
        S,
        pend,
        blobs,
        layer.w_blob,
        Is=IS,
        K=K,
        scale=2.5,
        limit=10.0,
        hc=HC,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
        simulate=True,
        grid=npg,
        dbg=1,
    )
    Sn_p, post_p, comb_p, rp_p, sp_p, xn_p, ids_p, wts_p = FH.run(
        S,
        pend,
        blobs,
        layer.w_blob,
        Is=IS,
        K=K,
        scale=2.5,
        group=mdd.group_size(1),
        ring=FH.RING,
        limit=10.0,
        rsp=0,
        hc=HC,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
        simulate=True,
        grid=npg,
        dbg=1,
    )

    assert torch.equal(Sn_d, Sn_p)
    assert torch.allclose(post_d, post_p, rtol=1e-5, atol=1e-6)
    assert torch.allclose(comb_d, comb_p, rtol=1e-4, atol=1e-5)
    assert torch.equal(xn_d, xn_p)
    assert torch.equal(ids_d, ids_p)
    assert torch.equal(wts_d, wts_p)
    assert torch.allclose(sp_d.sum(0), sp_p.sum(0), rtol=1e-5, atol=1e-5)

    got_routed = shell.add_partials(rp_d, torch.bfloat16).float()
    ref_pb = shell.add_partials(rp_p, torch.bfloat16).float()
    with torch.no_grad():
        topv, topi = model._route(layer, xn_d)
        want_routed = mdd.emulate(
            xn_d, topv, topi, layer.w_blob, act=mdd.ACTS["silu_clamp"], limit=10.0, pair_bf16=True
        ).float()
        want_total = mh.emulate(model, layer, xn_d).float()

    assert got_routed.abs().max() > 0.0
    bound = 0.015 * want_routed.abs().max()
    assert (got_routed - want_routed).abs().max() <= bound
    assert (got_routed - ref_pb).abs().max() <= bound

    got_total = (shell.add_partials(rp_d, torch.bfloat16) + shell.add_partials(sp_d, torch.bfloat16)).float()
    assert (got_total - want_total).abs().max() <= 0.01 * want_total.abs().max()

    # Positive control: deduplication actually collapses repeated expert IDs at T >= 16.
    assert int(ids_d.unique().numel()) < T * K


def test_cp_local_f_zero_disables_truncate_cap_in_mla():
    import ast
    import inspect

    src = inspect.getsource(mla.attention_cp_rows)
    assert "nF = n if CP_LOCAL_F == 0 else min(CP_LOCAL_F, n)" in src
    # Verify AST loads cleanly and no syntax regression
    ast.parse(src)


@needs_nki
def test_ffn_half_dedupe_288_experts_and_t72_chunking(monkeypatch):
    """Verify full GLM-5.3-Flash E=288 expert IDs (including >=256) and T>64 token chunking (T=72, c24 MTP k=2)."""
    T, npg = 72, 2
    model, layer, blobs, S, pend, H, IS, K, HC = _make_ffn_case(T, npg, seed=19, E_override=288, H_override=512)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", str(npg))
    monkeypatch.setattr(shell, "programs", lambda: npg)

    Sn_d, post_d, comb_d, rp_d, sp_d, xn_d, ids_d, wts_d = FHD.run(
        S,
        pend,
        blobs,
        layer.w_blob,
        Is=IS,
        K=K,
        scale=2.5,
        limit=10.0,
        hc=HC,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
        simulate=True,
        grid=npg,
        dbg=1,
    )
    assert int(ids_d.max()) >= 256
    assert int(ids_d.unique().numel()) <= 288 < T * K

    got_routed = shell.add_partials(rp_d, torch.bfloat16).float()
    with torch.no_grad():
        topv, topi = model._route(layer, xn_d)
        want_routed = mdd.emulate(
            xn_d, topv, topi, layer.w_blob, act=mdd.ACTS["silu_clamp"], limit=10.0, pair_bf16=True
        ).float()
    assert torch.equal(ids_d.long().sort(-1).values, topi.sort(-1).values)
    assert got_routed.abs().max() > 0.0
    assert (got_routed - want_routed).abs().max() <= 0.015 * want_routed.abs().max()


@needs_nki
@pytest.mark.parametrize("rsp", [1, 2])
def test_ffn_half_dedupe_rsplit_matches_emulation(rsp, monkeypatch):
    """RSPLIT (1/2) splits router weights across LNC=2 inside ffn_half_dedupe without altering routing/outputs."""
    T, npg = 24, 2
    model, layer, blobs, S, pend, H, IS, K, HC = _make_ffn_case(T, npg, seed=23)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", str(npg))
    monkeypatch.setattr(shell, "programs", lambda: npg)

    Sn_d, post_d, comb_d, rp_d, sp_d, xn_d, ids_d, wts_d = FHD.run(
        S,
        pend,
        blobs,
        layer.w_blob,
        Is=IS,
        K=K,
        scale=2.5,
        limit=10.0,
        rsp=rsp,
        hc=HC,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
        simulate=True,
        grid=npg,
        dbg=1,
    )
    with torch.no_grad():
        topv, topi = model._route(layer, xn_d)
        want_total = mh.emulate(model, layer, xn_d).float()
    assert torch.equal(ids_d.long().sort(-1).values, topi.sort(-1).values)
    got_total = (shell.add_partials(rp_d, torch.bfloat16) + shell.add_partials(sp_d, torch.bfloat16)).float()
    assert (got_total - want_total).abs().max() <= 0.01 * want_total.abs().max()


@needs_nki
def test_kda_shell_verify_q4_matches_verify_host(monkeypatch):
    """Verify kda_shell.verify supports spec_k=3 (Q=4, vq=4) end-to-end in the NKI simulator."""
    from tests import test_kda_shell_verify as TKSV
    from trnrt.kernels import kda_shell as KS

    layer, g = TKSV._layer(monkeypatch, npg=2, seed=13, R=20)
    KS.fill(layer)
    model = TKSV._model()
    B, Q = 2, 4
    T = B * Q
    state_slot = torch.tensor([[1, 2, 3, 4, 5], [7, 8, 9, 10, 11]], dtype=torch.int64)
    positions = torch.tensor([[0, 1, 2, 3], [6, 7, 8, 9]], dtype=torch.int64).reshape(T)
    streams = (torch.randn(T, TKSV.HC * TKSV.H, generator=g) * 0.5).to(TKSV.BF)
    pend = TKSV._pend(g, T)

    conv0, rec0 = layer.conv_state.clone(), layer.rec_state.clone()
    monkeypatch.setattr(HY, "SHELL_HOST", True)
    S_host, (post_h, comb_h, Y_h) = KS.verify(
        model, layer, streams.view(T, TKSV.HC, TKSV.H), positions, state_slot, pend=HY._shell_pend(layer, pend)
    )
    conv_want, rec_want = layer.conv_state.clone(), layer.rec_state.clone()

    layer.conv_state.copy_(conv0)
    layer.rec_state.copy_(rec0)
    monkeypatch.setattr(HY, "SHELL_HOST", False)
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setattr(KS.KH, "half_programs", lambda: 2)
    monkeypatch.setattr(KS, "_sim_run", None, raising=False)
    monkeypatch.setattr(KS, "RECB", 1)
    monkeypatch.setattr(KS, "CBAT", 1)

    H = TKSV.H
    blobs = {torch.bfloat16: getattr(layer, KS.PREFIX + "blob_bf16"), torch.float32: getattr(layer, KS.PREFIX + "blob_f32")}
    st = torch.full_like(state_slot[:, 0], shell.start_row(layer.rec_state.shape[0]))
    rd = torch.stack([torch.where(positions.view(B, Q)[:, 0] > 0, state_slot[:, 0], st)] + [st] * (Q - 1), 1)
    slots = torch.stack([rd.reshape(B * Q), state_slot[:, 1:].reshape(B * Q)]).to(torch.int32)
    args = KS.run(
        streams.view(T, TKSV.HC, H),
        blobs,
        layer.conv_state,
        layer.rec_state,
        slots,
        H=H,
        nv=2,
        hc=TKSV.HC,
        iters=20,
        hc_eps=1e-6,
        rms_eps=1e-5,
        lb=layer.spec.lower_bound,
        pend=HY._shell_pend(layer, pend),
        grid=2,
        fin=2,
        vq=Q,
        build_only=True,
    )
    import ml_dtypes
    import numpy as np

    def to_np(t):
        if not isinstance(t, torch.Tensor):
            return t
        return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy()

    outs = KS.nki.simulate(KS.kda_shell_kernel[2])(**{n: to_np(t) for n, t in args.items()})
    Sn_sim = torch.from_numpy(np.asarray(outs[0]).astype(np.float32)).to(TKSV.BF).view(T, TKSV.HC, H)
    P_sim = torch.from_numpy(np.asarray(outs[3]).astype(np.float32)).to(TKSV.BF)
    conv_sim = torch.from_numpy(np.asarray(outs[4]).astype(np.float32)).to(TKSV.BF)
    rec_sim = torch.from_numpy(np.asarray(outs[5]).astype(np.float32))

    assert torch.equal(Sn_sim, S_host)
    assert torch.allclose(P_sim.float().sum(0), Y_h.float().sum(0), rtol=2e-2, atol=4e-3)
    rec_diff = (rec_sim.float() - rec_want.float()).abs()
    conv_diff = (conv_sim.float() - conv_want.float()).abs()
    assert torch.allclose(rec_sim.float(), rec_want.float(), rtol=2e-2, atol=1e-3)
    assert rec_diff.mean() < 1e-4
    assert torch.allclose(conv_sim.float(), conv_want.float(), rtol=2e-2, atol=1e-2)
    assert conv_diff.mean() < 1e-4

    one, ref, st, scratch = TKSV._verify_forms(B=2, Q=4, grid=2, mix=True, seed=941)
    keep = torch.ones(one[5].shape[0], dtype=torch.bool)
    keep[scratch] = False
    for name, got, want in zip(("S", "post", "comb", "P", "conv", "rec"), one, ref, strict=True):
        a, b = (got[keep], want[keep]) if name in ("conv", "rec") else (got, want)
        assert torch.equal(a, b), (name, (a.float() - b.float()).abs().max())
    for q in range(1, 4):
        assert not torch.equal(one[5][st[:, q + 1]], one[5][st[:, q]])
