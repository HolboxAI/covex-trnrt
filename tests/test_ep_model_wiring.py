"""COVEX Part 3: expert-parallel MoE wiring (models/decoder.py moe_ep_layout, models/loader.py _load_experts_ep,
models/hybrid.py _moe_ep), the --covex-profile build-field overrides and the strided checkpoint retention, on the CPU.
The device kernel (kernels/moe_ep_fp8.py) has its own tests; nothing here runs it."""

from __future__ import annotations

import types

import pytest
import torch

from trnrt.models import decoder, hybrid


def _cfg(E=8, I=8, H=16, k=2):
    hy = types.SimpleNamespace(swiglu_limit=10.0)
    return types.SimpleNamespace(num_experts=E, moe_intermediate_size=I, hidden_size=H, num_experts_per_tok=k,
                                 hybrid=hy)


def test_layout_splits_experts_by_group_and_rows_inside_a_group():
    cfg = _cfg(E=288, I=2048)
    seen = set()
    for r in range(32):
        n, tp_in, im, ep_id, in_rank = decoder.moe_ep_layout(cfg, 32, r, 8)
        assert (n, tp_in, im) == (36, 4, 512) and ep_id == r // 4 and in_rank == r % 4
        seen.add((ep_id, in_rank))
    assert len(seen) == 32
    assert decoder.moe_ep_layout(cfg, 32, 31, 32) == (9, 1, 2048, 31, 0)
    for bad in (5, 64):
        with pytest.raises(ValueError):
            decoder.moe_ep_layout(cfg, 32, 0, bad)


def test_group_count_reads_the_environment(monkeypatch):
    monkeypatch.delenv(decoder.MOE_EP_ENV, raising=False)
    assert decoder.moe_ep_groups() == 1
    monkeypatch.setenv(decoder.MOE_EP_ENV, "8")
    assert decoder.moe_ep_groups() == 8
    monkeypatch.setenv(decoder.MOE_EP_ENV, "0")
    with pytest.raises(ValueError):
        decoder.moe_ep_groups()


@pytest.mark.parametrize("tp,groups", [(4, 2), (4, 4), (8, 2)])
def test_rank_partials_sum_to_the_dense_routed_output(tp, groups):
    """Every rank's _moe_ep partial, summed over the world, is the routed experts' output of the unsharded model: the
    pairs of an expert land on its group only, and the group's ranks split its intermediate rows."""
    torch.manual_seed(0)
    cfg = _cfg()
    E, I, H, k, T = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts_per_tok, 5
    w_gu = torch.randn(E, 2 * I, H)
    w_down = torch.randn(E, I, H)  # stored [E, Im, H] (down_t)
    x = torch.randn(T, H)
    topi = torch.stack([torch.randperm(E)[:k] for _ in range(T)])
    topv = torch.rand(T, k)

    def act(gu, im):
        return torch.nn.functional.silu(gu[..., :im].clamp(max=10.0)) * gu[..., im:].clamp(min=-10.0, max=10.0)

    a = act(torch.einsum("th,eih->eti", x, w_gu), I)
    ye = torch.einsum("eti,eih->eth", a, w_down)
    want = torch.einsum("eth,te->th", ye, torch.zeros(T, E).scatter(1, topi, topv))

    got = torch.zeros(T, H)
    for r in range(tp):
        n, tp_in, im, ep_id, in_rank = decoder.moe_ep_layout(cfg, tp, r, groups)
        es, rows = slice(ep_id * n, (ep_id + 1) * n), slice(in_rank * im, (in_rank + 1) * im)
        local = {"w_gu": torch.cat([w_gu[es, :I][:, rows], w_gu[es, I:][:, rows]], dim=1), "w_down": w_down[es, rows]}
        layer = types.SimpleNamespace(ep_E_loc=n, ep_packed=False)  # (as a _LayerView: instance attributes only)
        model = types.SimpleNamespace(cfg=cfg, dtype=torch.float32, moe_inter=im,
                                      ep_start_t=torch.tensor([ep_id * n], dtype=torch.int64),
                                      _experts=lambda _l, name, local=local: local[name])
        got = got + hybrid._moe_ep(model, layer, x, 10.0, (topv, topi))
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


def test_ffn_half_call_is_off_for_an_expert_parallel_layer():
    layer = types.SimpleNamespace(moe=True, moe_ep_groups=8, mh_blob_bf16=object())
    assert hybrid.ffn_half_takes(None, layer, torch.zeros(8, 4), True, False) is False


def test_expert_parallel_engine_generates_what_one_rank_does(tmp_path, monkeypatch):
    """The whole path on the CPU: two ranks, each loading its half of the experts (loader._load_experts_ep), generate
    the tokens of the single-rank model, and both ranks hold the group's shapes."""
    from tests.test_glm5_next import build, engine, prompts

    from trnrt.engine.request import SamplingParams

    path = str(tmp_path)
    build(path, seed=1, index_topk=16, hidden_size=512)
    ps = prompts(3, (11, 41))
    sp = SamplingParams(max_new_tokens=10, ignore_eos=True)
    kw = {"max_num_seqs": 2, "page_size": 8, "kv_cache_dtype": "fp8"}
    monkeypatch.delenv(decoder.MOE_EP_ENV, raising=False)
    want = [r.output_ids for r in engine(path, **kw).generate(ps, sp)]
    monkeypatch.setenv(decoder.MOE_EP_ENV, "2")
    two = engine(path, tp=2, **kw)
    try:
        m = two.model
        assert m.moe_ep_groups == 2 and m.ep_E_loc == 4 and m.moe_inter == 128
        assert m.moe_ep is True and m._sp_gather_kernel_ok()
        moe = [l for l in m.layers if l.moe]
        assert moe and all(l.w_gu.shape[0] == 4 and l.router.shape[0] == 8 for l in moe)
        got = [r.output_ids for r in two.generate(ps, sp)]
    finally:
        two.close()
    assert got == want


# -- the profile's build fields and environment ----------------------------------------------------------------------


def test_ep8_mtp_profile_turns_on_the_speculation_safe_throughput_routes(monkeypatch):
    import trnrt.__main__ as cli
    from trnrt import covex_profiles as CP

    RC_ENV = "TRNRT_PRESERVE_STRIDED_CKPTS"
    assert set(CP.profile_env("ep8-mtp")) == {decoder.MOE_EP_ENV, RC_ENV}
    cfg = cli.engine_config(["--model", "m", "--covex-profile", "ep8-mtp"])
    assert (cfg.spec_method, cfg.spec_k, cfg.max_running) == ("mtp", 2, 16)
    assert cfg.shell_mix_row_split and cfg.state_ckpt_mid_export and cfg.sp_gather_direct
    assert cfg.dsa_slots_pipe_rows == 64 and cfg.dsa_drop_unread_o_dec and cfg.dsa_topk_rowsplit_big
    assert cfg.kda_shell is True and cfg.dsa_row_classes == ""  # the verify form's shell; no classes with speculation
    assert cfg.host_cache_gb == 24.0
    sch = cli.scheduling(["--model", "m", "--covex-profile", "ep8-mtp"])
    assert (sch.policy, sch.eviction_policy) == ("lpm", "tlru")
    # building the config sets nothing in this process: only the engine's start does (apply_preset_env)
    assert decoder.MOE_EP_ENV not in __import__("os").environ and RC_ENV not in __import__("os").environ


def test_other_profiles_and_presets_keep_their_builds_fields():
    import trnrt.__main__ as cli

    for argv in (["--preset", "latency"], ["--preset", "throughput"], ["--covex-profile", "latency"],
                 ["--covex-profile", "throughput-mtp"], ["--covex-profile", "extreme-mtp"]):
        a = cli.parse_engine_args(["--model", "m", *argv])
        assert cli.covex_build_fields(a) == cli.build_fields(a.preset, a.device)


def test_a_profile_may_not_switch_a_field_outside_its_list(monkeypatch):
    from trnrt import covex_profiles as CP

    monkeypatch.setitem(CP.COVEX_PROFILES["ep8-mtp"], "build_fields", {"kda_shell": False})
    with pytest.raises(ValueError):
        CP.profile_build_fields("ep8-mtp")


def test_engine_start_puts_the_profiles_environment_and_an_explicit_value_wins(monkeypatch):
    import trnrt.__main__ as cli
    from trnrt.engine import radix_cache as RC

    import os

    monkeypatch.setenv("TRNRT_DMA_HW", "1")  # (the preset's own, so its import-order guard has nothing to set)
    monkeypatch.setenv(RC.STRIDED_ENV, "1024")
    # (os.environ directly: apply_preset_env sets the variable itself, and monkeypatch would restore that value)
    assert decoder.MOE_EP_ENV not in os.environ
    try:
        new = cli.apply_preset_env(["--model", "m", "--covex-profile", "ep8-mtp"])
        assert new == {decoder.MOE_EP_ENV: "8"} and decoder.moe_ep_groups() == 8
        assert os.environ[RC.STRIDED_ENV] == "1024"
    finally:
        os.environ.pop(decoder.MOE_EP_ENV, None)
    assert cli.apply_preset_env(["--model", "m", "--preset", "latency"]) == {}


# -- strided checkpoint retention (engine/radix_cache.py free_dominated) ----------------------------------------------


def _path_with_checkpoints(stride, monkeypatch=None):
    from trnrt.engine.kv_pool import PagePool
    from trnrt.engine.radix_cache import RadixCache

    pool = PagePool(64)
    rad = RadixCache(pool, 4) if stride is None else RadixCache(pool, 4, preserve_strided_ckpts=stride)
    freed = []
    rad.free_ckpt = freed.append
    path = list(range(1, 25))  # 6 pages of 4 tokens
    res = rad.insert(path, pool.alloc(6))
    for pages, row in ((1, 9), (2, 10), (3, 11), (4, 12), (5, 13)):
        assert rad.attach_checkpoint(path, pages, row)
    return rad, res, freed


def test_strided_retention_is_off_by_default(monkeypatch):
    from trnrt.engine import radix_cache as RC

    monkeypatch.delenv(RC.STRIDED_ENV, raising=False)
    rad, res, freed = _path_with_checkpoints(None)
    assert rad.preserve_strided_ckpts == 0
    assert rad.free_dominated(res.node) == 4 and sorted(freed) == [9, 10, 11, 12] and rad.num_strided_kept == 0


def test_strided_retention_keeps_one_dominated_checkpoint_per_stride():
    """8 tokens a stride, checkpoints every 4: walking up from the deepest (page 5), pages 3 and 1 stay."""
    rad, res, freed = _path_with_checkpoints(8)
    assert rad.free_dominated(res.node) == 2
    assert sorted(freed) == [10, 12] and rad.num_ckpts == 3 and rad.num_strided_kept == 2
    m, _ = rad.match_checkpoint(list(range(1, 13)) + [900, 901, 902, 903])  # a branch after page 3
    assert m.node.ckpt == 11 and m.num_pages == 3


def test_strided_retention_reads_the_environment(monkeypatch):
    from trnrt.engine import radix_cache as RC

    monkeypatch.setenv(RC.STRIDED_ENV, "8")
    rad, res, freed = _path_with_checkpoints(None)
    assert rad.preserve_strided_ckpts == 8 and rad.free_dominated(res.node) == 2
    with pytest.raises(ValueError):
        RC.RadixCache(rad.pool, 4, preserve_strided_ckpts=-1)


def test_every_rank_has_the_same_tensors_so_one_graph_serves_them_all(tmp_path, monkeypatch):
    """The compile cache keys a graph by its inputs' shapes and dtypes: the ranks of different expert groups must differ
    in values only (ep_start_t, a buffer), never in a shape or in a Python constant of the trace."""
    from tests.test_glm5_next import build

    from trnrt.models.config import ModelConfig
    from trnrt.models.decoder import DecoderForCausalLM

    path = str(tmp_path)
    build(path, seed=2, layers=4, index_topk=16, hidden_size=512)
    cfg = ModelConfig.from_pretrained(path)
    monkeypatch.setenv(decoder.MOE_EP_ENV, "2")

    def tensors(rank):
        m = DecoderForCausalLM(cfg, torch.float32, 64, tp_rank=rank, tp_size=2)
        named = [*m.named_parameters(), *m.named_buffers()]
        return m, {n: (tuple(t.shape), t.dtype) for n, t in named}

    m0, t0 = tensors(0)
    m1, t1 = tensors(1)
    assert t0 == t1 and "ep_start_t" in t0 and t0["ep_start_t"][0] == (1,)
    # the piecewise graphs' key (model_runner): a layer's public attributes and its tensors' shapes
    assert all(m0.layer_kind(i) == m1.layer_kind(i) for i in range(len(m0.layers)))
    moe = [l for l in m1.layers if l.moe]
    assert moe and all((l._ep_e0, l._ep_rank) == (4, 0) for l in moe)
    assert not any(n in vars(l) for l in moe for n in ("ep_e0", "ep_rank"))
    assert int(m0.ep_start_t) == 0 and int(m1.ep_start_t) == 4  # two groups of one rank: 4 of the 8 experts each
    assert (m0.ep_E_loc, m0.moe_inter) == (4, 128)


def test_the_device_branch_runs_on_a_layer_view_and_bounds_the_prefill_blocks(monkeypatch):
    """A piecewise graph's layer is a _LayerView: instance attributes and tensors, no class attribute. The packed
    branch must find its six tensors there, and give the kernel the block bound (292 for a 4,096-token chunk of 36
    local experts at k = 8, where the kernel's own default is 1,152)."""
    from trnrt.kernels import moe_ep_fp8 as EP
    from trnrt.models.decoder import EP_BLOBS, _LayerView

    seen = {}

    def run(x, slot_e, slot_w, packed, **kw):
        seen.update(kw, packed=sorted(packed), slots=tuple(slot_w.shape))
        return torch.zeros_like(x)

    monkeypatch.setattr(EP, "run_ep_fp8", run)
    T, H, n, k = 4096, 16, 36, 8
    layer = _LayerView({"ep_E_loc": n, "ep_packed": True}, {"ep_" + b: torch.zeros(1) for b in EP_BLOBS})
    assert not hasattr(layer, "EP_BLOBS")
    cfg = types.SimpleNamespace(num_experts_per_tok=k)
    model = types.SimpleNamespace(cfg=cfg, dtype=torch.float32, ep_start_t=torch.tensor([72], dtype=torch.int64))
    topi = torch.randint(0, 288, (T, k))
    y = hybrid._moe_ep(model, layer, torch.zeros(T, H), 10.0, (torch.rand(T, k), topi))
    assert y.shape == (T, H) and seen["packed"] == sorted(EP_BLOBS) and seen["slots"] == (n, T)
    assert seen["max_blocks"] == 292 and seen["skip_mode"] == 1
    hybrid._moe_ep(model, layer, torch.zeros(24, H), 10.0, (torch.rand(24, k), topi[:24]))
    assert seen["max_blocks"] == 36  # a decode call: one block an expert at most


def test_packed_expert_parallel_layers_group_in_a_prefill_graph_like_the_tensor_parallel_ones():
    """Without this an expert-parallel model's 42 MoE layers would each be a prefill graph of their own (the XLA MoE
    path's rule): the grouping reads whether the layers run an NKI kernel, of either layout."""
    from trnrt.engine import model_runner as MR

    def model(**moe):
        dense = types.SimpleNamespace(moe=False)
        return types.SimpleNamespace(layers=[dense, types.SimpleNamespace(moe=True, **moe), dense])

    assert MR.nki_moe(model(ep_packed=True)) and MR.nki_moe(model(moe_blob=True))
    assert not MR.nki_moe(model()) and not MR.nki_moe(model(ep_packed=False, moe_blob=False))
    n, alone = 45, [i for i in range(45) if i % 15]  # 42 MoE layers
    assert len(MR.piecewise_groups(n, 4)) == 12 and len(MR.piecewise_groups(n, None, alone)) == 45
