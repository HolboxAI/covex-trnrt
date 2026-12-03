"""GLM-5.3's opt-in expert-parallel MoE layout (TRNRT_GLM_MOE_EP, models/glm_moe_dsa.py): each tensor-parallel rank holds
WHOLE FP8 experts and runs only the pairs routed to them through kernels/moe_ep.py (its torch emulation on the CPU).

Reference: a random fp32 transformers 5.17.0 glm_moe_dsa model of 6 layers with hidden 512, moe_intermediate 128, 8
experts (top 2), 4 heads, index_topk 8 (the shapes moe_ep takes), quantized to FP8 with 128 x 128 block scales; the
reference holds the dequantized weights. Prompt of 14 tokens in chunks of 7 (padded to 8), then 4 decode steps; every
position's logits are compared at tp=2 and tp=4, with the expert-parallel layout on (the module constant set by the
test, never the environment) against the transformers model and against the tensor-parallel layout (FP8 kept).

Tolerance. The tensor-parallel layout dequantizes in fp32 and matches transformers to ~1e-5. moe_ep's emulation is the
kernel's arithmetic: expert weights dequantized to bf16 (an 8-bit mantissa), gate, up and the activation rounded to
bf16, each pair's weighted output and the running sum over a token's experts rounded to bf16, so a routed output
carries a relative error of about 2^-8 = 0.4% per rounding, a handful of them per output. That is the bf16 floor of
the kernel, not a bug: the logits here are of order 1 to 10, and the expert branch is a fraction of each residual
update. On the pinned prompt the largest error against transformers is 0.016 at tp=2 and 0.015 at tp=4, so 0.05
absolute on logits of order 1 to 10 is the stated bound, and the test also requires the same greedy tokens at every
position.

A near-tie is not rounding noise but a discontinuity: if two experts' scores are closer than the rounding, the bf16
arithmetic can send a token to the other expert, which moves that token's logits by far more than the bound (the same
holds for a flip of the indexer's selection). Other prompts of this reduced model can hit one; the pinned prompt does
not, and the test is deterministic."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from tests.family_harness import Harness
from tests.glm_moe_dsa_ref import Ranks, quantize_checkpoint, reference_model
from trnrt.models import glm_moe_dsa
from trnrt.models.config import ModelConfig
from trnrt.models.loader import load_model

PROMPT, DECODE = 14, 4
ATOL_EP = 0.05  # bf16 rounding of the kernel's arithmetic (module docstring)
ATOL_TP = 1e-4  # the tensor-parallel layout, fp32 dequantization


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    from transformers import GlmMoeDsaForCausalLM

    ref = reference_model(seed=7, hidden_size=512, intermediate_size=512, moe_intermediate_size=128, std=0.05)
    root = tmp_path_factory.mktemp("glm_moe_dsa_ep")
    src, fp8, deq = str(root / "src"), str(root / "fp8"), str(root / "deq")
    ref.save_pretrained(src)
    quantize_checkpoint(src, fp8, deq, 128)
    return GlmMoeDsaForCausalLM.from_pretrained(deq, dtype=torch.float32).eval(), fp8


def _ids(seed: int = 9) -> list[int]:
    return torch.randint(0, 95, (PROMPT + DECODE,), generator=torch.Generator().manual_seed(seed)).tolist()


def _run(model, ids):
    h = Harness(model, page_size=4, num_pages=32, seqs=1)
    parts = [h.prefill(ids[a : min(a + 7, PROMPT)], start=a, seq=0, bucket=8) for a in range(0, PROMPT, 7)]
    parts += [h.decode([ids[p]], [p], seqs=[0]) for p in range(PROMPT, len(ids))]
    return torch.cat(parts)


def _ranks(path, tp, ep, monkeypatch):
    monkeypatch.setattr(glm_moe_dsa, "MOE_EP", ep)
    cfg = ModelConfig.from_pretrained(path)
    ranks = Ranks(tp)
    models = [
        load_model(path, cfg, torch.float32, torch.device("cpu"), 64, tp_rank=r, tp_size=tp, keep_fp8=True)
        for r in range(tp)
    ]
    for r, m in enumerate(models):
        m._all_reduce = ranks.reducer(r)
    return ranks, models


@pytest.mark.parametrize("tp", [2, 4])
def test_expert_parallel_layout_matches_transformers_and_the_tensor_parallel_layout(ckpt, tp, monkeypatch):
    ref, path = ckpt
    ids = _ids()
    with torch.no_grad():
        want = ref(torch.tensor([ids])).logits[0]
    ranks, tp_models = _ranks(path, tp, False, monkeypatch)
    tp_logits = ranks.run(lambda r: _run(tp_models[r], ids))[0]
    torch.testing.assert_close(tp_logits, want, atol=ATOL_TP, rtol=0)
    ranks, ep_models = _ranks(path, tp, True, monkeypatch)
    layer = ep_models[0].layers[2]
    # whole experts: E / tp of them, every intermediate row, in moe_ep's layout; no slice of every expert
    assert layer.ep and not hasattr(layer, "w_gu") and layer.ep_gu.shape == (8 // tp, 128, 1, 2, 4, 128)
    assert [lay.ep for lay in ep_models[0].layers] == [False, False, True, True, True, True]
    El = 8 // tp  # rank 0 holds experts 0 .. El - 1, local indices 0 .. El - 1; every other expert maps to El
    assert layer.ep_lmap.tolist() == [[*range(El), *([El] * (8 - El)), El]]
    outs = ranks.run(lambda r: _run(ep_models[r], ids))
    for o in outs:
        torch.testing.assert_close(o, want, atol=ATOL_EP, rtol=0)
        torch.testing.assert_close(o, tp_logits, atol=ATOL_EP, rtol=0)
        assert torch.equal(o.argmax(-1), want.argmax(-1))
    # the bf16 rounding is really in play: not bit-equal to the fp32 dequantization of the other layout
    assert (outs[0] - tp_logits).abs().max() > 1e-5


def test_each_rank_computes_only_its_own_experts(ckpt, monkeypatch):
    """A rank's routed output for a token whose chosen experts are all on other ranks is zero; the ranks' outputs add up
    to the routed output over all experts."""
    from trnrt.kernels import moe_ep

    _, path = ckpt
    _, models = _ranks(path, 4, True, monkeypatch)
    layers = [m.layers[2] for m in models]
    x = torch.randn(6, 512, generator=torch.Generator().manual_seed(1))
    ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [0, 7], [2, 5]])
    w = torch.full((6, 2), 0.5)
    parts = []
    for layer in layers:
        blob = {k: getattr(layer, "ep_" + k) for k in ("gu", "dn", "dsg", "dsd", "tsg", "tsd")}
        parts.append(moe_ep.route_ep(x, w, ids, blob, layer.ep_lmap, act=0))
    # rank r holds experts 2r, 2r + 1: token 0 (experts 0, 1) is rank 0's alone, token 3 (6, 7) rank 3's alone
    assert parts[0][0].abs().max() > 0 and all(p[0].abs().max() == 0 for p in parts[1:])
    assert parts[3][3].abs().max() > 0 and all(p[3].abs().max() == 0 for p in parts[:3])
    assert all(p[4].abs().max() > 0 for p in (parts[0], parts[3])) and parts[1][4].abs().max() == 0


def test_the_default_is_off_and_changes_nothing(ckpt, monkeypatch):
    _, path = ckpt
    monkeypatch.setattr(glm_moe_dsa, "MOE_EP", False)  # the default, even if the suite runs with the opt-in set
    model = load_model(path, ModelConfig.from_pretrained(path), torch.float32, torch.device("cpu"), 64, keep_fp8=True)
    layer = model.layers[2]
    assert not layer.ep and layer.w_gu.shape == (8, 2 * 128, 512) and not hasattr(layer, "ep_gu")
    # the environment variable is what turns it on, at import
    code = "import trnrt.models.glm_moe_dsa as m; print(m.MOE_EP)"
    for value, want in (("1", "True"), ("0", "False"), ("", "False")):
        env = {**os.environ, "TRNRT_GLM_MOE_EP": value}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == want


def test_expert_parallel_is_refused_where_the_kernel_cannot_run(ckpt, tmp_path, monkeypatch):
    _, path = ckpt
    monkeypatch.setattr(glm_moe_dsa, "MOE_EP", True)
    cfg = ModelConfig.from_pretrained(path)
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="FP8 weights kept"):
        load_model(path, cfg, torch.float32, cpu, 64, keep_fp8=False)
    with pytest.raises(ValueError, match="does not divide the 8 routed experts"):
        glm_moe_dsa._check_ep(cfg, 3, True)  # a tp the heads allow always divides these experts; the check is direct
    # shapes the kernel does not take: the reduced model of the other tests (hidden 128, expert intermediate 32)
    small = reference_model(seed=1)
    src, fp8, deq = str(tmp_path / "s"), str(tmp_path / "f"), str(tmp_path / "d")
    small.save_pretrained(src)
    quantize_checkpoint(src, fp8, deq, 128)
    with pytest.raises(ValueError, match="not shapes the kernel takes"):
        load_model(fp8, ModelConfig.from_pretrained(fp8), torch.float32, cpu, 64, keep_fp8=True)
    # 32 x 32 block scales: the kernel's tiles are 128 x 128
    quantize_checkpoint(src, str(tmp_path / "f32"), str(tmp_path / "d32"), 32)
    with pytest.raises(ValueError, match="128 x 128 FP8 block scales"):
        load_model(
            str(tmp_path / "f32"),
            ModelConfig.from_pretrained(str(tmp_path / "f32")),
            torch.float32,
            cpu,
            64,
            keep_fp8=True,
        )
