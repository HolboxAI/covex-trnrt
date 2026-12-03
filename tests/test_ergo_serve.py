"""CPU serving, prefix-snapshot, EOS, production startup, and benchmark wiring tests for Ergo."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from trnrt.config import EngineConfig
from trnrt.engine.engine import LLMEngine
from trnrt.engine.ergo_engine import ErgoEngine
from trnrt.engine.request import SamplingParams
from trnrt.engine.scheduler import Scheduling
from trnrt.models.ergo import ErgoConfig, pack_mxfp4
from trnrt.models.ergo_engine import ErgoReferenceCausalLM

ROOT = Path(__file__).resolve().parent.parent

# Minimal Jinja chat template using loopcontrols (`{% break %}`) like Amazon-FMR/Ergo.
_ERGO_TEST_TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'stop_loop' -%}{%- break -%}{%- endif -%}"
    "<ctrl0> {{ m['role'] }} {{ m['content'] }} <ctrl100> "
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<ctrl0> assistant {%- endif -%}"
)


def _tiny_ergo_cfg() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=320,
        hidden_size=256,
        num_hidden_layers=4,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        moe_intermediate_size=64,
        shared_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_attention_every_n_layers=4,
        local_attention_window=8,
        max_position_embeddings=512,
    )


def _write_ergo_checkpoint(ckpt_dir: Path, cfg: ErgoConfig, *, seed: int = 11) -> Path:
    torch.manual_seed(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    h = cfg.hidden_size
    q_w = cfg.num_attention_heads * cfg.head_dim
    kv_w = cfg.num_key_value_heads * cfg.head_dim

    weights: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": torch.randn(cfg.vocab_size, h, dtype=torch.float32) * 0.15,
        "norm.weight": torch.ones(h, dtype=torch.float32),
        "output.weight": torch.randn(cfg.vocab_size, h, dtype=torch.bfloat16) * 0.15,
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        weights.update(
            {
                p + "attention_norm.weight": torch.ones(h, dtype=torch.float32),
                p + "attention.wqkv.weight": torch.randn(q_w + 2 * kv_w, h, dtype=torch.bfloat16) * 0.06,
                p + "attention.wo.weight": torch.randn(h, q_w, dtype=torch.bfloat16) * 0.06,
                p + "attention.q_norm.weight": torch.ones(cfg.head_dim, dtype=torch.float32),
                p + "attention.k_norm.weight": torch.ones(cfg.head_dim, dtype=torch.float32),
                p + "post_attention_norm.weight": torch.ones(h, dtype=torch.float32),
                p + "post_attention_residual.scale": torch.zeros(h, dtype=torch.float32),
                p + "ffn_norm.weight": torch.ones(h, dtype=torch.float32),
                p + "post_ffn_norm.weight": torch.ones(h, dtype=torch.float32),
                p + "post_ffn_residual.scale": torch.zeros(h, dtype=torch.float32),
            }
        )
        if cfg.is_moe_layer(i):
            fp = p + "feed_forward."
            up_u8, up_sc = pack_mxfp4(torch.randn(cfg.num_experts, cfg.moe_intermediate_size, h) * 0.06)
            dn_u8, dn_sc = pack_mxfp4(torch.randn(cfg.num_experts, h, cfg.moe_intermediate_size) * 0.06)
            weights.update(
                {
                    fp + "gate_kernel": torch.randn(h, cfg.num_experts, dtype=torch.bfloat16) * 0.1,
                    fp + "router_bias": torch.randn(cfg.num_experts, dtype=torch.float32) * 0.02,
                    fp + "up_proj": up_u8,
                    fp + "up_proj_scale": up_sc,
                    fp + "down_proj": dn_u8,
                    fp + "down_proj_scale": dn_sc,
                    fp + "expert_output_norm.scale": torch.ones(cfg.num_experts, h, dtype=torch.float32),
                    fp + "shared_up_proj": torch.randn(h, cfg.shared_intermediate_size, dtype=torch.bfloat16) * 0.06,
                    fp + "shared_down_proj": torch.randn(cfg.shared_intermediate_size, h, dtype=torch.bfloat16) * 0.06,
                    fp + "shared_expert_output_norm.scale": torch.ones(h, dtype=torch.float32),
                }
            )
        else:
            fp = p + "feed_forward."
            weights[fp + "up.weight"] = torch.randn(cfg.first_dense_intermediate_size, h, dtype=torch.bfloat16) * 0.06
            weights[fp + "down.weight"] = torch.randn(h, cfg.first_dense_intermediate_size, dtype=torch.bfloat16) * 0.06

    save_file(weights, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["ErgoForCausalLM"],
                "bos_token_id": 2,
                "eos_token_id": [1, 248],
                "pad_token_id": 0,
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_dense_blocks": cfg.num_dense_blocks,
                "first_dense_intermediate_size": cfg.first_dense_intermediate_size,
                "moe_intermediate_size": cfg.moe_intermediate_size,
                "shared_intermediate_size": cfg.shared_intermediate_size,
                "num_experts": cfg.num_experts,
                "num_experts_per_tok": cfg.num_experts_per_tok,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "global_attention_every_n_layers": cfg.global_attention_every_n_layers,
                "local_attention_window": cfg.local_attention_window,
                "max_position_embeddings": cfg.max_position_embeddings,
                "quantization_config": {"quant_method": "mxfp4"},
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 2, "eos_token_id": [1, 248], "pad_token_id": 0}),
        encoding="utf-8",
    )

    vocab: dict[str, int] = {f"<tok{i}>": i for i in range(cfg.vocab_size)}
    vocab.update(
        {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<ctrl0>": 7,
            "<ctrl100>": 248,
            "<unk>": 3,
            **{
                w: i for i, w in enumerate(("user", "assistant", "hello", "world", "france", "paris", "stop", "\n"), 10)
            },
        }
    )
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.Fuse()
    tk.save(str(ckpt_dir / "tokenizer.json"))
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>"}),
        encoding="utf-8",
    )
    (ckpt_dir / "chat_template.jinja").write_text(_ERGO_TEST_TEMPLATE, encoding="utf-8")
    return ckpt_dir


def test_production_llmengine_startup_and_warmup(tmp_path: Path):
    """LLMEngine(cfg, sched) dispatches ErgoForCausalLM to ErgoEngine and warmup() succeeds."""
    ckpt = _write_ergo_checkpoint(tmp_path / "ckpt", _tiny_ergo_cfg())
    cfg = EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=256, max_prefill_tokens=16)
    eng = LLMEngine(cfg, Scheduling())
    assert isinstance(eng, ErgoEngine)
    assert eng.mcfg.architecture == "ErgoForCausalLM"
    assert eng.mcfg.eos_token_ids == (1, 248)
    warm = eng.warmup()
    assert warm["graphs"] == 1
    assert eng.startup_seconds is not None and eng.startup_seconds >= 0.0
    eng.close()


def test_chat_template_both_eos_ids_and_ignore_eos(tmp_path: Path):
    """Chat rendering uses loopcontrols template, stops on both 1 and 248, and honors ignore_eos."""
    ckpt = _write_ergo_checkpoint(tmp_path / "ckpt", _tiny_ergo_cfg())
    eng = ErgoEngine(
        EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=256, max_prefill_tokens=16),
        Scheduling(),
    )
    rendered_ids = eng.tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}, {"role": "stop_loop", "content": "ignored"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if hasattr(rendered_ids, "keys"):
        rendered_ids = rendered_ids["input_ids"]
    prompt_ids = list(rendered_ids)
    assert prompt_ids

    with torch.no_grad():
        for eos_tok in (1, 248):
            eng.flush_cache()
            eng.model.output.weight.zero_()
            eng.model.output.weight[eos_tok].fill_(8.0)
            req = eng.add_request(prompt_ids, SamplingParams(max_new_tokens=6, ignore_eos=False))
            done = []
            while eng.has_work():
                done.extend(eng.step())
            assert [r.rid for r in done] == [req.rid]
            assert req.output_ids[-1] == eos_tok
            assert req.finish_reason == "stop"

        # With ignore_eos=True, emitting 248 does not stop early before max_new_tokens.
        eng.flush_cache()
        eng.model.output.weight.zero_()
        eng.model.output.weight[248].fill_(8.0)
        req_ing = eng.add_request(prompt_ids, SamplingParams(max_new_tokens=4, ignore_eos=True))
        while eng.has_work():
            eng.step()
        assert 248 in req_ing.output_ids
        assert len(req_ing.output_ids) == 4
        assert req_ing.finish_reason == "length"
    eng.close()


def test_multichunk_prefill_matches_cold_logits(tmp_path: Path):
    """Prefill prompts exceeding 2 chunks attend over prior prefix and match cold single-pass logits."""
    cfg = _tiny_ergo_cfg()
    ckpt = _write_ergo_checkpoint(tmp_path / "ckpt", cfg)
    eng = ErgoEngine(
        EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=256, max_prefill_tokens=5),
        Scheduling(),
        prefill_chunk_size=5,
        snapshot_interval=10,
    )
    ref = ErgoReferenceCausalLM.from_checkpoint(str(ckpt), cfg)
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13, 14, 15, 16, 17, 12, 13, 14]
    cold_logits = ref(torch.tensor([prompt], dtype=torch.long))[0, -1, :]

    req = eng.add_request(prompt, SamplingParams(max_new_tokens=1, temperature=0.0))
    chunks = 0
    while eng.has_work():
        chunks += 1
        eng.step()
    assert chunks == 4  # 19 tokens / chunk 5 -> 4 steps
    got_logits = eng.last_logits(req)
    assert got_logits is not None
    assert (got_logits - cold_logits).abs().max().item() < 0.125
    assert req.output_ids[0] == int(torch.argmax(cold_logits).item())
    eng.close()


def test_prefix_snapshots_branch_beyond_window_and_mid_fork(tmp_path: Path):
    """Parent -> child (> local window) -> parent resume and mid-fork restore exact logits."""
    cfg = _tiny_ergo_cfg()  # local_attention_window = 8
    ckpt = _write_ergo_checkpoint(tmp_path / "ckpt", cfg, seed=23)
    eng = ErgoEngine(
        EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=256, max_prefill_tokens=6),
        Scheduling(),
        prefill_chunk_size=6,
        snapshot_interval=6,
    )
    ref = ErgoReferenceCausalLM.from_checkpoint(str(ckpt), cfg)

    parent_a = [10, 11, 12, 13, 14, 15, 16, 17, 10, 12, 14, 16]  # len=12 (> window 8)
    req_a = eng.add_request(parent_a, SamplingParams(max_new_tokens=2, temperature=0.0))
    while eng.has_work():
        eng.step()
    assert req_a.num_cached_tokens == 0

    # Child branches off end of A with > local_attention_window new tokens (11 > 8), overwriting local ring.
    child_b = [*parent_a, 11, 13, 15, 17, 10, 11, 12, 13, 14, 15, 16]
    req_b = eng.add_request(child_b, SamplingParams(max_new_tokens=2, temperature=0.0))
    while eng.has_work():
        eng.step()
    assert req_b.num_cached_tokens == len(parent_a)

    # Resuming parent at A + C must match cold replay of A + C with zero reprefill.
    resume_ac = [*parent_a, 17, 11, 14, 15]
    cold_ac_t1 = int(torch.argmax(ref(torch.tensor([resume_ac], dtype=torch.long))[0, -1, :]).item())
    cold_ac_logits_2 = ref(torch.tensor([[*resume_ac, cold_ac_t1]], dtype=torch.long))[0, -1, :]
    cold_ac_t2 = int(torch.argmax(cold_ac_logits_2).item())
    req_c = eng.add_request(resume_ac, SamplingParams(max_new_tokens=2, temperature=0.0))
    while eng.has_work():
        eng.step()
    assert req_c.num_cached_tokens == len(parent_a)
    assert eng.reprefilled_tokens(req_c) == 0
    assert req_c.output_ids == [cold_ac_t1, cold_ac_t2]
    assert (eng.last_logits(req_c) - cold_ac_logits_2).abs().max().item() < 0.125  # type: ignore[operator]

    # Branching inside A at offset 9 (between snapshot_interval=6 and prompt end 12): restores 6, reprefills 3.
    mid_branch = [*parent_a[:9], 15, 16, 17]
    cold_mid_logits = ref(torch.tensor([mid_branch], dtype=torch.long))[0, -1, :]
    req_m = eng.add_request(mid_branch, SamplingParams(max_new_tokens=1, temperature=0.0))
    while eng.has_work():
        eng.step()
    assert req_m.num_cached_tokens == 6
    assert eng.reprefilled_tokens(req_m) == 3
    assert req_m.output_ids[0] == int(torch.argmax(cold_mid_logits).item())
    assert (eng.last_logits(req_m) - cold_mid_logits).abs().max().item() < 0.125  # type: ignore[operator]
    eng.close()


def test_refusals_and_lfs_pointer_guard(tmp_path: Path):
    """Unsupported parameters and Git LFS tokenizer pointers fail fast with clear ValueErrors."""
    ckpt = _write_ergo_checkpoint(tmp_path / "ckpt", _tiny_ergo_cfg())
    eng = ErgoEngine(
        EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=16, max_prefill_tokens=8),
        Scheduling(),
    )
    with pytest.raises(ValueError, match="penalties"):
        eng.add_request([10, 11], SamplingParams(repetition_penalty=1.1))
    with pytest.raises(ValueError, match="min_tokens"):
        eng.add_request([10, 11], SamplingParams(min_tokens=1))
    with pytest.raises(ValueError, match="does not fit max_model_len=16"):
        eng.add_request([10] * 16, SamplingParams(max_new_tokens=1))
    eng.close()

    (ckpt / "tokenizer.json").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 33604895\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Git LFS pointer"):
        ErgoEngine(EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=16), Scheduling())


def test_http_chat_stream_usage_and_400_if_fastapi_present(tmp_path: Path):
    """Exercise FastAPI /v1/chat/completions streaming usage and 400 refusal through ErgoEngine."""
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    assert fastapi is not None
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    ckpt = _write_ergo_checkpoint(tmp_path / "ckpt", _tiny_ergo_cfg())
    eng = LLMEngine(
        EngineConfig(model_path=str(ckpt), device="cpu", max_model_len=128, max_prefill_tokens=8),
        Scheduling(),
    )
    assert isinstance(eng, ErgoEngine)
    eng.warmup()
    client = TestClient(api.build_app(eng, "ergo"))
    with client:
        bad = client.post(
            "/v1/chat/completions",
            json={"model": "ergo", "messages": [{"role": "user", "content": "hello"}], "repetition_penalty": 1.2},
        )
        assert bad.status_code == 400 and "penalties" in bad.text

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "ergo",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 3,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp:
            assert resp.status_code == 200
            events = [
                json.loads(ln[6:]) for ln in resp.iter_lines() if ln.startswith("data: ") and ln != "data: [DONE]"
            ]
        assert events[-1]["usage"]["completion_tokens"] >= 1
    eng.close()


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ergo_preflight_client_and_16_chip_scoring(tmp_path: Path):
    """Verify 64-rank preflight, client_ergo.sh --dry-run, and 16-chip AgentX scoring accounting."""
    preflight = _load_mod("ergo_bench_preflight", ROOT / "benchmarks" / "preflight.py")
    score_mod = _load_mod("ergo_bench_score", ROOT / "benchmarks" / "agentx" / "score.py")

    # 64-rank preflight accepts tp_size=64 and refuses GLM's tp_size=32
    assert preflight.mismatch({"dp_size": 1, "tp_size": 64}, "", tp_size=64, skip_preset_check=True) is None
    assert "tp_size" in preflight.mismatch({"dp_size": 1, "tp_size": 32}, "", tp_size=64, skip_preset_check=True)
    assert (
        preflight.main(
            ["agentx-c1", "http://h:8000", "--tp-size", "64", "--skip-preset-check", "--skip-acceptance-check"],
            get=lambda u, p: {"dp_size": 1, "tp_size": 64},
        )
        == 0
    )

    r = subprocess.run(
        [
            "bash",
            str(ROOT / "benchmarks" / "agentx" / "client_ergo.sh"),
            "--dry-run",
            "1",
            "http://h:8000",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "TOKENIZER": str(tmp_path / "tok"), "PYTHON": sys.executable},
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "--model ergo" in r.stdout
    assert "--tp-size 64" in r.stdout
    assert "--benchmark-duration 3600" in r.stdout
    assert "16 chips, tp=64" in r.stdout

    # 16-chip scoring tracks profiled + error_dropped cleanly
    recs = [
        {
            "metadata": {"benchmark_phase": "profiling", "request_start_ns": int(1e9), "request_end_ns": int(11e9)},
            "metrics": {
                "input_sequence_length": {"value": 1600},
                "output_sequence_length": {"value": 320},
                "time_to_first_token": {"value": 500},
                "request_latency": {"value": 10000},
                "inter_token_latency": {"value": 25},
            },
        },
        {
            "metadata": {"benchmark_phase": "profiling", "request_start_ns": 0, "request_end_ns": int(1e9)},
            "error": {"type": "TimeoutError"},
            "metrics": {},
        },
    ]
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "profile_export.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
    scored = score_mod.score(art, 16, {"sa": 0.58}, "ergo-c1")
    assert scored["chips"] == 16
    assert scored["profiled"] == 1
    assert scored["error_dropped"] == 1
    assert scored["p90_interactivity_tok_s_per_user"] == round(1.0 / 0.025, 3)
    assert scored["total_tokens_per_usd_millions"]["sa"] == round((1920 / 10 / 16) * 3600 / 0.58 / 1e6, 3)
