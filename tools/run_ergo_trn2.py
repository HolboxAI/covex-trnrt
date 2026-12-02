#!/usr/bin/env python3
"""Compile-verify and execute the 64-rank Neuron NKI runner for Amazon-FMR/Ergo."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from trnrt.kernels.ergo_gqa import HEAD_DIM, KV_BLOCK
from trnrt.models.ergo import ErgoConfig
from trnrt.models.ergo_neuron import (
    ErgoNeuronDenseDecode,
    ErgoNeuronDensePrefill,
    ErgoNeuronEmbed,
    ErgoNeuronFinalHead,
    ErgoNeuronMoEDecode,
    ErgoNeuronMoEPrefillAttn,
    ErgoNeuronMoEPrefillFFNChunk,
    ErgoNeuronRunner,
)


def _parse_compile_log(log_text: str) -> dict[str, int]:
    sb_spills = sum(int(m) for m in re.findall(r"SB spills\s*=\s*(\d+)\s*tensors", log_text))
    psum_score = sum(int(m) for m in re.findall(r"PSUM score\s*=\s*(\d+)", log_text))
    dram_demotions = sum(int(m) for m in re.findall(r"Number of tensors demoted to DRAM:\s*(\d+)", log_text))
    curbb = [int(m) for m in re.findall(r"number of instrions in the curbb (\d+)", log_text)]
    hlo_insts = [int(m) for m in re.findall(r"Total HLO instructions:\s*(\d+)", log_text)]
    return {
        "sb_spills": sb_spills,
        "psum_score": psum_score,
        "dram_demotions": dram_demotions,
        "curbb_max": max(curbb, default=0),
        "curbb_sum": sum(curbb),
        "hlo_insts": hlo_insts[-1] if hlo_insts else 0,
    }


def _meta_layer_args(cfg: ErgoConfig, tp_world: int, *, is_moe: bool, dev: torch.device) -> list[torch.Tensor]:
    h = cfg.hidden_size
    d = HEAD_DIM
    q_r = (cfg.num_attention_heads // tp_world) * d
    kv_r = (1 if tp_world >= cfg.num_key_value_heads else cfg.num_key_value_heads // tp_world) * d
    args: list[torch.Tensor] = [
        torch.empty(h, dtype=torch.float32, device=dev),  # attention_norm
        torch.empty(q_r + 2 * kv_r, h, dtype=torch.bfloat16, device=dev),  # wqkv
        torch.empty(h, q_r, dtype=torch.bfloat16, device=dev),  # wo
        torch.empty(d, dtype=torch.float32, device=dev),  # q_norm
        torch.empty(d, dtype=torch.float32, device=dev),  # k_norm
        torch.empty(h, dtype=torch.float32, device=dev),  # post_attention_norm
        torch.empty(h, dtype=torch.float32, device=dev),  # post_attention_residual_scale
        torch.empty(h, dtype=torch.float32, device=dev),  # ffn_norm
    ]
    if not is_moe:
        i_r = cfg.first_dense_intermediate_size // tp_world
        args.extend(
            [
                torch.empty(i_r, h, dtype=torch.bfloat16, device=dev),  # dense_up
                torch.empty(h, i_r, dtype=torch.bfloat16, device=dev),  # dense_down
            ]
        )
    else:
        f_cols = h + 4 * (h // 128)
        sh_r = cfg.shared_intermediate_size // tp_world
        args.extend(
            [
                torch.empty(h, cfg.num_experts, dtype=torch.bfloat16, device=dev),  # gate_kernel
                torch.empty(cfg.num_experts, dtype=torch.float32, device=dev),  # router_bias
                torch.empty(cfg.num_experts, 128, f_cols, dtype=torch.uint8, device=dev),  # blob_u8
                torch.empty(cfg.num_experts, h, dtype=torch.float32, device=dev),  # expert_output_norm_scale
                torch.empty(h, sh_r, dtype=torch.bfloat16, device=dev),  # shared_up_proj
                torch.empty(sh_r, h, dtype=torch.bfloat16, device=dev),  # shared_down_proj
                torch.empty(h, dtype=torch.float32, device=dev),  # shared_norm
            ]
        )
    args.extend(
        [
            torch.empty(h, dtype=torch.float32, device=dev),  # post_ffn_norm
            torch.empty(h, dtype=torch.float32, device=dev),  # post_ffn_residual_scale
        ]
    )
    return args


def _default_compile_workers(n_graphs: int) -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                avail_gib = int(line.split()[1]) / (1024 * 1024)
                return max(1, min(n_graphs, int(avail_gib // 16)))
    except OSError:
        pass
    return max(1, min(n_graphs, 4))


def run_cpu_compile(
    meta_config: Path,
    *,
    cache_dir: Path,
    world_size: int,
    prefill_len: int,
    prefill_ffn_chunk: int,
    decode_kv_global: int,
    compile_workers: int = 0,
    strict_zero_spills: bool = False,
    gather_hw: int = 1,
) -> tuple[int, dict]:
    from trnrt import platform
    from trnrt.compile import cache
    from trnrt.compile.capture import CAPTURED, backend, configure_env, init_fake_world
    from trnrt.compile.farm import run_compile
    from trnrt.engine.model_runner import neuronx_cc_args

    if world_size != 64:
        raise ValueError("Ergo runner cpu-compile expects --world 64")
    if not shutil.which("neuronx-cc"):
        return 2, {"mode": "cpu-compile", "status": "missing neuronx-cc"}
    configure_env("trn2", str(cache_dir.resolve()))
    platform.configure_runtime_env()
    init_fake_world(0, world_size)
    import libtorch_neuronx_lite  # noqa: F401

    cfg = ErgoConfig.from_json(meta_config)
    dev = torch.device("meta")
    opts = {"compiler_args": neuronx_cc_args(torch.bfloat16)}
    bk = backend()

    def _comp(mod: torch.nn.Module):
        return torch.compile(mod.to(dev), backend=bk, fullgraph=True, dynamic=False, options=opts)

    CAPTURED.clear()
    key_to_meta: dict[str, dict] = {}

    def _rec(kind: str, fn, *args) -> None:
        before = set(CAPTURED)
        with torch.no_grad():
            fn(*args)
        added = list(set(CAPTURED) - before)
        if len(added) != 1:
            raise RuntimeError(f"Expected 1 graph for {kind}, got {len(added)}")
        key_to_meta[added[0]] = {"kind": kind}

    h = cfg.hidden_size
    vr = -(-cfg.vocab_size // world_size)
    emb_w = torch.empty(vr, h, dtype=torch.float32, device=dev)
    norm_w = torch.empty(h, dtype=torch.float32, device=dev)
    out_w = torch.empty(vr, h, dtype=torch.bfloat16, device=dev)

    emb_c = _comp(ErgoNeuronEmbed(world_size, vr))
    _rec("embed_prefill", emb_c, torch.empty(1, prefill_len, dtype=torch.int64, device=dev), emb_w)
    _rec("embed_decode", emb_c, torch.empty(1, 1, dtype=torch.int64, device=dev), emb_w)

    head_c = _comp(ErgoNeuronFinalHead(world_size, cfg.vocab_size, vr, cfg.rms_norm_eps))
    _rec("final_head_greedy", head_c, torch.empty(1, h, dtype=torch.float32, device=dev), norm_w, out_w)

    xp = torch.empty(prefill_len, h, dtype=torch.float32, device=dev)
    cos_p = torch.empty(prefill_len, HEAD_DIM // 2, dtype=torch.float32, device=dev)
    sin_p = torch.empty(prefill_len, HEAD_DIM // 2, dtype=torch.float32, device=dev)
    dmask = torch.empty(KV_BLOCK, KV_BLOCK, dtype=torch.float32, device=dev)
    wmask = torch.empty(KV_BLOCK, KV_BLOCK, dtype=torch.float32, device=dev)

    dense_args = _meta_layer_args(cfg, world_size, is_moe=False, dev=dev)
    moe_args = _meta_layer_args(cfg, world_size, is_moe=True, dev=dev)

    _rec(
        "dense_prefill",
        _comp(ErgoNeuronDensePrefill(cfg, world_size)),
        xp,
        cos_p,
        sin_p,
        dmask,
        wmask,
        *dense_args,
    )
    _rec(
        "moe_prefill_attn_local",
        _comp(ErgoNeuronMoEPrefillAttn(cfg, world_size, is_local=True)),
        xp,
        cos_p,
        sin_p,
        dmask,
        wmask,
        *moe_args[:7],
    )
    _rec(
        "moe_prefill_attn_global",
        _comp(ErgoNeuronMoEPrefillAttn(cfg, world_size, is_local=False)),
        xp,
        cos_p,
        sin_p,
        dmask,
        wmask,
        *moe_args[:7],
    )
    _rec(
        "moe_prefill_ffn_chunk",
        _comp(ErgoNeuronMoEPrefillFFNChunk(cfg, world_size, gather_hw=gather_hw)),
        torch.empty(prefill_ffn_chunk, h, dtype=torch.float32, device=dev),
        *moe_args[7:],
    )

    xd = torch.empty(1, h, dtype=torch.float32, device=dev)
    cos_d = torch.empty(1, HEAD_DIM // 2, dtype=torch.float32, device=dev)
    sin_d = torch.empty(1, HEAD_DIM // 2, dtype=torch.float32, device=dev)
    loc_blks = cfg.local_attention_window // KV_BLOCK
    glb_blks = decode_kv_global // KV_BLOCK
    kl = torch.empty(1, loc_blks, HEAD_DIM, KV_BLOCK, dtype=torch.bfloat16, device=dev)
    vl = torch.empty(1, loc_blks, KV_BLOCK, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    ml = torch.empty(1, loc_blks, 1, KV_BLOCK, dtype=torch.float32, device=dev)
    kg = torch.empty(1, glb_blks, HEAD_DIM, KV_BLOCK, dtype=torch.bfloat16, device=dev)
    vg = torch.empty(1, glb_blks, KV_BLOCK, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    mg = torch.empty(1, glb_blks, 1, KV_BLOCK, dtype=torch.float32, device=dev)
    s_blk = torch.empty(1, dtype=torch.int64, device=dev)
    s_off = torch.empty(1, dtype=torch.int64, device=dev)

    _rec(
        "dense_decode",
        _comp(ErgoNeuronDenseDecode(cfg, world_size)),
        xd,
        cos_d,
        sin_d,
        kl,
        vl,
        ml,
        s_blk,
        s_off,
        *dense_args,
    )
    _rec(
        "moe_decode_local",
        _comp(ErgoNeuronMoEDecode(cfg, world_size, is_local=True, gather_hw=gather_hw)),
        xd,
        cos_d,
        sin_d,
        kl,
        vl,
        ml,
        s_blk,
        s_off,
        *moe_args,
    )
    _rec(
        "moe_decode_global",
        _comp(ErgoNeuronMoEDecode(cfg, world_size, is_local=False, gather_hw=gather_hw)),
        xd,
        cos_d,
        sin_d,
        kg,
        vg,
        mg,
        s_blk,
        s_off,
        *moe_args,
    )

    keys = list(CAPTURED)
    root = Path(cache.local_root(str(cache_dir.resolve())))

    def _compile_one(key: str) -> tuple[bool, dict]:
        entry = root / key
        meta = key_to_meta[key]
        if cache.is_complete(str(entry)) and Path(cache.neff_path(str(entry))).stat().st_size > 0:
            neff_sz = Path(cache.neff_path(str(entry))).stat().st_size
            log_path = entry / cache.LOG
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            stats = _parse_compile_log(log_text)
            return True, {"key": key, **meta, "status": "cache_hit", "neff_bytes": neff_sz, **stats}
        result = run_compile(str(entry))
        log_path = entry / cache.LOG
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        stats = _parse_compile_log(log_text)
        rec = {**asdict(result), **meta, **stats}
        ok = bool(result.ok and result.neff_bytes > 0 and cache.is_complete(str(entry)))
        return ok, rec

    workers = compile_workers if compile_workers > 0 else _default_compile_workers(len(keys))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_compile_one, keys))

    results = [rec for _, rec in outcomes]
    if not all(ok for ok, _ in outcomes):
        return 1, {"mode": "cpu-compile", "status": "compile_failed", "entries": results}

    sb = sum(r.get("sb_spills", 0) for r in results)
    ps = sum(r.get("psum_score", 0) for r in results)
    dr = sum(r.get("dram_demotions", 0) for r in results)
    non_prefill_attn_spills = sum(
        r.get("sb_spills", 0)
        for r in results
        if r.get("kind") not in ("dense_prefill", "moe_prefill_attn_local", "moe_prefill_attn_global")
    )
    zero_spills = sb == 0 and ps == 0 and dr == 0
    ok_spills = zero_spills if strict_zero_spills else (ps == 0 and dr == 0 and non_prefill_attn_spills == 0)
    spill_status = "zero_spills" if zero_spills else ("prefill_hlo_sb_spills" if ok_spills else "spills_detected")
    return (0 if ok_spills else 1), {
        "mode": "cpu-compile",
        "backend": "neuron_neff",
        "world": world_size,
        "prefill_len": prefill_len,
        "prefill_ffn_chunk": prefill_ffn_chunk,
        "decode_kv_global": decode_kv_global,
        "n_graphs": len(results),
        "entries": results,
        "status": "artifacts_ready",
        "spill_status": spill_status,
        "totals": {"sb_spills": sb, "psum_score": ps, "dram_demotions": dr},
    }


class _ErgoTok:
    """Thin tokenizer.json wrapper avoiding trust_remote_code for custom ErgoTokenizer configs."""

    def __init__(self, tok) -> None:
        self._tok = tok

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)


def _load_ergo_tokenizer(model_dir: Path) -> _ErgoTok:
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    if tok_path.is_file() and tok_path.stat().st_size > 1024:
        return _ErgoTok(Tokenizer.from_file(str(tok_path)))
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)

    class _HFWrap:
        def encode(self, text: str) -> list[int]:
            return list(hf_tok.encode(text, add_special_tokens=False))

        def decode(self, ids: list[int]) -> str:
            return hf_tok.decode(ids, skip_special_tokens=False)

    return _HFWrap()  # type: ignore[return-value]


def _render_chat_prompt(model_dir: Path, user_text: str, *, enable_thinking: bool = False) -> str:
    import jinja2

    tpl_path = model_dir / "chat_template.jinja"
    if not tpl_path.is_file():
        return user_text
    env = jinja2.Environment(
        extensions=["jinja2.ext.loopcontrols"],
        autoescape=False,  # noqa: S701 - plain-text chat prompt template, not HTML
    )

    def _raise_exc(msg: str) -> None:
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise_exc
    tmpl = env.from_string(tpl_path.read_text(encoding="utf-8"))
    return tmpl.render(
        messages=[{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        tools=None,
    )


def _build_exact_length_ids(
    tok: _ErgoTok, model_dir: Path, base_user_text: str, target_len: int, *, chat: bool
) -> list[int]:
    unit = "Trainium2 executes tiled BF16 matrix multiplications across tensor-parallel cores using SRAM buffers. "
    if chat and (model_dir / "chat_template.jinja").is_file():
        marker = "__ERGO_PROMPT_FILLER__"
        tpl = _render_chat_prompt(model_dir, marker + base_user_text)
        head_str, tail_str = tpl.split(marker, 1)
        head_ids = tok.encode(head_str)
        tail_ids = tok.encode(tail_str)
        total_fixed = len(head_ids) + len(tail_ids)
        if total_fixed >= target_len:
            return (head_ids + tail_ids)[:target_len]
        needed = target_len - total_fixed
        unit_ids = tok.encode(unit)
        filler_ids = (unit_ids * (needed // len(unit_ids) + 1))[:needed]
        return head_ids + filler_ids + tail_ids
    base_ids = tok.encode(base_user_text)
    if len(base_ids) >= target_len:
        return base_ids[:target_len]
    needed = target_len - len(base_ids)
    unit_ids = tok.encode(unit)
    filler_ids = (unit_ids * (needed // len(unit_ids) + 1))[:needed]
    return filler_ids + base_ids


def _parse_dump_layers(spec: str | None, active_layers: int) -> set[int] | None:
    """Parse --dump-layers specs ('0-3', '0,15,31', 'all') into active layer indices."""
    if spec is None or not spec.strip():
        return None
    text = spec.strip().lower()
    if text == "all":
        return set(range(active_layers))
    layers: set[int] = set()
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Invalid empty layer entry in --dump-layers {spec!r}")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid layer range {part!r} in --dump-layers {spec!r}")
            lo, hi = int(bounds[0]), int(bounds[1])
            if lo > hi or lo < 0 or hi >= active_layers:
                raise ValueError(f"Layer range {part!r} out of bounds for 0..{active_layers - 1}")
            layers.update(range(lo, hi + 1))
        else:
            idx = int(part)
            if idx < 0 or idx >= active_layers:
                raise ValueError(f"Layer index {idx} out of bounds for 0..{active_layers - 1}")
            layers.add(idx)
    return layers


def run_generate(
    model_dir: Path,
    config_path: Path,
    *,
    mode_name: str = "generate",
    use_neuron: bool = True,
    prompt: str,
    prompt_ids_csv: str | None,
    chat: bool = False,
    warmup_runs: int = 0,
    long_prompt_tokens: int = 0,
    max_new_tokens: int,
    prefill_len: int,
    prefill_ffn_chunk: int,
    decode_kv_global: int,
    world_size: int,
    cache_dir: Path,
    gather_hw: int = 1,
    max_layers: int = 0,
    dump_hidden_dir: Path | None = None,
    dump_layers_spec: str | None = None,
    save_packed_dir: Path | None = None,
    load_packed_dir: Path | None = None,
    neuron_explorer_dir: Path | None = None,
) -> tuple[int, dict]:
    import torch.distributed as dist

    from trnrt import platform
    from trnrt.engine import tp

    if world_size != 64 or int(os.environ.get("WORLD_SIZE", "0")) != 64:
        return 2, {"mode": mode_name, "status": "requires torchrun with 64 ranks"}
    rank = int(os.environ["RANK"])
    port = int(os.environ["MASTER_PORT"])
    if use_neuron:
        if neuron_explorer_dir is not None:
            exp_rank_dir = neuron_explorer_dir.resolve() / f"rank_{rank:02d}"
            exp_rank_dir.mkdir(parents=True, exist_ok=True)
            os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
            os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "session"
            os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = str(exp_rank_dir)
        os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = str(cache_dir.resolve())
        platform.configure_runtime_env()
        tp.neuron_env(rank, port, 0, world=world_size)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=60))
    torch.set_num_threads(tp.rank_threads(world_size))
    try:
        if use_neuron:
            import libtorch_neuronx_lite  # noqa: F401

            from trnrt.engine.model_runner import canonical_neuron_backend

            dev = torch.device("neuron:0")
            backend_fn = canonical_neuron_backend()
        else:
            dev = torch.device("cpu")
            backend_fn = None

        cfg = ErgoConfig.from_json(config_path)
        if prompt_ids_csv:
            ids = [int(x.strip()) for x in prompt_ids_csv.split(",") if x.strip()]
            tok_dec = None
        else:
            tok_dec = _load_ergo_tokenizer(model_dir)
            prompt_text = _render_chat_prompt(model_dir, prompt) if chat else prompt
            ids = tok_dec.encode(prompt_text)

        t_load0 = time.perf_counter()
        runner = ErgoNeuronRunner.from_checkpoint(
            str(model_dir),
            cfg,
            rank=rank,
            tp_world=world_size,
            prefill_len=prefill_len,
            prefill_ffn_chunk=prefill_ffn_chunk,
            decode_kv_global=decode_kv_global,
            device=dev,
            backend_fn=backend_fn,
            use_nki=use_neuron,
            gather_hw=gather_hw,
            max_layers=max_layers,
            load_packed_dir=load_packed_dir,
            save_packed_dir=save_packed_dir,
        )
        load_s = round(time.perf_counter() - t_load0, 3)

        for _ in range(max(0, warmup_runs)):
            runner.prefill_and_generate(torch.tensor([ids], dtype=torch.long), max_new_tokens=max_new_tokens)

        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        gen_ids = runner.prefill_and_generate(
            torch.tensor([ids], dtype=torch.long),
            max_new_tokens=max_new_tokens,
            timings=timings,
            dump_hidden_dir=dump_hidden_dir,
            dump_rank=rank,
            dump_layers=_parse_dump_layers(dump_layers_spec, runner.active_layers),
        )
        dt = time.perf_counter() - t0
        payload: dict[str, object] = {
            "mode": mode_name,
            "use_nki": use_neuron,
            "gather_hw": gather_hw,
            "active_layers": runner.active_layers,
            "load_s": load_s,
            "chat": chat,
            "warmup_runs": warmup_runs,
            "prompt_tokens": len(ids),
            "generated_token_ids": gen_ids,
            "generated_text": tok_dec.decode(gen_ids) if tok_dec is not None else "",
            "wall_s": round(dt, 3),
            **timings,
        }
        if long_prompt_tokens > 0 and tok_dec is not None:
            long_ids = _build_exact_length_ids(tok_dec, model_dir, prompt, long_prompt_tokens, chat=chat)
            long_timings: dict[str, float] = {}
            tl0 = time.perf_counter()
            long_gen = runner.prefill_and_generate(
                torch.tensor([long_ids], dtype=torch.long),
                max_new_tokens=max_new_tokens,
                timings=long_timings,
            )
            payload["long_prompt"] = {
                "prompt_tokens": len(long_ids),
                "generated_token_ids": long_gen,
                "generated_text": tok_dec.decode(long_gen),
                "wall_s": round(time.perf_counter() - tl0, 3),
                **long_timings,
            }
        return 0, payload
    finally:
        dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--mode", choices=("cpu-compile", "generate", "cpu-ref"), default="cpu-compile")
    ap.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports" / "ergo-meta" / "Ergo" / "config.json",
    )
    ap.add_argument("--model-dir", type=Path, default=Path("/opt/ergo-weights"))
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "trnrt" / "ergo-runner")
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--prefill-len", type=int, default=2048)
    ap.add_argument("--prefill-ffn-chunk", type=int, default=16)
    ap.add_argument("--decode-kv-global", type=int, default=4096)
    ap.add_argument("--compile-workers", type=int, default=0)
    ap.add_argument("--strict-zero-spills", action="store_true")
    ap.add_argument("--moe-gather-hw", type=int, choices=(0, 1), default=1)
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--dump-hidden-dir", type=Path, default=None)
    ap.add_argument("--dump-layers", type=str, default=None)
    ap.add_argument("--save-packed-dir", type=Path, default=None)
    ap.add_argument("--load-packed-dir", type=Path, default=None)
    ap.add_argument("--neuron-explorer-dir", type=Path, default=None)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--warmup-runs", type=int, default=0)
    ap.add_argument("--long-prompt-tokens", type=int, default=0)
    ap.add_argument("--prompt", type=str, default="Explain sliding-window attention in one sentence.")
    ap.add_argument("--prompt-ids", type=str, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.mode == "cpu-compile":
        rc, res = run_cpu_compile(
            args.config,
            cache_dir=args.cache_dir,
            world_size=args.world,
            prefill_len=args.prefill_len,
            prefill_ffn_chunk=args.prefill_ffn_chunk,
            decode_kv_global=args.decode_kv_global,
            compile_workers=args.compile_workers,
            strict_zero_spills=args.strict_zero_spills,
            gather_hw=args.moe_gather_hw,
        )
    else:
        rc, res = run_generate(
            args.model_dir,
            args.config,
            mode_name=args.mode,
            use_neuron=args.mode == "generate",
            prompt=args.prompt,
            prompt_ids_csv=args.prompt_ids,
            chat=args.chat,
            warmup_runs=args.warmup_runs,
            long_prompt_tokens=args.long_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            prefill_len=args.prefill_len,
            prefill_ffn_chunk=args.prefill_ffn_chunk,
            decode_kv_global=args.decode_kv_global,
            world_size=args.world,
            cache_dir=args.cache_dir,
            gather_hw=args.moe_gather_hw,
            max_layers=args.max_layers,
            dump_hidden_dir=args.dump_hidden_dir,
            dump_layers_spec=args.dump_layers,
            save_packed_dir=args.save_packed_dir,
            load_packed_dir=args.load_packed_dir,
            neuron_explorer_dir=args.neuron_explorer_dir,
        )
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if args.mode == "cpu-compile" or int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(res, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
