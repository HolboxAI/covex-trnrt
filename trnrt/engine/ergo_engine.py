"""Serving engine adapter for Amazon-FMR/Ergo with chunked prefill and hybrid local-ring prefix snapshots."""

from __future__ import annotations

import itertools
import json
import logging
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..config import EngineConfig, ModelConfig
from ..models.ergo import ErgoConfig, apply_gptj_rope
from ..models.ergo_engine import ErgoReferenceCausalLM
from ..models.loader import resolve_model_path
from .request import Request, SamplingParams, Status, unsupported
from .scheduler import Scheduling

logger = logging.getLogger(__name__)

_MIN_TOKENIZER_BYTES = 512


@dataclass
class StepStats:
    """Per-step execution counters matching LLMEngine.last_step."""

    num_decode: int = 0
    num_prefill_tokens: int = 0
    seconds: float = 0.0
    decode_calls: int = 0
    prefill_calls: int = 0
    num_restored: int = 0
    prefill_chunks: int = 0
    reprefilled_tokens: int = 0


def _load_ergo_hf_tokenizer(model_path: str) -> Any:
    """Load Ergo tokenizer.json + chat_template.jinja into a Hugging Face fast tokenizer."""
    root = Path(model_path)
    tok_json = root / "tokenizer.json"
    if tok_json.is_file():
        size = tok_json.stat().st_size
        if size < _MIN_TOKENIZER_BYTES:
            head = tok_json.read_text(encoding="utf-8", errors="ignore")
            if "version https://git-lfs" in head:
                raise ValueError(
                    f"{tok_json} is a {size}-byte Git LFS pointer; fetch the real tokenizer.json before serving"
                )
        from transformers import PreTrainedTokenizerFast

        cfg_file = root / "tokenizer_config.json"
        tok_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        init_kw: dict[str, Any] = {}
        for attr in ("bos_token", "eos_token", "pad_token", "unk_token"):
            val = tok_cfg.get(attr)
            if isinstance(val, dict):
                val = val.get("content")
            if isinstance(val, str):
                init_kw[attr] = val
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json), **init_kw)
        if isinstance(tok_cfg.get("chat_template"), str) and getattr(tok, "chat_template", None) is None:
            tok.chat_template = tok_cfg["chat_template"]
        tpl_file = root / "chat_template.jinja"
        if tpl_file.is_file():
            tok.chat_template = tpl_file.read_text(encoding="utf-8")
        return tok

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(root))


@dataclass
class _ErgoKVState:
    """Per-sequence hybrid KV cache: sliceable global KV plus fixed-window local ring buffers."""

    cfg: ErgoConfig
    pos: int = 0
    global_k: dict[int, torch.Tensor] = field(default_factory=dict)
    global_v: dict[int, torch.Tensor] = field(default_factory=dict)
    local_k: dict[int, torch.Tensor] = field(default_factory=dict)
    local_v: dict[int, torch.Tensor] = field(default_factory=dict)

    def read_local_active(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if layer_idx not in self.local_k or self.pos == 0:
            return None, None
        win = self.cfg.local_attention_window
        k_buf = self.local_k[layer_idx]
        v_buf = self.local_v[layer_idx]
        if self.pos <= win:
            return k_buf[:, :, : self.pos, :], v_buf[:, :, : self.pos, :]
        start_mod = self.pos % win
        order = (torch.arange(win, device=k_buf.device) + start_mod) % win
        return k_buf[:, :, order, :], v_buf[:, :, order, :]

    def write_local(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int) -> None:
        win = self.cfg.local_attention_window
        s = k_new.shape[2]
        if layer_idx not in self.local_k:
            bsz, n_kv, _, head_dim = k_new.shape
            self.local_k[layer_idx] = torch.zeros(bsz, n_kv, win, head_dim, dtype=k_new.dtype, device=k_new.device)
            self.local_v[layer_idx] = torch.zeros(bsz, n_kv, win, head_dim, dtype=v_new.dtype, device=v_new.device)
        if s >= win:
            k_src = k_new[:, :, -win:, :]
            v_src = v_new[:, :, -win:, :]
            pos_idx = torch.arange(start_pos + s - win, start_pos + s, device=k_new.device) % win
        else:
            k_src = k_new
            v_src = v_new
            pos_idx = torch.arange(start_pos, start_pos + s, device=k_new.device) % win
        self.local_k[layer_idx][:, :, pos_idx, :] = k_src
        self.local_v[layer_idx][:, :, pos_idx, :] = v_src

    def write_global(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx not in self.global_k or start_pos == 0:
            self.global_k[layer_idx] = k_new.clone()
            self.global_v[layer_idx] = v_new.clone()
        else:
            prev_k = self.global_k[layer_idx][:, :, :start_pos, :]
            prev_v = self.global_v[layer_idx][:, :, :start_pos, :]
            self.global_k[layer_idx] = torch.cat((prev_k, k_new), dim=2)
            self.global_v[layer_idx] = torch.cat((prev_v, v_new), dim=2)
        return self.global_k[layer_idx], self.global_v[layer_idx]

    def snapshot(self, pos: int) -> _ErgoKVState:
        return _ErgoKVState(
            cfg=self.cfg,
            pos=pos,
            global_k={k: v[:, :, :pos, :].clone() for k, v in self.global_k.items()},
            global_v={k: v[:, :, :pos, :].clone() for k, v in self.global_v.items()},
            local_k={k: v.clone() for k, v in self.local_k.items()},
            local_v={k: v.clone() for k, v in self.local_v.items()},
        )

    def clone(self) -> _ErgoKVState:
        return self.snapshot(self.pos)


class _SnapshotTrie:
    """In-memory prefix store retaining local-window ring + global KV snapshots at fork points."""

    def __init__(self) -> None:
        self._seen_tokens: set[tuple[int, ...]] = set()
        self._snaps: dict[tuple[int, ...], _ErgoKVState] = {}

    def clear(self) -> None:
        self._seen_tokens.clear()
        self._snaps.clear()

    def record_tokens(self, tokens: list[int]) -> None:
        for end in range(1, len(tokens) + 1):
            self._seen_tokens.add(tuple(tokens[:end]))

    def save_snapshot(self, tokens: list[int], kv: _ErgoKVState) -> None:
        key = tuple(tokens[: kv.pos])
        if key not in self._snaps:
            self._snaps[key] = kv.snapshot(kv.pos)
        self.record_tokens(tokens[: kv.pos])

    def match(self, prompt_ids: list[int]) -> tuple[int, _ErgoKVState | None, int]:
        """Return (snap_pos, cloned_kv, longest_seen_prefix) strictly below len(prompt_ids)."""
        max_p = len(prompt_ids) - 1
        longest_seen = 0
        for p in range(max_p, 0, -1):
            if tuple(prompt_ids[:p]) in self._seen_tokens:
                longest_seen = p
                break
        for p in range(max_p, 0, -1):
            snap = self._snaps.get(tuple(prompt_ids[:p]))
            if snap is not None:
                return p, snap.clone(), max(longest_seen, p)
        return 0, None, longest_seen

    @property
    def count(self) -> int:
        return len(self._snaps)


@torch.no_grad()
def _forward_ergo_chunk(
    model: ErgoReferenceCausalLM,
    token_ids: torch.Tensor,
    start_pos: int,
    kv: _ErgoKVState,
) -> torch.Tensor:
    """Run one prefill chunk or decode step over ErgoReferenceCausalLM with hybrid KV cache."""
    cfg = model.cfg
    bsz, seq = token_ids.shape
    x = F.embedding(token_ids, model.tok_embeddings.weight)
    positions = torch.arange(start_pos, start_pos + seq, device=x.device, dtype=torch.long)
    rep = cfg.num_attention_heads // cfg.num_key_value_heads

    for layer_idx, blk in enumerate(model.layers):
        attn = blk.attention
        attn_in = blk.attention_norm(x.to(torch.bfloat16))
        qkv = attn.wqkv(attn_in)
        q, k, v = qkv.split((attn.q_width, attn.kv_width, attn.kv_width), dim=-1)
        q = attn.q_norm(q.view(bsz, seq, cfg.num_attention_heads, cfg.head_dim))
        k = attn.k_norm(k.view(bsz, seq, cfg.num_key_value_heads, cfg.head_dim))
        v = v.view(bsz, seq, cfg.num_key_value_heads, cfg.head_dim)
        if attn.is_local:
            cos, sin = attn.rotary.cos_sin(positions)
            q = apply_gptj_rope(q, cos, sin)
            k = apply_gptj_rope(k, cos, sin)

        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)

        if attn.is_local:
            # Read ring history BEFORE writing the incoming chunk so tokens inside the chunk attend
            # accurately to earlier window keys that this chunk's tail will later overwrite.
            k_prev, v_prev = kv.read_local_active(layer_idx)
            k_cat = torch.cat((k_prev, k_h), dim=2) if k_prev is not None else k_h
            v_cat = torch.cat((v_prev, v_h), dim=2) if v_prev is not None else v_h
            kv.write_local(layer_idx, k_h, v_h, start_pos)
            first_k_pos = start_pos - (k_prev.shape[2] if k_prev is not None else 0)
            q_pos = torch.arange(start_pos, start_pos + seq, device=x.device, dtype=torch.long)
            k_pos = torch.arange(first_k_pos, start_pos + seq, device=x.device, dtype=torch.long)
            dist = q_pos.view(-1, 1) - k_pos.view(1, -1)
            mask = (dist >= 0) & (dist < cfg.local_attention_window)
        else:
            k_cat, v_cat = kv.write_global(layer_idx, k_h, v_h, start_pos)
            q_pos = torch.arange(start_pos, start_pos + seq, device=x.device, dtype=torch.long)
            k_pos = torch.arange(0, start_pos + seq, device=x.device, dtype=torch.long)
            mask = (q_pos.view(-1, 1) - k_pos.view(1, -1)) >= 0

        k_rep = k_cat.repeat_interleave(rep, dim=1) if rep > 1 else k_cat
        v_rep = v_cat.repeat_interleave(rep, dim=1) if rep > 1 else v_cat
        attn_ctx = F.scaled_dot_product_attention(
            q_h, k_rep, v_rep, attn_mask=mask, scale=attn.scaling, is_causal=False
        )
        attn_out = attn.wo(attn_ctx.transpose(1, 2).contiguous().view(bsz, seq, attn.q_width))
        h = blk.post_attention_residual(blk.post_attention_norm(attn_out), x)
        ffn_in = blk.ffn_norm(h.to(torch.bfloat16))
        ffn_out = blk.feed_forward(ffn_in)
        x = blk.post_ffn_residual(blk.post_ffn_norm(ffn_out), h)

    kv.pos = start_pos + seq
    return F.linear(model.norm(x).to(torch.bfloat16), model.output.weight).float()


def _sample_next_token(logits: torch.Tensor, params: SamplingParams, rng: torch.Generator | None) -> int:
    if params.temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())
    scaled = logits.float() / float(params.temperature)
    if params.top_k > 0 and params.top_k < scaled.numel():
        top_v, _ = torch.topk(scaled, k=params.top_k)
        scaled = scaled.masked_fill(scaled < top_v[-1], float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < params.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = cum - sorted_probs > params.top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    if params.min_p > 0.0:
        thresh = params.min_p * probs.max()
        probs = probs.masked_fill(probs < thresh, 0.0)
    total = float(probs.sum().item())
    if total <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())
    probs = probs / total
    return int(torch.multinomial(probs, num_samples=1, generator=rng).item())


class ErgoEngine:
    """CPU/TrnRT-compatible serving engine for Amazon-FMR/Ergo behind trnrt/serve/api.py."""

    host_sampling: Any = None

    def __init__(
        self,
        cfg: EngineConfig,
        scheduling: Scheduling | None = None,
        *,
        prefill_chunk_size: int | None = None,
        snapshot_interval: int = 2048,
    ) -> None:
        self.cfg = cfg
        self.scheduling = scheduling or Scheduling()
        self.t_start = time.perf_counter()
        self.startup_seconds: float | None = None
        path = resolve_model_path(cfg.model_path, cfg.model_revision)
        self.model_path = path
        self.mcfg = ModelConfig.from_pretrained(path)
        if cfg.num_layers is not None:
            self.mcfg = self.mcfg.truncated(cfg.num_layers)
        if self.mcfg.ergo is None:
            raise ValueError(f"Model at {path} is not an Ergo architecture")
        self.ergo_cfg = self.mcfg.ergo
        if cfg.num_layers is not None:
            self.ergo_cfg = ErgoConfig(**{**self.ergo_cfg.__dict__, "num_hidden_layers": self.mcfg.num_layers})
        self.model = ErgoReferenceCausalLM.from_checkpoint(path, self.ergo_cfg)
        self.model.eval()
        self.tokenizer = _load_ergo_hf_tokenizer(path)
        self._eos_ids = set(self.mcfg.eos_token_ids)
        self.prefill_chunk_size = max(1, int(prefill_chunk_size or min(cfg.max_prefill_tokens, 512)))
        self.snapshot_interval = max(1, int(snapshot_interval))

        usable_pages = cfg.num_pages or max(256, cfg.max_model_len // max(1, cfg.page_size) * cfg.max_num_seqs)
        self.pool = types.SimpleNamespace(num_usable=usable_pages, num_free=usable_pages)
        self.radix = types.SimpleNamespace(evictable_pages=0)
        self.scheduler = types.SimpleNamespace(running=[], waiting=[], num_preemptions=0)
        self._ids = itertools.count()
        self.last_step = StepStats()
        self._snapshots = _SnapshotTrie()
        self._states: dict[str, _ErgoKVState] = {}
        self._rngs: dict[str, torch.Generator | None] = {}
        self._reprefilled: dict[str, int] = {}
        self._last_logits: dict[str, torch.Tensor] = {}

    def warmup(self, reverse: bool = False) -> dict[str, float | int]:
        """Run a 1-token warmup forward and record startup_seconds."""
        del reverse
        t0 = time.perf_counter()
        kv = _ErgoKVState(self.ergo_cfg)
        _forward_ergo_chunk(self.model, torch.zeros((1, 1), dtype=torch.long), 0, kv)
        self.startup_seconds = time.perf_counter() - self.t_start
        return {"seconds": round(time.perf_counter() - t0, 4), "graphs": 1}

    def add_request(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        rid: str | None = None,
        session_id: str | None = None,
        priority: int | None = None,
    ) -> Request:
        why = unsupported(params, self.cfg.structured_outputs, self.cfg.penalties)
        if why:
            raise ValueError(f"{why} is not supported; send the request without it")
        self.scheduling.check_priority(priority)
        if len(prompt_ids) >= self.cfg.max_model_len:
            raise ValueError(f"prompt of {len(prompt_ids)} tokens does not fit max_model_len={self.cfg.max_model_len}")
        req = Request(rid or f"req-{next(self._ids)}", list(prompt_ids), params, session_id=session_id)
        req.priority = priority
        snap_pos, restored_kv, longest_seen = self._snapshots.match(prompt_ids)
        req.num_cached_tokens = snap_pos
        req.num_computed = snap_pos
        kv = restored_kv if restored_kv is not None else _ErgoKVState(self.ergo_cfg)
        self._states[req.rid] = kv
        self._reprefilled[req.rid] = max(0, longest_seen - snap_pos)
        if params.seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(params.seed))
            self._rngs[req.rid] = gen
        else:
            self._rngs[req.rid] = None
        req.status = Status.RUNNING
        self.scheduler.running.append(req)
        self._update_pool_gauges()
        return req

    def _update_pool_gauges(self) -> None:
        used_tokens = sum(kv.pos for kv in self._states.values())
        used_pages = (used_tokens + self.cfg.page_size - 1) // self.cfg.page_size
        self.pool.num_free = max(0, self.pool.num_usable - used_pages - self._snapshots.count)
        self.radix.evictable_pages = self._snapshots.count

    def has_work(self) -> bool:
        return bool(self.scheduler.running or self.scheduler.waiting)

    def reprefilled_tokens(self, req: Request) -> int:
        return self._reprefilled.get(req.rid, 0)

    def last_logits(self, req: Request) -> torch.Tensor | None:
        return self._last_logits.get(req.rid)

    def _stop_matched(self, req: Request) -> bool:
        stops = req.params.stop
        if not stops or len(req.output_ids) <= req.params.min_tokens:
            return False
        text = self.tokenizer.decode(req.output_ids)
        protected = self.tokenizer.decode(req.output_ids[: req.params.min_tokens]) if req.params.min_tokens > 0 else ""
        return any(text.find(s, max(0, len(protected) - len(s) + 1)) >= 0 for s in stops)

    def step(self) -> list[Request]:
        t0 = time.perf_counter()
        self.last_step = StepStats()
        finished: list[Request] = []
        for req in list(self.scheduler.running):
            kv = self._states[req.rid]
            prompt_len = len(req.prompt_ids)
            if req.num_computed < prompt_len:
                end = min(prompt_len, req.num_computed + self.prefill_chunk_size)
                chunk_ids = torch.tensor([req.prompt_ids[req.num_computed : end]], dtype=torch.long)
                logits = _forward_ergo_chunk(self.model, chunk_ids, req.num_computed, kv)
                self.last_step.num_prefill_tokens += end - req.num_computed
                self.last_step.prefill_calls += 1
                self.last_step.prefill_chunks += 1
                self.last_step.reprefilled_tokens += self._reprefilled.get(req.rid, 0)
                if end % self.snapshot_interval == 0 and end < prompt_len:
                    self._snapshots.save_snapshot(req.prompt_ids, kv)
                req.num_computed = end
                if end < prompt_len:
                    continue
                step_logits = logits[0, -1, :]
            else:
                pos = req.num_computed - 1
                if kv.pos <= pos:
                    tok_t = torch.tensor([[req.token_ids[-1]]], dtype=torch.long)
                    logits = _forward_ergo_chunk(self.model, tok_t, pos, kv)
                    step_logits = logits[0, -1, :]
                else:
                    tok_t = torch.tensor([[req.token_ids[-1]]], dtype=torch.long)
                    logits = _forward_ergo_chunk(self.model, tok_t, kv.pos, kv)
                    step_logits = logits[0, -1, :]
                self.last_step.num_decode += 1
                self.last_step.decode_calls += 1

            # Snapshot at end of prompt before appending generated tokens, and periodically in prefill/decode
            if req.num_computed == prompt_len and len(req.output_ids) == 0:
                self._snapshots.save_snapshot(req.prompt_ids, kv)

            self._last_logits[req.rid] = step_logits.clone()
            tok_id = _sample_next_token(step_logits, req.params, self._rngs.get(req.rid))
            req.token_ids.append(tok_id)
            req.num_computed = len(req.token_ids) - 1
            now = time.monotonic()
            if req.first_token_time is None:
                req.first_token_time = now
            if req.params.logprobs is not None:
                n_lp = req.params.logprobs
                lp = F.log_softmax(step_logits.float(), dim=-1)
                top_vals, top_idx = torch.topk(lp, k=max(1, n_lp))
                req.logprobs.append((float(lp[tok_id].item()), top_idx[:n_lp].tolist(), top_vals[:n_lp].tolist()))

            stop_eos = (not req.params.ignore_eos) and (tok_id in self._eos_ids)
            stop_id = tok_id in req.params.stop_token_ids
            if stop_eos or stop_id or self._stop_matched(req):
                req.finish_reason = "stop"
            elif len(req.output_ids) >= req.params.max_new_tokens or len(req.token_ids) >= self.cfg.max_model_len:
                req.finish_reason = "length"

            if req.finish_reason is not None:
                req.status = Status.FINISHED
                req.finish_time = now
                self._snapshots.save_snapshot(req.token_ids, kv)
                self.scheduler.running.remove(req)
                self._states.pop(req.rid, None)
                self._rngs.pop(req.rid, None)
                finished.append(req)
            elif kv.pos % self.snapshot_interval == 0:
                self._snapshots.save_snapshot(req.token_ids, kv)

        self._update_pool_gauges()
        self.last_step.seconds = time.perf_counter() - t0
        return finished

    def abort(self, req: Request) -> None:
        if req in self.scheduler.running:
            self.scheduler.running.remove(req)
        req.status = Status.FINISHED
        req.finish_reason = "abort"
        self._states.pop(req.rid, None)
        self._rngs.pop(req.rid, None)
        self._update_pool_gauges()

    def flush_cache(self) -> None:
        self._snapshots.clear()
        self._update_pool_gauges()

    def dead_ranks(self) -> list[int]:
        return []

    def local_k_counts(self) -> list[float] | None:
        return None

    def close_failed(self) -> None:
        self._states.clear()

    def close(self) -> None:
        self._states.clear()
