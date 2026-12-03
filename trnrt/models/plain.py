"""The engine-facing decoder of the model families in models/families.py: one residual stream per token, no
hyper-connections, static shapes over the paged KV cache.

GLM-5.3-Flash's DecoderForCausalLM (models/decoder.py) builds hyper-connections into every layer, so a model without
them cannot reuse it without editing that frozen file. This class implements the same contract for ModelRunner
(engine/model_runner.py) and the engine, with the same graph entry points and argument order:

- `forward_decode`: B sequences with one token each, as one graph;
- `forward_prefill`: one sequence's chunk of C tokens, served piecewise as `prep_prefill`, one graph per run of layers
  (`group_fn`) and `post_prefill`;
- the cache contract: `kv_shapes` / `bind_kv_cache` for the attention layers, `state_shapes` / `bind_state` for the
  layers with a recurrent state (the state pool's conv rows in the model dtype and recurrent rows in fp32),
  `token_state_shapes` / `bind_token_states` and `aux_kv_shapes` / `bind_aux_kv`.

A family subclasses it and provides `build_layer(i)` and the layer's token mixer and MLP. `group_fn` traces a run of
layers through a flat view of each layer's static attributes and tensors (`_LayerView`), so a layer is a flat module
whose parameters, buffers and bound caches are its own attributes, and its arithmetic reads them from the layer it is
handed: never a submodule, never a method of the layer.

Tensor parallelism is Megatron-style, as in DecoderForCausalLM: the mixers' and MLPs' input projections split on their
output dimension, the output projections on their input dimension followed by an all-reduce over the tp ranks. With
vocab_parallel each rank holds 1 / tp of the embedding and lm_head rows. Every rank samples the same tokens from the
same noise.

Speculative decoding, sequence-parallel prefill streams, context parallelism, sliding-window layers, prompt logprobs
and mixed batches are not served by these families yet: the methods the runner calls for them refuse.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..engine.sampler import sample
from .config import LinearSpec, ModelConfig
from .quant import dequant

NEG_INF = -1e30
# KV gather granularity: below this many tokens a cache is gathered by token slots, from it on by whole pages, as
# DecoderForCausalLM._gather does.
PAGE_GATHER_MIN_TOKENS = 2048


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in fp32, cast back, then scaled by w in the input dtype (models/decoder.py rms_norm's arithmetic)."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(dtype)


def part(n_total: int, rank: int, size: int) -> slice:
    """This rank's contiguous 1 / size of n_total rows."""
    k = n_total // size
    return slice(rank * k, (rank + 1) * k)


class PlainDecoder(nn.Module):
    """See the module docstring. Subclasses set nothing before calling this __init__, which builds the layers through
    `build_layer` once the shared attributes exist."""

    def __init__(self, cfg: ModelConfig, dtype: torch.dtype, max_positions: int, tp_rank: int = 0, tp_size: int = 1,
                 tp_group=None, keep_fp8: bool = False, vocab_parallel: bool = False, moe_kernel: str = "xla",
                 attn_tp: int | None = None, attn_group=None, mtp: bool = False):
        super().__init__()
        if mtp:
            raise NotImplementedError(f"{cfg.architecture}: speculative decoding (spec_method mtp) is not served for "
                                      "this model family yet")
        if attn_tp is not None and attn_tp != tp_size:
            raise NotImplementedError(f"{cfg.architecture}: attention TP {attn_tp} differs from tp={tp_size}")
        self.cfg = cfg
        self.dtype = dtype
        self.max_positions = max_positions
        self.keep_fp8 = keep_fp8
        self.moe_kernel = moe_kernel
        self.tp_rank, self.tp_size, self.tp_group = tp_rank, tp_size, tp_group
        # The token mixers run at the model's TP; the runner and engine read these names.
        self.attn_tp, self.attn_rank, self.attn_group = tp_size, tp_rank, tp_group
        self.cp, self.cp_rows, self.cp_group = 1, 1, None  # no context parallelism
        self.prefill_sp = False  # no sequence-parallel prefill streams
        self.window = None  # no sliding-window layers
        self.mtp = None  # no multi-token prediction layer
        self.page_size = 0
        self.fp8_max: float | None = None
        V, H = cfg.vocab_size, cfg.hidden_size
        self.vocab_parallel = vocab_parallel and tp_size > 1
        self.vocab_rows = -(-V // tp_size) if self.vocab_parallel else V
        self.vocab_start = tp_rank * self.vocab_rows if self.vocab_parallel else 0
        self.embed = nn.Parameter(torch.empty(self.vocab_rows, H, dtype=dtype), requires_grad=False)
        # A tensor, not a Python int, so that every rank traces the same graph (DecoderForCausalLM.vocab_start_t).
        self.register_buffer("vocab_start_t", torch.tensor(self.vocab_start, dtype=torch.int64), persistent=False)
        self.layers = nn.ModuleList(self.build_layer(i) for i in range(cfg.num_layers))
        self.norm = nn.Parameter(torch.empty(H, dtype=dtype), requires_grad=False)
        self.lm_head = (None if cfg.tie_word_embeddings
                        else nn.Parameter(torch.empty(self.vocab_rows, H, dtype=dtype), requires_grad=False))
        first = next(iter(self.kv_layers()), None)
        self.nh, self.nkv, self.kv_offset = (getattr(first, "nh", 0), getattr(first, "nkv", 0), 0) if first else (0, 0, 0)

    # -- what a family provides ----------------------------------------------------------

    def build_layer(self, i: int) -> nn.Module:
        """Layer i: a flat module with `spec` (an AttnSpec or LinearSpec), `moe` (bool) and its own weights."""
        raise NotImplementedError

    def mixer(self, layer, x, positions, slot_mapping, table, bias, state_slot):
        """The token mixer on a normalised input x [T, H]: its output projection, all-reduced over the tp ranks."""
        raise NotImplementedError

    def mlp(self, layer, x):
        """The MLP (dense or MoE) on a normalised input x [T, H], all-reduced over the tp ranks."""
        raise NotImplementedError

    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """The model's RMSNorm (a family with another norm overrides it)."""
        return rms_norm(x, w, self.cfg.rms_norm_eps)

    def _layer(self, layer, h, positions, slot_mapping, table, bias, state_slot=None):
        """One pre-norm residual block over h [T, H]: the token mixer, then the MLP."""
        h = h + self.mixer(layer, self._norm(h, layer.in_norm), positions, slot_mapping, table, bias, state_slot)
        return h + self.mlp(layer, self._norm(h, layer.post_norm))

    def rank_buffers(self, device=None) -> None:
        """DecoderForCausalLM's per-rank buffers: none beyond vocab_start_t."""

    # -- caches and state ------------------------------------------------------------------

    def kv_layers(self) -> list:
        """Every layer with a KV cache, in order. Layers with a recurrent state are state_layers."""
        return [l for l in self.layers if not isinstance(l.spec, LinearSpec)]

    def state_layers(self) -> list:
        """Layers whose per-sequence state is a fixed-size recurrent state."""
        return [l for l in self.layers if isinstance(l.spec, LinearSpec)]

    def kv_shapes(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """Per KV layer: this rank's per-token ((nkv, Dk), (nkv, Dv)) K and V cache shapes (layer.kv_shape())."""
        return [l.kv_shape() for l in self.kv_layers()]

    def state_shapes(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """Per state layer: this rank's per-sequence (conv, recurrent) state shapes (layer.state_shape()). The pool keeps
        the first in the model dtype and the second in fp32 (engine/state_pool.py)."""
        return [l.state_shape() for l in self.state_layers()]

    def bind_state(self, conv_states: list[torch.Tensor], rec_states: list[torch.Tensor]) -> None:
        for layer, c, r in zip(self.state_layers(), conv_states, rec_states):
            layer.conv_state = c
            layer.rec_state = r

    def token_state_shapes(self) -> list[dict[str, tuple[int, ...]]]:
        """No token-slot state caches beside K and V."""
        return [{} for _ in self.kv_layers()]

    def bind_token_states(self, caches: list[dict[str, torch.Tensor]]) -> None:
        for layer, d in zip(self.kv_layers(), caches):
            for n, t in d.items():
                setattr(layer, n, t)

    def aux_kv_shapes(self) -> list[tuple[int, ...]]:
        return []

    def bind_aux_kv(self, caches: list[torch.Tensor]) -> None:
        if caches:
            raise ValueError(f"{self.cfg.architecture} has no per-token caches beside K and V; got {len(caches)}")

    def bind_kv_cache(self, k_caches: list[torch.Tensor], v_caches: list[torch.Tensor], page_size: int,
                      fp8_max: float | None = None, max_rows: int = 1, max_keys: int | None = None) -> None:
        """fp8_max: the cache is float8 e4m3 and values are clamped to +-fp8_max on write. max_rows / max_keys: the most
        query rows one call carries and the longest context one reads (bind_scratch)."""
        for layer, k, v in zip(self.kv_layers(), k_caches, v_caches):
            layer.k_cache = k
            layer.v_cache = v
        self.page_size = page_size
        self.fp8_max = fp8_max
        self.bind_scratch(max_rows, max_keys or (k_caches[0].shape[0] if k_caches else None))

    def bind_scratch(self, max_rows: int, max_keys: int | None) -> None:
        """A family whose layers need scratch sized by the call's rows or keys allocates it here."""

    def _store(self, cache: torch.Tensor, slots: torch.Tensor, x: torch.Tensor) -> None:
        if self.fp8_max is not None:
            x = x.float().clamp(-self.fp8_max, self.fp8_max).to(cache.dtype)  # a finite value past max casts to inf
        cache.index_put_((slots,), x)

    def _load(self, cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
        kv = self._gather(cache, block_table)
        return kv.to(self.dtype) if self.fp8_max is not None else kv

    def _gather(self, cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
        """Paged cache [num_pages * page_size, ...] gathered by a block table [..., P] into [..., P * page_size, ...]."""
        ps = self.page_size
        tokens = block_table.shape[-1] * ps
        if tokens < PAGE_GATHER_MIN_TOKENS:
            offs = torch.arange(ps, device=block_table.device, dtype=block_table.dtype)
            return cache[(block_table.unsqueeze(-1) * ps + offs).flatten(-2)]
        pages = cache.view(-1, ps, *cache.shape[1:])[block_table]  # [..., P, ps, ...]
        return pages.flatten(block_table.dim() - 1, block_table.dim())

    def _slots(self, pos: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """Cache slots of positions pos through a block table: [P] for one sequence's chunk, [B, P] for B sequences."""
        ps = self.page_size
        if table.dim() == 1:
            pages = table[pos // ps]
        else:
            B = table.shape[0]
            pages = torch.gather(table, 1, (pos // ps).reshape(B, -1)).reshape(pos.shape)
        return pages * ps + pos % ps

    # -- shared pieces ---------------------------------------------------------------------

    def _all_reduce(self, x: torch.Tensor, group=None) -> torch.Tensor:
        """Sum over the tensor-parallel ranks (DecoderForCausalLM._all_reduce: gloo on the host, the in-graph
        functional collective on the device)."""
        if self.tp_size == 1:
            return x
        group = self.tp_group if group is None else group
        if x.device.type == "cpu":
            import torch.distributed as dist

            y = x.clone()
            dist.all_reduce(y, group=group)
            return y
        import torch.distributed._functional_collectives as funcol

        return funcol.all_reduce(x, "sum", group)

    def _w(self, layer, name: str) -> torch.Tensor:
        """A layer weight in the model dtype: an FP8 weight with its `<name>_scale` is dequantized in-graph."""
        return dequant(getattr(layer, name), getattr(layer, name + "_scale", None), self.dtype)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        if not self.vocab_parallel:
            return F.embedding(ids, self.embed)
        local = ids - self.vocab_start_t
        mine = (local >= 0) & (local < self.vocab_rows)
        e = F.embedding(local.clamp(0, self.vocab_rows - 1), self.embed)
        return self._all_reduce(torch.where(mine.unsqueeze(-1), e, torch.zeros_like(e)))

    def _hidden_in(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._embed(input_ids)

    def _final(self, h: torch.Tensor) -> torch.Tensor:
        """The last hidden state normalised for the lm_head."""
        return self._norm(h, self.norm)

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        """fp32 logits [T, V] of normalised hidden states. Vocab-parallel: each rank's shard placed by a one-hot multiply
        and summed over the ranks (DecoderForCausalLM._head's form)."""
        w = self.embed if self.lm_head is None else self.lm_head
        if not self.vocab_parallel:
            return F.linear(h, w).float()
        T, Vr = h.shape[0], self.vocab_rows
        local = F.linear(h, w)
        mine = (torch.arange(self.tp_size, device=h.device) * Vr == self.vocab_start_t).to(local.dtype)
        full = (local.unsqueeze(1) * mine.view(1, -1, 1)).reshape(T, self.tp_size * Vr)
        return self._all_reduce(full)[:, : self.cfg.vocab_size].float()

    def _sample(self, hn, temperature, top_p, top_k, min_p, noise, bitmask, penalties) -> torch.Tensor:
        return sample(self._head(hn), temperature, top_p, top_k, min_p, noise, bitmask, penalties)

    @staticmethod
    def _bias(visible: torch.Tensor) -> torch.Tensor:
        return torch.where(visible, 0.0, NEG_INF)

    def _attn_inputs(self, vis_full, block_table, shape):
        """(bias, table) of the attention layers, under key None (the runner's convention). vis_full: visibility over
        block_table's keys [..., L]; shape: the view of a bias row set."""
        return {None: (self._bias(vis_full).view(*shape, -1), block_table)}

    def _run_layers(self, h, positions, slot_mapping, attn, state_slot=None):
        bias, table = attn[None]
        for layer in self.layers:
            h = self._layer(layer, h, positions, slot_mapping, table, bias, state_slot)
        return h

    # -- piecewise execution (models/decoder.py's scheme) --------------------------------------

    def _layer_split(self, i: int):
        layer = self.layers[i]
        tensors = {n: t for n, t in [*layer._parameters.items(), *layer._buffers.items(), *vars(layer).items()]
                   if isinstance(t, torch.Tensor)}
        static = {n: v for n, v in vars(layer).items()
                  if not n.startswith("_") and n not in tensors and not isinstance(v, (nn.Module, torch.Tensor))}
        static.update({n: None for n, t in [*layer._parameters.items(), *layer._buffers.items()] if t is None})
        return static, tensors

    def layer_kind(self, i: int) -> tuple:
        static, tensors = self._layer_split(i)
        return (tuple(sorted((n, repr(v)) for n, v in static.items())),
                tuple((n, tuple(t.shape), t.dtype) for n, t in tensors.items()))

    def layer_tensors(self, i: int) -> tuple:
        return tuple(self._layer_split(i)[1].values())

    def group_fn(self, idxs):
        """f(h, positions, slot_mapping, table, bias, table_w, bias_w, *tensors, state_slot=None, mixed=None) -> h
        running layers idxs in order (DecoderForCausalLM.group_fn's contract); table_w / bias_w must be None."""
        parts = []
        for i in idxs:
            static, tensors = self._layer_split(i)
            parts.append((static, tuple(tensors)))

        def f(h, positions, slot_mapping, table, bias, table_w, bias_w, *ts, state_slot=None, mixed=None):
            if mixed is not None:
                raise NotImplementedError("mixed batches")
            o = 0
            for static, names in parts:
                view = _LayerView(static, dict(zip(names, ts[o : o + len(names)])))
                o += len(names)
                h = self._layer(view, h, positions, slot_mapping, table, bias, state_slot)
            return h

        return f

    # -- decode: B sequences x 1 token ---------------------------------------------------------

    def prep_decode(self, input_ids, positions, block_table, context_lens, board, read_slot,
                    swa_table=None, swa_first=None, ngram_ids=None):
        input_ids = torch.where(read_slot >= 0, board[read_slot.clamp(min=0)].long(), input_ids)
        B = input_ids.shape[0]
        j = torch.arange(block_table.shape[1] * self.page_size, device=block_table.device).unsqueeze(0)
        attn = self._attn_inputs(j < context_lens.unsqueeze(1), block_table, (B, 1, 1))
        return self._hidden_in(input_ids), attn

    def post_decode(self, h, temperature, top_p, top_k, min_p, noise, board, write_slot, bitmask=None,
                    penalties=None):
        out = self._sample(self._final(h), temperature, top_p, top_k, min_p, noise, bitmask, penalties)
        board.index_put_((write_slot,), out[:, 0])
        return out

    def forward_decode(self, input_ids, positions, block_table, context_lens, slot_mapping,
                       temperature, top_p, top_k, min_p, noise, board, read_slot, write_slot,
                       bitmask=None, penalties=None, swa_table=None, swa_first=None, state_slot=None,
                       ngram_ids=None):
        """DecoderForCausalLM.forward_decode's contract: a row with read_slot >= 0 takes its input token from the board;
        every row writes its sampled token to board[write_slot]. state_slot [B]: each sequence's state row."""
        h, attn = self.prep_decode(input_ids, positions, block_table, context_lens, board, read_slot)
        h = self._run_layers(h, positions, slot_mapping, attn, state_slot)
        return self.post_decode(h, temperature, top_p, top_k, min_p, noise, board, write_slot, bitmask, penalties)

    # -- prefill: one sequence x C tokens --------------------------------------------------------

    def prep_prefill(self, input_ids, positions, block_table, swa_table=None, swa_first=None, ngram_ids=None):
        """block_table [P] covers the sequence's whole context."""
        C = input_ids.shape[0]
        j = torch.arange(block_table.shape[0] * self.page_size, device=block_table.device).unsqueeze(0)
        attn = self._attn_inputs(j <= positions.unsqueeze(1), block_table, (1, 1, C))
        return self._hidden_in(input_ids), attn

    def post_prefill(self, h, last_index, temperature, top_p, top_k, min_p, noise, board, write_slot,
                     bitmask=None, penalties=None, plp_targets=None):
        if plp_targets is not None:
            raise NotImplementedError("prompt logprobs")
        out = self._sample(self._final(h).index_select(0, last_index), temperature, top_p, top_k, min_p, noise,
                           bitmask, penalties)
        board.index_put_((write_slot,), out[:, 0])
        return out

    def forward_prefill(self, input_ids, positions, block_table, slot_mapping, last_index,
                        temperature, top_p, top_k, min_p, noise, board, write_slot,
                        bitmask=None, penalties=None, swa_table=None, swa_first=None, plp_targets=None,
                        state_slot=None, ngram_ids=None):
        """state_slot [3]: [the sequence's state row, an in-chunk checkpoint's row, k] (models/linear_attn.py's chunk
        form). The whole-graph form of the piecewise prefill."""
        h, attn = self.prep_prefill(input_ids, positions, block_table)
        h = self._run_layers(h, positions, slot_mapping, attn, state_slot)
        return self.post_prefill(h, last_index, temperature, top_p, top_k, min_p, noise, board, write_slot,
                                 bitmask, penalties, plp_targets)

    # -- logits, for tests and tools -------------------------------------------------------------

    def prefill_logits(self, input_ids, positions, block_table, slot_mapping, state_slot=None) -> torch.Tensor:
        """fp32 logits [C, V] of every row of a prefill chunk (forward_prefill without the sampler)."""
        h, attn = self.prep_prefill(input_ids, positions, block_table)
        return self._head(self._final(self._run_layers(h, positions, slot_mapping, attn, state_slot)))

    def decode_logits(self, input_ids, positions, block_table, context_lens, slot_mapping,
                      state_slot=None) -> torch.Tensor:
        """fp32 logits [B, V] of a decode step (forward_decode without the board and the sampler)."""
        B = input_ids.shape[0]
        board = torch.zeros(1, device=input_ids.device)
        read = torch.full((B,), -1, dtype=torch.int64, device=input_ids.device)
        h, attn = self.prep_decode(input_ids, positions, block_table, context_lens, board, read)
        return self._head(self._final(self._run_layers(h, positions, slot_mapping, attn, state_slot)))


class _LayerView:
    """A layer's static attributes plus the tensors passed in as graph inputs (models/decoder.py _LayerView)."""

    def __init__(self, static: dict, tensors: dict):
        for d in (static, tensors):  # setattr, not __dict__.update: dynamo traces this
            for k, v in d.items():
                setattr(self, k, v)


# -- loading -------------------------------------------------------------------------------------


def load(cls, path: str, cfg: ModelConfig, dtype: torch.dtype, device: torch.device, max_positions: int,
         load_layer, tp_rank: int = 0, tp_size: int = 1, tp_group=None, keep_fp8: bool = False,
         fp8_max: float = 240.0, vocab_parallel: bool = False, moe_kernel: str = "xla", attn_tp: int | None = None,
         attn_group=None, mtp: bool = False, prefix: str = "model."):
    """Build `cls` on the meta device and fill it from a safetensors checkpoint module by module (as models/loader.py
    load_model does): each layer is staged and filled one at a time (peak host memory is not measured). load_layer(model, layer, ck, i, pre): fills layer i
    from the checkpoint names under pre (f"{prefix}layers.{i}."); a buffer a layer needs on the device is registered
there, after its parameters are materialised (a layer built on the meta device has none of its own). The embedding, the final norm and the lm_head are
    filled here; the composite checkpoints' model.language_model. names read as model. (loader._Checkpoint)."""
    from . import loader as _loader

    with torch.device("meta"):
        model = cls(cfg, dtype, max_positions, tp_rank, tp_size, tp_group, keep_fp8=keep_fp8,
                    vocab_parallel=vocab_parallel, moe_kernel=moe_kernel, attn_tp=attn_tp, attn_group=attn_group,
                    mtp=mtp)
    ck = _loader._Checkpoint(path)

    def put_vocab(param, name):
        """This rank's vocabulary rows; rows past the vocabulary (the last shard's padding) are zero."""
        start, rows, V = model.vocab_start, model.vocab_rows, cfg.vocab_size
        stop = min(start + rows, V)
        param.data.zero_()
        param.data[: stop - start].copy_(ck.get(name, slice(start, stop)).to(dtype))

    done = _loader._materialize(model, device)
    put_vocab(model.embed, prefix + "embed_tokens.weight")
    model.norm.data.copy_(ck.get(prefix + "norm.weight").float().to(dtype))
    if model.lm_head is not None:
        if "lm_head.weight" not in ck:
            raise KeyError("checkpoint has untied embeddings but no lm_head.weight")
        put_vocab(model.lm_head, "lm_head.weight")
    done()
    for i, layer in enumerate(model.layers):
        layer_done = _loader._materialize(layer, device)
        try:
            load_layer(model, layer, ck, i, f"{prefix}layers.{i}.")
        except KeyError as e:
            raise KeyError(f"layer {i}: checkpoint is missing {e}") from None
        layer_done()
    model.register_buffer("vocab_start_t", torch.tensor(model.vocab_start, dtype=torch.int64).to(device),
                          persistent=False)
    stray = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device != device]
    if stray:
        raise RuntimeError(f"{len(stray)} tensors not on {device} after loading, e.g. {stray[:3]}")
    return model.eval()
