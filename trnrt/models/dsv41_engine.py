"""DeepSeek-V4.1-Flash as an engine model: the paged compressed-key caches, the per-request state rows and the in-graph
Engram ids around the decoder of dsv41_model, behind the runner's contract (`models/plain.py` PlainDecoder).

What the engine gives a model: a page pool addressed by one block table per request, a state pool of rows (a request's
row, and checkpoint rows for the prefix cache), and graphs called as `forward_decode` (B sequences x 1 token) and
`forward_prefill` (one sequence's chunk of C tokens). The model's own cache layout, mapped onto that:

  window ring    STATE row, `conv` pool of a pseudo state layer: [n_layers, window, head_dim] in the model dtype. Slot =
                 position mod window; which positions are valid is derived from the query's position, so a row that
                 is reused needs no reset. Each step writes by gather-then-write: a ring slot takes the newest live
                 position of the step that maps to it, else keeps its value, so no scatter has duplicate destinations
                 at any chunk length.
  open group     STATE row, `rec` pool of the same pseudo layer: [ratio-2 key sources, 2 (kv, score), head_dim] in fp32,
                 the last token's compressor inputs, which a ratio-2 group whose first token ended the previous step
                 needs. Ratio 1 has no open group. Only ratios 1 and 2 exist (checked).
  Engram history STATE row, `rec` pool of a second pseudo layer (only with Engram layers): the compressed ids of the
                 last max_ngram_size - 1 tokens, fp32 (an id below 2^24 is exact), oldest first.
  compressed     PAGES: the K cache of one pseudo KV layer per key SOURCE (not per layer) holds the compressed latents,
  keys           its V cache the index keys. An entry of ratio r is stored as r PIECES in the r token slots of its
                 group (entry j, piece i at token position j * r + i), so entries advance at token rate on the
                 request's ordinary block table. A compacted entry page would, on a shared prefix, be written by the
                 second request into a page the first one still owns.

Every row copy the engine makes (prefix checkpoints, restoring one, moving a seat) copies the state pools whole, so the
ring, the open groups and the history follow the request through all of them with no model code. A page boundary must
not split a compressed group (a prefix hit would then close a group in a shared page), so `bind_kv_cache` refuses a page
size that is not a multiple of every ratio.

state_slot: decode [B], the rows of the B sequences (padded rows: the scratch row 0, which they may read and write and
which nothing real reads); prefill [row, ckpt_row, k]: the chunk's row, and the row that takes the state after the
chunk's first k real rows (the prefix cache's in-chunk checkpoint; k = C and the scratch row mean none). A sequence
whose first position is 0 needs no zeroed row: every read of state is of a position the sequence itself wrote or is
masked by position (a ring slot of a negative position, the look-back of Engram before the start of the sequence).
Padding never writes a live row's state or a real page: padded prefill rows (slot_mapping below page_size) and padded
decode rows write only the scratch state row 0 and slots of the null page.

Engram ids are computed in the graph. The runner passes no host ids, so the embedding step also hands the graph the
compressed id of every input token (`_hidden_in`: three base-256 digits after the embedding, exact in any float dtype),
and the graph hashes the n-grams ending at each position from those and the history row (`_engram_ids`), with the
reference's look-back rules (a look-back before the start of the sequence reads the pad id). Design concern for a device
(not run on one): the hash is int64 multiply, XOR and modulo on values up to 2^63 and the table split divides by a row
count, which is not exact on an accelerator whose integer products go through fp32; such a device would need these steps
on the host or in limb arithmetic. On the CPU the ids equal the reference's hash (tests/test_deepseek_v41_engine.py).

Prefill is ONE graph over all layers. The runner cuts prefill into runs of layers and a layer's attention selects with
the top-k of the last index layer before it, which a cut in between would have to carry across graphs; `group_fn`
therefore runs every layer in the run that starts at layer 0 and returns the hidden state unchanged for the others, and
that first run ends in the final collapse of the streams. `layer_tensors` is empty (the run closes over its modules) and
`layer_kind` is unique per layer. Design concern for a device (not run on one): a graph of all layers, and of the
attention of a whole chunk against every cached entry, is larger than the layer runs the runner otherwise compiles; a
device path would want the runner to cut at index layers, or the selection carried between graphs.

Write form. A graph that writes one tensor from several places (a ring per layer, the open groups per source and half,
a request's row and its checkpoint row) is a pattern to avoid on the device: the design keeps each tensor to one write
per graph, after its last read (not yet run there; the CPU validates the values, not the device schedule).
`EngineCaches` therefore has a deferred form: every write of the graph is queued under a string tag and `flush()`,
called once after the last layer, writes each tensor with ONE flat `index_copy_` of the concatenated rows. It is used
for a prefill chunk (always: each ring layer, open group and history row is written for the request's row and for the
checkpoint row) and for decode at B >= 2; decode at B = 1 keeps its in-place writes. Grouping is by tag, never by
`id(tensor)`: an id() of a tensor in traced code makes the tracer guard on that tensor's identity, which is avoided.
The values written are the same as in place (the CPU caches are bit-equal, tests/test_deepseek_v41_engine.py). What is
deferred, and why no read of the graph needs it:
- the window ring [rows, layers, W, D], and the open groups and the Engram history: a layer reads only its own ring
  entry and a source's open-group entry, and reads each before its single write; no entry is written and then read
  again in the same graph.
- the paged compressed latents and index keys of each key source: a layer that reads them in the graph takes the entries
  produced in this same graph from their in-graph values (`dsv41_attn._substitute`, which overrides exactly the
  entries a source writes), so no read depends on the write having landed; entries the graph does not write are read
  as they were, and no graph reads a cache after scattering into it.
Several padded decode rows share the scratch state row and the null page's slots: the rows they write there are equal
(or never read), so the order within one `index_copy_` does not matter.

Not served: speculative decoding (the checkpoint's draft head is not part of this model), mixed batches, an FP8 KV
cache, experts other than the dense slots of the XLA path, attention tensor parallelism that differs from tp (DP
attention)."""

from __future__ import annotations

import os

import torch
from torch import nn

from . import dsv41_attn as A
from .deepseek_v41 import hc_collapse
from .dsv41_engram import compressed_token_map, rows_per_rank
from .dsv41_model import Block, source_maps, tp_moe_layout, vocab_logits
from .plain import PlainDecoder

DIGITS = 3  # base-256 digits of a compressed token id carried beside the embedding: ids up to 2^24


def _imod(x: torch.Tensor, d: int) -> torch.Tensor:
    return torch.fmod(x, d)


def _quantize_default() -> bool:
    """The released numerics unless TRNRT_DSV41_QUANTIZE is 0 / false / off."""
    return os.environ.get("TRNRT_DSV41_QUANTIZE", "1").strip().lower() not in ("0", "false", "off")


class _KvSource:
    """A pseudo KV layer: the compressed keys (K) and index keys (V) of one key source, one row per token slot."""

    def __init__(self, layer: int, k_width: int, v_width: int):
        self.layer, self._k, self._v = layer, (1, k_width), (1, v_width)
        self.k_cache = self.v_cache = None

    def kv_shape(self):
        return self._k, self._v


class _StateRows:
    """A pseudo state layer: one `conv` row (model dtype) and one `rec` row (fp32) per request."""

    def __init__(self, conv: tuple[int, ...], rec: tuple[int, ...]):
        self._shapes = (conv, rec)
        self.conv_state = self.rec_state = None

    def state_shape(self):
        return self._shapes


class EngineCaches(A.Caches):
    """`dsv41_attn.Caches` over the engine's pools for one call: n requests (rows), their block tables [n, P], their
    state rows [n], and for a prefill chunk the checkpoint row and the number k of real rows it takes the state after.

    Reads of the window and of this step's own compressor inputs are served from the state rows and from the values the
    step just computed; the compressed keys are read and written through the block table.

    defer: every write waits for `flush()` at the end of the graph, one flat `index_copy_` per tensor, the writes of
    several layers (and of a request's row and its checkpoint row) concatenated in call order. Tensors are grouped by a
    string tag, never by `id(tensor)`. See the module docstring for which writes these are and why none is read back."""

    def __init__(self, model: DeepseekV41ForCausalLM, table, rows, step: A.Step, ckpt=None, defer: bool = False):
        self.m, self.table, self.rows, self.step, self.ckpt = model, table, rows, step, ckpt
        self.defer = defer
        self._pending: dict[str, tuple[torch.Tensor, list, list]] = {}
        self.ps = model.page_size
        self.pos0 = step.pos[:, :1]
        self._buf: dict = {}
        self._prev: dict = {}
        T = step.T
        # the rows that count towards the checkpoint: the chunk's first k
        self.live_k = None if ckpt is None else step.live & (torch.arange(T, device=step.pos.device) < ckpt[1])

    # -- addressing -------------------------------------------------------------------------------
    def _slot(self, tok: torch.Tensor) -> torch.Tensor:
        """token position (>= 0, < width) -> flat slot through this request's block table."""
        P = self.table.shape[1]
        page = self.table.gather(1, A._idiv(tok, self.ps).clamp(0, P - 1).flatten(1)).view_as(tok)
        return page * self.ps + _imod(tok, self.ps)

    def width(self, group: str, key: int) -> int:
        return self.table.shape[1] * self.ps // self.m.ratio(key)

    # -- reads ------------------------------------------------------------------------------------
    def read(self, group: str, key: int, idx: torch.Tensor) -> torch.Tensor:
        n = idx.shape[0]
        if group == "window":
            W = self.m.window_size
            ring = self.m.ring[self.rows, key]  # [n, W, D]
            s = _imod(idx + W, W).clamp(0, W - 1)  # idx >= -W
            return ring.gather(1, s.unsqueeze(-1).expand(n, idx.shape[1], ring.shape[-1]))
        if group in ("tok_kv", "tok_score"):
            buf = self._buf[(group, key)]  # [n, T, D] fp32: this step's values
            T = buf.shape[1]
            rel = idx - self.pos0
            inside = (rel >= 0) & (rel < T)
            cur = buf.gather(1, rel.clamp(0, T - 1).unsqueeze(-1).expand(n, idx.shape[1], buf.shape[-1]))
            prev = self._prev[(group, key)].unsqueeze(1)  # [n, 1, D]: the open group's token from before the step
            return torch.where(inside.unsqueeze(-1), cur, prev.expand_as(cur))
        cache, r = self._paged(group, key)
        N = idx.shape[1]
        tok = idx.unsqueeze(-1) * r + torch.arange(r, device=idx.device)  # [n, N, r]
        bad = (idx < 0) | (idx >= self.width(group, key))
        slot = torch.where(bad.unsqueeze(-1), torch.zeros_like(tok), self._slot(tok.clamp(min=0)))
        return cache[slot.flatten()].reshape(n, N, -1)

    # -- writes -----------------------------------------------------------------------------------
    def _stage(self, tag: str, target: torch.Tensor, slots: torch.Tensor, vals: torch.Tensor) -> None:
        """Queue rows `vals` for rows `slots` of the flat view `target`, under the string `tag`."""
        entry = self._pending.setdefault(tag, (target, [], []))
        entry[1].append(slots)
        entry[2].append(vals)

    def flush(self) -> None:
        """The deferred writes, after every read of the graph: ONE flat index_copy_ per tensor, of the rows in the order
        of the calls that queued them. index_copy_ leaves a destination that appears twice in its index undefined, so
        every row of a destination written more than once carries the value of the LAST queued row of that destination:
        whichever copy lands, the later value does, as it would in place. The shapes are static (no row is dropped) and
        nothing is sorted: an amax scatter of the queue positions over the tensor's rows finds each destination's last
        queued row. Whether that scatter lowers on the device is not known (not run there)."""
        for target, slots, vals in self._pending.values():
            slot, val = torch.cat(slots), torch.cat(vals)
            order = torch.arange(slot.numel(), device=slot.device)
            last = torch.full((target.shape[0],), -1, dtype=order.dtype, device=slot.device)
            last = last.scatter_reduce(0, slot, order, reduce="amax")  # each destination's last queued row
            target.index_copy_(0, slot, val[last[slot]])
        self._pending.clear()

    def put_history(self, new: torch.Tensor, new_ckpt: torch.Tensor | None) -> None:
        """The Engram history rows after the step (and, for a prefill chunk, after its first k rows)."""
        hist = self.m.hist
        if self.defer:
            rows = self.rows if self.ckpt is None else torch.cat([self.rows, self.ckpt[0]])
            vals = new if self.ckpt is None else torch.cat([new, new_ckpt])
            self._stage("hist", hist, rows, vals)
            return
        hist.index_put_((self.rows,), new)
        if self.ckpt is not None:
            hist.index_put_((self.ckpt[0],), new_ckpt)

    def write(self, group: str, key: int, idx: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        n = idx.shape[0]
        if group == "window":
            self._write_ring(key, idx, val, live)
            return
        if group in ("tok_kv", "tok_score"):
            # this step's values, for the reads that follow; the open-group row keeps the LAST live token's, and a
            # group that closes in this step reads the token before it from the row as it was BEFORE this write
            j = self.m.open_index(key)
            g = 0 if group == "tok_kv" else 1
            st = self.m.open_group
            prev = st[self.rows, j, g]
            self._prev[(group, key)] = prev
            self._buf[(group, key)] = val.float()
            self._put_open(st, self.rows, j, g, self._open_after(val, live, prev))
            if self.ckpt is not None:
                self._put_open(st, self.ckpt[0], j, g, self._open_after(val, self.live_k, prev))
            return
        cache, r = self._paged(group, key)
        G = idx.shape[1]
        ok = live & (idx >= 0) & (idx < self.width(group, key))
        tok = idx.unsqueeze(-1) * r + torch.arange(r, device=idx.device)
        # pieces that are not written go to slots 1 .. page_size - 1 of the null page in turn, never slot 0 (a padded
        # row reads slot 0); at page_size 1 the null page has only slot 0, and a spill must not land on page 1
        spill = torch.arange(n * G * r, device=idx.device).view(n, G, r)
        pad = 1 + _imod(spill, self.ps - 1) if self.ps > 1 else torch.zeros_like(spill)
        slot = torch.where(ok.unsqueeze(-1), self._slot(tok.clamp(min=0)), pad)
        if self.defer:
            self._stage(
                f"{group}:{key}",
                cache.view(cache.shape[0], -1),
                slot.flatten(),
                val.reshape(n * G * r, -1).to(cache.dtype),
            )
            return
        cache.index_put_((slot.flatten(),), val.reshape(n * G * r, 1, -1).to(cache.dtype))

    @staticmethod
    def _open_after(val, live, prev) -> torch.Tensor:
        """The open-group row after the step: the last live token's value, or `prev` when none is live."""
        n, T = live.shape
        last = torch.where(live, torch.arange(T, device=val.device), torch.full_like(live, -1, dtype=torch.long)).amax(
            -1
        )
        pick = val.float().gather(1, last.clamp(min=0).view(n, 1, 1).expand(n, 1, val.shape[-1]))[:, 0]
        return torch.where((last >= 0).unsqueeze(-1), pick, prev)

    def _put_open(self, st, rows, j: int, g: int, new: torch.Tensor) -> None:
        if self.defer:  # st [rows, sources, 2, D] as flat rows ((row * sources) + source) * 2 + g
            self._stage("open", st.view(-1, st.shape[-1]), (rows * st.shape[1] + j) * 2 + g, new)
            return
        st.index_put_((rows, torch.full_like(rows, j), torch.full_like(rows, g)), new)

    def _write_ring(self, layer: int, pos: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        """Layer `layer`'s window ring, by gather-then-write: ring slot s takes the newest live position q <= last with
        q = s mod W if q lies in this step, else keeps its value. One gather of the read row's ring, before any
        write."""
        ring = self.m.ring
        old = ring[self.rows, layer]  # [n, W, D]
        targets = [(self.rows, live)] + ([] if self.ckpt is None else [(self.ckpt[0], self.live_k)])
        for rows, lv in targets:
            new = self._ring_after(pos, val, lv, old)
            if self.defer:  # ring [rows, layers, W, D] as flat rows row * layers + layer
                self._stage("ring", ring.view(-1, *ring.shape[2:]), rows * ring.shape[1] + layer, new)
            else:
                ring.index_put_((rows, torch.full_like(rows, layer)), new)

    def _ring_after(self, pos, val, live, old) -> torch.Tensor:
        n, T = pos.shape
        W = old.shape[1]
        first = torch.where(self.step.live, pos, torch.full_like(pos, A.POS_BIG)).amin(-1, keepdim=True)
        last = torch.where(live, pos, torch.full_like(pos, -1)).amax(-1, keepdim=True)
        s = torch.arange(W, device=pos.device).unsqueeze(0)
        q = last - _imod(last - s + W, W)  # last - s + W >= 0
        take = (q >= first) & (q >= 0)
        j = (q - self.pos0).clamp(0, T - 1)
        cur = val.gather(1, j.unsqueeze(-1).expand(n, W, val.shape[-1])).to(old.dtype)
        return torch.where(take.unsqueeze(-1), cur, old)

    def _paged(self, group: str, key: int):
        k = self.m.source_index(key)
        return (self.m.kv_sources_layers[k].k_cache if group == "comp" else self.m.kv_sources_layers[k].v_cache), (
            self.m.ratio(key)
        )


class DeepseekV41ForCausalLM(PlainDecoder):
    """The engine's model for `DeepseekV41ForCausalLM` (models/families.py): PlainDecoder's embedding, final norm, head
    and sampler around dsv41_model's blocks, which hold the layers' weights under the reference's names. The residual of
    a token is the model's hc_mult streams: `_run_layers` expands the embedding to them, runs every block, and collapses
    the streams with the last FFN's `pre` (so the hidden state the base class's final norm and head see is [rows, dim]).

    `quantize`: the released model's numerics, the activation roundings of dsv41_quant (the default); the environment
    variable TRNRT_DSV41_QUANTIZE=0 (read when a model is built, so by every tensor-parallel rank) builds the
    full-precision form instead, and the class attribute, when set to True or False, overrides the variable."""

    quantize: bool | None = None

    def __init__(
        self,
        cfg,
        dtype: torch.dtype,
        max_positions: int,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group=None,
        keep_fp8: bool = False,
        vocab_parallel: bool = False,
        moe_kernel: str = "xla",
        attn_tp: int | None = None,
        attn_group=None,
        mtp: bool = False,
    ):
        if moe_kernel != "xla":
            raise NotImplementedError(
                f"{cfg.architecture}: moe_kernel {moe_kernel!r}; the dense slots of the XLA path only"
            )
        if cfg.tie_word_embeddings:
            raise NotImplementedError(f"{cfg.architecture}: tied embeddings")
        if tp_size > 1 and not vocab_parallel:
            raise NotImplementedError(
                f"{cfg.architecture}: tp > 1 needs vocab_parallel (the checkpoint reader cuts the rows)"
            )
        v = cfg.v41
        bad = sorted({v.ratio(s) for s in v.kv_source_layers if s < v.n_layers} - {1, 2})
        if bad:
            raise NotImplementedError(f"compress ratios {bad}: the open-group state row holds one token (ratio 2)")
        if v.vocab_size % tp_size:
            raise ValueError(f"tp={tp_size} does not divide vocab_size={v.vocab_size}")
        # attributes the layer builder and the cache hooks read, set before the base class builds the layers
        self.v = v
        self.window_size = v.window_size
        self.kv_sources, self.index_sources, self.kv_source, self.index_owner = source_maps(v)
        self.r2 = tuple(s for s in self.kv_sources if v.ratio(s) == 2)
        self.engram_layers = tuple(i for i in range(v.n_layers) if i in tuple(v.engram_layer_ids))
        self.kv_sources_layers = [
            _KvSource(s, v.head_dim // v.ratio(s), v.index_head_dim // v.ratio(s)) for s in self.kv_sources
        ]
        self._ring_state = _StateRows((v.n_layers, v.window_size, v.head_dim), (max(1, len(self.r2)), 2, v.head_dim))
        self._hist_state = (
            _StateRows((1,), (v.engram_max_ngram_size - 1,))
            if self.engram_layers and v.engram_max_ngram_size > 1
            else None
        )
        self.ring = self.open_group = self.hist = None
        self.defer_writes: bool | None = None  # None: the rule of `_run_layers`; True / False force a form (tests)
        self.quantize = _quantize_default() if type(self).quantize is None else type(self).quantize
        super().__init__(
            cfg,
            dtype,
            max_positions,
            tp_rank,
            tp_size,
            tp_group,
            keep_fp8=keep_fp8,
            vocab_parallel=vocab_parallel,
            moe_kernel=moe_kernel,
            attn_tp=attn_tp,
            attn_group=attn_group,
            mtp=mtp,
        )
        # the head is fp32 in the reference whatever the model dtype
        self.lm_head = nn.Parameter(torch.empty(self.vocab_rows, v.dim, dtype=torch.float32), requires_grad=False)
        self.reset_engram_buffers()

    # -- the layers ---------------------------------------------------------------------------------
    def build_layer(self, i: int) -> nn.Module:
        layout = tp_moe_layout(self.v, self.tp_size, self.tp_rank) if self.tp_size > 1 else None
        blk = Block(
            self.v, i, self.tp_size, self.tp_rank, self._all_reduce if self.tp_size > 1 else None, layout, self.quantize
        )
        blk.spec = self.cfg.attn_layers[i]
        blk.moe = False  # every layer is one run of the runner's plan (see the module docstring on group_fn)
        return blk

    def ratio(self, src: int) -> int:
        return self.v.ratio(src)

    def source_index(self, src: int) -> int:
        return self.kv_sources.index(src)

    def open_index(self, src: int) -> int:
        return self.r2.index(src)

    # -- caches and state ---------------------------------------------------------------------------
    def kv_layers(self) -> list:
        return getattr(self, "kv_sources_layers", [])

    def bind_kv_cache(self, k_caches, v_caches, page_size, fp8_max=None, max_rows=1, max_keys=None) -> None:
        if fp8_max is not None:
            raise NotImplementedError("an FP8 KV cache for DeepSeek-V4.1 (its quality is unmeasured)")
        bad = sorted({self.ratio(s) for s in self.kv_sources if page_size % self.ratio(s)})
        if bad:
            raise ValueError(
                f"page_size {page_size} is not a multiple of compress ratio {bad}: a page boundary would split a "
                "compressed group, and a prefix hit would then close that group in a shared page"
            )
        super().bind_kv_cache(k_caches, v_caches, page_size, fp8_max, max_rows, max_keys)

    def state_layers(self) -> list:
        return [self._ring_state] + ([self._hist_state] if self._hist_state is not None else [])

    def bind_state(self, conv_states, rec_states) -> None:
        super().bind_state(conv_states, rec_states)
        self.ring, self.open_group = self._ring_state.conv_state, self._ring_state.rec_state
        self.hist = None if self._hist_state is None else self._hist_state.rec_state

    # -- the hidden state ---------------------------------------------------------------------------
    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return A.rms_norm(x, w, self.cfg.rms_norm_eps)

    def _hidden_in(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[rows, dim] embeddings, then (with Engram layers) the compressed id of each token as DIGITS base-256
        digits."""
        e = self._embed(input_ids)
        if not self.engram_layers:
            return e
        c = self.engram_token_map[input_ids]
        d = torch.stack([(c // 256**k) % 256 for k in range(DIGITS)], dim=-1)
        return torch.cat([e, d.to(e.dtype)], dim=-1)

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        return vocab_logits(
            self.lm_head,
            h,
            self.vocab_start_t,
            self.vocab_rows,
            self.cfg.vocab_size,
            self._all_reduce if self.vocab_parallel else None,
        )

    def _attn_inputs(self, vis_full, block_table, shape):
        """The layers read the caches and the table: no attention bias is built."""
        return {None: (torch.zeros(1, device=block_table.device), block_table)}

    # -- Engram -------------------------------------------------------------------------------------
    def reset_engram_buffers(self, device=None) -> None:
        """The hash's constant tables as non-persistent buffers built on the CPU (a meta-device build would leave them
        empty), then moved to `device`: the compressed-token map (filled by `set_engram_token_map`), the multipliers,
        the bucket primes and their offsets, the rows per rank. Without Engram layers there are none."""
        if not self.engram_layers:
            return
        from .dsv41_engram import bucket_primes, hash_multipliers

        v = self.v
        dev = device or "cpu"
        cpu = {"device": "cpu"}  # explicit: under a meta-device context a bare torch.tensor would be a meta tensor
        L, n, H = len(v.engram_layer_ids), v.engram_max_ngram_size, v.engram_n_heads
        primes = torch.tensor(bucket_primes(v.engram_layer_ids, n, H, v.engram_vocab_size), dtype=torch.int64, **cpu)
        flat = primes.reshape(L, -1)
        offsets = torch.cat([torch.zeros(L, 1, dtype=torch.int64, **cpu), torch.cumsum(flat, 1)[:, :-1]], 1)
        mult = torch.from_numpy(hash_multipliers(v.engram_layer_ids, n, v.engram_compressed_vocab_size)).to(**cpu)
        per = torch.tensor([rows_per_rank(r, self.tp_size) for r in v.engram_num_embeddings], dtype=torch.int64, **cpu)
        old = getattr(self, "engram_token_map", None)
        keep = old is not None and old.device.type != "meta"
        tm = old.cpu() if keep else torch.zeros(v.vocab_size, dtype=torch.int64, **cpu)
        pad = self.engram_pad.cpu() if keep else torch.zeros((), dtype=torch.int64, **cpu)
        for name, t in (
            ("engram_primes", primes),
            ("engram_offsets", offsets),
            ("engram_mult", mult),
            ("engram_per_rank", per),
            ("engram_token_map", tm),
            ("engram_pad", pad),
        ):
            self.register_buffer(name, t.to(dev), persistent=False)

    def set_engram_token_map(self, lookup: list[int]) -> None:
        """The compressed id of every token (the tokenizer's, `compressed_token_map`), and the pad token's."""
        v = self.v
        tm = torch.zeros(v.vocab_size, dtype=torch.int64)
        n = min(len(lookup), v.vocab_size)
        tm[:n] = torch.tensor(lookup[:n], dtype=torch.int64)
        dev = self.engram_token_map.device
        self.engram_token_map = tm.to(dev)
        self.engram_pad = torch.tensor(lookup[v.engram_pad_id], dtype=torch.int64).to(dev)

    def _engram_ids(self, h: torch.Tensor, caches: EngineCaches, step: A.Step):
        """The ids of the Engram layers' lookups [n, T, L * 2 * cols] (dsv41_engram `split_ids`' layout), and the
        history row's new contents after the step (and after the checkpoint's k rows): hash the n-grams ending at each
        position from the compressed ids of the chunk and of the history row, as the reference's NgramHashState does."""
        v = self.v
        n, T = step.pos.shape
        N, L = v.engram_max_ngram_size, len(v.engram_layer_ids)
        d = h[:, v.dim : v.dim + DIGITS].float().round().long().view(n, T, DIGITS)
        cids = d[..., 0] + 256 * d[..., 1] + 65536 * d[..., 2]  # [n, T]
        hist = self.hist[caches.rows].round().long()  # [n, N - 1] oldest first
        full = torch.cat([hist, cids], dim=1)  # position t's look-back s is full[:, N - 1 + t - s]
        pos = step.pos
        blocked = torch.zeros_like(pos, dtype=torch.bool)
        toks = []
        for s in range(N):
            blocked = blocked | (pos < s)  # before the start of the sequence: the pad id
            toks.append(torch.where(blocked, self.engram_pad, full[:, N - 1 - s : N - 1 - s + T]))
        tokens = torch.stack(toks, dim=-1)  # [n, T, N]
        prod = tokens.unsqueeze(2) * self.engram_mult  # [n, T, L, N]
        rolling, outs = prod[..., 0], []
        for i in range(1, N):  # after step i: the hash of the (i + 1)-gram, in its own prime-sized bucket range
            rolling = torch.bitwise_xor(rolling, prod[..., i])
            outs.append(rolling.unsqueeze(-1) % self.engram_primes[:, i - 1])
        g = torch.cat(outs, dim=-1) + self.engram_offsets  # [n, T, L, cols] global rows
        per = self.engram_per_rank.view(1, 1, L, 1)
        shard = torch.div(g, per, rounding_mode="floor")
        ids = torch.cat([shard, g - shard * per], dim=-1).reshape(n, T, -1)
        # the history after the step: the last N - 1 of (history, live tokens); the live rows are a prefix
        nlive = step.live.sum(-1)

        def after(count):
            at = count.unsqueeze(-1) + torch.arange(N - 1, device=h.device)
            return full.gather(1, at).to(self.hist.dtype)

        caches.put_history(
            after(nlive),
            None if caches.ckpt is None else after(torch.minimum(nlive, caches.ckpt[1].expand_as(nlive))),
        )
        return ids

    # -- the layers' graph --------------------------------------------------------------------------
    def _run_layers(self, h, positions, slot_mapping, attn, state_slot=None):
        v = self.v
        table = attn[None][1]
        if table.dim() == 2:  # decode: B sequences x 1 token
            n_g, T, srow, ckpt = positions.shape[0], 1, state_slot.view(-1), None
        else:  # prefill: one chunk of C tokens, state_slot [row, ckpt_row, k]
            n_g, T, srow, ckpt = 1, positions.shape[0], state_slot[:1], (state_slot[1:2], state_slot[2])
        # padded rows (and a padded sequence) write the null page's slots and the scratch state row, never a real one
        live = (slot_mapping >= self.page_size).view(n_g, T) & (srow != 0).view(n_g, 1)
        step = A.Step(pos=positions.view(n_g, T), live=live, decode=table.dim() == 2)
        defer = self.defer_writes if self.defer_writes is not None else (n_g >= 2 or ckpt is not None)
        caches = EngineCaches(self, table.view(n_g, -1), srow, step, ckpt, defer)
        ngram = self._engram_ids(h, caches, step) if self.engram_layers else None
        x = h[:, : v.dim].reshape(n_g, T, 1, v.dim).expand(-1, -1, v.hc_mult, -1).contiguous()
        shared = {"fresh": {}, "kv_source": self.kv_source, "index_owner": self.index_owner}
        pre_z = None
        for blk in self.layers:
            x, pre_z = blk(x, pre_z, step, caches, shared, ngram)
        caches.flush()
        return hc_collapse(x, self.layers[-1].pre_of(pre_z)).reshape(n_g * T, v.dim)

    # -- the runner's piecewise prefill -------------------------------------------------------------
    def layer_kind(self, i: int) -> tuple:
        """One graph per run: the layers are closed over, not passed, so runs do not share graphs."""
        return ("dsv41", i)

    def layer_tensors(self, i: int) -> tuple:
        return ()

    def group_fn(self, idxs):
        """The run that starts at layer 0 runs every layer (and the final collapse); the others pass h through. See the
        module docstring."""
        idxs = list(idxs)
        if idxs[0] != 0:
            return lambda h, *a, state_slot=None, mixed=None: h

        def f(h, positions, slot_mapping, table, bias, table_w, bias_w, *ts, state_slot=None, mixed=None):
            if mixed is not None:
                raise NotImplementedError("mixed batches for DeepSeek-V4.1")
            return self._run_layers(h, positions, slot_mapping, {None: (bias, table)}, state_slot)

        return f

    def forward_mixed(self, *a, **k):
        raise NotImplementedError("mixed batches for DeepSeek-V4.1")

    def reset_buffers(self, device=None) -> None:
        """Every non-persistent buffer rebuilt on the CPU and moved to `device`, after a meta-device build."""
        self.register_buffer(
            "vocab_start_t",
            torch.tensor(self.vocab_start, dtype=torch.int64, device="cpu").to(device or "cpu"),
            persistent=False,
        )
        for blk in self.layers:
            blk.attn.reset_buffers(device)
            blk.ffn.reset_buffers(device)
            if blk.engram is not None:
                blk.engram.embed.reset_buffers(device)
        self.reset_engram_buffers(device)


# ------------------------------------------------------------------------------------------- loading
# floating parameters that stay fp32 whatever the model dtype, as the reference keeps them
KEEP_FP32 = ("lm_head", "attn.attn_sink", "ffn.gate.bias", ".hc_", "compressor.")


def load(
    path: str,
    cfg,
    dtype: torch.dtype,
    device: torch.device,
    max_positions: int,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
    keep_fp8: bool = False,
    fp8_max: float = 240.0,
    vocab_parallel: bool = False,
    moe_kernel: str = "xla",
    attn_tp: int | None = None,
    attn_group=None,
    mtp: bool = False,
    **_,
) -> DeepseekV41ForCausalLM:
    """Build the model on the meta device and fill it from the checkpoint at `path` through dsv41_ckpt.V41Checkpoint,
    this rank's part of it (`RankLayout(tp, rank)`: world tensor parallelism, routed experts cut by columns), one module
    at a time: a module gets host storage, is filled, cast and moved to `device` before the next, so it stages and fills
    one layer at a time (peak host memory is not measured). Every parameter must be filled: an unfilled one raises. The
    FP8 weights are dequantized (exactly) and the routed experts, MXFP4 as released, are refit to FP8 and dequantized,
    to `dtype`; `keep_fp8` is not used.

    With Engram layers the checkpoint directory's tokenizer gives the compressed-token map (dsv41_engram
    `compressed_token_map`), whose size must equal the config's `engram_compressed_vocab_size`."""
    from .dsv41_ckpt import RankLayout, V41Checkpoint

    with torch.device("meta"):
        model = DeepseekV41ForCausalLM(
            cfg,
            dtype,
            max_positions,
            tp_rank,
            tp_size,
            tp_group,
            keep_fp8=keep_fp8,
            vocab_parallel=vocab_parallel,
            moe_kernel=moe_kernel,
            attn_tp=attn_tp,
            attn_group=attn_group,
            mtp=mtp,
        )
    lay = RankLayout(tp=tp_size, rank=tp_rank)
    got: set[str] = set()

    def put(mod: nn.Module, rel: str, name: str, t: torch.Tensor, full: str) -> None:
        p = mod.get_parameter(rel)
        if tuple(p.shape) != tuple(t.shape):
            raise ValueError(f"{name}: checkpoint {tuple(t.shape)} at rank {tp_rank}, model {tuple(p.shape)}")
        with torch.no_grad():
            p.copy_(t.to(p.dtype))
        got.add(full)

    def finish(mod: nn.Module, prefix: str) -> None:
        for n, p in mod.named_parameters():
            if p.is_floating_point() and not any(k in prefix + n for k in KEEP_FP32):
                p.data = p.data.to(dtype)
        mod.to(device)

    with V41Checkpoint(path) as ck:
        top = ck.tensors(lay)
        for attr, name, want in (
            ("embed", "embed.weight", dtype),
            ("norm", "norm.weight", dtype),
            ("lm_head", "head.weight", torch.float32),
        ):
            t = top[name]
            p = getattr(model, attr)
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"{name}: checkpoint {tuple(t.shape)} at rank {tp_rank}, model {tuple(p.shape)}")
            setattr(model, attr, nn.Parameter(t.to(want).to(device), requires_grad=False))
            got.add(attr)
        for i, blk in enumerate(model.layers):
            blk.to_empty(device="cpu")
            names = {n for n, _ in blk.named_parameters()}
            pre = f"layers.{i}."
            for name, t in ck.tensors(lay, i).items():
                rel = name[len(pre) :]
                if rel not in names:
                    raise ValueError(f"{name}: in the checkpoint, not in the model")
                put(blk, rel, name, t, name)
            es = ck.experts_fp8(i, lay)
            if es.expert_ids.tolist() != list(blk.ffn._ids) or es.width != blk.ffn.width:
                raise ValueError(f"layer {i}: the checkpoint's expert slots differ from the model's")
            for j in range(len(es.expert_ids)):
                p = f"ffn.experts.{j}."
                for w in ("w1", "w3", "w2"):
                    put(
                        blk,
                        f"{p}{w}.weight",
                        f"{pre}{p}{w}",
                        getattr(es, w)[j].float() * getattr(es, w + "_scale")[j],
                        f"{pre}{p}{w}.weight",
                    )
            if blk.engram is not None:
                rows = ck.engram_rows(i, lay)
                put(blk, "engram.embed.weight", f"{pre}engram.embed.weight", rows.weight, f"{pre}engram.embed.weight")
                put(blk, "engram.embed.scale", f"{pre}engram.embed.scale", rows.scale, f"{pre}engram.embed.scale")
            finish(blk, pre)
    want = {"embed", "norm", "lm_head"} | {
        f"layers.{i}.{n}" for i, b in enumerate(model.layers) for n, _ in b.named_parameters()
    }
    missing = sorted(want - got)
    if missing:
        raise ValueError(f"{len(missing)} parameters not in the checkpoint, e.g. {missing[:4]}")
    if model.engram_layers:
        model.reset_buffers(device)
        lookup = _token_map(path, cfg.v41)
        model.set_engram_token_map(lookup)
    else:
        model.reset_buffers(device)
    return model.eval()


def _token_map(path: str, v) -> list[int]:
    """The compressed-token map of the checkpoint's tokenizer, checked against the config."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: Engram needs the checkpoint's tokenizer for its compressed-token map ({e})") from e
    lookup, n = compressed_token_map(tok)
    if n != v.engram_compressed_vocab_size:
        raise ValueError(
            f"the tokenizer compresses to {n} ids, the config says engram_compressed_vocab_size="
            f"{v.engram_compressed_vocab_size}: every hash multiplier derives from it (wrong tokenizer?)"
        )
    return lookup
