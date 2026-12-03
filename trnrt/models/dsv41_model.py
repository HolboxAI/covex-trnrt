"""DeepSeek-V4.1-Flash decoder: the layer kinds, the shifted mHC block and the layer stack over dsv41_attn's caches.

Parameter names are the reference's exactly (`embed.weight`, `layers.{i}.attn.wq_a.weight`, `layers.{i}.hc_attn_fn`,
`norm.weight`, `head.weight`), so the state dict of DeepSeek's released model code loads here with
`load_state_dict(strict=True)`, and a missing or unexpected key is a structural failure reported before any number is
compared. Both sides then compute from the same weights, and a disagreement is a disagreement about the computation.

Layer kinds (`V41Spec.kind` names them):

  W    window only (`compress_ratio == 0`): no compressor, no indexer, no selection
  S2   window + a ratio-2 compressor it owns + the index keys of its readers
  S1   the same at ratio 1 (one token per entry, so the pooling gate disappears)
  R2   a reader at ratio 2: its own window, but it reads the compressed entries of the S2 before it
  R1   a reader at ratio 1
  I1   a reader that also runs its own indexer over its source's keys
  Engram layers (`dsv41_engram.Engram`) add an n-gram lookup to the streams BEFORE the layer's first mHC step.

A compressed entry is written once, by its source layer, and read by every later layer of the same ratio until the next
source, so the cache is keyed by source and `source_of` resolves a reader to its source. Index keys live with the kv
source that owns them.

The shift of the mHC (see deepseek_v41) is built into `Block.forward`: `pre_z` is required, and is None exactly at
layer 0.

Numerics. The released model rounds the input of every FP8 / MXFP4 linear through FP8, the window keys through FP8 and
the compressed latents and the indexer's keys and queries through FP4 (dsv41_quant). The blocks do the same by default
(`quantize=True`); `quantize=False` is the full-precision form. A rank's expert slice and output-projection input must
be whole blocks of 32 for the rounding to be the released one (refused otherwise). Ranks that share an o_group sum their
fp32 partial projections (one more world sum per layer) before the one rounding.

Tensor parallelism: attention heads, the output projection's groups, the routed experts' and the shared expert's columns
and the vocabulary rows are split over `tp` ranks; the queries' and compressor's projections, the indexer and the
Engram `wkv` are replicated. Each sublayer returns this rank's PARTIAL output; `all_reduce` (a sum over the ranks, in
fp32, cast afterwards as the reference's RowParallelLinear does) is required at tp > 1. The mHC arithmetic around a
sublayer is replicated on every rank and never reduced.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import dsv41_attn as A
from . import dsv41_quant as Q
from .deepseek_v41 import (
    V41Spec,
    clamped_swiglu,
    hc_collapse,
    hc_comb,
    hc_expand,
    hc_post,
    hc_pre_from_logit,
    hc_pre_logit,
    route,
)


def source_of(layer: int, sources) -> int | None:
    """The newest source at or before `layer`; None if there is none yet."""
    seen = [s for s in sources if s <= layer]
    return max(seen) if seen else None


def source_maps(v: V41Spec):
    """(kv sources, index sources, kv source of each layer that compresses, index-key owner of each index layer) of the
    first v.n_layers layers. Every kv source is an index source (it owns the index keys), and a reader's sources have
    its ratio."""
    n = v.n_layers
    ratios = v.compress_ratios[:n]
    kv_sources = tuple(s for s in v.kv_source_layers if s < n)
    index_sources = tuple(s for s in v.index_source_layers if s < n)
    if not set(kv_sources) <= set(index_sources):
        raise ValueError("every kv source must be an index source: it owns the index keys")
    kv_source = {i: source_of(i, kv_sources) for i in range(n) if ratios[i]}
    index_owner = {i: source_of(i, kv_sources) for i in index_sources}
    for i, s in kv_source.items():
        x = source_of(i, index_sources)
        if s is None or x is None or ratios[s] != ratios[i] or ratios[x] != ratios[i]:
            raise ValueError(f"layer {i}: no kv/index source of ratio {ratios[i]}")
    return kv_sources, index_sources, kv_source, index_owner


def _lin(in_f: int, out_f: int) -> nn.Linear:
    return nn.Linear(in_f, out_f, bias=False)


def _span(n: int, tp: int, rank: int, what: str) -> tuple[int, int]:
    """[start, stop) of rank's 1 / tp of n columns or rows."""
    if n % tp:
        raise ValueError(f"tp={tp} does not divide {what}={n}")
    return rank * (n // tp), (rank + 1) * (n // tp)


def tp_moe_layout(v: V41Spec, tp: int, rank: int):
    """`MoE`'s (slots, width, shared) for rank `rank` of `tp`: every routed expert and the shared expert cut by
    intermediate columns [rank * I / tp, (rank + 1) * I / tp), the layout of dsv41_ckpt's RankLayout(experts="tp")."""
    c0, c1 = _span(v.moe_inter_dim, tp, rank, "moe_inter_dim")
    return [(e, c0) for e in range(v.n_routed_experts)], c1 - c0, (c0, c1)


class _Norm(nn.Module):
    """A bare RMSNorm weight under the reference's name (`.weight`)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return A.rms_norm(x, self.weight, self.eps)


class Compressor(nn.Module):
    def __init__(self, v: V41Spec, layer: int):
        super().__init__()
        self.ratio = v.ratio(layer)
        self.norm = _Norm(v.head_dim, v.norm_eps)
        self.wkv = _lin(v.dim, v.head_dim)
        if self.ratio > 1:
            self.wgate = _lin(v.dim, v.head_dim)


class Indexer(nn.Module):
    def __init__(self, v: V41Spec, layer: int):
        super().__init__()
        self.owns_k = layer in v.kv_source_layers
        self.wq_b = _lin(v.q_lora_rank, v.index_n_heads * v.index_head_dim)
        self.weights_proj = _lin(v.dim, v.index_n_heads)
        if self.owns_k:
            self.wk = _lin(v.head_dim, v.index_head_dim)
            self.k_norm = _Norm(v.index_head_dim, v.norm_eps)


class Attention(nn.Module):
    """One token mixer: a sliding window of raw keys, plus selected compressed entries.

    The output projection is a two-stage low-rank pair and `wo_a` is BLOCK-DIAGONAL over `o_groups`: group g's
    `o_lora_rank` rows see only group g's heads. Flattening it to one dense [n_groups * rank, n_heads * head_dim] matmul
    is a different map that happens to have the right shape.

    `g0` and `head_in_group` say which slice of the full weights this rank holds, which the shapes alone do not: at
    tp = 64 (o_groups 8, 8 heads per group) rank 9 holds group 1, head 1, i.e. columns [512, 1024) of that group's
    4,096 `wo_a` columns and group 1's 1,024 `wo_b` columns of 8,192. Past `o_groups` ranks, several ranks share one
    group and each holds the partial projection of its own heads; `wo_b` is linear, so the sublayer all-reduce sums them
    exactly."""

    def __init__(self, v: V41Spec, layer: int, tp: int = 1, rank: int = 0, quantize: bool = True):
        super().__init__()
        self.layer, self.v, self.quantize = layer, v, quantize
        self.ratio = v.ratio(layer)
        self.softmax_scale = v.head_dim**-0.5
        if v.n_heads % tp:
            raise ValueError(f"tp={tp} does not divide n_heads={v.n_heads}")
        self.n_heads = v.n_heads // tp
        self.h0 = rank * self.n_heads
        per_group = v.n_heads // v.o_groups
        if v.n_heads % v.o_groups:
            raise ValueError(f"o_groups={v.o_groups} does not divide n_heads={v.n_heads}")
        if self.n_heads >= per_group:
            if self.n_heads % per_group:
                raise ValueError(f"local heads {self.n_heads} do not divide into o_groups of {per_group}")
            self.n_groups, self.group_heads = self.n_heads // per_group, per_group
        else:
            if per_group % self.n_heads:
                raise ValueError(f"o_group heads {per_group} do not divide over {self.n_heads} local heads")
            self.n_groups, self.group_heads = 1, self.n_heads
        self.shared_group = self.n_heads < per_group  # ranks share one o_group: each holds a partial group projection
        # the output projection's input is rounded in blocks of 32: this rank's own inputs, or, when ranks share an
        # o_group, the whole [o_groups * o_lora_rank] vector they all rebuild
        rounded = v.o_groups * v.o_lora_rank if self.shared_group else self.n_groups * v.o_lora_rank
        if quantize and rounded % Q_BLOCK:
            raise NotImplementedError(
                f"tp={tp}: {rounded} output-projection inputs are not whole blocks of {Q_BLOCK}; the quantized form "
                "needs them (quantize=False otherwise)"
            )
        self.all_reduce = None  # the world sum, set by the Block that holds this (ranks sharing an o_group need it)
        self.g0 = self.h0 // per_group
        self.head_in_group = self.h0 % per_group
        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads))
        self.wq_a = _lin(v.dim, v.q_lora_rank)
        self.q_norm = _Norm(v.q_lora_rank, v.norm_eps)
        self.wq_b = _lin(v.q_lora_rank, self.n_heads * v.head_dim)
        self.wkv = _lin(v.dim, v.head_dim)
        self.kv_norm = _Norm(v.head_dim, v.norm_eps)
        self.wo_a = _lin(self.group_heads * v.head_dim, self.n_groups * v.o_lora_rank)
        self.wo_b = _lin(self.n_groups * v.o_lora_rank, v.dim)
        self.compressor = Compressor(v, layer) if layer in v.kv_source_layers else None
        self.indexer = Indexer(v, layer) if layer in v.index_source_layers else None
        self.register_buffer("freqs", self._freqs(), persistent=False)

    def reset_buffers(self, device=None) -> None:
        """`freqs` again, from the cached CPU table, for a model that was built on the meta device."""
        self.register_buffer("freqs", self._freqs().to(device or "cpu"), persistent=False)

    def _freqs(self):
        """Layers that compress rotate at compress_rope_theta with the YaRN correction; window-only layers at rope_theta
        with none (original_seq_len 0)."""
        v = self.v
        if self.ratio:
            return A.rope_freqs(
                v.rope_head_dim, v.original_seq_len, v.compress_rope_theta, v.rope_factor, v.beta_fast, v.beta_slow
            )
        return A.rope_freqs(v.rope_head_dim, 0, v.rope_theta, v.rope_factor, v.beta_fast, v.beta_slow)


class Fresh:
    """What a source produced this step, before any reader trusts its cache rows."""

    __slots__ = ("gid", "index_k", "latent", "valid")

    def __init__(self, latent, index_k, gid, valid):
        self.latent, self.index_k, self.gid, self.valid = latent, index_k, gid, valid


Q_BLOCK = 32  # the activation rounding's block (dsv41_quant)


class _IxParams:
    """The indexer's parameters and static attributes, flattened for `dsv41_attn.indexer`."""

    def __init__(self, v: V41Spec, layer: int, ix: Indexer, quantize: bool):
        self.quantize = quantize
        self.index_n_heads, self.index_head_dim = v.index_n_heads, v.index_head_dim
        self.rope_head_dim, self.index_topk = v.rope_head_dim, v.index_topk
        self.ix_wq_b, self.ix_weights_proj = ix.wq_b.weight, ix.weights_proj.weight
        self.is_candidate_source = layer == v.candidate_source_layer
        self.uses_candidates = 0 <= v.candidate_source_layer < layer
        self.candidate_topk_blocks = v.candidate_topk_blocks
        self.candidate_block_size = v.candidate_block_size


def attention(at: Attention, x, step: A.Step, caches: A.Caches, shared: dict):
    """The whole token mixer, for any layer kind. Returns this rank's PARTIAL output projection."""
    v = at.v
    cos, sin = A.rope_cos_sin(at.freqs, step.pos)
    # The released model rounds the input of each quantized linear through FP8 (dsv41_quant), and what it caches as keys
    # through FP8 / FP4; `quantize=False` is the full-precision form.
    rt = Q.fp8_roundtrip if at.quantize else (lambda t: t)
    xq = rt(x)
    qr = at.q_norm(at.wq_a(xq))
    q = at.wq_b(rt(qr)).unflatten(-1, (at.n_heads, v.head_dim))
    q = A.rope_tail(q, cos.unsqueeze(2), sin.unsqueeze(2), v.rope_head_dim)
    kv = A.rope_tail(at.kv_norm(at.wkv(xq)), cos, sin, v.rope_head_dim)
    if at.quantize:
        kv = Q.fp8_roundtrip(kv)  # the window key / value is cached rounded, over the whole head

    # --- the window: history from the cache, then this step's own tokens
    W = v.window_size
    # The W positions BEFORE this step, oldest first. A query at position p sees (p - W, p], so the step's own tokens
    # plus these W cover every query of the step whatever T is.
    hpos = step.pos[:, :1] - torch.arange(W, 0, -1, device=x.device)  # [n, W]
    hist = caches.read("window", at.layer, hpos).to(kv.dtype)
    hok = hpos >= 0
    caches.write("window", at.layer, step.pos, kv, step.live)
    keys = torch.cat([hist, kv], dim=1)
    kpos = torch.cat([hpos, step.pos], dim=1)
    kok = torch.cat([hok, step.live], dim=1)
    qp = step.pos.unsqueeze(-1)
    mask = kok.unsqueeze(1) & (kpos.unsqueeze(1) <= qp) & (kpos.unsqueeze(1) > qp - W)

    # --- compressed entries
    if at.ratio:
        if at.compressor is not None:
            raw, gid, valid = A.compress(
                step,
                x,
                at.compressor.wkv.weight,
                getattr(at.compressor, "wgate", None) and at.compressor.wgate.weight,
                at.ratio,
                caches,
                at.layer,
            )
            raw = raw.to(x.dtype)  # the pooled latent is rounded to the activation dtype before its norm
            latent = at.compressor.norm(raw)
            jpos = gid * at.ratio  # a group is rotated as its FIRST token
            ccos, csin = A.rope_cos_sin(at.freqs, jpos)
            ik = A.index_keys(
                raw,
                at.compressor.norm.weight,
                v.norm_eps,
                at.indexer.wk.weight,
                at.indexer.k_norm.weight,
                ccos,
                csin,
                v.rope_head_dim,
            )
            latent = A.rope_tail(latent, ccos, csin, v.rope_head_dim)
            if at.quantize:
                ik = Q.fp4_roundtrip(ik, 32, "e8m0")
                latent = Q.fp4_roundtrip(latent, 16, "e4m3")
            caches.write("comp", at.layer, gid, latent, valid)
            caches.write("index_k", at.layer, gid, ik, valid)
            shared["fresh"][at.layer] = Fresh(latent, ik, gid, valid)
        if at.indexer is not None:
            owner = shared["index_owner"][at.layer]
            shared["topk"] = A.indexer(
                step,
                x,
                qr,
                _IxParams(v, at.layer, at.indexer, at.quantize),
                cos,
                sin,
                at.ratio,
                caches,
                owner,
                shared["fresh"].get(owner),
                shared,
            )
        if "topk" not in shared:
            # a reader takes the selection of the index layer before it, which must be in the same graph
            raise ValueError(f"layer {at.layer}: no top-k selection in this graph (it was split from its index layer)")
        sel = shared["topk"]  # [n, T, N] bool: the selected entries
        src = shared["kv_source"][at.layer]
        # A source that ran in an EARLIER graph has its entries in the cache already; substitution is only for a source
        # in this same graph, whose writes this read must not depend on.
        fresh: Fresh | None = shared["fresh"].get(src)
        N = caches.width("comp", src)
        lat = caches.read("comp", src, torch.arange(N, device=x.device).unsqueeze(0).expand(step.n, N))
        if fresh is not None:
            lat = A._substitute(lat, fresh.latent, fresh.gid, fresh.valid)
        if sel.shape[-1] != N:
            raise ValueError(f"layer {at.layer}: selection over {sel.shape[-1]} entries, cache {N}")
        keys = torch.cat([keys, lat.to(keys.dtype)], dim=1)
        mask = torch.cat([mask, sel], dim=-1)

    o = A.attend(q, keys, mask, at.attn_sink, at.softmax_scale)
    # INVERSE rotation: the latent is the value as well as the key, so the output carries the query's rotation, which
    # has to come back off (see dsv41_attn's module docstring).
    o = A.rope_tail(o, cos.unsqueeze(2), sin.unsqueeze(2), v.rope_head_dim, inverse=True)
    G = at.n_groups
    o = o.reshape(step.n, step.T, G, -1)
    wo_a = at.wo_a.weight.view(G, v.o_lora_rank, -1)
    o = torch.einsum("ntgd,grd->ntgr", o.float(), wo_a.float())
    if at.shared_group:
        # Ranks that share an o_group each hold a PARTIAL projection of it, which must not be rounded before the ranks
        # are summed. Without the rounding: through wo_b in fp32 (it is linear), and the sublayer sum rounds once. With
        # it: each rank puts its partial in its group's slot of a zero [groups, rank] vector, the world sum gives every
        # rank the whole projection (sum first), it is rounded once and quantized as the released model does, and
        # only the first rank of each group applies that group's wo_b (so the sublayer sum adds each group once).
        if not at.quantize:
            return F.linear(o.flatten(2), at.wo_b.weight.float())
        full = o.new_zeros(step.n, step.T, v.o_groups, v.o_lora_rank)
        full[:, :, at.g0] = o[:, :, 0]
        full = at.all_reduce(full).to(x.dtype)
        mine = rt(full.flatten(2)).view_as(full)[:, :, at.g0]
        y = at.wo_b(mine)
        return y if at.head_in_group == 0 else torch.zeros_like(y)
    return at.wo_b(rt(o.flatten(2).to(x.dtype)))


# --------------------------------------------------------------------------------- MoE
class Expert(nn.Module):
    def __init__(self, dim: int, inter: int):
        super().__init__()
        self.w1, self.w2, self.w3 = _lin(dim, inter), _lin(inter, dim), _lin(dim, inter)


class Gate(nn.Module):
    def __init__(self, n_experts: int, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_experts, dim))
        self.bias = nn.Parameter(torch.zeros(n_experts, dtype=torch.float32))


class MoE(nn.Module):
    """Top-k routed experts plus the shared expert every token goes through. `route` (deepseek_v41) decides which
    experts; this decides nothing.

    One form serves every layout through SLOTS: `experts[j]` is this rank's slot j, columns [col0_j, col0_j + width) of
    expert `slot_expert[j]`. At tp = 1 slot j is expert j at full width, so the reference's names
    (`experts.{e}.w1.weight`) load strictly. With `slots` given, a token routed to expert e goes through every local
    slot of e, and a token whose expert has no slot here adds nothing: the sublayer all-reduce sums the slices over the
    ranks. SwiGLU is elementwise over the intermediate dimension, so cutting it is exact. The shared expert is cut by
    columns the same way (`shared` = [start, stop)). Without `slots` and `shared`, all experts at full width.

    Every slot runs over every token, weighted by its routing weight (0 where the token is not routed to it), so no
    shape depends on the routing. `forward` returns this rank's partial sum in fp32; the block reduces it before the
    cast."""

    def __init__(
        self,
        v: V41Spec,
        slots: list[tuple[int, int]] | None = None,
        width: int | None = None,
        shared: tuple[int, int] | None = None,
        quantize: bool = True,
    ):
        super().__init__()
        self.v, self.quantize = v, quantize
        self.gate = Gate(v.n_routed_experts, v.dim)
        if slots is None:
            slots, width = [(e, 0) for e in range(v.n_routed_experts)], v.moe_inter_dim
        self.width = width
        self.experts = nn.ModuleList([Expert(v.dim, width) for _ in slots])
        self._ids = tuple(e for e, _ in slots)
        self.reset_buffers()
        self.slot_col0 = tuple(c for _, c in slots)  # load time only
        s0, s1 = shared or (0, v.moe_inter_dim)
        self.shared_cols = (s0, s1)
        self.shared_experts = Expert(v.dim, s1 - s0)
        if quantize and ((width or 0) % Q_BLOCK or (s1 - s0) % Q_BLOCK):
            raise NotImplementedError(
                f"expert slices of {width} and {s1 - s0} columns are not whole blocks of {Q_BLOCK}: the input of the "
                "down projection is rounded in blocks (quantize=False otherwise)"
            )

    def reset_buffers(self, device=None) -> None:
        """`slot_expert` [slots], each slot's expert id, as a buffer built on the CPU (a meta build would leave it
        empty)
        and moved to `device`."""
        ids = torch.tensor(self._ids, dtype=torch.int64, device="cpu")
        self.register_buffer("slot_expert", ids.to(device or "cpu"), persistent=False)

    def forward(self, x):
        v = self.v
        xf = x.reshape(-1, v.dim)
        logits = F.linear(xf.float(), self.gate.weight.float())
        w, idx = route(logits, self.gate.bias, v.n_activated_experts, v.norm_topk_prob, v.route_scale, v.gate_temp)
        y = torch.zeros_like(xf, dtype=torch.float32)
        rt = Q.fp8_roundtrip if self.quantize else (lambda t: t)  # the input of every expert linear is rounded (FP8)
        xq = rt(xf)
        for j, ex in enumerate(self.experts):
            # this slot's routing weight per token, 0 where the token is not routed to it
            scale = (w * (idx == self.slot_expert[j])).sum(-1, keepdim=True)
            h = clamped_swiglu(F.linear(xq, ex.w1.weight).float(), F.linear(xq, ex.w3.weight).float(), v.swiglu_limit)
            # the weight multiplies BEFORE w2, as the reference's Expert does: the value is the same (w2 is linear), the
            # rounding point is not
            y = y + F.linear(rt((scale * h).to(x.dtype)), ex.w2.weight).float()
        sh = self.shared_experts
        h = clamped_swiglu(F.linear(xq, sh.w1.weight).float(), F.linear(xq, sh.w3.weight).float(), v.swiglu_limit)
        y = y + F.linear(rt(h.to(x.dtype)), sh.w2.weight).float()
        return y.reshape(x.shape)  # fp32, this rank's partial sum


# ------------------------------------------------------------------------------- block
class Block(nn.Module):
    """One layer: Engram (on its layers), then shifted mHC around the token mixer, then shifted mHC around the FFN.

    `all_reduce` is the world sum. The Engram table is row-split over the world, so its lookup is one rank's rows plus
    zeros and needs it at tp > 1; Engram refuses to build without one there."""

    def __init__(
        self,
        v: V41Spec,
        layer: int,
        tp: int = 1,
        rank: int = 0,
        all_reduce=None,
        moe_layout: tuple[list[tuple[int, int]], int, tuple[int, int]] | None = None,
        quantize: bool = True,
    ):
        """quantize: the released numerics (activation roundings, dsv41_quant); False: full precision."""
        super().__init__()
        from .dsv41_engram import Engram

        self.v, self.layer = v, layer
        hc, dim = v.hc_mult, v.dim
        if tp > 1 and all_reduce is None:
            raise ValueError(f"tp={tp}: a block's sublayer outputs are partial sums and need all_reduce")
        self.all_reduce = all_reduce if tp > 1 else None
        self.engram = (
            Engram(v, layer, tp, rank, all_reduce=all_reduce, quantize=quantize)
            if layer in tuple(v.engram_layer_ids)
            else None
        )
        self.attn = Attention(v, layer, tp, rank, quantize)
        self.attn.all_reduce = self.all_reduce
        if moe_layout is None and tp > 1:  # each rank holds its columns of the experts, as V41Decoder lays them out
            moe_layout = tp_moe_layout(v, tp, rank)
        self.ffn = MoE(v, *moe_layout, quantize=quantize) if moe_layout is not None else MoE(v, quantize=quantize)
        self.attn_norm = _Norm(dim, v.norm_eps)
        self.ffn_norm = _Norm(dim, v.norm_eps)
        mix = (2 + hc) * hc
        for b in ("attn", "ffn"):
            setattr(self, f"hc_{b}_fn", nn.Parameter(torch.zeros(mix, hc * dim)))
            setattr(self, f"hc_{b}_base", nn.Parameter(torch.zeros(mix)))
            setattr(self, f"hc_{b}_scale", nn.Parameter(torch.zeros(3)))

    def _mixes(self, h, fn, scale, base):
        """(pre logit, post, comb) from ONE projection of the RMS-normalised concatenated streams.

        The norm has no weight: it is a bare rsqrt over the flattened streams applied AFTER the projection
        (`linear(x) * rsqrt`), the reference's order. `pre` is returned as its pre-sigmoid logit, which is what the next
        sublayer consumes (the shift); it applies `pre_of` itself."""
        v = self.v
        x = h.flatten(-2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + v.norm_eps)
        mixes = F.linear(x, fn.float()) * rsqrt
        hc = v.hc_mult
        scale, base = scale.float(), base.float()
        post = hc_post(mixes, scale, base, hc)
        comb = hc_comb(mixes, scale, base, hc, v.hc_sinkhorn_iters, v.hc_eps)
        return hc_pre_logit(mixes, scale, base, hc), post, comb

    def pre_of(self, z):
        """`pre = sigmoid(z) + eps` of a carried logit."""
        return hc_pre_from_logit(z, self.v.hc_eps)

    def first_pre(self, h):
        """Layer 0's attention collapse weight: the one-hot [1, 0, .., 0] (the reference's make_identity_pre_mix)."""
        pre = torch.zeros(*h.shape[:-2], self.v.hc_mult, dtype=torch.float32, device=h.device)
        pre[..., 0] = 1.0
        return pre

    def _reduce(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """A sublayer's output: this rank's partial sum, reduced over the world in fp32 and cast after, as the
        reference's RowParallelLinear does."""
        x = x.float()
        if self.all_reduce is not None:
            x = self.all_reduce(x)
        return x.to(dtype)

    def forward(self, h, pre_z, step, caches, shared, ngram_ids=None, engram_rows: torch.Tensor | None = None):
        """`pre_z`: the PREVIOUS sublayer's pre logit (the mHC shift), None exactly at layer 0; both directions are
        checked, so neither a missing shift nor a stray one can be constructed. `engram_rows`: this layer's lookup,
        already all-reduced (`dsv41_engram.lookup_rows`), in place of the ids. Returns (streams, this layer's FFN pre
        logit) for the next layer."""
        if (pre_z is None) != (self.layer == 0):
            raise ValueError(f"layer {self.layer}: pre_z must be None exactly at layer 0 (the one-hot start)")
        if self.engram is not None:
            # BEFORE the first mHC step: the reference adds the n-gram value to the STREAMS, then the attention sublayer
            # collapses them. Applying it after the collapse type-checks and is wrong.
            if engram_rows is not None:
                h = self.engram.add_lookup(h, engram_rows)
            elif ngram_ids is None:
                raise ValueError(
                    f"layer {self.layer} has an Engram table and needs ngram_ids; "
                    "refusing to run without its contribution"
                )
            else:
                h = self.engram(h, ngram_ids)
        residual = h
        a_z, a_post, a_comb = self._mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        pre_mix = self.first_pre(h) if pre_z is None else self.pre_of(pre_z)
        x = self.attn_norm(hc_collapse(h, pre_mix))
        x = self._reduce(attention(self.attn, x, step, caches, shared), h.dtype)
        h = hc_expand(x, residual, a_post, a_comb)
        residual = h
        f_z, f_post, f_comb = self._mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(hc_collapse(h, self.pre_of(a_z)))  # THIS layer's attention pre, shifted
        x = self._reduce(self.ffn(x), h.dtype)
        h = hc_expand(x, residual, f_post, f_comb)
        return h, f_z  # for the NEXT layer's attention


# ------------------------------------------------------------------------------- model
def vocab_lookup(embed, tokens: torch.Tensor, start_t: torch.Tensor, rows: int, all_reduce) -> torch.Tensor:
    """A vocabulary-row-split table's lookup: `embed` is an nn.Embedding of this rank's `rows` rows from `start_t`, a
    buffer (a Python int would give every rank its own graph). At tp > 1 ids off this rank read row 0 and are zeroed
    (the index is clamped BEFORE the gather, so it is never negative or past the table), and the all-reduce sums one
    real row per token: the reference's ParallelEmbedding."""
    if all_reduce is None:
        return embed(tokens)
    local = tokens - start_t
    off = (local < 0) | (local >= rows)
    e = embed(torch.where(off, torch.zeros_like(local), local))
    return all_reduce(torch.where(off.unsqueeze(-1), torch.zeros_like(e), e))


def vocab_logits(
    weight: torch.Tensor, x: torch.Tensor, start_t: torch.Tensor, rows: int, vocab: int, all_reduce
) -> torch.Tensor:
    """Logits over a vocabulary-row-split head `weight` [rows, d]: this rank's columns, zero-padded to the full
    vocabulary and all-reduced, in fp32 from the head's own dtype (fp32 in the reference) whatever the activations'
    dtype.

    The shard is placed by a select over the shards, not by an index copy into zeros: each column is then its owner's
    value plus exact zeros, and the shard is found by comparing `start_t` with `shard * rows` rather than by dividing.
    A non-finite logit stays in its own column: the other shards' columns of its row are exact zeros."""
    y = F.linear(x.to(weight.dtype).float(), weight.float())
    if all_reduce is None:
        return y
    n = -(-vocab // rows)  # shards
    mine = (torch.arange(n, device=y.device) * rows == start_t).view(n, 1)  # [n, 1]: this rank's shard
    # a select, not a multiply by a 0 / 1 mask: 0 * inf is NaN, and one non-finite local logit would turn the other
    # ranks' columns of its row to NaN in the sum
    full = torch.where(mine, y.unsqueeze(-2), torch.zeros_like(y).unsqueeze(-2)).reshape(*y.shape[:-1], n * rows)
    return all_reduce(full)[..., :vocab]


class V41Decoder(nn.Module):
    """The layer stack under the reference's names."""

    def __init__(
        self,
        v: V41Spec,
        tp: int = 1,
        rank: int = 0,
        all_reduce=None,
        moe_layout: tuple[list[tuple[int, int]], int, tuple[int, int]] | None = None,
        quantize: bool = True,
    ):
        """tp / rank: the world. all_reduce: the world sum, required at tp > 1. moe_layout: `(slots, width, shared)` of
        `MoE`, how this rank holds the experts; by default (tp > 1) every expert's columns [rank * I / tp, (rank + 1) *
        I / tp) and the shared expert's the same. quantize: the released model's numerics, the activation roundings of
        dsv41_quant (the default); False computes in full precision."""
        super().__init__()
        if tp > 1 and all_reduce is None:
            raise ValueError(f"tp={tp}: the decoder needs the world all_reduce (sublayer outputs are partial sums)")
        self.v, self.tp, self.rank = v, tp, rank
        self.all_reduce = all_reduce if tp > 1 else None
        n = v.n_layers
        self.kv_sources, self.index_sources, self.kv_source, self.index_owner = source_maps(v)
        if v.vocab_size % tp:
            raise ValueError(f"tp={tp} does not divide vocab_size={v.vocab_size}")
        self.vocab_rows = v.vocab_size // tp
        self.vocab_start = rank * self.vocab_rows
        self.embed = nn.Embedding(self.vocab_rows, v.dim)
        if moe_layout is None and tp > 1:
            moe_layout = tp_moe_layout(v, tp, rank)
        self.layers = nn.ModuleList([Block(v, i, tp, rank, all_reduce, moe_layout, quantize) for i in range(n)])
        self.engram_layers = tuple(i for i in range(n) if self.layers[i].engram is not None)
        self.norm = _Norm(v.dim, v.norm_eps)
        self.head = _lin(v.dim, self.vocab_rows)
        self.reset_rank_buffers()

    def reset_rank_buffers(self, device=None) -> None:
        """This rank's vocabulary offset as a BUFFER, never a Python int in the forward: a per-rank constant would give
        every rank its own graph."""
        start = torch.tensor([self.vocab_start], dtype=torch.int64, device="cpu")
        self.register_buffer("vocab_start_t", start.to(device or "cpu"), persistent=False)

    def reset_buffers(self, device=None) -> None:
        """Every non-persistent buffer rebuilt on the CPU and moved to `device`: after a meta build and `to_empty`,
        which leaves them uninitialised (rotary tables, expert slot ids, Engram byte tables)."""
        self.reset_rank_buffers(device)
        for blk in self.layers:
            blk.attn.reset_buffers(device)
            blk.ffn.reset_buffers(device)
            if blk.engram is not None:
                blk.engram.embed.reset_buffers(device)

    def caches(self, n: int, max_seq: int) -> A.FlatCaches:
        """Flat caches, one row per position, for n requests."""
        return A.FlatCaches(n, max_seq, self.v.head_dim, self.v.index_head_dim, range(self.v.n_layers), self.kv_sources)

    def paged_caches(self, n: int, page_size: int, num_pages: int, reserve: int | None = None) -> A.PagedCaches:
        """Paged caches for n requests. `reserve` pre-allocates pages for positions [0, reserve) in every group, as a
        scheduler does before a forward; without it the first read of a group sees a zero-width block table."""
        c = A.PagedCaches(
            n,
            page_size,
            num_pages,
            self.v.head_dim,
            self.v.index_head_dim,
            range(self.v.n_layers),
            self.kv_sources,
        )
        if reserve:
            c.reserve_all(reserve)
        return c

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return vocab_lookup(self.embed, tokens, self.vocab_start_t, self.vocab_rows, self.all_reduce)

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        return vocab_logits(
            self.head.weight, x, self.vocab_start_t, self.vocab_rows, self.v.vocab_size, self.all_reduce
        )

    def forward(
        self, tokens: torch.Tensor, step: A.Step, caches: A.Caches, ngram_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """fp32 logits [n, T, vocab] of every position. tokens / step: every row of the call. `ngram_ids` [n, T, width]
        (or [n * T, width]): the host's Engram ids (`dsv41_engram.EngramHostIds.rows`), required when the model has
        Engram layers, for ALL rows (the table is split over the world)."""
        v = self.v
        if self.engram_layers:
            if ngram_ids is None:
                raise ValueError(f"Engram layers {self.engram_layers} need ngram_ids")
            ngram_ids = ngram_ids.reshape(step.n, step.T, -1)
        h = self._embed(tokens)
        # The streams are [n, T, hc, dim] and EVERY stream starts as a copy of the embedding (the reference's
        # `h.unsqueeze(2).repeat(1, 1, hc_mult, 1)`), not stream 0 with the rest zero. A one-hot pre_mix gives the same
        # layer-0 attention input either way, but the residual differs, `comb` mixes it at once, and `_mixes` reads all
        # the streams flattened, so the stacks would diverge from layer 0 on.
        h = h.unsqueeze(-2).expand(-1, -1, v.hc_mult, -1).contiguous()
        pre_z = None  # layer 0 starts from the one-hot (Block.first_pre)
        shared = {"fresh": {}, "kv_source": self.kv_source, "index_owner": self.index_owner}
        for blk in self.layers:
            h, pre_z = blk(h, pre_z, step, caches, shared, ngram_ids)
        h = hc_collapse(h, self.layers[-1].pre_of(pre_z))  # the final collapse uses the LAST ffn's pre
        return self._logits(self.norm(h))
