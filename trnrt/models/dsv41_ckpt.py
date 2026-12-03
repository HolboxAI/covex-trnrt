"""DeepSeek-V4.1-Flash checkpoint reader: each rank's tensors, under DeepSeek's reference names.

The released checkpoint (https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash, 48 safetensors files, 96,085 tensors)
does not use transformers names. It uses the names of DeepSeek's reference code (`inference/model.py`; `inference/
convert.py` maps an HF-style export onto them), with no `model.` prefix: `embed.weight`,
`layers.{i}.attn.wq_a.weight`, `layers.{i}.ffn.experts.{e}.w1.weight`, `layers.{i}.hc_attn_fn`, `head.weight`. Its
quantization scales are `.scale` tensors in float8_e8m0fnu (powers of two) over 32 x 32 blocks, where
models/loader.py's `_Checkpoint.linear` looks for `.weight_scale_inv` over 128 x 128 blocks and would hand these FP8
bytes back as if they were unquantized values. Hence this separate reader. Every tensor it returns carries the
reference's name; the model maps those names onto its own parameters.

How each stored tensor is read (dtypes and shapes checked against every header of the release in
tests/test_dsv41_ckpt.py):

==========================  =========================================  ==============================
tensors                     stored                                     returned
==========================  =========================================  ==============================
attention wq_a wq_b wkv     F8_E4M3 [N, K] + `.scale` F8_E8M0          bf16, dequantized (exact)
wo_a wo_b, indexer.wq_b,    [ceil(N/32), ceil(K/32)]
shared_experts.w1/w2/w3,
engram.wkv
routed experts w1 w2 w3     MXFP4: I8 [N, K/2], two e2m1 codes per     `experts_fp8`: FP8 e4m3 with a
                            byte, LOW nibble first, + `.scale` F8_E8M0  power-of-two fp32 scale per
                            [N, K/32]                                   output channel (exact)
engram.embed                F8_E4M3 [rows, 256] + `.scale` [rows, 8]    `engram_rows`: raw uint8 rows
head.weight, ratio>1        BF16                                        fp32 (the reference's dtype)
compressor.wkv / wgate
everything else             BF16 / F32                                  as stored
vision.*, aligner.*,        --                                          dropped (outside the text model)
image_*, ffn.gate.bias_vl
mtp.*                       --                                          dropped (the draft stages)
==========================  =========================================  ==============================

Both dequantizations are exact: an e4m3 value (3 mantissa bits) or an e2m1 value (1 bit) times a power of two fits
bf16 (7 bits) while its exponent stays in bf16's range; a non-finite result raises rather than passing on.

**Interface** (all per rank; `RankLayout` says where the rank sits):

* `V41Checkpoint(path)`: lazy. It opens a shard on first use and memory-maps it; a returned tensor is a copy of just
  the bytes it covers, never a whole shard. Every stored name is classified up front (`build_plan`): an unknown name,
  a quantized weight without its scale, an orphan scale, a stored dtype other than expected, or a tensor the config
  implies that the checkpoint lacks, all raise.
* `get(name, dtype=None, rows=None, cols=None)`: one tensor, dequantized; `rows` / `cols` read only the 32 x 32
  blocks covering that sub-block.
* `shard(name, layout)`: this rank's part of `name` under the layout (below).
* `experts_fp8(layer, layout)`: the layer's routed experts on this rank, refit to FP8 (`ExpertShard`).
* `engram_rows(layer, layout)`: this rank's rows of an Engram table, raw bytes (`EngramRows`).
* `tensors(layout, layer=None)`: every other tensor of one layer (or the top level), sharded.
* `rank_nbytes(layout)`: bytes per rank by family, from the headers alone.

A compile farm shape directory (config.json plus the headers file `trnrt.compile.capture.HEADERS`, no weights) is read
as a checkpoint of zeros with the real names, dtypes and shapes, so the capture builds the shapes of the real run.

**Layout** (`RankLayout`): `tp` ranks, attention either on all of them or in `dp_attention` groups of
`attn_tp = tp / dp_attention` consecutive ranks (rank r is attention rank r % attn_tp of group r // attn_tp). The
tests pin a 64-rank layout, DP attention 8 x attention TP 8.

* World TP (all `tp` ranks): `embed` / `head` vocabulary rows; shared expert w1 / w3 rows and w2 columns; routed
  experts; Engram table rows (ceil, the last rank padded).
* Attention TP (`attn_tp` ranks, every DP group holding the same): `wq_b` rows and `attn_sink` by head
  (n_heads / attn_tp each); `wo_a` (block-diagonal over o_groups) rows by o_group, and `wo_b` columns by o_group. Past
  o_groups attention ranks a rank holds its heads' columns of one group, located by `AttnPart.g0` / `head_in_group`.
* Replicated: `wq_a`, `wkv`, the norms, compressor and indexer, router, mHC, Engram `wkv` / `q_weight` / `k_weight`.
"""

from __future__ import annotations

import json
import math
import mmap
import re
import struct
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from .dsv41_mxfp4 import (
    E8M0_ONE,
    FP8_BLOCK,
    FP8_MAX,
    MX_BLOCK,
    dequant_mxfp4,
    e8m0_values,
    quant_from_hf,
    refit_fp8,
    unpack_e2m1,
)

INDEX_FILE = "model.safetensors.index.json"

_ST = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.float8_e8m0fnu,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I32": torch.int32,
    "I64": torch.int64,
}
# What a quantized weight is stored as: returning one of these for a `.scale`-bearing name is the bug this reader
# exists to prevent.
_RAW = (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.int8, torch.uint8)


# ----------------------------------------------------------------------------------------- geometry
# config.json key (under text_config) -> field; the spelling of the released config.
_HF_KEYS = {
    "vocab_size": "vocab_size",
    "hidden_size": "dim",
    "num_hidden_layers": "n_layers",
    "num_attention_heads": "n_heads",
    "head_dim": "head_dim",
    "o_groups": "o_groups",
    "o_lora_rank": "o_lora_rank",
    "n_routed_experts": "n_routed_experts",
    "moe_intermediate_size": "moe_inter_dim",
    "n_shared_experts": "n_shared_experts",
    "compress_ratios": "compress_ratios",
    "kv_source_layer_ids": "kv_source_layers",
    "index_source_layer_ids": "index_source_layers",
    "engram_layer_ids": "engram_layer_ids",
    "engram_num_embeddings": "engram_num_embeddings",
    "engram_head_dim": "engram_head_dim",
}


@dataclass(frozen=True)
class V41Geometry:
    """The config values the reader needs, in DeepSeek's reference spelling. No defaults: a defaulted value that
    happens to equal the released one would hide an unread key."""

    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    head_dim: int
    o_groups: int
    o_lora_rank: int
    n_routed_experts: int
    moe_inter_dim: int
    n_shared_experts: int
    compress_ratios: tuple[int, ...]  # one per layer, then one per draft stage (not read)
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    engram_layer_ids: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_head_dim: int

    @classmethod
    def from_hf(cls, config: dict) -> V41Geometry:
        """From the checkpoint's config.json (the top level with `text_config`, or the text config itself). Refuses a
        quantization other than 32 x 32 FP8 blocks with MXFP4 experts (`quant_from_hf`)."""
        text = config.get("text_config") or config
        out = {}
        for key, field in _HF_KEYS.items():
            v = text.get(key)
            if v is None:
                raise ValueError(f"DeepSeek-V4.1 config is missing {key!r}")
            out[field] = tuple(v) if isinstance(v, list) else v
        quant_from_hf(config)
        geom = cls(**out)
        if geom.n_shared_experts != 1:
            raise NotImplementedError(f"n_shared_experts={geom.n_shared_experts}; the checkpoint format has one")
        if len(geom.compress_ratios) < geom.n_layers:
            raise ValueError(f"compress_ratios has {len(geom.compress_ratios)} entries for {geom.n_layers} layers")
        if len(geom.engram_layer_ids) != len(geom.engram_num_embeddings):
            raise ValueError("engram_layer_ids and engram_num_embeddings differ in length")
        return geom

    def ratio(self, layer: int) -> int:
        return self.compress_ratios[layer]


# ------------------------------------------------------------------------------------------- layout
@dataclass(frozen=True)
class RankLayout:
    """Where one rank sits.

    tp: ranks in the engine (the world); routed experts, shared expert, vocabulary and Engram rows split over all of
    them. dp_attention: DP-attention groups; the attention TP is then tp / dp_attention and rank r is attention rank
    r % attn_tp (consecutive ranks form a group). attn_tp may also be given without DP attention (attention-TP groups
    inside one engine); weights depend only on it.
    experts: "tp" gives each rank columns [rank * I / tp, (rank + 1) * I / tp) of every expert's intermediate
    dimension I; "slice_major" cuts each expert's intermediate dimension into I / expert_slice slices and sends global
    slice g = (I / expert_slice) * e + s to rank g % tp, so at the released I = 2,304 and tp = 64 every rank holds 216
    slices of 64 columns, at most one per expert. With fewer ranks than slices per expert an expert has several slots
    on a rank (`max_slots_per_expert`).
    """

    tp: int
    rank: int
    dp_attention: int = 1
    attn_tp: int | None = None
    experts: str = "tp"
    expert_slice: int = 64

    def __post_init__(self):
        if self.tp < 1 or not 0 <= self.rank < self.tp:
            raise ValueError(f"rank {self.rank} not in [0, {self.tp})")
        if self.dp_attention < 1 or self.tp % self.dp_attention:
            raise ValueError(f"dp_attention={self.dp_attention} does not divide tp={self.tp}")
        atp = self.tp // self.dp_attention
        if self.dp_attention > 1 and self.attn_tp not in (None, atp):
            raise ValueError(f"dp_attention={self.dp_attention} at tp={self.tp} is attention TP {atp}, not {self.attn_tp}")
        if self.attn_tp is not None:
            atp = self.attn_tp
        if atp < 1 or self.tp % atp:
            raise ValueError(f"attn_tp={atp} does not divide tp={self.tp}")
        object.__setattr__(self, "attn_tp", atp)
        if self.experts not in ("tp", "slice_major"):
            raise ValueError(f"experts={self.experts!r}: 'tp' or 'slice_major'")

    @classmethod
    def plan(cls, rank: int, experts: str = "tp") -> RankLayout:
        """The 64-rank layout the tests pin: tp=64, DP attention 8 x attention TP 8."""
        return cls(tp=64, rank=rank, dp_attention=8, experts=experts)

    @property
    def attn_rank(self) -> int:
        return self.rank % self.attn_tp

    def attention(self, geom: V41Geometry) -> AttnPart:
        """This rank's heads and o_group coordinates (g0, head_in_group): `attention_part`."""
        return attention_part(geom, self)

    @property
    def dp_group(self) -> int:
        return self.rank // self.attn_tp


def _div(n: int, d: int, what: str) -> int:
    if d < 1 or n % d:
        raise ValueError(f"{what}: {n} does not divide by {d}")
    return n // d


def _even(n: int, parts: int, idx: int, what: str) -> tuple[int, int]:
    k = _div(n, parts, what)
    return idx * k, (idx + 1) * k


@dataclass(frozen=True)
class AttnPart:
    """This rank's share of one attention layer.

    Heads [h0, h0 + n_heads). The output projection is a two-stage low-rank map: `wo_a` is block-diagonal over
    o_groups (stored [o_groups * o_lora_rank, heads_per_group * head_dim]; group g's rows project only group g's
    heads, the reference's einsum("bsgd,grd->bsgr") over wo_a.view(G, R, -1)), then `wo_b` [dim, o_groups *
    o_lora_rank]. The rank owns o_groups [g0, g0 + n_groups). When attn_tp > o_groups it owns only part of group g0: its
    `group_heads` heads start at head `head_in_group` inside the group, so it holds wo_a's rows of g0 and the columns
    [head_in_group * head_dim, (head_in_group + group_heads) * head_dim), plus g0's wo_b columns, and the attention
    all-reduce sums the partial projections (wo_b is linear). Neither g0 nor head_in_group is visible in the shard
    shapes: a rank that is head 1 of a group and one that is head 0 hold the same shapes and different weights."""

    h0: int
    n_heads: int
    g0: int
    n_groups: int
    group_heads: int
    head_in_group: int


def attention_part(geom: V41Geometry, layout: RankLayout) -> AttnPart:
    h0, h1 = _even(geom.n_heads, layout.attn_tp, layout.attn_rank, "n_heads")
    n = h1 - h0
    per_group = _div(geom.n_heads, geom.o_groups, "n_heads per o_group")
    if n >= per_group:
        n_groups, group_heads = _div(n, per_group, "local heads per o_group"), per_group
    else:
        _div(per_group, n, "o_group heads per rank")
        n_groups, group_heads = 1, n
    return AttnPart(h0, n, h0 // per_group, n_groups, group_heads, h0 % per_group)


# ----------------------------------------------------------------------------------------------- plan
KEEP, TO_FP32, DEQUANT_FP8, EXPERT_MXFP4, ENGRAM_TABLE, SCALE, DROP = (
    "keep",
    "to_fp32",
    "dequant_fp8",
    "expert_mxfp4",
    "engram_table",
    "scale",
    "drop",
)
_EMITTED = (KEEP, TO_FP32, DEQUANT_FP8, EXPERT_MXFP4, ENGRAM_TABLE)
_PAIRED = (DEQUANT_FP8, EXPERT_MXFP4, ENGRAM_TABLE)  # a weight that consumes its `.scale`

_L = r"layers\.(?P<layer>\d+)\."
_COMPRESSOR = "compressor"  # to_fp32 above ratio 1 (the reference pools in fp32), keep at ratio 1
# (pattern, stored dtype, action, which layers may have it)
_RULES: list[tuple[re.Pattern, str, str, str | None]] = [
    (re.compile(p), d, a, r)
    for p, d, a, r in [
        (r"embed\.weight", "BF16", KEEP, None),
        (r"head\.weight", "BF16", TO_FP32, None),
        (r"norm\.weight", "BF16", KEEP, None),
        (_L + r"(attn_norm|ffn_norm)\.weight", "BF16", KEEP, None),
        (_L + r"hc_(attn|ffn)_(fn|base|scale)", "F32", KEEP, None),
        (_L + r"attn\.attn_sink", "F32", KEEP, None),
        (_L + r"attn\.(q_norm|kv_norm)\.weight", "BF16", KEEP, None),
        (_L + r"attn\.(wq_a|wq_b|wkv|wo_a|wo_b)\.weight", "F8_E4M3", DEQUANT_FP8, None),
        (_L + r"attn\.compressor\.norm\.weight", "BF16", KEEP, "kv_source"),
        (_L + r"attn\.compressor\.wkv\.weight", "BF16", _COMPRESSOR, "kv_source"),
        (_L + r"attn\.compressor\.wgate\.weight", "BF16", _COMPRESSOR, "pooling"),
        (_L + r"attn\.indexer\.wq_b\.weight", "F8_E4M3", DEQUANT_FP8, "index_source"),
        (_L + r"attn\.indexer\.weights_proj\.weight", "BF16", KEEP, "index_source"),
        (_L + r"attn\.indexer\.(wk|k_norm)\.weight", "BF16", KEEP, "index_key_owner"),
        (_L + r"engram\.embed\.weight", "F8_E4M3", ENGRAM_TABLE, "engram"),
        (_L + r"engram\.(q_weight|k_weight)", "BF16", KEEP, "engram"),
        (_L + r"engram\.wkv\.weight", "F8_E4M3", DEQUANT_FP8, "engram"),
        (_L + r"ffn\.gate\.weight", "BF16", KEEP, None),
        (_L + r"ffn\.gate\.bias", "F32", KEEP, None),
        (_L + r"ffn\.shared_experts\.(w1|w2|w3)\.weight", "F8_E4M3", DEQUANT_FP8, None),
        (_L + r"ffn\.experts\.(?P<expert>\d+)\.(w1|w2|w3)\.weight", "I8", EXPERT_MXFP4, None),
    ]
]
_DROPS: list[tuple[re.Pattern, str]] = [
    (re.compile(p), why)
    for p, why in [
        (r"vision\..+", "vision tower: text-only scope"),
        (r"aligner\..+", "vision-to-text aligner: text-only scope"),
        (r"image_(start|end|newline)", "image span delimiters: text-only scope"),
        (_L + r"ffn\.gate\.bias_vl", "routing bias for image-span tokens: text-only scope"),
        (r"mtp\..+", "draft stages (speculative decoding): not loaded"),
    ]
]
_STRUCTURE = {
    "kv_source": lambda g, i: i in g.kv_source_layers,
    "pooling": lambda g, i: i in g.kv_source_layers and g.ratio(i) > 1,
    "index_source": lambda g, i: i in g.index_source_layers,
    "index_key_owner": lambda g, i: i in g.index_source_layers and i in g.kv_source_layers,
    "engram": lambda g, i: i in g.engram_layer_ids,
}


@dataclass(frozen=True)
class Entry:
    """What happens to one stored tensor."""

    name: str
    action: str
    stored_dtype: str  # safetensors dtype string the rule expects
    scale: str | None = None  # the `.scale` a paired weight consumes
    reason: str = ""  # for drops

    @property
    def dtype(self) -> torch.dtype | None:
        """The reference's dtype for this tensor: what `get` returns unless told otherwise."""
        if self.action in (DEQUANT_FP8, EXPERT_MXFP4):
            return torch.bfloat16
        if self.action == TO_FP32:
            return torch.float32
        if self.action in (KEEP, ENGRAM_TABLE):
            return _ST[self.stored_dtype]
        return None


def classify(name: str, geom: V41Geometry) -> Entry:
    """One stored name -> its Entry (scale pairing is `build_plan`'s). Raises on an unknown name."""
    for pattern, why in _DROPS:
        if pattern.fullmatch(name):
            return Entry(name, DROP, "", reason=why)
    for pattern, dtype, action, need in _RULES:
        m = pattern.fullmatch(name)
        if not m:
            continue
        g = m.groupdict()
        if g.get("layer") is not None:
            i = int(g["layer"])
            if i >= geom.n_layers:
                raise ValueError(f"{name}: layer {i} >= n_layers {geom.n_layers}")
            if need and not _STRUCTURE[need](geom, i):
                raise ValueError(f"{name}: the config says layer {i} has no {need} component")
            if action == _COMPRESSOR:
                action = TO_FP32 if geom.ratio(i) > 1 else KEEP
        if g.get("expert") is not None and int(g["expert"]) >= geom.n_routed_experts:
            raise ValueError(f"{name}: expert >= n_routed_experts {geom.n_routed_experts}")
        return Entry(name, action, dtype)
    if name.endswith(".scale"):
        return Entry(name, SCALE, "F8_E8M0")
    raise ValueError(f"unrecognised DeepSeek-V4.1 tensor {name!r}")


def expected_names(geom: V41Geometry) -> set[str]:
    """Every tensor the text model needs (scales excluded), from the config alone."""
    out = {"embed.weight", "head.weight", "norm.weight"}
    for i in range(geom.n_layers):
        p = f"layers.{i}."
        out |= {
            p + n
            for n in (
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn.attn_sink",
                "attn.q_norm.weight",
                "attn.kv_norm.weight",
                "ffn.gate.weight",
                "ffn.gate.bias",
            )
        }
        out |= {f"{p}hc_{s}_{k}" for s in ("attn", "ffn") for k in ("fn", "base", "scale")}
        out |= {f"{p}attn.{w}.weight" for w in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")}
        out |= {f"{p}ffn.shared_experts.{w}.weight" for w in ("w1", "w2", "w3")}
        out |= {f"{p}ffn.experts.{e}.{w}.weight" for e in range(geom.n_routed_experts) for w in ("w1", "w2", "w3")}
        if i in geom.kv_source_layers:
            out |= {p + "attn.compressor.norm.weight", p + "attn.compressor.wkv.weight"}
            if geom.ratio(i) > 1:
                out.add(p + "attn.compressor.wgate.weight")
        if i in geom.index_source_layers:
            out |= {p + "attn.indexer.wq_b.weight", p + "attn.indexer.weights_proj.weight"}
            if i in geom.kv_source_layers:
                out |= {p + "attn.indexer.wk.weight", p + "attn.indexer.k_norm.weight"}
        if i in geom.engram_layer_ids:
            out |= {p + n for n in ("engram.embed.weight", "engram.q_weight", "engram.k_weight", "engram.wkv.weight")}
    return out


class WeightPlan:
    """Every stored name, assigned exactly one Entry."""

    def __init__(self, entries: dict[str, Entry]):
        self.entries = entries

    def entry(self, name: str) -> Entry:
        e = self.entries.get(name)
        if e is None:
            raise KeyError(f"{name!r} is not in the checkpoint")
        if e.action == DROP:
            raise KeyError(f"{name!r} is dropped: {e.reason}")
        if e.action == SCALE:
            raise KeyError(f"{name!r} is a scale; it is applied when its weight is read")
        return e

    def emitted(self) -> list[Entry]:
        return [e for e in self.entries.values() if e.action in _EMITTED]

    def counts(self) -> Counter:
        return Counter(e.action for e in self.entries.values())

    def drop_reasons(self) -> Counter:
        return Counter(e.reason for e in self.entries.values() if e.action == DROP)


def build_plan(names: Iterable[str], geom: V41Geometry, dtypes: Mapping[str, str] | None = None) -> WeightPlan:
    """Classify every stored name and pair each quantized weight with its `.scale`.

    Raises on an unknown name, a duplicate, a quantized weight without its scale, a scale nothing consumes, a tensor
    `expected_names` needs that is absent, and, given `dtypes` (stored dtype strings from the headers), a stored dtype
    other than the rule's.
    """
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate tensor names in the checkpoint index")
    entries = {n: classify(n, geom) for n in names}
    consumed = set()
    for n, e in list(entries.items()):
        if e.action not in _PAIRED:
            continue
        s = n.removesuffix(".weight") + ".scale"
        if s not in entries:
            raise ValueError(f"{n} is quantized but {s} is missing")
        if entries[s].action != SCALE:
            raise ValueError(f"{s} is claimed by {n} but classified {entries[s].action}")
        consumed.add(s)
        entries[n] = Entry(n, e.action, e.stored_dtype, scale=s)
    orphans = sorted(n for n, e in entries.items() if e.action == SCALE and n not in consumed)
    if orphans:
        raise ValueError(f"{len(orphans)} scales with no quantized weight, e.g. {orphans[:3]}")
    missing = sorted(expected_names(geom) - {e.name for e in entries.values() if e.action in _EMITTED})
    if missing:
        raise ValueError(f"{len(missing)} tensors the config implies are not in the checkpoint, e.g. {missing[:3]}")
    if dtypes is not None:
        bad = [
            (n, dtypes.get(n), e.stored_dtype)
            for n, e in entries.items()
            if e.action != DROP and n in dtypes and dtypes[n] != e.stored_dtype
        ]
        if bad:
            raise ValueError(f"{len(bad)} tensors stored in an unexpected dtype (name, stored, expected): {bad[:3]}")
    return WeightPlan(entries)


# ----------------------------------------------------------------------------------- shard rules
_VOCAB = re.compile(r"(embed|head)\.weight")
_WQ_B = re.compile(_L + r"attn\.wq_b\.weight")
_SINK = re.compile(_L + r"attn\.attn_sink")
_WO_A = re.compile(_L + r"attn\.wo_a\.weight")
_WO_B = re.compile(_L + r"attn\.wo_b\.weight")
_SHARED = re.compile(_L + r"ffn\.shared_experts\.(?P<w>w1|w2|w3)\.weight")

Span = tuple[int, int]


def shard_span(
    name: str, shape: tuple[int, ...], geom: V41Geometry, layout: RankLayout
) -> tuple[Span | None, Span | None] | None:
    """(rows, cols) of `name` this rank holds, None for a replicated tensor. Routed experts and the Engram table are
    not cut here: `experts_fp8` / `engram_rows`."""
    if _VOCAB.fullmatch(name):
        return _even(shape[0], layout.tp, layout.rank, f"{name} vocab"), None
    if m := _SHARED.fullmatch(name):
        span = _even(geom.moe_inter_dim, layout.tp, layout.rank, "shared expert moe_inter_dim")
        return (None, span) if m["w"] == "w2" else (span, None)
    if _WQ_B.fullmatch(name) or _SINK.fullmatch(name) or _WO_A.fullmatch(name) or _WO_B.fullmatch(name):
        a = attention_part(geom, layout)
        R, Dh = geom.o_lora_rank, geom.head_dim
        if _WQ_B.fullmatch(name):
            return (a.h0 * Dh, (a.h0 + a.n_heads) * Dh), None
        if _SINK.fullmatch(name):
            return (a.h0, a.h0 + a.n_heads), None
        groups = (a.g0 * R, (a.g0 + a.n_groups) * R)
        if _WO_B.fullmatch(name):
            return None, groups
        cols = None if a.group_heads * Dh == shape[1] else (a.head_in_group * Dh, (a.head_in_group + a.group_heads) * Dh)
        return groups, cols
    return None


def _check_shape(name: str, shape: tuple[int, ...], geom: V41Geometry) -> None:
    """The shapes the shard rules depend on, against the config (a wrong config must not cut silently)."""
    H, Dh, G, R, D = geom.n_heads, geom.head_dim, geom.o_groups, geom.o_lora_rank, geom.dim
    want: tuple[int | None, ...] | None = None
    if _VOCAB.fullmatch(name):
        want = (geom.vocab_size, D)
    elif _WQ_B.fullmatch(name):
        want = (H * Dh, None)
    elif _SINK.fullmatch(name):
        want = (H,)
    elif _WO_A.fullmatch(name):
        want = (G * R, H * Dh // G)
    elif _WO_B.fullmatch(name):
        want = (D, G * R)
    elif m := _SHARED.fullmatch(name):
        want = (D, geom.moe_inter_dim) if m["w"] == "w2" else (geom.moe_inter_dim, D)
    if want is not None and (len(want) != len(shape) or any(w not in (None, s) for w, s in zip(want, shape))):
        raise ValueError(f"{name}: stored shape {tuple(shape)} does not match the config ({want})")


# -------------------------------------------------------------------------------------- dequant
def _out_dtype(e: Entry, dtype: torch.dtype | None) -> torch.dtype:
    """`dtype`, or the reference's. The reference's fp32 tensors (head, ratio>1 compressor, attn_sink, ffn.gate.bias,
    hc_*) are never downcast: asking for that raises."""
    if dtype is None:
        assert e.dtype is not None
        return e.dtype
    if e.dtype == torch.float32 and dtype != torch.float32:
        raise ValueError(f"{e.name} is fp32 in the reference; refusing to return it as {dtype}")
    return dtype


def _check_finite(name: str, t: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name}: non-finite values after dequantization (NaN code or e8m0 255 scale)")
    return t


def dequant_fp8(w: torch.Tensor, scale: torch.Tensor, name: str = "", row0: int = 0, col0: int = 0) -> torch.Tensor:
    """FP8 e4m3 `w` with e8m0 block scales -> fp32. `w` is a sub-block starting at (row0, col0) of the stored weight;
    `scale` covers it, starting at block (row0 // 32, col0 // 32)."""
    n, k = w.shape
    rb = (torch.arange(row0, row0 + n) // FP8_BLOCK) - row0 // FP8_BLOCK
    cb = (torch.arange(col0, col0 + k) // FP8_BLOCK) - col0 // FP8_BLOCK
    s = e8m0_values(scale)
    if row0 % FP8_BLOCK == 0 and col0 % FP8_BLOCK == 0 and n % FP8_BLOCK == 0 and k % FP8_BLOCK == 0:
        out = w.float().view(n // FP8_BLOCK, FP8_BLOCK, k // FP8_BLOCK, FP8_BLOCK)
        out.mul_(s[: n // FP8_BLOCK, : k // FP8_BLOCK, None].unsqueeze(1))
        out = out.view(n, k)
    else:
        out = w.float().mul_(s[rb][:, cb])
    return _check_finite(name, out)


# ------------------------------------------------------------------------------------- results
@dataclass
class ExpertShard:
    """One layer's routed experts on one rank. Slot j holds expert `expert_ids[j]`'s intermediate columns
    [col_start[j], col_start[j] + width): w1 / w3 rows and w2 columns, in DeepSeek's orientation.

    w1, w3: float8_e4m3fn [n, width, dim]; w1_scale, w3_scale: fp32 [n, width, 1] (per row)
    w2:     float8_e4m3fn [n, dim, width]; w2_scale: fp32 [n, dim, 1] (per output row, from this rank's columns only,
            so it differs per rank)
    The FP8 format of models/quant.py (`w` [N, K], `scale` [N, K / bk]) with bk = K, so quant.dequant(w[j], scale[j],
    dtype) is the exact value. Every scale is a power of two.
    """

    layer: int
    w1: torch.Tensor
    w1_scale: torch.Tensor
    w3: torch.Tensor
    w3_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    expert_ids: torch.Tensor  # [n] int64
    col_start: torch.Tensor  # [n] int64
    width: int

    def slot_of(self, n_experts: int) -> torch.Tensor:
        """[n_experts] int64: each expert's local slot, -1 when this rank holds none of it. The routing remap for
        slice-major experts; it must reach the graph as a per-rank tensor, not a constant."""
        out = torch.full((n_experts,), -1, dtype=torch.int64)
        for j, e in enumerate(self.expert_ids.tolist()):
            if out[e] >= 0:
                raise ValueError(f"expert {e} has more than one slot on this rank")
            out[e] = j
        return out

    def dedupe_layout(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The slots in the fp32 128 x 128 block-scale form kernels/moe_dedupe takes (`supports`, `pack`):

        w_gu   fp8  [n, 2 width, H]       w1 rows (gate) then w3 rows (up), fused as gate_up
        s_gu   fp32 [n, 2 width, H / 128] each row's one scale broadcast over the H / 128 input blocks
        w_down fp8  [n, width, H]         w2 transposed: the intermediate dimension first
        s_down fp32 [n, 1, H]             one scale per output column

        The broadcast is exact, not a requantization: a per-row scale is constant along H, so every 128-wide block of
        a row carries the value it already had. The per-row form ([n, 2 width, 1]) does not satisfy `supports`."""
        H = self.w1.shape[-1]
        if H % 128:
            raise ValueError(f"hidden {H} is not a multiple of the 128-wide scale block")
        w_gu = torch.cat([self.w1, self.w3], dim=1)
        s_gu = torch.cat([self.w1_scale, self.w3_scale], dim=1).expand(-1, -1, H // 128).contiguous()
        w_down = self.w2.transpose(1, 2).contiguous()
        s_down = self.w2_scale.transpose(1, 2).contiguous()
        return w_gu, s_gu, w_down, s_down

    def named(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Reference names -> (fp8, scale), one entry per slot (contiguous TP only: one slot per expert)."""
        if len(set(self.expert_ids.tolist())) != len(self.expert_ids):
            raise ValueError("an expert has several slots; use the stacked tensors")
        p = f"layers.{self.layer}.ffn.experts."
        out = {}
        for j, e in enumerate(self.expert_ids.tolist()):
            for w in ("w1", "w2", "w3"):
                out[f"{p}{e}.{w}.weight"] = (getattr(self, w)[j], getattr(self, w + "_scale")[j])
        return out


@dataclass
class EngramRows:
    """This rank's rows [start, start + rows) of one Engram n-gram table, as stored bytes.

    weight: uint8 [rows, head_dim], e4m3fn codes (decode through a 256-entry table, never a device fp8 cast); scale:
    uint8 [rows, head_dim / 32], e8m0 bytes, value 2^(b - 127). Rows past the table on the last rank are padded as
    DeepSeek's convert.py pads them: weight 0, scale 1.0. A hashed id `i` is local row `i - start` when 0 <= that < rows.
    """

    weight: torch.Tensor
    scale: torch.Tensor
    start: int
    rows: int
    num_embeddings: int


# ---------------------------------------------------------------------------------- the reader
class _Shard:
    """One safetensors file, memory-mapped. `view` is zero-copy; callers copy only what they cut."""

    def __init__(self, path: Path):
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
            # ACCESS_COPY (MAP_PRIVATE): writable for torch.frombuffer, never written, so every page stays the shared
            # page-cache copy
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        self._base = 8 + n
        self.meta = {k: v for k, v in header.items() if k != "__metadata__"}

    def view(self, name: str) -> torch.Tensor:
        m = self.meta[name]
        dt, shape = _ST[m["dtype"]], tuple(m["shape"])
        s, e = m["data_offsets"]
        if e == s:
            return torch.empty(shape, dtype=dt)
        raw = torch.frombuffer(self._mm, dtype=torch.uint8, count=e - s, offset=self._base + s)
        return raw.view(dt).view(shape)


class _HeaderShard:
    """A shape directory's stand-in for every safetensors file (compile/capture.py write_shape_dir: config.json plus
    {name: [dtype, shape]}). `view` returns zero-stride zeros of the stored dtype and shape, so cutting a rank's part
    costs only that part (an Engram table is ~98 GB as a real tensor). Zeros dequantize to finite zeros, and every
    shape-dependent check runs as on the real files."""

    def __init__(self, index: dict):
        self.meta = {n: {"dtype": d, "shape": list(sh)} for n, (d, sh, *_) in index.items()}

    def view(self, name: str) -> torch.Tensor:
        m = self.meta[name]
        return torch.zeros((), dtype=_ST[m["dtype"]]).expand(tuple(m["shape"]))


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """json's object hook that refuses a key named twice in one object (json keeps the last silently): a tensor assigned
    to two shards of the index."""
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"the index names {k!r} twice")
        out[k] = v
    return out


class V41Checkpoint:
    """The checkpoint directory, read lazily. See the module docstring for the interface.

    A compile farm shape directory (no `model.safetensors.index.json`, the headers file of compile/capture.py) is
    read as a checkpoint of zeros with the real names, dtypes and shapes (`_HeaderShard`)."""

    def __init__(self, path: str | Path, geometry: V41Geometry | None = None):
        self.dir = Path(path)
        self._header: _HeaderShard | None = None
        self.weight_map: dict[str, str]
        if (self.dir / INDEX_FILE).exists():
            index = json.loads((self.dir / INDEX_FILE).read_text(), object_pairs_hook=_no_duplicate_keys)
            self.weight_map = index["weight_map"]
        else:
            from ..compile.capture import HEADERS  # only a shape directory needs it: no capture import otherwise

            if not (self.dir / HEADERS).exists():
                raise FileNotFoundError(f"{self.dir}: neither {INDEX_FILE} nor {HEADERS}")
            self._header = _HeaderShard(json.loads((self.dir / HEADERS).read_text()))
            self.weight_map = {n: HEADERS for n in self._header.meta}
        self.geom = geometry or V41Geometry.from_hf(json.loads((self.dir / "config.json").read_text()))
        self.plan = build_plan(self.weight_map, self.geom)
        self._shards: dict[str, _Shard | _HeaderShard] = {}

    # -- raw access
    def _shard(self, name: str) -> _Shard | _HeaderShard:
        return self._open(self.weight_map[name])

    def _open(self, fname: str) -> _Shard | _HeaderShard:
        sh = self._shards.get(fname)
        if sh is None:
            sh = self._header if self._header is not None else _Shard(self.dir / fname)
            bad = [
                (n, m["dtype"], self.plan.entries[n].stored_dtype)
                for n, m in sh.meta.items()
                if n in self.plan.entries
                and self.plan.entries[n].action != DROP
                and m["dtype"] != self.plan.entries[n].stored_dtype
            ]
            if bad:
                raise ValueError(f"{fname}: {len(bad)} tensors in an unexpected dtype (name, stored, expected): {bad[:3]}")
            self._shards[fname] = sh  # kept only once it has passed: a later read must not skip the check
        return sh

    def raw(self, name: str) -> torch.Tensor:
        """A stored tensor exactly as stored: quantized bytes stay quantized. A zero-copy view of the memory map; slice
        it, then copy. Not for model weights: use `get` / `shard`."""
        return self._shard(name).view(name)

    def stored(self, name: str) -> tuple[str, tuple[int, ...]]:
        """(safetensors dtype, shape) from the header."""
        m = self._shard(name).meta[name]
        return m["dtype"], tuple(m["shape"])

    def headers(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """(dtype, shape) of every stored tensor; opens (maps) every shard, reads no data."""
        out = {}
        for fname in sorted(set(self.weight_map.values())):
            for n, m in self._open(fname).meta.items():
                out[n] = (m["dtype"], tuple(m["shape"]))
        return out

    # -- dequantized tensors
    def get(
        self, name: str, dtype: torch.dtype | None = None, rows: Span | None = None, cols: Span | None = None
    ) -> torch.Tensor:
        """`name` dequantized, in `dtype` (default: the reference's: bf16 for quantized weights, fp32 for `head.weight`
        and ratio>1 compressor weights, else as stored, so attn_sink, ffn.gate.bias and hc_* are fp32; an fp32 one is
        never downcast). rows / cols: (start, stop) of a sub-block; only the blocks covering it are read. The Engram
        tables are refused: `engram_rows`."""
        e = self.plan.entry(name)
        if e.action == ENGRAM_TABLE:
            raise ValueError(f"{name}: an Engram table (~98 GB); read this rank's rows with engram_rows()")
        v = self.raw(name)
        n_rows = v.shape[0] if v.ndim else 1
        r0, r1 = rows or (0, n_rows)
        n_cols = 2 * v.shape[1] if e.action == EXPERT_MXFP4 else (v.shape[1] if v.ndim > 1 else 0)
        if not 0 <= r0 < r1 <= n_rows or (cols is not None and not 0 <= cols[0] < cols[1] <= n_cols):
            raise ValueError(f"{name}: rows {rows} / cols {cols} outside {(n_rows, n_cols)}")
        if e.action == DEQUANT_FP8:
            assert e.scale is not None
            c0, c1 = cols or (0, v.shape[1])
            s = self.raw(e.scale)
            if tuple(s.shape) != (-(-v.shape[0] // FP8_BLOCK), -(-v.shape[1] // FP8_BLOCK)):
                raise ValueError(f"{name}: scale {tuple(s.shape)} does not tile {tuple(v.shape)} in 32 x 32 blocks")
            sb = s[r0 // FP8_BLOCK : -(-r1 // FP8_BLOCK), c0 // FP8_BLOCK : -(-c1 // FP8_BLOCK)]
            out = dequant_fp8(v[r0:r1, c0:c1], sb, name, r0, c0)
        elif e.action == EXPERT_MXFP4:
            assert e.scale is not None
            c0, c1 = cols or (0, 2 * v.shape[1])
            s = self.raw(e.scale)
            if tuple(s.shape) != (v.shape[0], 2 * v.shape[1] // MX_BLOCK):
                raise ValueError(f"{name}: scale {tuple(s.shape)} does not match packed {tuple(v.shape)}")
            b0, b1 = c0 // 2, -(-c1 // 2)
            out = dequant_mxfp4(v[r0:r1, b0:b1], s[r0:r1, c0 // MX_BLOCK : -(-c1 // MX_BLOCK)], name, 2 * b0)
            out = out[:, c0 - 2 * b0 : c1 - 2 * b0]
        else:
            part = v if not v.ndim else v[r0:r1] if cols is None else v[r0:r1, cols[0] : cols[1]]
            out = part.clone()
        out = out.to(_out_dtype(e, dtype)).contiguous()
        if e.scale is not None and out.dtype in _RAW:
            raise AssertionError(f"{name} has a .scale but would be returned as {out.dtype}")
        return out

    def shard(
        self, name: str, layout: RankLayout, dtype: torch.dtype | None = None, dim: int | None = None
    ) -> torch.Tensor:
        """This rank's part of `name` under the layout (module docstring). `dim`: instead split evenly along `dim` over
        all `layout.tp` ranks (for experiments; not a layout the family uses)."""
        e = self.plan.entry(name)
        if e.action == EXPERT_MXFP4:
            raise ValueError(f"{name}: a routed expert; read the layer with experts_fp8()")
        if e.action == ENGRAM_TABLE:
            raise ValueError(f"{name}: an Engram table; read this rank's rows with engram_rows()")
        shape = self.stored(name)[1]
        _check_shape(name, shape, self.geom)
        sp: tuple[Span | None, Span | None] | None
        if dim is not None:
            if not -len(shape) <= dim < len(shape):
                raise ValueError(f"{name}: dim {dim} for a tensor of shape {tuple(shape)}")
            axis = dim % len(shape)  # -1 of a 1-D tensor is its rows, not its columns
            span = _even(shape[axis], layout.tp, layout.rank, name)
            sp = (span, None) if axis == 0 else (None, span)
        else:
            sp = shard_span(name, shape, self.geom, layout)
        if sp is None:
            return self.get(name, dtype)
        return self.get(name, dtype, rows=sp[0], cols=sp[1])

    def tensors(
        self, layout: RankLayout, layer: int | None = None, dtype: torch.dtype | None = None
    ) -> dict[str, torch.Tensor]:
        """Every emitted tensor of `layer` (None: the top level: embed, norm, head) for this rank, except the routed
        experts and the Engram table. `dtype` applies to the bf16 ones; fp32 ones stay fp32."""
        if layer is None:
            names = ["embed.weight", "norm.weight", "head.weight"]
        else:
            p = f"layers.{layer}."
            names = sorted(
                e.name
                for e in self.plan.emitted()
                if e.name.startswith(p) and e.action not in (EXPERT_MXFP4, ENGRAM_TABLE)
            )
        return {n: self.shard(n, layout, None if self.plan.entries[n].dtype == torch.float32 else dtype) for n in names}

    def experts_fp8(self, layer: int, layout: RankLayout, fp8_max: float = FP8_MAX, chunk: int = 64) -> ExpertShard:
        """The layer's routed experts on this rank as FP8 with per-output-channel power-of-two scales: MXFP4 -> exact
        fp32 -> `refit_fp8`, which raises unless the result is exact. Reads only the packed bytes and scales covering
        this rank's columns. `chunk` slots are converted at a time."""
        p = f"layers.{layer}.ffn.experts."
        ids, starts, width = expert_slots(self.geom, layout)
        parts: dict[str, list] = {k: [] for k in ("w1", "w1_scale", "w3", "w3_scale", "w2", "w2_scale")}
        for j0 in range(0, len(ids), chunk):
            vals: dict[str, list] = {w: [] for w in ("w1", "w3", "w2")}
            for e, c in zip(ids[j0 : j0 + chunk], starts[j0 : j0 + chunk]):
                for w in ("w1", "w3"):
                    vals[w].append(self._expert_f32(f"{p}{e}.{w}.weight", rows=(c, c + width)))
                vals["w2"].append(self._expert_f32(f"{p}{e}.w2.weight", cols=(c, c + width)))
            for w in ("w1", "w3", "w2"):
                q, s = refit_fp8(torch.stack(vals[w]), -1, fp8_max, f"{p}*.{w} slots {j0}+")
                parts[w].append(q)
                parts[w + "_scale"].append(s)
        if ids:
            cat = {k: torch.cat(v) for k, v in parts.items()}
        else:  # a rank with no slice of any expert (more ranks than slices): the empty layout of the same shapes
            D = self.geom.dim
            shape = {"w1": (width, D), "w3": (width, D), "w2": (D, width)}
            cat = {}
            for w, (r, k) in shape.items():
                cat[w] = torch.zeros(0, r, k, dtype=torch.float8_e4m3fn)
                cat[w + "_scale"] = torch.zeros(0, r, 1, dtype=torch.float32)
        return ExpertShard(
            layer,
            expert_ids=torch.tensor(ids, dtype=torch.int64),
            col_start=torch.tensor(starts, dtype=torch.int64),
            width=width,
            **cat,
        )

    def _expert_f32(self, name: str, rows: Span | None = None, cols: Span | None = None) -> torch.Tensor:
        e = self.plan.entry(name)
        if e.action != EXPERT_MXFP4:
            raise ValueError(f"{name}: not a routed expert")
        v = self.raw(name)
        I, D = self.geom.moe_inter_dim, self.geom.dim
        want = (D, I) if ".w2." in name else (I, D)
        if (v.shape[0], 2 * v.shape[1]) != want:
            raise ValueError(f"{name}: packed {tuple(v.shape)} is not {want} in MXFP4")
        return self.get(name, torch.float32, rows=rows, cols=cols)

    def engram_table(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer `layer`'s whole Engram table as stored, (weight e4m3fn [rows, head_dim], scale e8m0 [rows, head_dim /
        32]), checked against the config. Zero-copy views of the memory map (zero-stride zeros on a shape directory),
        for a host-side lookup that keeps them for the engine's life: every rank process then reads one page-cache copy
        and touches only the rows it gathers. The views keep the map alive after `close`."""
        name = f"layers.{layer}.engram.embed.weight"
        e = self.plan.entry(name)
        if e.action != ENGRAM_TABLE:
            raise ValueError(f"{name}: not an Engram table")
        assert e.scale is not None
        w, s = self.raw(name), self.raw(e.scale)
        n, hd = w.shape
        k = self.geom.engram_layer_ids.index(layer)
        if n != self.geom.engram_num_embeddings[k] or hd != self.geom.engram_head_dim:
            raise ValueError(
                f"{name}: stored {tuple(w.shape)}, config says "
                f"({self.geom.engram_num_embeddings[k]}, {self.geom.engram_head_dim})"
            )
        if tuple(s.shape) != (n, hd // FP8_BLOCK):
            raise ValueError(f"{e.scale}: {tuple(s.shape)} is not one scale per 32 of {tuple(w.shape)}")
        return w, s

    def engram_rows(self, layer: int, layout: RankLayout) -> EngramRows:
        """This rank's rows of layer `layer`'s Engram table: ceil(rows / tp) each over the world, the last rank padded
        (the split and padding of DeepSeek's convert.py). Raw bytes; decoding is the Engram module's."""
        w, s = self.engram_table(layer)
        n, hd = w.shape
        per = -(-n // layout.tp)
        r0, r1 = layout.rank * per, min((layout.rank + 1) * per, n)
        wb = torch.zeros(per, hd, dtype=torch.uint8)
        sb = torch.full((per, hd // FP8_BLOCK), E8M0_ONE, dtype=torch.uint8)
        if r1 > r0:
            wb[: r1 - r0] = w[r0:r1].view(torch.uint8)
            sb[: r1 - r0] = s[r0:r1].view(torch.uint8)
        return EngramRows(wb, sb, r0, per, n)

    def rank_nbytes(self, layout: RankLayout) -> dict[str, int]:
        """Bytes this rank holds, by family, from the headers alone (see the module function)."""
        return rank_nbytes(self.headers(), self.geom, layout)

    def close(self) -> None:
        self._shards.clear()

    def __enter__(self) -> V41Checkpoint:
        return self

    def __exit__(self, *exc):
        self.close()


def expert_slots(geom: V41Geometry, layout: RankLayout) -> tuple[list[int], list[int], int]:
    """(expert id per slot, first intermediate column per slot, slot width) on this rank."""
    E, I = geom.n_routed_experts, geom.moe_inter_dim
    if layout.experts == "tp":
        c0, c1 = _even(I, layout.tp, layout.rank, "moe_inter_dim")
        return list(range(E)), [c0] * E, c1 - c0
    W = layout.expert_slice
    S = _div(I, W, f"moe_inter_dim in {W}-column slices")
    gs = range(layout.rank, E * S, layout.tp)
    return [g // S for g in gs], [(g % S) * W for g in gs], W


def max_slots_per_expert(geom: V41Geometry, layout: RankLayout) -> int:
    """The most slots one expert has on any rank: ceil(slices per expert / tp) slice-major (1 at the released
    dimensions and tp=64, 2 at tp=32), 1 for "tp" experts. The same on every rank, so it can size the routing remap and
    every rank still traces one graph."""
    if layout.experts == "tp":
        return 1
    S = _div(geom.moe_inter_dim, layout.expert_slice, f"moe_inter_dim in {layout.expert_slice}-column slices")
    return -(-S // layout.tp)


def family(name: str) -> str:
    """The accounting family of an emitted name."""
    for pat, fam in (
        (r"embed\.weight", "embed"),
        (r"head\.weight", "head"),
        (r".*ffn\.experts\..*", "experts"),
        (r".*engram\.embed\..*", "engram_table"),
        (r".*engram\..*", "engram_proj"),
        (r".*attn\.compressor\..*", "compressor"),
        (r".*attn\.indexer\..*", "indexer"),
        (r".*attn\..*", "attention"),
        (r".*ffn\.shared_experts\..*", "shared_expert"),
        (r".*ffn\.gate\..*", "router"),
        (r".*hc_.*", "mhc"),
    ):
        if re.fullmatch(pat, name):
            return fam
    return "norms"


def rank_nbytes(
    shapes: Mapping[str, tuple[str, tuple[int, ...]]], geom: V41Geometry, layout: RankLayout
) -> dict[str, int]:
    """Bytes one rank holds under `layout`, by `family`, from stored (dtype, shape) alone: every tensor in the dtype
    `get` returns by default (bf16 for dequantized FP8, fp32 head and ratio>1 compressor), routed experts as
    `experts_fp8` returns them (1 B per value plus fp32 scales: 'expert_scales'), the Engram tables as `engram_rows`
    does."""
    plan = build_plan(shapes, geom, {n: d for n, (d, _) in shapes.items()})
    out: Counter = Counter()
    for e in plan.emitted():
        shape = shapes[e.name][1]
        fam = family(e.name)
        if e.action == EXPERT_MXFP4:
            continue
        if e.action == ENGRAM_TABLE:
            per = -(-shape[0] // layout.tp)
            out[fam] += per * shape[1] + per * (shape[1] // FP8_BLOCK)
            continue
        _check_shape(e.name, shape, geom)
        sp = shard_span(e.name, shape, geom, layout)
        dims = list(shape)
        if sp is not None:
            for d, span in enumerate(sp):
                if span is not None:
                    dims[d] = span[1] - span[0]
        assert e.dtype is not None
        out[fam] += math.prod(dims) * e.dtype.itemsize
    ids, _, width = expert_slots(geom, layout)
    D = geom.dim
    out["experts"] = geom.n_layers * len(ids) * 3 * width * D
    out["expert_scales"] = geom.n_layers * len(ids) * (2 * width + D) * 4
    return dict(out)


def with_null_slots(layout: tuple, k: int) -> tuple:
    """`ExpertShard.dedupe_layout` plus `k` all-zero null slots after the real ones (FP8 zeros, unit scales), for a
    routing that sends a (token, expert) pair with no local expert to its own null slot with weight 0: the kernels then
    see no repeated (token, slot) pair and every null slot outputs exactly 0."""
    out = []
    for t, fill in zip(layout, (None, 1.0, None, 1.0)):
        shape = (k, *t.shape[1:])
        pad = (
            torch.zeros(shape, dtype=torch.uint8).view(t.dtype)
            if fill is None
            else torch.full(shape, fill, dtype=t.dtype)
        )
        out.append(torch.cat([t, pad]).contiguous())
    return tuple(out)


__all__ = [
    "DEQUANT_FP8",
    "DROP",
    "ENGRAM_TABLE",
    "EXPERT_MXFP4",
    "FP8_BLOCK",
    "INDEX_FILE",
    "KEEP",
    "MX_BLOCK",
    "SCALE",
    "TO_FP32",
    "AttnPart",
    "EngramRows",
    "Entry",
    "ExpertShard",
    "RankLayout",
    "V41Checkpoint",
    "V41Geometry",
    "WeightPlan",
    "attention_part",
    "build_plan",
    "classify",
    "dequant_fp8",
    "dequant_mxfp4",
    "e8m0_values",
    "expected_names",
    "expert_slots",
    "family",
    "max_slots_per_expert",
    "rank_nbytes",
    "refit_fp8",
    "shard_span",
    "unpack_e2m1",
    "with_null_slots",
]
