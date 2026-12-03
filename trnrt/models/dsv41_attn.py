"""DeepSeek-V4.1-Flash attention: a sliding window of raw keys plus, on layers that compress, `index_topk` selected
compressed entries, all in ONE softmax with a per-head sink logit.

Keys and values are the same tensor: the cached latent (head_dim wide, rotary dims included) is both, so attention is
multi-query with one KV head and there is no kv_b projection and no separate value cache. The arithmetic follows
`Attention`, `Compressor`, `Indexer` and `select_candidate_blocks` of DeepSeek's released inference/model.py
(deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027).

Everything is expressed over absolute positions and has static shapes: a step carries `pos` [n, T] for every token and
the caches are read and written by (request, position or entry id), so a chunk may start at any position, a prompt may
be processed in chunks of any length, and a compressed group may close in a later chunk than the one that opened it.
`Step`, `FlatCaches` and `PagedCaches` carry that; the model code (dsv41_model.attention) is the same over both.

Three things here are easy to get wrong and invisible afterwards:

- The attention output carries the query's rotation, because the cached latent is the value as well as the key, so it
  is rotated back by the INVERSE rotation (`rope_tail(..., inverse=True)`). Omitting it runs and gives finite logits;
  the tests show it only by comparison with the reference.
- The index keys come from the compressor's pre-norm latent: `wk(norm(raw))`, with the norm's per-row scale applied
  after the matmul. The same linear map, rounded differently; reading the post-norm latent is a different bug.
- A compressed group closes on its LAST token. A chunk boundary inside a group means the group closes in the next chunk
  from tokens of two chunks, so every token's (kv, score) pair is cached on a key source, not only the open group's.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import torch
import torch.nn.functional as F

from . import dsv41_quant as Q
from .deepseek_v41 import topk_floor

# ------------------------------------------------------------------------------- helpers


# Larger than any position, for min-reductions over positions. A power of two below 2^31, so it is exact in int32 and
# in fp32 (positions stay below 2^21 at a million tokens of context).
POS_BIG = 1 << 30


def _idiv(x: torch.Tensor, d: int) -> torch.Tensor:
    """Integer division of a NON-NEGATIVE tensor, as truncating division (equal to floor division for these values)."""
    return torch.div(x, d, rounding_mode="trunc")


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The reference's RMSNorm: fp32 reduction, the weight applied in fp32, then cast back."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (w.float() * xf).to(dtype)


@functools.lru_cache(maxsize=16)
def rope_freqs(
    dim: int, original_seq_len: int, base: float, factor: float, beta_fast: float, beta_slow: float
) -> torch.Tensor:
    """The rotary frequencies, fp32 [dim / 2], as the reference's `precompute_freqs_cis` computes them before taking
    the outer product with the positions. With `original_seq_len > 0` the YaRN correction applies: frequencies whose
    wavelength fits inside the training context are kept, those far beyond it are divided by `factor`, and a linear
    ramp between the `beta_fast` and `beta_slow` rotation counts blends the two. `original_seq_len == 0` turns the
    correction off, which is how the window-only layers (using rope_theta rather than compress_rope_theta) run."""
    # device="cpu" explicitly: this is cached, and a first call inside a meta-device context would cache a meta tensor
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim))
    if original_seq_len > 0:

        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device="cpu") - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs


def rope_cos_sin(freqs: torch.Tensor, pos: torch.Tensor):
    """`pos` of any integer shape -> cos, sin of shape `pos.shape + [dim / 2]`, fp32."""
    ang = pos.to(torch.float32).unsqueeze(-1) * freqs
    return torch.cos(ang), torch.sin(ang)


def rope_tail(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rd: int, inverse: bool = False) -> torch.Tensor:
    """Rotate the LAST `rd` dims of `x` as adjacent (re, im) pairs; `inverse` rotates the other way.

    Adjacent pairs, not the two halves Llama uses: the models differ only by a permutation of the rotary dims, so using
    the wrong one has no shape error and loses accuracy with position."""
    head, tail = x[..., :-rd], x[..., -rd:].float().unflatten(-1, (-1, 2))
    a, b = tail[..., 0], tail[..., 1]
    if inverse:
        sin = -sin
    rot = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
    return torch.cat([head, rot.to(x.dtype)], dim=-1)


def topk_indices(x: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the `k` largest values along the last dim, by the function form of torch.topk."""
    return torch.topk(x, k, dim=-1).indices


def safe_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """`topk_indices` for ids that feed a gather or scatter: NaN and -inf are read at `topk_floor` (finite in bfloat16
    too) BEFORE the top-k, and the ids are clamped into the row AFTER it. Rows with NaN are real (a padded decode row;
    an unwritten cache row that a query can reach), and an out-of-range id would index past the row.

    Which of several EXACTLY tied scores a top-k keeps is not defined, and here it depends on the row's width (the cache
    width, where the reference's row holds only the reachable entries): a known difference from the reference that the
    tests avoid by using enough indexer heads that ties do not occur. A follow-up, not addressed here."""
    safe = torch.where(
        torch.isnan(scores) | torch.isneginf(scores), torch.full_like(scores, topk_floor(scores.dtype)), scores
    )
    return topk_indices(safe, k).clamp(0, scores.shape[-1] - 1)


# ---------------------------------------------------------------------------- the step


@dataclasses.dataclass
class Step:
    """One forward step as [n, T], prefill and decode alike.

    `pos` is the ABSOLUTE position of every token, so a chunk continuing a cached prefix needs nothing else: there is no
    start position and no assumption that a chunk begins on a group or window boundary.
    """

    pos: torch.Tensor  # [n, T] int64, absolute
    live: torch.Tensor  # [n, T] bool; padding rows are dead
    decode: bool

    @property
    def n(self) -> int:
        return self.pos.shape[0]

    @property
    def T(self) -> int:
        return self.pos.shape[1]


class Caches:
    """What the model needs from a cache, by name.

    Three groups at two addressing rates, which is why this model cannot use one KV pool:

      window[layer]      raw key = value, one row per TOKEN; only the last `window_size` positions are ever read
      comp[source]       the compressed latent, one row per ENTRY (per `ratio` tokens), shared by every reader of the
                         source: keyed by source, not layer, since an entry is written once and read by every later
                         layer of the same ratio
      index_k[source]    the indexer's keys, entry-addressed like `comp`, `index_head_dim` wide
      tok_kv / tok_score one row per token on a key source: the compressor's inputs, kept so that a group closing in a
                         later chunk can be rebuilt

    Subclasses differ only in how a position or entry id becomes a row.
    """

    def read(self, group: str, key: int, idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def write(self, group: str, key: int, idx: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        raise NotImplementedError

    def width(self, group: str, key: int) -> int:
        """How many entries of `group` a read may address. The indexer needs this as a STATIC bound."""
        raise NotImplementedError


class FlatCaches(Caches):
    """One row per absolute position (or entry id), no page table.

    Every row starts as NaN: a read of a row the request never wrote then poisons the output instead of contributing a
    plausible zero, which would hide exactly the masking bugs the caches are for. (NaN * 0 is NaN, so the model zeroes
    unreachable rows with `where` before a matmul instead of multiplying them out.)"""

    def __init__(
        self,
        n: int,
        max_seq: int,
        head_dim: int,
        index_head_dim: int,
        window_layers,
        source_layers,
        dtype=torch.float32,
    ):
        nan = float("nan")
        self.max_seq = max_seq
        self._p = {}
        for i in window_layers:
            self._p[("window", i)] = torch.full((n, max_seq, head_dim), nan, dtype=dtype)
        for i in source_layers:
            self._p[("tok_kv", i)] = torch.full((n, max_seq, head_dim), nan, dtype=dtype)
            self._p[("tok_score", i)] = torch.full((n, max_seq, head_dim), nan, dtype=dtype)
            self._p[("comp", i)] = torch.full((n, max_seq, head_dim), nan, dtype=dtype)
            self._p[("index_k", i)] = torch.full((n, max_seq, index_head_dim), nan, dtype=dtype)

    def width(self, group: str, key: int) -> int:
        return self._p[(group, key)].shape[1]

    def read(self, group: str, key: int, idx: torch.Tensor) -> torch.Tensor:
        """`cache[b, idx[b, k]]`, out-of-range indices clamped: callers must mask, a clamped index reads a real row."""
        c = self._p[(group, key)]
        g = idx.clamp(0, c.shape[1] - 1)
        return c.gather(1, g.unsqueeze(-1).expand(c.shape[0], g.shape[1], c.shape[2]))

    def write(self, group: str, key: int, idx: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        """`cache[b, idx[b, t]] = val[b, t]` wherever `live[b, t]`. Dead rows go to a spill row past the cache instead
        of being masked in place: two tokens of one step can carry the same index (a padded decode row repeats a live
        row's slot), and writing the dead one second would clobber the live one."""
        c = self._p[(group, key)]
        n, M, d = c.shape
        spill = torch.full_like(idx, M)
        tgt = torch.where(live & (idx >= 0) & (idx < M), idx, spill)
        pad = torch.cat([c, torch.zeros(n, 1, d, dtype=c.dtype)], dim=1)
        pad.scatter_(1, tgt.unsqueeze(-1).expand(n, tgt.shape[1], d), val.to(c.dtype))
        c.copy_(pad[:, :M])


class PagedCaches(Caches):
    """Rows live in a shared page pool, and a per-request block table maps an index to its page.

    The only difference from `FlatCaches` is the addressing; the model code and its tests are the same over both, so a
    paging bug cannot hide behind a numerics change. The three groups have different widths and fill rates, so each has
    its own table. Pages start as 0xFF bytes (NaN in fp32 and bf16), so a read of a page the request does not own, as
    from an off-by-one in a block table, shows up as a poisoned logit rather than as slightly worse accuracy."""

    def __init__(
        self,
        n: int,
        page_size: int,
        num_pages: int,
        head_dim: int,
        index_head_dim: int,
        window_layers,
        source_layers,
        dtype=torch.float32,
    ):
        self.page_size, self.num_pages = page_size, num_pages
        self._p, self._tab, self._w = {}, {}, {}
        widths = {
            "window": head_dim,
            "tok_kv": head_dim,
            "tok_score": head_dim,
            "comp": head_dim,
            "index_k": index_head_dim,
        }
        groups = [("window", i) for i in window_layers] + [
            (g, i) for i in source_layers for g in ("tok_kv", "tok_score", "comp", "index_k")
        ]
        for g, i in groups:
            d = widths[g]
            # the 0xFF fill is per byte, so that the pool is NaN at any dtype: the buffer has itemsize times the rows
            n_bytes = num_pages * page_size * d * torch.empty((), dtype=dtype).element_size()
            raw = torch.full((n_bytes,), -1, dtype=torch.int8)
            self._p[(g, i)] = raw.view(dtype).view(num_pages * page_size, d)
            self._w[(g, i)] = d
        # one table per request per group; page 0 is the null page that dead rows write to
        self._tab = {k: torch.zeros(n, 0, dtype=torch.long) for k in self._p}
        self._free = list(range(1, num_pages))

    def reserve(self, group: str, key: int, upto: int) -> None:
        """Pages covering indices [0, upto) for every request. Ids come from one pool across the groups and interleave,
        as a shared pool's do: a per-group pool would hand out the same ids to both and hide a group mix-up."""
        t = self._tab[(group, key)]
        need = -(-upto // self.page_size)
        if need <= t.shape[1]:
            return
        wanted = (need - t.shape[1]) * t.shape[0]
        if wanted > len(self._free):  # before any page leaves the free list: a refused reserve changes nothing
            raise ValueError(f"{group}[{key}]: {wanted} pages wanted, {len(self._free)} free")
        extra = torch.tensor(
            [[self._free.pop(0) for _ in range(need - t.shape[1])] for _ in range(t.shape[0])], dtype=torch.long
        )
        self._tab[(group, key)] = torch.cat([t, extra], dim=1)

    def share_prefix(self, src: int, dst: int, tokens: int, ratios: dict) -> None:
        """Request `dst` starts with `src`'s first `tokens` positions already cached, by pointing at the same pages
        (what prefix caching is, and why the compressed groups are keyed by source rather than copied per reader).

        The two addressing rates have to agree: `tokens` positions are `tokens // ratio` entries, so a boundary that is
        page-aligned for the window group need not be for an entry-addressed one. This refuses rather than share a
        partial page, which would hand `dst` half of a compressed group that `src` closed with tokens `dst` does not
        have."""
        ps = self.page_size
        counts = {(g, k): tokens if g in ("window", "tok_kv", "tok_score") else tokens // ratios[k] for g, k in self._p}
        for (g, k), n in counts.items():  # every group is checked before any table changes
            if n % ps:
                raise ValueError(
                    f"{g}[{k}]: a {tokens}-token prefix is {n} entries, not a multiple of "
                    f"page_size {ps}; pick a prefix length divisible by "
                    f"page_size * ratio ({ps * ratios.get(k, 1)})"
                )
        for (g, k), n in counts.items():
            t = self._tab[(g, k)]
            t[dst, : n // ps] = t[src, : n // ps]

    def reserve_all(self, upto: int) -> None:
        """Pages for indices [0, upto) in every group, as a scheduler provides before a forward. The entry-addressed
        groups fill `ratio` times slower than the token groups, so this over-provisions them: pages, not correctness."""
        for g, k in list(self._p):
            self.reserve(g, k, upto)

    def width(self, group: str, key: int) -> int:
        return self._tab[(group, key)].shape[1] * self.page_size

    def _slots(self, group: str, key: int, idx: torch.Tensor) -> torch.Tensor:
        """index -> flat row of the pool, through the request's block table."""
        t = self._tab[(group, key)]
        ps = self.page_size
        page = t.gather(1, (idx // ps).clamp(0, max(t.shape[1] - 1, 0)))
        return page * ps + idx % ps

    def read(self, group: str, key: int, idx: torch.Tensor) -> torch.Tensor:
        pool = self._p[(group, key)]
        bad = (idx < 0) | (idx >= self.width(group, key))
        slot = torch.where(bad, torch.zeros_like(idx), self._slots(group, key, idx))
        return pool[slot]

    def write(self, group: str, key: int, idx: torch.Tensor, val: torch.Tensor, live: torch.Tensor) -> None:
        """Pages must be reserved already: growing a block table is a host decision made before the forward. A write
        past the reserved width goes to the null page instead of silently extending."""
        ok = live & (idx >= 0) & (idx < self.width(group, key))
        slot = torch.where(ok, self._slots(group, key, idx), torch.zeros_like(idx))
        pool = self._p[(group, key)]
        d = self._w[(group, key)]
        # the null page absorbs dead rows and is never read back as data
        pool.index_put_((slot.flatten(),), val.reshape(-1, d).to(pool.dtype))
        pool[0] = 0.0


# --------------------------------------------------------------------------- compression


def compress(
    step: Step, x: torch.Tensor, w_kv: torch.Tensor, w_gate: torch.Tensor | None, ratio: int, caches: Caches, layer: int
):
    """Pool `ratio` consecutive tokens into one latent with a learned softmax gate.

    -> (raw latent [n, G, head_dim] BEFORE its RMSNorm, entry ids [n, G], valid [n, G]). The latent is returned pre-norm
    because the index keys are built from it; the caller norms it for the attention side.

    Every token's (kv, score) is written to the cache first, and the groups that CLOSE in this step then read their
    `ratio` members back. A group whose members straddle a chunk boundary therefore needs no open-group state, and a
    ratio other than 2 needs no new code. At ratio 1 there is nothing to pool: no gate, no per-token state, and the
    entry id is the position."""
    n, T = step.n, step.T
    kv = F.linear(x.float(), w_kv.float())
    if ratio == 1:
        return kv, step.pos, step.live
    if w_gate is None:
        raise ValueError(f"layer {layer}: compress ratio {ratio} needs a gate projection")
    score = F.linear(x.float(), w_gate.float())
    caches.write("tok_kv", layer, step.pos, kv, step.live)
    caches.write("tok_score", layer, step.pos, score, step.live)

    # The groups closing in this step are those whose last token is among its live tokens, derived from positions, so it
    # holds at any chunk alignment. The group count is static: a chunk of T tokens starting anywhere touches at most
    # (T - 1) // ratio + 1 groups, and the extra one is masked off by `valid`.
    g_lo = _idiv(step.pos[:, :1], ratio)
    G = (T - 1) // ratio + 1
    gid = g_lo + torch.arange(G, device=x.device).unsqueeze(0)  # [n, G]
    end = gid * ratio + (ratio - 1)
    live_last = torch.where(step.live, step.pos, torch.full_like(step.pos, -1)).amax(-1, keepdim=True)
    live_first = torch.where(step.live, step.pos, torch.full_like(step.pos, POS_BIG)).amin(-1, keepdim=True)
    valid = (end <= live_last) & (end >= live_first)
    members = gid.unsqueeze(-1) * ratio + torch.arange(ratio, device=x.device)  # [n, G, r]
    flat = members.flatten(1)
    mk = caches.read("tok_kv", layer, flat).unflatten(1, (G, ratio))
    ms = caches.read("tok_score", layer, flat).unflatten(1, (G, ratio))
    # an explicit max-subtracted softmax over the group, then the weighted sum
    m = ms.amax(dim=2, keepdim=True)
    e = torch.exp(ms - m)
    latent = (mk * e).sum(dim=2) / e.sum(dim=2)
    return latent, gid, valid


def index_keys(
    raw: torch.Tensor, norm_w: torch.Tensor, eps: float, w_k: torch.Tensor, k_norm_w: torch.Tensor, cos, sin, rd: int
) -> torch.Tensor:
    """Index keys from the compressor's PRE-norm latent: `wk(norm(raw))` with the norm's per-row scale applied after the
    matmul, `((raw * w) @ wk^T) * rsqrt(mean(raw^2) + eps)`. The same map as norming first (the scale is per row and
    the matmul is linear in the row), rounded differently; then the keys' own norm and rotation."""
    xr = raw.float()
    scale = torch.rsqrt(xr.square().mean(-1, keepdim=True) + eps)
    k = F.linear(xr * norm_w.float(), w_k.float()) * scale
    return rope_tail(rms_norm(k, k_norm_w, eps), cos, sin, rd)


# ------------------------------------------------------------------------------- indexer


def select_candidate_blocks(
    logits: torch.Tensor, lens: torch.Tensor, topk_blocks: int, block_size: int
) -> torch.Tensor:
    """Level one of the two-level selection: keep whole blocks of compressed entries, as a bool mask shaped like
    `logits` [..., N] (positions a query cannot reach are -inf in it). A block scores as its best position, and the
    block holding each query's newest reachable entry is pinned (+inf), so the most recent context is never dropped by
    the block stage."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = torch.where(lens > 0, _idiv((lens - 1).clamp_min(0), block_size), torch.full_like(lens, -1))
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    if topk_blocks >= num_blocks:
        # every block is picked, so the picks are exactly the reachable (or pinned) ones: no top-k needed
        keep = ~torch.isneginf(scores)
    else:
        # NaN block scores are real (an unwritten reachable cache row) and are read at the floor before the top-k; the
        # -inf test reads the ORIGINAL scores, so an unreachable block is still dropped
        top = safe_topk(scores, topk_blocks)
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, ~torch.isneginf(scores.gather(-1, top)))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def indexer(
    step: Step,
    x: torch.Tensor,
    qr: torch.Tensor,
    p,
    cos,
    sin,
    ratio: int,
    caches: Caches,
    owner: int,
    fresh,
    shared: dict,
):
    """Score every reachable compressed entry and keep the best `index_topk` per query.

    -> the selection as a MASK [n, T, N] bool over the owner's N addressable entries (what attention needs: which
    entries, with no index list and no scatter in the consumers). The score is `sum_h w_h * relu(q_h . k)`: a relu
    before the weighted sum, so a head can only add to a score, with `w` carrying both 1/sqrt(d) and 1/sqrt(heads).

    `p` carries the indexer's weights and static settings (dsv41_model._IxParams); `fresh` is the owner's output of this
    same step, or None when the owner ran in an earlier graph and its keys are in the cache already."""
    n, T = step.n, step.T
    nh, d, rd = p.index_n_heads, p.index_head_dim, p.rope_head_dim
    # the released model rounds the input of its quantized linear through FP8 and the rotated queries through FP4
    qin = Q.fp8_roundtrip(qr) if p.quantize else qr
    q = F.linear(qin.float(), p.ix_wq_b.float()).unflatten(-1, (nh, d))
    q = rope_tail(q, cos.unsqueeze(2), sin.unsqueeze(2), rd)
    if p.quantize:
        q = Q.fp4_roundtrip(q, 32, "e8m0")
    w = F.linear(x.float(), p.ix_weights_proj.float()) * (d**-0.5 * nh**-0.5)

    lens = _idiv(step.pos + 1, ratio)  # [n, T] entries each query can reach
    # a STATIC width from the cache, not from lens.max(): unreachable columns are masked to -inf below, so a wider read
    # changes no pick
    N = max(caches.width("index_k", owner), 1)
    ent = torch.arange(N, device=x.device)
    k = caches.read("index_k", owner, ent.unsqueeze(0).expand(n, N))
    if fresh is not None:
        k = _substitute(k, fresh.index_k, fresh.gid, fresh.valid)
    reach = ent < lens.unsqueeze(-1)  # [n, T, N]
    # zero the rows no query can reach BEFORE the matmul: an unwritten row is NaN and NaN * 0 is NaN
    k = torch.where(reach.any(dim=1).unsqueeze(-1), k, torch.zeros_like(k)).float()
    s = torch.einsum("nthd,nmd->nthm", q.float(), k).relu()
    score = (s * w.unsqueeze(-1)).sum(dim=2)
    score = score.masked_fill(~reach, float("-inf"))

    if p.is_candidate_source:
        shared["candidates"] = select_candidate_blocks(
            score, lens.unsqueeze(-1), p.candidate_topk_blocks, p.candidate_block_size
        )
    elif p.uses_candidates:
        cand = shared.get("candidates")
        if cand is None:
            # The candidate source ran in an earlier graph. Skipping its mask is exact only in the dense candidate
            # regime, where the source keeps every block holding a reachable entry and this layer reaches the same
            # entries; beyond it the mask would have to cross the graphs.
            if N > p.candidate_topk_blocks * p.candidate_block_size:
                raise NotImplementedError(
                    f"{N} entries > {p.candidate_topk_blocks} candidate blocks x {p.candidate_block_size}: the "
                    "candidate mask must cross graphs above the dense regime (not implemented)"
                )
        else:
            score = score.masked_fill(~cand, float("-inf"))
    if p.index_topk >= N:
        # The dense regime: every addressable entry is picked, so there is nothing to select and no top-k runs. A pick
        # is valid iff it is reachable, the reference's rule (`idxs < compress_lens`), which keeps a reachable pick even
        # when the candidate mask scored it -inf.
        return reach
    idx = safe_topk(score, p.index_topk)
    # invalid picks go to a spill column instead of being scattered as False: a row may name an entry twice only when
    # -inf-tied, and writing False in place could clear a True that a valid pick of the same entry had just set
    tgt = torch.where(idx < lens.unsqueeze(-1), idx, torch.full_like(idx, N))
    return torch.zeros(n, T, N + 1, dtype=torch.bool, device=x.device).scatter(-1, tgt, True)[..., :N]


def _substitute(gathered: torch.Tensor, fresh: torch.Tensor, gid: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """`gathered [n, N, d]` with this step's fresh entries put in their own slots.

    A reader runs in the same step as its source, so for the entries the source produced in THIS step the cache may hold
    anything. Substituting makes every read independent of whether this step's writes have landed, which is what lets a
    source and its readers share one compiled graph in any order."""
    n, N, _ = gathered.shape
    G = fresh.shape[1]
    rel = torch.arange(N, device=gathered.device).unsqueeze(0) - gid[:, :1]
    inside = (rel >= 0) & (rel < G)
    g = rel.clamp(0, G - 1)
    take = fresh.gather(1, g.unsqueeze(-1).expand(n, N, fresh.shape[-1]))
    ok = inside & valid.gather(1, g)
    return torch.where(ok.unsqueeze(-1), take.to(gathered.dtype), gathered)


# ----------------------------------------------------------------------------- attention


def attend(q: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor, sink: torch.Tensor, scale: float) -> torch.Tensor:
    """Sparse attention as a masked dense one, with a per-head sink; the keys are also the values.

    q [n, T, H, D]; keys [n, M, D] shared by the step's T queries; mask [n, T, M]. The sink logit enters the denominator
    only: it is not a key and has no value, and it lets a query attend to nothing. A query with no valid key gets zeros,
    as the reference kernel's -1e30 running max does."""
    used = mask.any(dim=1).unsqueeze(-1)  # [n, M, 1]
    keys = torch.where(used, keys, torch.zeros_like(keys)).float()
    s = torch.einsum("nthd,nmd->nthm", q.float(), keys) * scale
    s = s.masked_fill(~mask.unsqueeze(2), float("-inf"))
    smax = s.amax(-1).clamp_min(-1e30)
    pr = torch.exp(s - smax.unsqueeze(-1))
    denom = pr.sum(-1) + torch.exp(sink.float() - smax)
    o = torch.einsum("nthm,nmd->nthd", pr, keys) / denom.unsqueeze(-1)
    return o.to(q.dtype)
