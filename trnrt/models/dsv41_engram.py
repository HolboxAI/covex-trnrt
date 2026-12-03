"""DeepSeek-V4.1-Flash Engram: a hashed n-gram embedding memory whose rows are added to the residual streams before the
layers in `engram_layer_ids` (1 and 14 in the released model).

What one position contributes at one Engram layer (released numbers in brackets):

- The 2- .. max_ngram_size-grams ending at the position [2, 3, 4] are hashed over COMPRESSED token ids (ids that a
  normalising tokenizer collapses: " The", "the" and "THE" share one). Each look-back token is multiplied by an odd
  per-layer multiplier, the products are XORed together, and the result is taken modulo one prime per (n-gram size,
  head) [3 x 8 = 24 table rows per position].
- A table row is head_dim float8 e4m3 values [256] with one e8m0 scale per 32. The 24 rows are decoded to bf16 and
  concatenated [6,144 columns].
- `wkv` maps them to one key per stream plus one value shared by the streams [6,144 -> 4 x 5,120 + 5,120]. The gate is
  sigmoid(signed sqrt(<stream, q * k * key> / (rms(stream) * rms(key) * sqrt(dim)))), and every stream receives
  gate * value.

The hash needs exact 64-bit multiply, XOR and modulo, and exists in two forms with the same result. The standalone host
form (`EngramHasher`, `EngramHostIds`) is stateless: a row needs only the max_ngram_size - 1 tokens before its position,
so given the token list chunk boundaries and prefix-cache hits need no carried state, and the model takes its result as
`ngram_ids`. The engine adapter (dsv41_engine) hashes in the graph instead, from the compressed ids of the chunk and of
a carried history row of the last max_ngram_size - 1 tokens in the request's state. There is no reset at end-of-sequence
tokens: only the start of the sequence stops a look-back (the reference also stops at image tokens, which this text-only
model does not have).

A table has about 384M rows, so a row index exceeds 2^24. The host therefore sends, per id, the owning rank (`shard`)
and the row within that rank (`local`), and the model only compares `shard` with its own rank (a small integer) and
gathers at `local`. The rank layout is the reference's `ParallelEngramEmbedding`: ceil(rows / tp) rows per rank, the
last one zero-padded. Each rank decodes the rows it holds and zeroes the rest, and ONE all-reduce of the zero-padded
lookup sums them, which is exact (each element is one rank's value plus zeros). `wkv` is replicated, so no all-gather is
needed.

The table stays as raw bytes (uint8) and is decoded through two 256-entry tables built once on the CPU, `e4m3[b]` and
`e8m0[b]`; every byte goes through `.to(int32) & 255` before it indexes, so a byte read as signed cannot index below 0.

The bucket primes, the hash multipliers, the hash, the compressed-token map and the gate arithmetic are taken from
DeepSeek's released inference/engram.py and inference/model.py (deepseek-ai/DeepSeek-V4.1-Flash at revision
2cba9e42aa026125f3ed06c6d98c1db82f7ca027), which is MIT-licensed:

    MIT License

    Copyright (c) 2023 DeepSeek

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dsv41_quant import fp8_roundtrip

SCALE_BLOCK = 32  # one e8m0 scale per 32 table values (the reference's fp8_block_size)
GATE_FLOOR = 1e-6  # |dot| is clamped to this before the sqrt (the reference's clamp_value)


# ------------------------------------------------------------------------------ host: the hash
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def bucket_primes(
    layer_ids: Sequence[int], max_ngram_size: int, n_heads: int, vocab_size: int
) -> list[list[list[int]]]:
    """`[layer][n-gram size - 2][head]` moduli, as the reference's EngramLayout.from_args draws them: each search starts
    at vocab_size (the next prime above vocab_size - 1), and a prime is never reused across heads, n-gram sizes or
    layers."""
    out, seen = [], set()
    for _ in layer_ids:
        per = []
        for _ in range(max_ngram_size - 1):
            sizes, cur = [], vocab_size - 1
            for _ in range(n_heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        out.append(per)
    return out


def hash_multipliers(layer_ids: Sequence[int], max_ngram_size: int, compressed_vocab: int) -> np.ndarray:
    """[layers, max_ngram_size] odd int64 multipliers from a per-layer generator (seed 10007 * layer id), bounded so
    that a compressed id times its multiplier stays below 2^63 (the reference's compute_hash_multipliers)."""
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    return np.stack(
        [
            np.random.default_rng(10007 * lid).integers(0, bound, size=(max_ngram_size,), dtype=np.int64) * 2 + 1
            for lid in layer_ids
        ]
    )


def compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """The reference's build_compressed_token_map: tokens that normalise alike (NFKC, NFD, accents stripped, lowercased,
    whitespace runs collapsed) share an id. The number of distinct ids seeds every multiplier, so it must equal
    `engram_compressed_vocab_size` (EngramHasher checks). Needs a fast tokenizer: it decodes through the Rust backend
    without clean-up, as training did."""
    from tokenizers import Regex, normalizers

    sentinel = ""  # a token that is exactly one space survives Strip() as itself
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:  # a partial UTF-8 byte token: keyed by its raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        lookup[token_id] = key_to_new.setdefault(key, len(key_to_new))
    return lookup, len(key_to_new)


class EngramHasher:
    """Token history -> GLOBAL table rows [T, n_engram_layers, (max_ngram_size - 1) * n_heads] int64, bit-exact with the
    reference's NgramHashState on text."""

    def __init__(self, spec, token_map: Sequence[int], compressed_vocab: int):
        """spec: anything with the engram_* fields (V41Spec, or the reference's ModelArgs)."""
        if compressed_vocab != spec.engram_compressed_vocab_size:
            raise ValueError(
                f"compressed vocab {compressed_vocab} != config {spec.engram_compressed_vocab_size}: "
                "every hash multiplier derives from it (wrong tokenizer?)"
            )
        self.n = int(spec.engram_max_ngram_size)
        if self.n < 2:
            raise ValueError(f"engram_max_ngram_size {self.n}: nothing to hash below 2-grams")
        self.layer_ids = tuple(spec.engram_layer_ids)
        self.n_heads = int(spec.engram_n_heads)
        self.cols = (self.n - 1) * self.n_heads
        L = len(self.layer_ids)
        self.primes = np.array(
            bucket_primes(self.layer_ids, self.n, self.n_heads, spec.engram_vocab_size), np.int64
        )  # [L, n - 1, H]
        flat = self.primes.reshape(L, -1)
        self.offsets = np.concatenate([np.zeros((L, 1), np.int64), np.cumsum(flat, 1)[:, :-1]], 1)  # [L, cols]
        self.mult = hash_multipliers(self.layer_ids, self.n, compressed_vocab)  # [L, n]
        self.token_map = np.asarray(token_map, np.int64)
        self.pad = int(self.token_map[spec.engram_pad_id])
        self.num_rows = tuple(int(r) for r in spec.engram_num_embeddings)
        for lid, rows, need in zip(self.layer_ids, self.num_rows, flat.sum(1), strict=True):
            if need > rows:
                raise ValueError(f"engram layer {lid}: the buckets need {need} rows, the table has {rows}")

    def hash_windows(self, window: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """window [T, n]: raw token ids at positions p, p - 1, .., p - n + 1 (any valid id where that is negative);
        pos [T]: p. -> [T, L, cols] global rows."""
        ids = self.token_map[window]
        T = pos.shape[0]
        toks = np.empty((T, self.n), np.int64)
        blocked = np.zeros(T, bool)
        for s in range(self.n):  # cumulative: once a look-back crosses the start, every longer one does
            blocked |= pos < s
            toks[:, s] = np.where(blocked, self.pad, ids[:, s])
        prod = toks[:, None, :] * self.mult[None]  # [T, L, n]; below 2^63 by the multiplier bound
        out = np.empty((T, len(self.layer_ids), self.cols), np.int64)
        rolling = prod[..., 0]
        H = self.n_heads
        for i in range(1, self.n):  # after step i: the hash of the (i + 1)-gram
            rolling = np.bitwise_xor(rolling, prod[..., i])
            out[..., (i - 1) * H : i * H] = rolling[..., None] % self.primes[None, :, i - 1, :]
        return out + self.offsets[None]

    def __call__(self, tokens, start: int, end: int) -> np.ndarray:
        """Rows of positions start .. end - 1 of a sequence whose ids are `tokens` (at least `end` long)."""
        lo = start - (self.n - 1)
        hist = np.asarray(tokens[max(0, lo) : end], np.int64)
        if hist.size and hist.min() < 0:
            raise ValueError("a token id is negative (a pending token?): Engram ids need every input token on the host")
        if lo < 0:
            hist = np.concatenate([np.zeros(-lo, np.int64), hist])
        T = end - start
        window = hist[(self.n - 1) + np.arange(T)[:, None] - np.arange(self.n)[None]]
        return self.hash_windows(window, np.arange(start, end))

    def many(self, spans) -> np.ndarray:
        """Rows of several (tokens, start, end) spans, concatenated in order: bitwise `self(tokens, start, end)` for
        each,
        in ONE hash_windows call, so a decode step is one call over all its requests."""
        n1 = self.n - 1
        flat: list[int] = []
        shift, starts, lens = [], [], []
        for tokens, start, end in spans:
            lo = start - n1
            seg = tokens[max(0, lo) : end]
            if len(seg) != end - max(0, lo):
                raise ValueError(f"tokens hold {len(tokens)} ids, the span needs {end}")
            shift.append(len(flat) - lo)  # position q of this span sits at flat[q + shift]
            if lo < 0:
                flat.extend([0] * -lo)  # positions lo .. -1: any valid id, hash_windows pads them
            flat.extend(seg.tolist() if isinstance(seg, np.ndarray) else seg)
            starts.append(start)
            lens.append(end - start)
        hist = np.asarray(flat, np.int64)
        if hist.size and hist.min() < 0:
            raise ValueError("a token id is negative (a pending token?): Engram ids need every input token on the host")
        lens_a = np.asarray(lens, np.int64)
        T = int(lens_a.sum())
        first = np.cumsum(lens_a) - lens_a  # each span's first output row
        pos = np.arange(T, dtype=np.int64) + np.repeat(np.asarray(starts, np.int64) - first, lens_a)
        at = pos + np.repeat(np.asarray(shift, np.int64), lens_a)
        return self.hash_windows(hist[at[:, None] - np.arange(self.n)[None]], pos)


# -------------------------------------------------------------- host: the rank split, the runner
def rows_per_rank(num_rows: int, tp: int) -> int:
    """The reference's ParallelEngramEmbedding: ceil(rows / world_size) rows on every rank."""
    return -(-int(num_rows) // int(tp))


def rank_range(num_rows: int, rank: int, tp: int) -> tuple[int, int]:
    """[start, stop) of the global rows `rank` holds, in its first stop - start local rows. The rest of its
    rows_per_rank rows (the last rank's tail) are zero padding that no id reaches."""
    r = rows_per_rank(num_rows, tp)
    start = min(rank * r, num_rows)
    return start, min(start + r, num_rows)


def split_ids(ids: np.ndarray, per_rank: Sequence[int]) -> np.ndarray:
    """Global rows [..., L, cols] -> the model's form [..., L * 2 * cols]: per layer, the owning rank of each row
    (`shard`, cols columns), then its row within that rank (`local`, cols columns)."""
    per = np.asarray(per_rank, np.int64)[:, None]
    shard = ids // per
    local = ids - shard * per
    # the width is given, not inferred: a span of no rows has nothing to infer it from
    return np.concatenate([shard, local], -1).reshape(*ids.shape[:-2], ids.shape[-2] * 2 * ids.shape[-1])


class EngramHostIds:
    """The per-token host ids of a model with Engram layers: rows(tokens, start, end) -> [end - start, width] int64 with
    width = n_layers * 2 * cols (split_ids). The hasher needs the checkpoint tokenizer's compressed-token map: it is
    built on first use from `model_path`, or pass `hasher` to supply one (tests)."""

    def __init__(self, spec, tp: int, hasher: EngramHasher | None = None, model_path: str | None = None):
        self.spec, self.tp = spec, int(tp)
        self.n_layers = len(spec.engram_layer_ids)
        self.cols = (spec.engram_max_ngram_size - 1) * spec.engram_n_heads
        self.width = self.n_layers * 2 * self.cols
        self.lookback = spec.engram_max_ngram_size - 1  # tokens before a row's position that its hash reads
        self.per_rank = tuple(rows_per_rank(r, self.tp) for r in spec.engram_num_embeddings)
        self._hasher, self._path = hasher, model_path

    @property
    def hasher(self) -> EngramHasher:
        if self._hasher is None:
            if self._path is None:
                raise RuntimeError(
                    "Engram host ids need the tokenizer's compressed-token map: build EngramHostIds "
                    "with model_path (the checkpoint directory) or with a hasher"
                )
            from transformers import AutoTokenizer

            lookup, vocab = compressed_token_map(AutoTokenizer.from_pretrained(self._path))
            self._hasher = EngramHasher(self.spec, lookup, vocab)
        return self._hasher

    def prepare(self) -> None:
        """Build the hasher now (it walks the whole vocabulary) rather than in the first request."""
        _ = self.hasher

    def rows(self, tokens, start: int, end: int) -> np.ndarray:
        return split_ids(self.hasher(tokens, start, end), self.per_rank)

    def rows_many(self, spans) -> np.ndarray:
        """rows() of several (tokens, start, end) spans, concatenated, in one hash call (EngramHasher.many)."""
        return split_ids(self.hasher.many(spans), self.per_rank)


# --------------------------------------------------------------------------- the lookup
def byte_tables(device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 values of every e4m3fn byte and every e8m0 byte, [256] each, built on the CPU (no fp8 or e8m0 tensor is
    ever part of a traced graph), then moved."""
    b = torch.arange(256, dtype=torch.int32, device="cpu").to(torch.uint8)
    e4m3 = b.view(torch.float8_e4m3fn).float()
    e8m0 = b.view(torch.float8_e8m0fnu).float()
    return e4m3.to(device or "cpu"), e8m0.to(device or "cpu")


def decode_rows(
    w: torch.Tensor, s: torch.Tensor, e4m3: torch.Tensor, e8m0: torch.Tensor, block: int = SCALE_BLOCK
) -> torch.Tensor:
    """uint8 values [..., D] and uint8 scales [..., D / block] -> fp32 [..., D]: e4m3(v) * e8m0(s), exactly as the
    reference's `values.float() * scales.float()`."""
    v = e4m3[w.to(torch.int32) & 255]
    sc = e8m0[s.to(torch.int32) & 255]
    return (v.unflatten(-1, (-1, block)) * sc.unsqueeze(-1)).flatten(-2)


def lookup_partial(
    ids: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    rank: torch.Tensor,
    e4m3: torch.Tensor,
    e8m0: torch.Tensor,
) -> torch.Tensor:
    """This rank's share of one layer's lookup, [..., cols * D] bf16: the decoded rows this rank holds and zeros for
    every row another rank holds. Summed over the ranks it is the full lookup.

    ids [..., 2 * cols]: (shard | local), from split_ids. weight [rows_per_rank, D] and scale [rows_per_rank, D / 32]:
    this rank's uint8 rows. rank: a 0-d int64 tensor (a tensor, so every rank traces the same graph)."""
    cols = ids.shape[-1] // 2
    shard, local = ids[..., :cols], ids[..., cols:]
    mine = shard == rank
    idx = torch.where(mine, local, torch.zeros_like(local))  # another rank's row reads row 0, then is zeroed
    v = decode_rows(F.embedding(idx, weight), F.embedding(idx, scale), e4m3, e8m0).to(torch.bfloat16)
    v = torch.where(mine.unsqueeze(-1), v, torch.zeros_like(v))
    return v.flatten(-2)


def engram_gate(h: torch.Tensor, key: torch.Tensor, qk: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 [..., hc]: sigmoid(signed sqrt(<h, qk * key> * rstd(h) * rstd(key) / sqrt(dim))), the RMS taken per (token,
    stream) over dim, NOT jointly over the streams. The signed square root is a select, `where(dot < 0, -root, root)`;
    it differs from the reference's copysign only at dot == -0.0, where the gate is sigmoid(+-1e-3) either way."""
    dim = h.shape[-1]
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * qk * key).sum(-1) * rstd * dim**-0.5
    root = dot.abs().clamp_min(GATE_FLOOR).sqrt()
    return torch.sigmoid(torch.where(dot < 0, -root, root))


def gate_apply(
    h: torch.Tensor,
    emb: torch.Tensor,
    wkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    quantize: bool = False,
) -> torch.Tensor:
    """The streams after Engram: h [..., hc, dim] -> h + gate * value, in h's dtype. emb [..., cols * D]: the
    all-reduced lookup; wkv [(hc + 1) * dim, cols * D]."""
    hc, dim = h.shape[-2:]
    emb = emb.to(wkv.dtype)
    if quantize:  # the input of the FP8 `wkv` is rounded through FP8 in blocks of 32 (dsv41_quant)
        emb = fp8_roundtrip(emb)
    kv = F.linear(emb, wkv)
    key, value = kv.split([hc * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc, dim))
    hf = h.float()
    gate = engram_gate(hf, key, q_weight.float() * k_weight.float(), eps)
    return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)


# ------------------------------------------------------------------------------- modules
class EngramEmbedding(nn.Module):
    """One layer's n-gram table: this rank's rows as raw bytes (`weight` uint8 [rows_per_rank, D], `scale` uint8
    [rows_per_rank, D / 32]), under the reference's names.

    Loading accepts the reference's tensors and converts them: float8_e4m3fn / float8_e8m0fnu tensors are viewed as
    bytes; any other float dtype (a state dict passed through `.float()`) is re-encoded, and only if the round trip is
    exact. A tensor of all `num_rows` rows is cut to this rank's range and zero-padded; one of rows_per_rank rows is
    taken as this rank's already."""

    def __init__(self, num_rows: int, dim: int, tp: int = 1, rank: int = 0):
        super().__init__()
        if dim % SCALE_BLOCK:
            raise ValueError(f"engram_head_dim {dim} is not a multiple of the scale block {SCALE_BLOCK}")
        self.num_rows, self.dim, self.tp, self.rank_id = int(num_rows), int(dim), int(tp), int(rank)
        self.rows_local = rows_per_rank(num_rows, tp)
        self.start, self.stop = rank_range(num_rows, rank, tp)  # load time only; forward reads `rank`
        self.weight = nn.Parameter(torch.zeros(self.rows_local, dim, dtype=torch.uint8), requires_grad=False)
        self.scale = nn.Parameter(
            torch.zeros(self.rows_local, dim // SCALE_BLOCK, dtype=torch.uint8), requires_grad=False
        )
        self.reset_buffers()

    def reset_buffers(self, device=None) -> None:
        """The byte tables and this rank's index, as non-persistent buffers built on the CPU (a meta-device build would
        leave them empty), then moved to `device`."""
        e4m3, e8m0 = byte_tables(device)
        self.register_buffer("e4m3", e4m3, persistent=False)
        self.register_buffer("e8m0", e8m0, persistent=False)
        self.register_buffer(
            "rank", torch.tensor(self.rank_id, dtype=torch.int64, device="cpu").to(device or "cpu"), persistent=False
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [..., 2 * cols] -> this rank's zero-padded share [..., cols * D] bf16 (lookup_partial)."""
        return lookup_partial(ids, self.weight, self.scale, self.rank, self.e4m3, self.e8m0)

    def local_bytes(self, t: torch.Tensor, name: str) -> torch.Tensor:
        fp8 = torch.float8_e4m3fn if name == "weight" else torch.float8_e8m0fnu
        if t.dtype == fp8:
            t = t.view(torch.uint8)
        elif t.dtype != torch.uint8:
            if not t.is_floating_point():
                raise TypeError(f"engram embed.{name}: {t.dtype}, want uint8, {fp8} or exact float values")
            q = t.to(fp8)
            back, ref = q.to(t.dtype), t  # in the input's own precision: a float64 value must not pass as float32
            if not torch.equal(torch.isnan(back), torch.isnan(ref)) or not torch.equal(
                torch.nan_to_num(back), torch.nan_to_num(ref)
            ):
                raise ValueError(f"engram embed.{name}: values are not exactly {fp8}; refusing to round them")
            t = q.view(torch.uint8)
        width = self.dim if name == "weight" else self.dim // SCALE_BLOCK
        if t.dim() != 2 or t.shape[1] != width:
            raise ValueError(f"engram embed.{name}: shape {tuple(t.shape)}, want [rows, {width}]")
        if t.shape[0] == self.rows_local:
            return t
        if t.shape[0] != self.num_rows:
            raise ValueError(
                f"engram embed.{name}: {t.shape[0]} rows, want {self.num_rows} (all) or {self.rows_local} (this rank's)"
            )
        out = torch.zeros(self.rows_local, width, dtype=torch.uint8)
        out[: self.stop - self.start] = t[self.start : self.stop]
        return out

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("weight", "scale"):
            if prefix + name in state_dict:
                state_dict[prefix + name] = self.local_bytes(state_dict[prefix + name], name)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class Engram(nn.Module):
    """One Engram layer under the reference's names (`layers.{i}.engram.`: `embed.weight`, `embed.scale`, `wkv.weight`,
    `q_weight`, `k_weight`).

    spec: V41Spec (or the reference's ModelArgs): dim, hc_mult, norm_eps, engram_*. all_reduce: a sum over the
    tensor-parallel group, required at tp > 1 (without it each rank keeps 1 / tp of the rows, which only looks like a
    smaller contribution). quantize: round the lookup through FP8 before `wkv`, as the released model does (default);
    False for full precision.

    One call at the layer:          h = engram(h, ngram_ids)        # h [..., hc, dim]
    or the lookup split from the gate, so that every Engram layer's lookup can share one all-reduce (`lookup_rows`):
                                    h = engram.add_lookup(h, rows)
    """

    def __init__(
        self,
        spec,
        layer_id: int,
        tp: int = 1,
        rank: int = 0,
        all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
        quantize: bool = True,
    ):
        super().__init__()
        self.quantize = quantize
        layers = tuple(spec.engram_layer_ids)
        if layer_id not in layers:
            raise ValueError(f"layer {layer_id} is not an Engram layer {layers}")
        if tp > 1 and all_reduce is None:
            raise ValueError("an Engram table split over tp > 1 ranks needs all_reduce")
        self.layer_id, self.index = layer_id, layers.index(layer_id)
        self.hc, self.dim, self.eps = int(spec.hc_mult), int(spec.dim), float(spec.norm_eps)
        self.cols = (spec.engram_max_ngram_size - 1) * spec.engram_n_heads
        self.head_dim = int(spec.engram_head_dim)
        self.all_reduce = all_reduce
        self.embed = EngramEmbedding(spec.engram_num_embeddings[self.index], spec.engram_head_dim, tp, rank)
        self.wkv = nn.Linear(self.cols * spec.engram_head_dim, self.dim * (self.hc + 1), bias=False)
        self.q_weight = nn.Parameter(torch.ones(self.hc, self.dim))
        self.k_weight = nn.Parameter(torch.ones(self.hc, self.dim))

    @property
    def width(self) -> int:
        """Columns of this layer's lookup: cols * head_dim (6,144 released)."""
        return self.cols * self.head_dim

    def ids_of(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """This layer's [..., 2 * cols] block of the runner's ngram_ids [..., n_layers * 2 * cols]."""
        w = 2 * self.cols
        return ngram_ids[..., self.index * w : (self.index + 1) * w]

    def lookup(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """The full (all-reduced) lookup [..., width], in wkv's dtype."""
        v = self.embed(self.ids_of(ngram_ids)).to(self.wkv.weight.dtype)
        return self.all_reduce(v) if self.all_reduce is not None else v

    def add_lookup(self, h: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """h [..., hc, dim], rows [..., width] (lookup's output) -> the streams after Engram."""
        return gate_apply(h, rows, self.wkv.weight, self.q_weight, self.k_weight, self.eps, self.quantize)

    def forward(self, h: torch.Tensor, ngram_ids: torch.Tensor) -> torch.Tensor:
        return self.add_lookup(h, self.lookup(ngram_ids))


def lookup_rows(
    engrams: Sequence[Engram],
    ngram_ids: torch.Tensor,
    all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Every Engram layer's lookup with ONE all-reduce: [..., sum of widths], layer j's rows at columns
    [j * width, (j + 1) * width) in engram_layer_ids order. Each Engram layer then takes its block:
    h = engrams[j].add_lookup(h, rows[..., j * w : (j + 1) * w])."""
    if [e.index for e in engrams] != list(range(len(engrams))):
        raise ValueError("pass every Engram layer, in engram_layer_ids order")
    v = torch.cat([e.embed(e.ids_of(ngram_ids)) for e in engrams], -1).to(engrams[0].wkv.weight.dtype)
    if all_reduce is None and any(e.embed.tp > 1 for e in engrams):
        raise ValueError("a table split over tp > 1 ranks needs all_reduce")
    return all_reduce(v) if all_reduce is not None else v
