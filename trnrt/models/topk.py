"""Exact top-k selection as a boolean mask, built from counting instead of sorting: the token selection of the DSA
lightning indexer (models/mla_rope.py).

An attention layer only needs to know WHICH keys a query selected, so `topk_mask` finds the keep-th largest score of
each row by counting how many scores reach a candidate value, then marks the scores above it and as many of the scores
equal to it as the budget leaves. Every step is a comparison, a sum or a where, so it traces as one static graph: no
sort, no gather, no scatter.

Tie rule (what the tests check against a stable sort): exactly `keep` positions are selected (every position when the
row has fewer); every selected score is >= every unselected one; among the scores equal to the keep-th largest the
lowest indices are taken. torch.topk returns the same set whenever the keep-th and (keep + 1)-th largest scores differ
and an arbitrary choice of the tied ones otherwise (on the CPU it is not lowest-index-first among ties). -0.0 and +0.0
are equal, as in every float comparison. Scores must not be NaN.

`kth_value` finds the threshold by a bisection over the ORDER of the fp32 values, not over their range: a bisection of
the values themselves cannot tell apart two scores closer than range / 2^rounds, and DSA scores span about 1e30 when
the keys a query cannot see sit at -1e30 while the threshold often sits at an exact 0. No comparison is written
against a float literal, and counts are float sums of 0 / 1 (exact below 2^24 positions).
"""

from __future__ import annotations

import torch

# Rounds of the bisection. Each round either halves the exponent distance between the ends (when one end is more than
# twice the other), halves the floats inside a binade (otherwise) or splits at zero, so the ends are adjacent floats
# after at most about 41 rounds; 48 leaves headroom.
BISECT_ROUNDS = 48
FLT_MAX = float(torch.finfo(torch.float32).max)


def _count(x: torch.Tensor) -> torch.Tensor:
    """How many entries of each row of the boolean x are True: [..., 1] fp32."""
    return x.float().sum(-1, keepdim=True)


def _split(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """A float inside [lo, hi] that roughly halves the floats between the ends (all [..., 1], lo <= hi; lo == hi gives
    lo). Zero when the interval holds both signs. Otherwise, on the magnitudes 0 <= x < y of the ends: the geometric
    mean sqrt(x y) when y > 2 x, the arithmetic mean when y <= 2 x, and for x = 0 the value sqrt(y) 2^-63 (the geometric
    mean of y and the smallest normal float) while it is below y / 2, y / 2 after. An infinite end splits like the
    largest finite float."""
    zero = torch.zeros_like(lo)
    neg = hi <= zero  # within (-inf, 0]: split the mirrored interval
    pos = lo >= zero
    x = torch.where(neg, -hi, lo)
    y = torch.where(neg, -lo, hi)
    xs, ys = torch.where(x > zero, x, zero), torch.where(y > zero, y, zero).clamp(max=FLT_MAX)
    ry = torch.sqrt(ys)
    tiny = ry * 2.0**-63
    m = torch.where(
        x > zero,
        torch.where(ys > x + x, torch.sqrt(xs) * ry, x * 0.5 + ys * 0.5),
        torch.where(tiny + tiny < ys, tiny, ys * 0.5),
    )
    m = torch.minimum(torch.maximum(m, xs), ys)  # the means of subnormals can round outside the ends
    m = torch.where((m == xs) & (ys > xs), ys, m)  # the mean rounded onto the lower end (e.g. FLT_MAX below an inf end)
    return torch.where(lo == hi, lo, torch.where(pos | neg, torch.where(neg, -m, m), zero))  # collapsed: keep the end


def kth_value(scores: torch.Tensor, keep: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(lo, hi) [..., 1] bracketing the keep-th largest score t of each row: count(s >= lo) >= keep > count(s >= hi)
    and no float strictly between them, so t == lo; lo == hi == the row's maximum when keep or more scores equal it.
    Rows need at least keep scores."""
    s = scores.float()
    lo = s.amin(-1, keepdim=True)
    hi = s.amax(-1, keepdim=True)
    lo = torch.where(_count(s >= hi) >= keep, hi, lo)
    for _ in range(BISECT_ROUNDS):
        mid = _split(lo, hi)
        ok = _count(s >= mid) >= keep
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    return lo, hi


def _first(tied: torch.Tensor, room: torch.Tensor) -> torch.Tensor:
    """The first `room` (lowest index) True entries of each row of `tied`, room >= 1 per row: a search for the largest
    position `lim` with fewer than `room` tied entries below it, one count per bit of the row length."""
    n = tied.shape[-1]
    j = torch.arange(n, dtype=torch.int32, device=tied.device)
    lim = torch.zeros(*tied.shape[:-1], 1, dtype=torch.int32, device=tied.device)
    for b in range(n.bit_length() - 1, -1, -1):
        cand = lim + (1 << b)
        lim = torch.where(_count(tied & (j < cand)) < room, cand, lim)
    return tied & (j <= lim)


def topk_mask(scores: torch.Tensor, keep: int) -> torch.Tensor:
    """Boolean [..., N]: the `keep` largest scores of each row under the tie rule of the module docstring."""
    if keep >= scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    s = scores.float()
    lo, hi = kth_value(s, keep)
    above = (s >= hi) & (hi > lo)  # lo == hi: the maximum itself is the threshold and nothing is strictly above it
    tied = (s >= lo) & ~above
    return above | _first(tied, keep - _count(above))


def mask_indices(sel: torch.Tensor, k: int) -> torch.Tensor:
    """The positions [..., k] of the k True entries of each row of sel [..., L], in order (exactly k per row): each
    selected position is scattered to its rank, the rest to a spare column that is dropped."""
    n = sel.shape[-1]
    rank = torch.where(sel, sel.long().cumsum(-1) - 1, k)
    pos = torch.arange(n, device=sel.device).expand(sel.shape)
    out = torch.zeros(*sel.shape[:-1], k + 1, dtype=torch.int64, device=sel.device)
    return out.scatter(-1, rank, pos)[..., :k]


def reference_mask(scores: torch.Tensor, keep: int) -> torch.Tensor:
    """The tie rule spelled out with a stable sort (the tests' reference): descending score, then ascending index."""
    if keep >= scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    order = torch.sort(scores.float(), dim=-1, descending=True, stable=True).indices[..., :keep]
    return torch.zeros_like(scores, dtype=torch.bool).scatter(-1, order, True)
