"""Gated DeltaNet, the Qwen3.5 / Qwen3.8 linear-attention token mixer, as a flat layer plus a free function.

Per head the state is a matrix S [Dk, Dv] updated by the gated delta rule
    S_t = exp(g_t) S_{t-1} + k_t (beta_t (v_t - (exp(g_t) S_{t-1})^T k_t))^T,    o_t = S_t^T q_t,
with q and k L2-normalised and q scaled by Dk^-0.5. The decay g_t is ONE scalar per value head (a Kimi-style layer has
one per key channel), so the chunked form works on [L, L] decay matrices. 16 key heads serve 48 value heads: each key
head is repeated for its consecutive value heads, as transformers does. After the conv the layer's output is a per-head
gated RMSNorm, then the output projection.

Numerics follow transformers 5.17.0 models/qwen3_5/modeling_qwen3_5.py: Qwen3_5GatedDeltaNet, l2norm,
torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule and Qwen3_5RMSNormGated. The L2 norm runs in the input
dtype before the fp32 cast; the gated norm multiplies its weight in the model dtype.

A layer is a flat module (parameters directly on it: no submodules), because the runner traces layers through a view
of their attributes (models/plain.py). `init_mixer` and `load_mixer` fill and read it; `mix` is its arithmetic, a free
function of (model, layer, x, positions, slot_mapping, state_slot) with the batch forms of the state pools:
  decode    x [B, H], state_slot [B]       B sequences, one token each, each on its own state row
  chunk     x [C, H], state_slot [1]       one sequence; rows whose slot_mapping is below the page size are padding
  chunk     x [C, H], state_slot [3]       [row, ckpt_row, k]: the state and conv window after the chunk's first k
                                           real rows also go to ckpt_row (k = C: nothing, ckpt_row is the scratch row)
  sequence  x [T, H], state_slot None      a whole sequence from zero state, nothing stored
A row whose first position is 0 starts from zero state whatever its state row holds. The conv window is kept in the
model dtype, the recurrent state in fp32. Tensor parallelism splits the heads: rank r of tp holds key heads
[r nk / tp, (r + 1) nk / tp) with their value heads, and the output projection's result is a partial sum for the caller
to all-reduce.

Kernel route (opt-in, not run on a device): with TRNRT_QWEN_GDN_KERNEL=1 in the environment when this module is first
imported, the chunk and sequence forms of a layer whose head dims are both 128, on a non-CPU device, run the chunked
delta rule through the NKI kernel (kernels/delta_rule.py `chunk`, which selects its Gated DeltaNet kind from the 2-D
decay) instead of `chunk_scan`, with the same operands and padding masks; the in-chunk checkpoint is still the second,
masked scan. Decode, the CPU and every other shape keep the torch path, and with the variable unset nothing changes.
The kernel's arithmetic is checked on the host against `chunk_scan` (delta_rule.emulate); the route itself has not
been run on a device.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import LinearSpec

CHUNK = 64  # tokens per sub-chunk of the chunked delta rule (transformers' chunk_size)
NEG = -1e30  # log-decay of a masked (upper-triangular) pair: exp underflows to exactly 0
INVERSE_BASE = 8  # diagonal blocks of _unit_lower_inverse inverted by repeated squaring
KERNEL_UNIT_GROUP = 6  # the delta-rule kernel's unit group (delta_rule.chunk's `ug`)
GDN_KERNEL = os.environ.get("TRNRT_QWEN_GDN_KERNEL") == "1"  # read once: the opt-in NKI route of the chunk forms


def _part(n_total: int, rank: int, size: int) -> slice:
    k = n_total // size
    return slice(rank * k, (rank + 1) * k)


def _softplus(x: torch.Tensor) -> torch.Tensor:
    """log(1 + exp(x)) from relu and log1p, with no comparison against a float literal; equal to F.softplus within fp32
    rounding."""
    return F.relu(x) + torch.log1p(torch.exp(-x.abs()))


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    """transformers' l2norm (eps 1e-6 added to the sum of squares). The caller widens to fp32 first, as transformers'
    torch_chunk_gated_delta_rule does: squaring in a 16-bit dtype can overflow."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _causal_conv(xe: torch.Tensor, w: torch.Tensor, T: int) -> torch.Tensor:
    """Depthwise causal conv: xe [..., K - 1 + T, D] holds the K - 1 inputs before the T new ones, w [D, K];
    out[t] = sum_j w[:, j] * xe[t + j], accumulated in fp32."""
    K = w.shape[1]
    wf = w.float()
    y = xe[..., 0:T, :].float() * wf[:, 0]
    for j in range(1, K):
        y = y + xe[..., j : j + T, :].float() * wf[:, j]
    return y


def _unit_lower_inverse(N: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    """(I - N)^-1 for a strictly lower-triangular N [..., L, L], with matmuls only.

    A block of up to INVERSE_BASE rows is inverted as the finite series I + N + ... + N^(b-1) = (I + N)(I + N^2)
    (I + N^4)...; larger blocks by merging halves, [[A, 0], [C, D]]^-1 = [[A^-1, 0], [-D^-1 C A^-1, D^-1]]. Squaring N
    over a whole 64-row sub-chunk is exact algebra but not exact arithmetic (the powers grow before they cancel), which
    is why the blocked form is used."""
    L = N.shape[-1]
    b = INVERSE_BASE
    if L <= b:
        t, pw, span = eye + N, N, 2
        while span < L:
            pw = pw @ pw
            t = t + t @ pw
            span *= 2
        return t
    if L % b == 0 and (L // b) & (L // b - 1) == 0:
        r = np.arange(L)
        block = torch.tensor((r[:, None] // b == r[None, :] // b).astype(np.float32), device=N.device)
        X, pw, span = eye + N * block, N * block, 2
        while span < b:
            pw = pw @ pw
            X = X + X @ pw
            span *= 2
        s = b
        while s < L:
            pair = r[:, None] // (2 * s) == r[None, :] // (2 * s)  # both rows in one block of 2 s
            low = pair & (r[:, None] // s % 2 == 1) & (r[None, :] // s % 2 == 0)  # row in the upper half
            X = X + X @ (N * torch.tensor(low.astype(np.float32), device=N.device)) @ X
            s *= 2
        return X
    h = 1 << ((L - 1).bit_length() - 1)  # any other L: by halves, the largest power of two first
    a = _unit_lower_inverse(N[..., :h, :h], eye[:h, :h])
    d = _unit_lower_inverse(N[..., h:, h:], eye[h:, h:])
    c = d @ N[..., h:, :h] @ a
    top = torch.cat([a, torch.zeros_like(N[..., :h, h:])], dim=-1)
    return torch.cat([top, torch.cat([c, d], dim=-1)], dim=-2)


def chunk_scan(q, k, v, g, beta, S, chunk: int = CHUNK):
    """The gated delta rule over one sequence in sub-chunks of `chunk` tokens (transformers
    torch_chunk_gated_delta_rule).

    q, k [T, H, Dk] (q already scaled), v [T, H, Dv], g [T, H] log decays, beta [T, H], S [H, Dk, Dv]; fp32. T is
    padded up to a multiple of `chunk` with beta = g = 0 tokens, which leave S unchanged. Returns o [T, H, Dv] and the
    final S."""
    T, H, Dk = k.shape
    L = min(chunk, T)
    pad = -T % L
    if pad:
        q, k, v, g, beta = (torch.cat([x, x.new_zeros((pad, *x.shape[1:]))]) for x in (q, k, v, g, beta))
    i = torch.arange(L, device=q.device)
    lower = i.view(-1, 1) >= i.view(1, -1)  # j <= i, the diagonal included
    strict = i.view(-1, 1) > i.view(1, -1)
    tri = lower.to(torch.float32)
    eye = (i.view(-1, 1) == i.view(1, -1)).to(torch.float32)
    outs = []
    for c in range((T + pad) // L):
        sl = slice(c * L, (c + 1) * L)
        qc, kc, vc = (x[sl].transpose(0, 1) for x in (q, k, v))  # [H, L, D]
        bc = beta[sl].transpose(0, 1).unsqueeze(-1)  # [H, L, 1]
        kb, vb = kc * bc, vc * bc
        G = g[sl].transpose(0, 1) @ tri.t()  # cumulative log decay [H, L]
        decay = torch.exp(torch.where(lower, G.unsqueeze(-1) - G.unsqueeze(-2), NEG))  # [H, L, L]
        A = (kb @ kc.transpose(-1, -2)) * decay
        qk = (qc @ kc.transpose(-1, -2)) * decay
        eG, gl = torch.exp(G).unsqueeze(-1), G[:, -1]  # gl [H]
        tail = torch.exp(gl.unsqueeze(-1) - G).unsqueeze(-1)  # [H, L, 1]
        s_decay = torch.exp(gl).view(H, 1, 1)
        Tm = _unit_lower_inverse(-torch.where(strict, A, torch.zeros_like(A)), eye)
        u = Tm @ vb  # [H, L, Dv]
        w = Tm @ (kb * eG)  # [H, L, Dk]
        vn = u - w @ S
        outs.append(((qc * eG) @ S + qk @ vn).transpose(0, 1))
        S = S * s_decay + (kc * tail).transpose(-1, -2) @ vn
    return torch.cat(outs)[:T], S


def recurrent_step(q, k, v, g, beta, S):
    """One token per row (transformers torch_recurrent_gated_delta_rule): q, k [B, H, Dk], v [B, H, Dv], g, beta [B, H],
    S [B, H, Dk, Dv]; fp32. Decay S, read k^T S, update S with the correction, then read q^T S."""
    S = S * torch.exp(g).view(*g.shape, 1, 1)
    delta = (v - (k.unsqueeze(-2) @ S).squeeze(-2)) * beta.unsqueeze(-1)
    S = S + k.unsqueeze(-1) * delta.unsqueeze(-2)
    return (q.unsqueeze(-2) @ S).squeeze(-2), S


def kernel_takes(spec: LinearSpec, x: torch.Tensor) -> bool:
    """Whether the chunk and sequence forms of this layer run the NKI delta-rule kernel: the opt-in is set, x is on a
    device (not the CPU) and both head dims are 128."""
    return GDN_KERNEL and x.device.type != "cpu" and spec.head_k_dim == 128 and spec.head_v_dim == 128


def _nki_chunk(q, k, v, g, beta, S):
    """chunk_scan's contract through kernels/delta_rule.py: q, k [T, H, 128] (q scaled), v [T, H, 128], g, beta [T, H],
    S [H, 128, 128]; fp32. The kernel pads T to whole 128-row tiles with beta = g = 0 and returns the first T rows."""
    from ..kernels import delta_rule

    return delta_rule.chunk(q, k, v, g, beta, S, keep_pad=False, ug=KERNEL_UNIT_GROUP)


def _write_rows(pool: torch.Tensor, rows: torch.Tensor, values: torch.Tensor) -> None:
    """pool[rows] = values. A one-row write also writes the scratch row (row 0 holds anything), so every write is a
    two-row index_put_."""
    if rows.shape[0] == 1:
        rows = torch.cat([rows, torch.zeros_like(rows)])
        values = torch.cat([values, values])
    pool.index_put_((rows,), values)


# -- the layer ----------------------------------------------------------------------------------


def heads_per_rank(spec: LinearSpec, tp: int) -> tuple[int, int]:
    """(key heads, value heads) on one of tp ranks."""
    if spec.num_k_heads % tp or spec.num_v_heads % tp:
        raise ValueError(f"tp={tp} does not divide {spec.num_k_heads} key / {spec.num_v_heads} value heads")
    return spec.num_k_heads // tp, spec.num_v_heads // tp


def init_mixer(layer: nn.Module, spec: LinearSpec, hidden_size: int, tp: int, dtype: torch.dtype) -> None:
    """Put the mixer's parameters and static attributes directly on `layer`, for one of `tp` ranks."""
    if spec.kind != "gdn":
        raise ValueError(f"linear attention kind {spec.kind!r}")
    layer.nk, layer.nv = heads_per_rank(spec, tp)
    dk, dv = spec.head_k_dim, spec.head_v_dim
    layer.conv_dim = 2 * layer.nk * dk + layer.nv * dv  # conv channels: q, then k, then v

    def p(*shape, dt=dtype):
        return nn.Parameter(torch.empty(*shape, dtype=dt), requires_grad=False)

    layer.in_qkv = p(layer.conv_dim, hidden_size)
    layer.in_z = p(layer.nv * dv, hidden_size)
    layer.in_b = p(layer.nv, hidden_size)
    layer.in_a = p(layer.nv, hidden_size)
    layer.conv_w = p(layer.conv_dim, spec.conv_kernel)
    layer.A_log = p(layer.nv, dt=torch.float32)
    layer.dt_bias = p(layer.nv, dt=torch.float32)
    layer.o_norm = p(dv)
    layer.out = p(hidden_size, layer.nv * dv)


def state_shape(layer: nn.Module, spec: LinearSpec) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Per-sequence (conv window, recurrent state) shapes on this rank."""
    return (spec.conv_kernel - 1, layer.conv_dim), (layer.nv, spec.head_k_dim, spec.head_v_dim)


def load_mixer(layer: nn.Module, spec: LinearSpec, ck, pre: str, rank: int, tp: int) -> None:
    """Fill the mixer from the checkpoint under `pre` (model.layers.{i}.) as rank `rank` of `tp`. Names:
    linear_attn.{in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv1d, out_proj, norm}.weight, linear_attn.dt_bias and
    linear_attn.A_log (Hugging Face Qwen/Qwen3.8-27B, model.safetensors.index.json)."""
    dk, dv = spec.head_k_dim, spec.head_v_dim
    kd_all, vd_all = spec.num_k_heads * dk, spec.num_v_heads * dv
    qs, vs = _part(kd_all, rank, tp), _part(vd_all, rank, tp)
    heads = _part(spec.num_v_heads, rank, tp)

    def shift(sl: slice, by: int) -> slice:
        return slice(sl.start + by, sl.stop + by)

    a = pre + "linear_attn."

    def put(param: torch.Tensor, t: torch.Tensor) -> None:
        param.data.copy_(t.to(param.dtype))

    # in_proj_qkv and conv1d hold the q, k and v channels in that order: this rank's rows of each.
    for name, param in (("in_proj_qkv.weight", layer.in_qkv), ("conv1d.weight", layer.conv_w)):
        put(param, torch.cat([ck.get(a + name, sl) for sl in (qs, shift(qs, kd_all), shift(vs, 2 * kd_all))]).reshape(
            param.shape))
    put(layer.in_z, ck.get(a + "in_proj_z.weight", vs))
    put(layer.in_b, ck.get(a + "in_proj_b.weight", heads))
    put(layer.in_a, ck.get(a + "in_proj_a.weight", heads))
    put(layer.dt_bias, ck.get(a + "dt_bias", heads))
    put(layer.A_log, ck.get(a + "A_log", heads))
    put(layer.o_norm, ck.get(a + "norm.weight"))
    put(layer.out, ck.get(a + "out_proj.weight", None, vs))


def mix(model, layer, x: torch.Tensor, positions: torch.Tensor, slot_mapping: torch.Tensor,
        state_slot: torch.Tensor | None, chunk: bool | None = None) -> torch.Tensor:
    """The mixer on a normalised input x [T, H]: the output projection before its all-reduce (see the module docstring
    for the batch forms). chunk: whether the call is one sequence's prefill chunk (the decoder passes it from the block
    table's rank, [P] against [B, P]); None tells the forms apart by the state slot's length, which cannot tell a chunk
    of 3 rows with a [row, ckpt_row, k] slot from a decode of 3 rows."""
    sp = layer.spec
    dt = model.dtype
    T, K = x.shape[0], sp.conv_kernel
    nk, nv, dk, dv = layer.nk, layer.nv, sp.head_k_dim, sp.head_v_dim
    qkv = F.linear(x, layer.in_qkv)  # [T, conv_dim]
    mid_row = mid_k = None
    if state_slot is None:
        form = "sequence"
    elif state_slot.dim() != 1:
        raise ValueError(f"state_slot {tuple(state_slot.shape)} matches no batch form of {T} tokens")
    elif state_slot.shape[0] == T and chunk is not True:
        form = "decode"
    elif state_slot.shape[0] == 1:
        form = "chunk"
    elif state_slot.shape[0] == 3 and (T > 3 or chunk is True):
        # [the sequence's row, the checkpoint's row, k]: the state and conv window after the chunk's first k real rows
        # also go to the checkpoint's row, so a later turn resumes there without the prefill having been split.
        form = "chunk"
        mid_row, mid_k = state_slot[1:2], state_slot[2]
        state_slot = state_slot[:1]
    else:
        raise ValueError(f"state_slot {tuple(state_slot.shape)} matches no batch form of {T} tokens")

    # The short conv over q, k, v, with the K - 1 previous inputs from the state.
    if form == "decode":
        keep = (positions > 0).view(T, 1, 1)
        prev = layer.conv_state[state_slot]
        prev = torch.where(keep, prev, torch.zeros_like(prev))
        xe = torch.cat([prev.to(qkv.dtype), qkv.unsqueeze(1)], dim=1)  # [B, K, D]
        y = _causal_conv(xe, layer.conv_w, 1)[:, 0]
        _write_rows(layer.conv_state, state_slot, xe[:, 1:].to(layer.conv_state.dtype))
    else:
        if form == "chunk":
            keep = (positions[:1] > 0).view(1, 1)
            prev = layer.conv_state[state_slot][0]
            prev = torch.where(keep, prev, torch.zeros_like(prev)).to(qkv.dtype)
            valid = slot_mapping >= model.page_size  # real tokens; padding writes the null page
        else:
            prev = qkv.new_zeros(K - 1, qkv.shape[1])
        xe = torch.cat([prev, qkv])  # [K - 1 + T, D]
        y = _causal_conv(xe, layer.conv_w, T)
        if form == "chunk":
            # The last K - 1 inputs of the sequence: rows n .. n + K - 2 of xe, for n real tokens.
            win = xe.index_select(0, valid.sum() + torch.arange(K - 1, device=xe.device))
            win = win.unsqueeze(0).to(layer.conv_state.dtype)
            if mid_k is None:
                _write_rows(layer.conv_state, state_slot, win)
            else:  # and the K - 1 inputs before row k: rows k .. k + K - 2 of xe
                at = mid_k + torch.arange(K - 1, device=xe.device)
                mid = xe.index_select(0, at).unsqueeze(0).to(layer.conv_state.dtype)
                _write_rows(layer.conv_state, torch.cat([state_slot, mid_row]), torch.cat([win, mid]))
    y = F.silu(y.to(dt))
    kd = nk * dk
    q = y[:, :kd].reshape(T, nk, dk)  # explicit slices, not torch.split
    k = y[:, kd : 2 * kd].reshape(T, nk, dk)
    v = y[:, 2 * kd :].reshape(T, nv, dv)

    z = F.linear(x, layer.in_z).reshape(T, nv, dv)
    beta = torch.sigmoid(F.linear(x, layer.in_b)).float()
    g = -torch.exp(layer.A_log) * _softplus(F.linear(x, layer.in_a).float() + layer.dt_bias)  # [T, nv]
    q, k = _l2norm(q.float()), _l2norm(k.float())
    q = q * dk**-0.5
    v = v.float()
    scan = _nki_chunk if kernel_takes(sp, x) else chunk_scan
    if nv != nk:  # each key head serves nv / nk consecutive value heads (repeat_interleave)
        q = q.unsqueeze(2).expand(T, nk, nv // nk, dk).reshape(T, nv, dk)
        k = k.unsqueeze(2).expand(T, nk, nv // nk, dk).reshape(T, nv, dk)

    if form == "decode":
        S = layer.rec_state[state_slot]
        S = torch.where(keep.view(T, 1, 1, 1), S, torch.zeros_like(S))
        o, S = recurrent_step(q, k, v, g, beta, S)
        _write_rows(layer.rec_state, state_slot, S)
    elif form == "chunk":
        S = layer.rec_state[state_slot][0]
        S = torch.where(keep.view(1, 1, 1), S, torch.zeros_like(S))
        vf = valid.view(T, 1)
        beta = torch.where(vf, beta, torch.zeros_like(beta))  # padding leaves the state untouched
        g = torch.where(vf, g, torch.zeros_like(g))
        o, S_end = scan(q, k, v, g, beta, S)
        if mid_k is None:
            _write_rows(layer.rec_state, state_slot, S_end.unsqueeze(0))
        else:
            # The state after the first k rows: the same scan with the rows from k on masked as padding, so the
            # checkpoint costs a second scan over the chunk, not a split of it.
            mf = vf & (torch.arange(T, device=vf.device).view(T, 1) < mid_k)
            _, S_mid = scan(q, k, v, torch.where(mf, g, torch.zeros_like(g)),
                            torch.where(mf, beta, torch.zeros_like(beta)), S)
            _write_rows(layer.rec_state, torch.cat([state_slot, mid_row]), torch.stack([S_end, S_mid]))
    else:
        o, _ = scan(q, k, v, g, beta, q.new_zeros(nv, dk, dv))

    # Gated RMSNorm per head (Qwen3_5RMSNormGated: the weight times the normalised value in the model dtype), then the
    # output projection.
    of = o.to(dt).float()
    of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + model.cfg.rms_norm_eps)
    of = layer.o_norm * of.to(dt)
    o = (of * F.silu(z.float())).to(dt)
    return F.linear(o.reshape(T, nv * dv), layer.out)
