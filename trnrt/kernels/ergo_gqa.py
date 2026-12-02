"""Trn2 (NeuronCore-v3) NKI GQA rank kernel + reference for Amazon Ergo at TP=64.

At TP=64 each core owns 1 Q head (d=128) and 1 replicated KV head (d=128), handling both local
sliding-window (W=512, GPT-J complex RoPE) and global NoPE layers.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..models.ergo import apply_gptj_rope

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:  # pragma: no cover
    nki = None
    nisa = None
    nl = None

HEAD_DIM = 128


def ergo_gqa_rank_torch_ref(
    x_bf16: torch.Tensor,  # [S, H]
    wqkv: torch.Tensor,  # [384, H] (1 Q head + 1 K head + 1 V head)
    wo: torch.Tensor,  # [H, 128]
    q_norm_w: torch.Tensor,  # [128] FP32
    k_norm_w: torch.Tensor,  # [128] FP32
    cos: torch.Tensor | None,  # [S, 64] FP32
    sin: torch.Tensor | None,  # [S, 64] FP32
    *,
    is_local: bool,
    window: int = 512,
    eps: float = 1e-12,
    scaling: float | None = None,
) -> torch.Tensor:
    """Torch reference partial output [S, H] for one TP=64 Ergo attention rank."""
    seq = x_bf16.shape[0]
    scale = (HEAD_DIM**-0.5) if scaling is None else float(scaling)
    qkv = F.linear(x_bf16.to(torch.bfloat16), wqkv)
    q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
    q = F.rms_norm(q.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), q_norm_w.float(), eps).to(torch.bfloat16)
    k = F.rms_norm(k.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), k_norm_w.float(), eps).to(torch.bfloat16)
    v = v.view(1, seq, 1, HEAD_DIM)
    if is_local and cos is not None and sin is not None:
        q = apply_gptj_rope(q, cos[None, :, :], sin[None, :, :])
        k = apply_gptj_rope(k, cos[None, :, :], sin[None, :, :])

    idx = torch.arange(seq, device=x_bf16.device)
    dist = idx[:, None] - idx[None, :]
    mask = dist >= 0
    if is_local:
        mask = mask & (dist < window)
    ctx = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask,
        scale=scale,
        is_causal=False,
    )
    return F.linear(ctx.view(seq, HEAD_DIM), wo)


if nki is not None:

    @nki.jit
    def ergo_gqa_rank_attn_kernel(
        q_in,  # bf16 [128, S] (normalized + rotated Q for 1 head)
        k_in,  # bf16 [128, S] (normalized + rotated K for 1 head)
        v_in,  # bf16 [128, S] (V for 1 head)
        mask_f32,  # float32 [S, S] (0.0 allowed, -1e9 masked)
        scale_f32: float,
    ):
        """Compute attention context [128, S] for S <= 128 tokens via TensorE Q^T K and P V."""
        seq = q_in.shape[1]
        q_sb = nl.ndarray((HEAD_DIM, seq), dtype=nl.bfloat16, buffer=nl.sbuf)
        k_sb = nl.ndarray((HEAD_DIM, seq), dtype=nl.bfloat16, buffer=nl.sbuf)
        v_sb = nl.ndarray((HEAD_DIM, seq), dtype=nl.bfloat16, buffer=nl.sbuf)
        m_sb = nl.ndarray((seq, seq), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb, src=q_in)
        nisa.dma_copy(dst=k_sb, src=k_in)
        nisa.dma_copy(dst=v_sb, src=v_in)
        nisa.dma_copy(dst=m_sb, src=mask_f32)

        # Compute Q^T K with stationary=q_sb[128, S_q], moving=k_sb[128, S_k] -> sc_qs[S_q, S_k].
        sc_qs_p = nl.ndarray((seq, seq), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=sc_qs_p, stationary=q_sb, moving=k_sb, accumulate=False)
        sc_qs = nl.ndarray((seq, seq), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sc_qs, data=sc_qs_p, op0=nl.multiply, operand0=float(scale_f32))
        nisa.tensor_tensor(dst=sc_qs, data1=sc_qs, data2=m_sb, op=nl.add)

        row_max = nl.ndarray((seq, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=row_max, op=nl.max, data=sc_qs, axis=1)
        shifted = nl.ndarray((seq, seq), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=shifted, data=sc_qs, op0=nl.subtract, operand0=row_max)
        probs = nl.ndarray((seq, seq), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=probs, op=nl.exp, data=shifted)
        row_sum = nl.ndarray((seq, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=row_sum, op=nl.add, data=probs, axis=1)
        inv_sum = nl.ndarray((seq, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv_sum, data=row_sum)
        probs_n = nl.ndarray((seq, seq), dtype=nl.bfloat16, buffer=nl.sbuf)
        probs_f = nl.ndarray((seq, seq), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=probs_f, data=probs, op0=nl.multiply, operand0=inv_sum)
        nisa.tensor_copy(dst=probs_n, src=probs_f)

        # Transpose probs_n [S_q, S_k] -> probs_t [S_k, S_q] and v_sb [128, S_k] -> v_t [S_k, 128]
        # via nc_transpose on PSUM (gen3+ requires transpose PSUM dst dtype == input dtype), then compute context [S_q, 128] = probs @ V.
        probs_t_p = nl.ndarray((seq, seq), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=probs_t_p, data=probs_n)
        probs_t = nl.ndarray((seq, seq), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=probs_t, src=probs_t_p)

        v_t_p = nl.ndarray((seq, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=v_t_p, data=v_sb)
        v_t = nl.ndarray((seq, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=v_t, src=v_t_p)

        ctx_p = nl.ndarray((seq, HEAD_DIM), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ctx_p, stationary=probs_t, moving=v_t, accumulate=False)
        ctx_sb = nl.ndarray((seq, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ctx_sb, src=ctx_p)
        ctx_hbm = nl.ndarray((seq, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=ctx_hbm, src=ctx_sb)
        return ctx_hbm


def run_ergo_gqa_rank(
    x_bf16: torch.Tensor,
    wqkv: torch.Tensor,
    wo: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    is_local: bool,
    window: int = 512,
    eps: float = 1e-12,
    simulate: bool = False,
) -> torch.Tensor:
    """Run one TP=64 Ergo attention rank, using NKI kernel for core attention when S <= 128."""
    seq = x_bf16.shape[0]
    if nki is None:
        raise RuntimeError("nki package is required for run_ergo_gqa_rank; refusing silent fallback to torch reference")
    if seq > 128:
        raise ValueError(f"run_ergo_gqa_rank NKI kernel supports seq <= 128, got seq={seq}; use run_ergo_gqa_decode")

    scale = math.pow(HEAD_DIM, -0.5)
    qkv = F.linear(x_bf16.to(torch.bfloat16), wqkv)
    q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
    q = F.rms_norm(q.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), q_norm_w.float(), eps).to(torch.bfloat16)
    k = F.rms_norm(k.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), k_norm_w.float(), eps).to(torch.bfloat16)
    if is_local and cos is not None and sin is not None:
        q = apply_gptj_rope(q, cos[None, :, :], sin[None, :, :])
        k = apply_gptj_rope(k, cos[None, :, :], sin[None, :, :])

    idx = torch.arange(seq, device=x_bf16.device)
    dist = idx[:, None] - idx[None, :]
    allow = dist >= 0
    if is_local:
        allow = allow & (dist < window)
    mask_f32 = torch.where(
        allow, torch.zeros_like(dist, dtype=torch.float32), torch.full_like(dist, -1e9, dtype=torch.float32)
    )

    qt = q.view(seq, HEAD_DIM).t().contiguous()
    kt = k.view(seq, HEAD_DIM).t().contiguous()
    vt = v.view(seq, HEAD_DIM).t().contiguous()

    if simulate:
        import ml_dtypes

        ctx_np = nki.simulate(ergo_gqa_rank_attn_kernel)(
            qt.detach().float().numpy().astype(ml_dtypes.bfloat16),
            kt.detach().float().numpy().astype(ml_dtypes.bfloat16),
            vt.detach().float().numpy().astype(ml_dtypes.bfloat16),
            mask_f32.detach().numpy(),
            scale,
        )
        ctx = torch.from_numpy(ctx_np.astype(np.float32)).to(dtype=torch.bfloat16, device=x_bf16.device)
    else:
        ctx = ergo_gqa_rank_attn_kernel(qt, kt, vt, mask_f32, scale)
    return F.linear(ctx, wo)


KV_BLOCK = 128


def pack_kv_cache_blocks(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [B, S_kv, 128] KV caches into [B, N_blk, 128, 128] Neuron TensorE blocks.

    Returns (k_blocks, v_blocks) where:
      - k_blocks: [B, N_blk, 128_d, 128_k] for direct Q^T K matmul
      - v_blocks: [B, N_blk, 128_k, 128_d] for direct P V matmul without runtime transpose
    """
    bsz, s_kv, d = k_cache.shape
    if d != HEAD_DIM or s_kv % KV_BLOCK != 0 or v_cache.shape != k_cache.shape:
        raise ValueError(
            f"Expected K/V [B, S_kv % 128 == 0, 128], got {tuple(k_cache.shape)} and {tuple(v_cache.shape)}"
        )
    n_blk = s_kv // KV_BLOCK
    k_blocks = k_cache.view(bsz, n_blk, KV_BLOCK, HEAD_DIM).permute(0, 1, 3, 2).contiguous()
    v_blocks = v_cache.view(bsz, n_blk, KV_BLOCK, HEAD_DIM).contiguous()
    return k_blocks, v_blocks


def build_decode_kv_mask(
    bsz: int,
    s_kv: int,
    kv_lens: torch.Tensor,
    *,
    is_local: bool,
    window: int = 512,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build [B, S_kv // 128, 1, 128] additive FP32 mask for decode S_q=1."""
    if s_kv % KV_BLOCK != 0:
        raise ValueError(f"s_kv must be a multiple of {KV_BLOCK}, got {s_kv}")
    pos = torch.arange(s_kv, device=device)[None, :]  # [1, S_kv]
    lens = kv_lens.to(device=device, dtype=torch.long).view(bsz, 1)
    allow = pos < lens
    if is_local:
        allow = allow & (pos >= (lens - int(window)))
    mask = torch.where(
        allow, torch.zeros_like(pos, dtype=torch.float32), torch.full_like(pos, -1e9, dtype=torch.float32)
    )
    return mask.view(bsz, s_kv // KV_BLOCK, 1, KV_BLOCK).contiguous()


def ergo_gqa_decode_torch_ref(
    q_bf16: torch.Tensor,  # [B, 128] already rms-normed & rotated for current token
    k_cache: torch.Tensor,  # [B, S_kv, 128] already rms-normed & rotated
    v_cache: torch.Tensor,  # [B, S_kv, 128]
    kv_lens: torch.Tensor,  # [B] int64 valid KV lengths (including current token)
    wo: torch.Tensor,  # [H, 128]
    *,
    is_local: bool,
    window: int = 512,
    scaling: float | None = None,
) -> torch.Tensor:
    """Exact Torch reference [B, H] for single-token decode (S_q=1) over cached K/V [B, S_kv, 128]."""
    bsz, s_kv, _ = k_cache.shape
    scale = (HEAD_DIM**-0.5) if scaling is None else float(scaling)
    scores = torch.bmm(q_bf16.float().unsqueeze(1), k_cache.float().transpose(1, 2)) * scale  # [B, 1, S_kv]
    pos = torch.arange(s_kv, device=q_bf16.device)[None, None, :]
    lens = kv_lens.to(device=q_bf16.device, dtype=torch.long).view(bsz, 1, 1)
    allow = pos < lens
    if is_local:
        allow = allow & (pos >= (lens - int(window)))
    scores = scores.masked_fill(~allow, float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
    ctx = torch.bmm(probs.float(), v_cache.float()).squeeze(1).to(torch.bfloat16)
    return F.linear(ctx, wo)


if nki is not None:

    @nki.jit
    def ergo_gqa_decode_kernel(
        q_in,  # bf16 [128, B]
        k_blocks,  # bf16 [B, N_blk, 128_d, 128_k]
        v_blocks,  # bf16 [B, N_blk, 128_k, 128_d]
        mask_blocks,  # float32 [B, N_blk, 1, 128_k]
        scale_f32: float,
        rev: int = 0,
    ):
        """Streaming online-softmax KV-cache decode kernel [B, 128] for S_kv >= 128.

        Uses 4-block (512-token) KV tiling when N_blk % 4 == 0, a 2-slot SBUF DMA prefetch ring,
        and LNC=2 split-KV across both physical cores with nisa.sendrecv merge when B == 1.
        """
        bsz = k_blocks.shape[0]
        n_blk = k_blocks.shape[1]
        tile_blks = 4 if n_blk % 4 == 0 else 1
        tile_kv = tile_blks * KV_BLOCK
        n_tiles = n_blk // tile_blks

        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() else (1, 0)
        split_kv = npg == 2 and bsz == 1 and n_tiles >= 2

        out_hbm = nl.ndarray((bsz, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if split_kv:
            state_sb = nl.ndarray((1, 2 + HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)
            rcv_state = nl.ndarray((1, 2 + HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)

        q_sb = nl.ndarray((HEAD_DIM, bsz), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb, src=q_in)

        k_ring = (
            nl.ndarray((HEAD_DIM, tile_kv), dtype=nl.bfloat16, buffer=nl.sbuf),
            nl.ndarray((HEAD_DIM, tile_kv), dtype=nl.bfloat16, buffer=nl.sbuf),
        )
        v_ring = (
            nl.ndarray((KV_BLOCK, tile_blks * HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf),
            nl.ndarray((KV_BLOCK, tile_blks * HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf),
        )
        m_ring = (
            nl.ndarray((1, tile_kv), dtype=nl.float32, buffer=nl.sbuf),
            nl.ndarray((1, tile_kv), dtype=nl.float32, buffer=nl.sbuf),
        )

        sc_p = nl.ndarray((1, tile_kv), dtype=nl.float32, buffer=nl.psum)
        sc_sb = nl.ndarray((1, tile_kv), dtype=nl.float32, buffer=nl.sbuf)
        blk_max = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        new_max = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        diff_m = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        alpha = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        shifted = nl.ndarray((1, tile_kv), dtype=nl.float32, buffer=nl.sbuf)
        probs = nl.ndarray((1, tile_kv), dtype=nl.float32, buffer=nl.sbuf)
        blk_sum = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_scaled = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        probs_bf = nl.ndarray((1, tile_kv), dtype=nl.bfloat16, buffer=nl.sbuf)
        probs_t_p = nl.ndarray((KV_BLOCK, 1), dtype=nl.bfloat16, buffer=nl.psum)
        probs_t = nl.ndarray((KV_BLOCK, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        pv_p = nl.ndarray((1, HEAD_DIM), dtype=nl.float32, buffer=nl.psum)
        pv_sb = nl.ndarray((1, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)
        acc_scaled = nl.ndarray((1, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)

        m_sb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_sb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        acc_sb = nl.ndarray((1, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)
        inv_l = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        out_row = nl.ndarray((1, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf)

        if split_kv:
            t_lo, t_hi = (0, n_tiles // 2) if pid == 0 else (n_tiles // 2, n_tiles)
            b_list = (0,)
        else:
            t_lo, t_hi = 0, n_tiles
            b_list = range(pid, bsz, npg)

        n_local_tiles = t_hi - t_lo
        for b in b_list:
            nisa.memset(dst=m_sb, value=-1e9)
            nisa.memset(dst=l_sb, value=0.0)
            nisa.memset(dst=acc_sb, value=0.0)
            q_col = q_sb[:, b : b + 1]

            for it in range(-1, n_local_tiles):
                tl = it + 1
                if 0 <= tl < n_local_tiles:
                    slot = tl % 2
                    b_base = t_lo + tl
                    for j in range(tile_blks):
                        blk_idx = b_base * tile_blks + j
                        k_off = j * KV_BLOCK
                        v_off = j * HEAD_DIM
                        nisa.dma_copy(
                            dst=k_ring[slot][:, k_off : k_off + KV_BLOCK],
                            src=k_blocks[b, blk_idx, :, :],
                        )
                        nisa.dma_copy(
                            dst=v_ring[slot][:, v_off : v_off + HEAD_DIM],
                            src=v_blocks[b, blk_idx, :, :],
                        )
                        nisa.dma_copy(
                            dst=m_ring[slot][:, k_off : k_off + KV_BLOCK],
                            src=mask_blocks[b, blk_idx, :, :],
                        )

                tc = it
                if 0 <= tc < n_local_tiles:
                    slot = tc % 2
                    nisa.nc_matmul(dst=sc_p, stationary=q_col, moving=k_ring[slot], accumulate=False)
                    nisa.tensor_scalar(dst=sc_sb, data=sc_p, op0=nl.multiply, operand0=float(scale_f32))
                    nisa.tensor_tensor(dst=sc_sb, data1=sc_sb, data2=m_ring[slot], op=nl.add)

                    nisa.tensor_reduce(dst=blk_max, op=nl.max, data=sc_sb, axis=1)
                    nisa.tensor_tensor(dst=new_max, data1=m_sb, data2=blk_max, op=nl.maximum)
                    nisa.tensor_tensor(dst=diff_m, data1=m_sb, data2=new_max, op=nl.subtract)
                    nisa.activation(dst=alpha, op=nl.exp, data=diff_m)

                    nisa.tensor_scalar(dst=shifted, data=sc_sb, op0=nl.subtract, operand0=new_max)
                    nisa.activation(dst=probs, op=nl.exp, data=shifted)
                    nisa.tensor_reduce(dst=blk_sum, op=nl.add, data=probs, axis=1)

                    nisa.tensor_tensor(dst=l_scaled, data1=l_sb, data2=alpha, op=nl.multiply)
                    nisa.tensor_tensor(dst=l_sb, data1=l_scaled, data2=blk_sum, op=nl.add)
                    nisa.tensor_copy(dst=m_sb, src=new_max)

                    nisa.tensor_copy(dst=probs_bf, src=probs)
                    for j in range(tile_blks):
                        k_off = j * KV_BLOCK
                        v_off = j * HEAD_DIM
                        nisa.nc_transpose(dst=probs_t_p, data=probs_bf[:, k_off : k_off + KV_BLOCK])
                        nisa.tensor_copy(dst=probs_t, src=probs_t_p)
                        nisa.nc_matmul(
                            dst=pv_p,
                            stationary=probs_t,
                            moving=v_ring[slot][:, v_off : v_off + HEAD_DIM],
                            accumulate=j > 0,
                        )
                    nisa.tensor_copy(dst=pv_sb, src=pv_p)

                    nisa.tensor_scalar(dst=acc_scaled, data=acc_sb, op0=nl.multiply, operand0=alpha)
                    nisa.tensor_tensor(dst=acc_sb, data1=acc_scaled, data2=pv_sb, op=nl.add)

            if not split_kv:
                nisa.reciprocal(dst=inv_l, data=l_sb)
                nisa.tensor_scalar(dst=acc_sb, data=acc_sb, op0=nl.multiply, operand0=inv_l)
                nisa.tensor_copy(dst=out_row, src=acc_sb)
                nisa.dma_copy(dst=out_hbm[b : b + 1, :], src=out_row)

        if split_kv:
            oth = 1 - pid
            nisa.tensor_copy(dst=state_sb[:, 0:1], src=m_sb)
            nisa.tensor_copy(dst=state_sb[:, 1:2], src=l_sb)
            nisa.tensor_copy(dst=state_sb[:, 2 : 2 + HEAD_DIM], src=acc_sb)
            nisa.sendrecv(src=state_sb, dst=rcv_state, send_to_rank=oth, recv_from_rank=oth, pipe_id=0)
            if pid == 0:
                m_oth = rcv_state[:, 0:1]
                l_oth = rcv_state[:, 1:2]
                acc_oth = rcv_state[:, 2 : 2 + HEAD_DIM]
                m_both = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                w0 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                w1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                diff0 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                diff1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                l0 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                l1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                acc_oth_scaled = nl.ndarray((1, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)

                nisa.tensor_tensor(dst=m_both, data1=m_sb, data2=m_oth, op=nl.maximum)
                nisa.tensor_tensor(dst=diff0, data1=m_sb, data2=m_both, op=nl.subtract)
                nisa.tensor_tensor(dst=diff1, data1=m_oth, data2=m_both, op=nl.subtract)
                nisa.activation(dst=w0, op=nl.exp, data=diff0)
                nisa.activation(dst=w1, op=nl.exp, data=diff1)

                nisa.tensor_tensor(dst=l0, data1=l_sb, data2=w0, op=nl.multiply)
                nisa.tensor_tensor(dst=l1, data1=l_oth, data2=w1, op=nl.multiply)
                nisa.tensor_tensor(dst=l_sb, data1=l0, data2=l1, op=nl.add)

                nisa.tensor_scalar(dst=acc_scaled, data=acc_sb, op0=nl.multiply, operand0=w0)
                nisa.tensor_scalar(dst=acc_oth_scaled, data=acc_oth, op0=nl.multiply, operand0=w1)
                nisa.tensor_tensor(dst=acc_sb, data1=acc_scaled, data2=acc_oth_scaled, op=nl.add)

                nisa.reciprocal(dst=inv_l, data=l_sb)
                nisa.tensor_scalar(dst=acc_sb, data=acc_sb, op0=nl.multiply, operand0=inv_l)
                nisa.tensor_copy(dst=out_row, src=acc_sb)
                nisa.dma_copy(dst=out_hbm[0:1, :], src=out_row)

        if npg > 1:
            nisa.core_barrier(data=out_hbm, cores=(0, 1))

        return out_hbm

    @nki.jit
    def ergo_gqa_prefill_kernel(
        q_blocks,  # bf16 [N_q, 128_d, 128_q]
        k_blocks,  # bf16 [N_k, 128_d, 128_k]
        v_blocks,  # bf16 [N_k, 128_k, 128_d]
        diag_mask_f32,  # float32 [128_q, 128_k]
        win_mask_f32,  # float32 [128_q, 128_k]
        scale_f32: float,
        is_local: int = 0,
        window_blks: int = 4,
        rev: int = 0,
    ):
        """Causal / sliding-window flash-attention prefill kernel [N_q, 128_q, 128_d] for S divisible by 128.

        Processes 128x128 Q/K/V blocks with a 2-slot K/V SBUF prefetch ring, online softmax in FP32,
        and LNC=2 Q-tile sharding across both physical NeuronCores.
        """
        n_q = q_blocks.shape[0]
        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() else (1, 0)

        out_hbm = nl.ndarray((n_q, KV_BLOCK, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        q_sb = nl.ndarray((HEAD_DIM, KV_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf)
        k_ring = (
            nl.ndarray((HEAD_DIM, KV_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf),
            nl.ndarray((HEAD_DIM, KV_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf),
        )
        v_ring = (
            nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf),
            nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf),
        )
        diag_sb = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.float32, buffer=nl.sbuf)
        win_sb = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=diag_sb, src=diag_mask_f32)
        if is_local != 0:
            nisa.dma_copy(dst=win_sb, src=win_mask_f32)

        sc_p = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.float32, buffer=nl.psum)
        sc_sb = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.float32, buffer=nl.sbuf)
        blk_max = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        new_max = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        diff_m = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        alpha = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        shifted = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.float32, buffer=nl.sbuf)
        probs = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.float32, buffer=nl.sbuf)
        blk_sum = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_scaled = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        probs_bf = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf)
        probs_t_p = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.bfloat16, buffer=nl.psum)
        probs_t = nl.ndarray((KV_BLOCK, KV_BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf)
        pv_p = nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.float32, buffer=nl.psum)
        pv_sb = nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)
        acc_scaled = nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)

        m_sb = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_sb = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        acc_sb = nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.float32, buffer=nl.sbuf)
        inv_l = nl.ndarray((KV_BLOCK, 1), dtype=nl.float32, buffer=nl.sbuf)
        out_bf = nl.ndarray((KV_BLOCK, HEAD_DIM), dtype=nl.bfloat16, buffer=nl.sbuf)

        for qb in range(pid, n_q, npg):
            nisa.dma_copy(dst=q_sb, src=q_blocks[qb, :, :])
            nisa.memset(dst=m_sb, value=-1e9)
            nisa.memset(dst=l_sb, value=0.0)
            nisa.memset(dst=acc_sb, value=0.0)

            kb_start = max(0, qb - window_blks) if is_local != 0 else 0
            n_kv_blks = qb - kb_start + 1

            for it in range(-1, n_kv_blks):
                kl_off = it + 1
                if 0 <= kl_off < n_kv_blks:
                    kb_load = kb_start + kl_off
                    slot = kl_off % 2
                    nisa.dma_copy(dst=k_ring[slot], src=k_blocks[kb_load, :, :])
                    nisa.dma_copy(dst=v_ring[slot], src=v_blocks[kb_load, :, :])

                kc_off = it
                if 0 <= kc_off < n_kv_blks:
                    kb_cur = kb_start + kc_off
                    slot = kc_off % 2
                    nisa.nc_matmul(dst=sc_p, stationary=q_sb, moving=k_ring[slot], accumulate=False)
                    nisa.tensor_scalar(dst=sc_sb, data=sc_p, op0=nl.multiply, operand0=float(scale_f32))
                    if kb_cur == qb:
                        nisa.tensor_tensor(dst=sc_sb, data1=sc_sb, data2=diag_sb, op=nl.add)
                    elif is_local != 0 and (qb - kb_cur) == window_blks:
                        nisa.tensor_tensor(dst=sc_sb, data1=sc_sb, data2=win_sb, op=nl.add)

                    nisa.tensor_reduce(dst=blk_max, op=nl.max, data=sc_sb, axis=1)
                    nisa.tensor_tensor(dst=new_max, data1=m_sb, data2=blk_max, op=nl.maximum)
                    nisa.tensor_tensor(dst=diff_m, data1=m_sb, data2=new_max, op=nl.subtract)
                    nisa.activation(dst=alpha, op=nl.exp, data=diff_m)

                    nisa.tensor_scalar(dst=shifted, data=sc_sb, op0=nl.subtract, operand0=new_max)
                    nisa.activation(dst=probs, op=nl.exp, data=shifted)
                    nisa.tensor_reduce(dst=blk_sum, op=nl.add, data=probs, axis=1)

                    nisa.tensor_tensor(dst=l_scaled, data1=l_sb, data2=alpha, op=nl.multiply)
                    nisa.tensor_tensor(dst=l_sb, data1=l_scaled, data2=blk_sum, op=nl.add)
                    nisa.tensor_copy(dst=m_sb, src=new_max)

                    nisa.tensor_copy(dst=probs_bf, src=probs)
                    nisa.nc_transpose(dst=probs_t_p, data=probs_bf)
                    nisa.tensor_copy(dst=probs_t, src=probs_t_p)
                    nisa.nc_matmul(dst=pv_p, stationary=probs_t, moving=v_ring[slot], accumulate=False)
                    nisa.tensor_copy(dst=pv_sb, src=pv_p)

                    nisa.tensor_scalar(dst=acc_scaled, data=acc_sb, op0=nl.multiply, operand0=alpha)
                    nisa.tensor_tensor(dst=acc_sb, data1=acc_scaled, data2=pv_sb, op=nl.add)

            nisa.reciprocal(dst=inv_l, data=l_sb)
            nisa.tensor_scalar(dst=acc_sb, data=acc_sb, op0=nl.multiply, operand0=inv_l)
            nisa.tensor_copy(dst=out_bf, src=acc_sb)
            nisa.dma_copy(dst=out_hbm[qb, :, :], src=out_bf)

        if npg > 1:
            nisa.core_barrier(data=out_hbm, cores=(0, 1))

        return out_hbm

else:
    ergo_gqa_decode_kernel = None
    ergo_gqa_prefill_kernel = None


def build_prefill_tile_masks(device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return static 128x128 diag and sliding-window boundary float32 additive masks."""
    idx = torch.arange(KV_BLOCK, device=device)
    diag = torch.where(idx[:, None] >= idx[None, :], 0.0, -1e9).to(torch.float32)
    win = torch.where(idx[:, None] < idx[None, :], 0.0, -1e9).to(torch.float32)
    return diag.contiguous(), win.contiguous()


def pack_prefill_qkv_blocks(
    q_bf16: torch.Tensor,  # [S, 128]
    k_bf16: torch.Tensor,  # [S, 128]
    v_bf16: torch.Tensor,  # [S, 128]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pad S to a multiple of 128 and pack Q/K [N, 128_d, 128_s] and V [N, 128_s, 128_d]."""
    seq = q_bf16.shape[0]
    pad_seq = ((seq + KV_BLOCK - 1) // KV_BLOCK) * KV_BLOCK
    if pad_seq != seq:
        pad = pad_seq - seq
        q_bf16 = F.pad(q_bf16, (0, 0, 0, pad))
        k_bf16 = F.pad(k_bf16, (0, 0, 0, pad))
        v_bf16 = F.pad(v_bf16, (0, 0, 0, pad))
    n_blk = pad_seq // KV_BLOCK
    q_blocks = q_bf16.to(torch.bfloat16).view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
    k_blocks = k_bf16.to(torch.bfloat16).view(n_blk, KV_BLOCK, HEAD_DIM).permute(0, 2, 1).contiguous()
    v_blocks = v_bf16.to(torch.bfloat16).view(n_blk, KV_BLOCK, HEAD_DIM).contiguous()
    return q_blocks, k_blocks, v_blocks, seq


def run_ergo_gqa_prefill_qkv(
    q_bf16: torch.Tensor,  # [S, 128]
    k_bf16: torch.Tensor,  # [S, 128]
    v_bf16: torch.Tensor,  # [S, 128]
    wo: torch.Tensor,  # [H, 128]
    *,
    is_local: bool,
    window: int = 512,
    scaling: float | None = None,
    simulate: bool = False,
    grid: int = 2,
) -> torch.Tensor:
    """Execute one TP=64 Ergo prefill attention rank [S, H] for arbitrary seq len S."""
    if nki is None:
        raise RuntimeError(
            "nki package is required for run_ergo_gqa_prefill_qkv; refusing silent fallback to torch reference"
        )
    if window % KV_BLOCK != 0:
        raise ValueError(f"prefill kernel requires window divisible by {KV_BLOCK}, got {window}")
    scale = (HEAD_DIM**-0.5) if scaling is None else float(scaling)
    q_blocks, k_blocks, v_blocks, seq = pack_prefill_qkv_blocks(q_bf16, k_bf16, v_bf16)
    diag_mask, win_mask = build_prefill_tile_masks(device=q_bf16.device)
    win_blks = window // KV_BLOCK
    local_flag = 1 if is_local else 0
    if simulate:
        import ml_dtypes

        kern = ergo_gqa_prefill_kernel[grid] if grid > 1 else ergo_gqa_prefill_kernel
        ctx_np = nki.simulate(kern)(
            q_blocks.detach().float().numpy().astype(ml_dtypes.bfloat16),
            k_blocks.detach().float().numpy().astype(ml_dtypes.bfloat16),
            v_blocks.detach().float().numpy().astype(ml_dtypes.bfloat16),
            diag_mask.detach().numpy(),
            win_mask.detach().numpy(),
            scale,
            local_flag,
            win_blks,
        )
        ctx = torch.from_numpy(ctx_np.astype(np.float32)).to(dtype=torch.bfloat16, device=q_bf16.device)
    else:
        ctx = ergo_gqa_prefill_kernel(q_blocks, k_blocks, v_blocks, diag_mask, win_mask, scale, local_flag, win_blks)
    ctx_flat = ctx.reshape(-1, HEAD_DIM)[:seq]
    return F.linear(ctx_flat, wo)


def run_ergo_gqa_prefill(
    x_bf16: torch.Tensor,
    wqkv: torch.Tensor,
    wo: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    is_local: bool,
    window: int = 512,
    eps: float = 1e-12,
    scaling: float | None = None,
    simulate: bool = False,
    grid: int = 2,
) -> torch.Tensor:
    """Compute QKV projections, RMSNorm, RoPE, and run ergo_gqa_prefill_kernel for [S, H]."""
    seq = x_bf16.shape[0]
    qkv = F.linear(x_bf16.to(torch.bfloat16), wqkv)
    q, k, v = qkv.split((HEAD_DIM, HEAD_DIM, HEAD_DIM), dim=-1)
    q = F.rms_norm(q.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), q_norm_w.float(), eps).to(torch.bfloat16)
    k = F.rms_norm(k.view(1, seq, 1, HEAD_DIM), (HEAD_DIM,), k_norm_w.float(), eps).to(torch.bfloat16)
    if is_local and cos is not None and sin is not None:
        q = apply_gptj_rope(q, cos[None, :, :], sin[None, :, :])
        k = apply_gptj_rope(k, cos[None, :, :], sin[None, :, :])
    return run_ergo_gqa_prefill_qkv(
        q.view(seq, HEAD_DIM),
        k.view(seq, HEAD_DIM),
        v.view(seq, HEAD_DIM),
        wo,
        is_local=is_local,
        window=window,
        scaling=scaling,
        simulate=simulate,
        grid=grid,
    )


def run_ergo_gqa_decode(
    q_bf16: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_lens: torch.Tensor,
    wo: torch.Tensor,
    *,
    is_local: bool,
    window: int = 512,
    scaling: float | None = None,
    simulate: bool = False,
    grid: int = 2,
) -> torch.Tensor:
    """Execute one TP=64 Ergo decode attention rank (S_q=1 over cached K/V [B, S_kv, 128])."""
    bsz, s_kv, _ = k_cache.shape
    scale = (HEAD_DIM**-0.5) if scaling is None else float(scaling)
    if nki is None:
        raise RuntimeError(
            "nki package is required for run_ergo_gqa_decode; refusing silent fallback to torch reference"
        )
    if s_kv % KV_BLOCK != 0:
        raise ValueError(f"run_ergo_gqa_decode requires s_kv divisible by {KV_BLOCK}, got {s_kv}")

    k_blocks, v_blocks = pack_kv_cache_blocks(k_cache, v_cache)
    mask_blocks = build_decode_kv_mask(bsz, s_kv, kv_lens, is_local=is_local, window=window, device=q_bf16.device)
    q_in = q_bf16.detach().t().contiguous()  # [128, B]

    if simulate:
        import ml_dtypes

        kern = ergo_gqa_decode_kernel[grid] if grid > 1 else ergo_gqa_decode_kernel
        ctx_np = nki.simulate(kern)(
            q_in.float().numpy().astype(ml_dtypes.bfloat16),
            k_blocks.detach().float().numpy().astype(ml_dtypes.bfloat16),
            v_blocks.detach().float().numpy().astype(ml_dtypes.bfloat16),
            mask_blocks.detach().numpy(),
            scale,
        )
        ctx = torch.from_numpy(ctx_np.astype(np.float32)).to(dtype=torch.bfloat16, device=q_bf16.device)
    else:
        ctx = ergo_gqa_decode_kernel(q_in, k_blocks, v_blocks, mask_blocks, scale)
    return F.linear(ctx, wo)
