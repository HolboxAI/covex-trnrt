"""GLM-5.3-Flash Expert-Parallel (EP=32) routed MoE kernel for Trainium2 LNC2.

Why EP=32 over TP=32 on Trainium2 (`trn2.48xlarge`, 32 logical NeuronCores per 8-chip engine):
- GLM-5.3-Flash has E = 288 routed experts with intermediate size I_full = 2048 per expert.
- TP=32 shards every expert to Is = 64 (half a 128-wide tile) and loops sequentially over T * 8 pairs
  using hardware DGE gathers (~467 us at T=24, ~602 us at T=32, ~750 us at T=42, scaling linearly
  to ~1.1-1.65 ms at T=64..96).
- EP=32 assigns E_loc = 288 // 32 = 9 full experts per LNC2 rank (`I_full = 2048 = 16 x 128` exact FP8
  blocks; split across grid=2 physical cores -> M = 8 tiles of 128 per core).
- HBM weight footprint per rank is byte-identical (9 * 24 MB = 216 MB/layer vs 288 * 0.75 MB).
- Zero extra collectives: post-attention AllReduce already replicates `x [T, H]` across all 32 ranks;
  each rank evaluates only its 9 local experts on `x` and participates in the same single post-MoE
  AllReduce.
- Every DMA uses static contiguous transfers (`dge_mode.none`, no indirect gathers, zero SBUF spills),
  giving near-constant HBM-bound latency across T=24..128 decode/MTP and fast chunked prefill.
"""

from __future__ import annotations

import zlib

import torch
import torch.nn.functional as F

from . import shell as SH

P = 128
FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
F32 = torch.float32
U8 = torch.uint8

try:  # the Neuron venv
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None


def _normalize_gu_scales(s_gu: torch.Tensor, E_loc: int, I_full: int, C: int) -> torch.Tensor:
    """Return gate/up block scales as `[E_loc, 2 * (I_full // P), C]` fp32."""
    M_full = I_full // P
    if tuple(s_gu.shape) == (E_loc, 2 * M_full, C):
        return s_gu.float().contiguous()
    if tuple(s_gu.shape) == (E_loc, 2 * I_full, C):
        s_blk = s_gu.float().view(E_loc, 2 * M_full, P, C)
        if not bool(torch.equal(s_blk, s_blk[:, :, :1, :].expand_as(s_blk))):
            raise ValueError("moe_ep32 requires constant 128x128 block scales along gate/up output rows")
        return s_blk[:, :, 0, :].contiguous()
    raise ValueError(f"unexpected s_gu shape {tuple(s_gu.shape)} for E_loc={E_loc}, I_full={I_full}, C={C}")


def _normalize_down(w_down: torch.Tensor, s_down: torch.Tensor, E_loc: int, H: int, I_full: int, down_t: bool):
    """Return `(w_down [E_loc, H, I_full], s_down_blk [E_loc, H // P, I_full // P])`."""
    C = H // P
    M_full = I_full // P
    if down_t:
        if tuple(w_down.shape) != (E_loc, I_full, H):
            raise ValueError(f"unexpected transposed w_down shape {tuple(w_down.shape)}")
        w_out = w_down.permute(0, 2, 1).contiguous()
        if tuple(s_down.shape) == (E_loc, M_full, H):
            s_blk = s_down.float().view(E_loc, M_full, C, P).permute(0, 2, 1, 3)
            if not bool(torch.equal(s_blk, s_blk[:, :, :, :1].expand_as(s_blk))):
                raise ValueError("moe_ep32 requires constant 128x128 block scales along down output rows")
            return w_out, s_blk[:, :, :, 0].contiguous()
        if tuple(s_down.shape) == (E_loc, M_full, C):
            return w_out, s_down.float().permute(0, 2, 1).contiguous()
        raise ValueError(f"unexpected transposed s_down shape {tuple(s_down.shape)}")

    if tuple(w_down.shape) != (E_loc, H, I_full):
        raise ValueError(f"unexpected w_down shape {tuple(w_down.shape)}")
    if tuple(s_down.shape) == (E_loc, C, M_full):
        return w_down.contiguous(), s_down.float().contiguous()
    if tuple(s_down.shape) == (E_loc, H, M_full):
        s_blk = s_down.float().view(E_loc, C, P, M_full)
        if not bool(torch.equal(s_blk, s_blk[:, :, :1, :].expand_as(s_blk))):
            raise ValueError("moe_ep32 requires constant 128x128 block scales along down output rows")
        return w_down.contiguous(), s_blk[:, :, 0, :].contiguous()
    raise ValueError(f"unexpected s_down shape {tuple(s_down.shape)}")


def pack_ep32(
    w_gu: torch.Tensor,
    s_gu: torch.Tensor,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    *,
    npg: int = 2,
    down_t: bool = False,
    fp8_max: float = 240.0,
) -> dict[str, torch.Tensor]:
    """Pack one rank's `E_loc` full FP8 experts into static LNC2 DMA tiles.

    Returns `{wg, wu, wd, sg, su, sd}`:
    - `wg`, `wu`: `uint8 [npg, E_loc, M, P, H]` (`wg[pid, e, m, i, c*P + j] = W_gate[e, (pid*M+m)*P+j, c*P+i]`)
    - `wd`: `uint8 [npg, E_loc, C, P, M*P]` (`wd[pid, e, c, i, m*P + j] = W_down[e, c*P+j, (pid*M+m)*P+i]`)
    - `sg`, `su`: `float32 [npg, E_loc, M, P, C]`
    - `sd`: `float32 [npg, E_loc, C, P, M]`
    """
    from ..models.quant import fit_e4m3_max

    if w_gu.ndim != 3:
        raise ValueError(f"w_gu must be 3D [E_loc, 2*I_full, H], got {tuple(w_gu.shape)}")
    E_loc, two_I, H = map(int, w_gu.shape)
    if two_I % 2 != 0 or H % P != 0:
        raise ValueError(f"bad w_gu shape {tuple(w_gu.shape)}")
    I_full = two_I // 2
    C = H // P
    if I_full % (npg * P) != 0:
        raise ValueError(f"I_full={I_full} must be divisible by npg*128={npg * P}")
    M = I_full // (npg * P)

    s_gu_blk = _normalize_gu_scales(s_gu, E_loc, I_full, C)
    w_dn, s_dn_blk = _normalize_down(w_down, s_down, E_loc, H, I_full, down_t)

    # Fit gate/up and down weights to Trn2 finite e4m3 max (240.0) per 128x128 block.
    w_gu_fit, s_gu_fit = fit_e4m3_max(
        w_gu.to(FP8),
        s_gu_blk.unsqueeze(2).expand(E_loc, 2 * (I_full // P), P, C).reshape(E_loc, 2 * I_full, C),
        fp8_max,
        row_group=P,
    )
    s_gu_blk = s_gu_fit.view(E_loc, 2 * (I_full // P), P, C)[:, :, 0, :]

    w_dn_fit, s_dn_fit = fit_e4m3_max(
        w_dn.to(FP8),
        s_dn_blk.unsqueeze(2).expand(E_loc, C, P, I_full // P).reshape(E_loc, H, I_full // P),
        fp8_max,
        row_group=P,
    )
    s_dn_blk = s_dn_fit.view(E_loc, C, P, I_full // P)[:, :, 0, :]

    w_g_bytes = w_gu_fit[:, :I_full, :].view(U8).view(E_loc, npg, M, P, C, P)
    w_u_bytes = w_gu_fit[:, I_full:, :].view(U8).view(E_loc, npg, M, P, C, P)
    # wg[pid, e, m, i, c, j] = w_g[e, pid, m, j, c, i]
    wg = w_g_bytes.permute(1, 0, 2, 5, 4, 3).reshape(npg, E_loc, M, P, H).contiguous()
    wu = w_u_bytes.permute(1, 0, 2, 5, 4, 3).reshape(npg, E_loc, M, P, H).contiguous()

    w_d_bytes = w_dn_fit.view(U8).view(E_loc, C, P, npg, M, P)
    # wd[pid, e, c, i, m, j] = w_d[e, c, j, pid, m, i]
    wd = w_d_bytes.permute(3, 0, 1, 5, 4, 2).reshape(npg, E_loc, C, P, M * P).contiguous()

    sg_blk = s_gu_blk[:, : I_full // P, :].view(E_loc, npg, M, C).permute(1, 0, 2, 3).contiguous()
    su_blk = s_gu_blk[:, I_full // P :, :].view(E_loc, npg, M, C).permute(1, 0, 2, 3).contiguous()
    sd_blk = s_dn_blk.view(E_loc, C, npg, M).permute(2, 0, 1, 3).contiguous()

    sg = sg_blk.unsqueeze(3).expand(npg, E_loc, M, P, C).contiguous()
    su = su_blk.unsqueeze(3).expand(npg, E_loc, M, P, C).contiguous()
    sd = sd_blk.unsqueeze(3).expand(npg, E_loc, C, P, M).contiguous()

    return {"wg": wg, "wu": wu, "wd": wd, "sg": sg, "su": su, "sd": sd}


def build_local_mask(
    topi: torch.Tensor,
    topv: torch.Tensor,
    e_start: int | torch.Tensor,
    E_loc: int,
    *,
    dtype: torch.dtype = BF16,
) -> torch.Tensor:
    """Return `[E_loc, T]` routing weight mask for local experts `[e_start, e_start + E_loc)`."""
    if topi.ndim != 2 or topv.shape != topi.shape:
        raise ValueError(f"topi {tuple(topi.shape)} and topv {tuple(topv.shape)} must match 2D [T, K]")
    if isinstance(e_start, torch.Tensor):
        base = e_start.to(device=topi.device, dtype=topi.dtype).reshape(())
    else:
        base = torch.tensor(int(e_start), device=topi.device, dtype=topi.dtype)
    local_ids = base + torch.arange(E_loc, device=topi.device, dtype=topi.dtype)  # [E_loc]
    # [E_loc, T, K] boolean match summed across K
    matches = topi.unsqueeze(0) == local_ids[:, None, None]
    mask = (matches.to(F32) * topv.to(F32).unsqueeze(0)).sum(dim=-1)
    return mask.to(dtype).contiguous()


def emulate_ep32(
    x: torch.Tensor,
    mask_w: torch.Tensor,
    w_gu: torch.Tensor,
    s_gu: torch.Tensor,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    *,
    limit: float = 10.0,
    down_t: bool = False,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for one EP rank's local experts -> `bf16 [T, H]`."""
    from ..models.quant import dequant

    E_loc, two_I, H = map(int, w_gu.shape)
    I_full = two_I // 2
    C = H // P
    s_gu_blk = _normalize_gu_scales(s_gu, E_loc, I_full, C)
    s_gu_rows = s_gu_blk.unsqueeze(2).expand(E_loc, 2 * (I_full // P), P, C).reshape(E_loc, 2 * I_full, C)
    w_dn, s_dn_blk = _normalize_down(w_down, s_down, E_loc, H, I_full, down_t)
    s_dn_rows = s_dn_blk.unsqueeze(2).expand(E_loc, C, P, I_full // P).reshape(E_loc, H, I_full // P)

    xf = x.float()
    mw = mask_w.to(BF16).float()
    acc = torch.zeros_like(xf)
    for e in range(E_loc):
        we = mw[e].unsqueeze(-1)
        gu = dequant(w_gu[e], s_gu_rows[e], F32)
        g_lin = F.linear(xf, gu[:I_full])
        u_lin = F.linear(xf, gu[I_full:])
        act = (F.silu(g_lin.clamp(max=limit)) * u_lin.clamp(min=-limit, max=limit)).to(BF16).float()
        dn = dequant(w_dn[e], s_dn_rows[e], F32)
        y_e = F.linear(act, dn)
        acc = acc + y_e * we
    return acc.to(x.dtype)


# -- the kernel source (REV covers from here to moe_ep32_kernel = None) -----------------------------------------------

if nki is not None:
    @nki.jit
    def moe_ep32_kernel(x, mask_w, wg, wu, wd, sg, su, sd, limit: float, rev: int):
        """Run `E_loc` full FP8 experts across `npg` LNC2 cores using static DMAs and zero SBUF spills.

        Inputs:
        - `x`: bf16 `[T, H]` (`T <= 128`, `H % 128 == 0`)
        - `mask_w`: bf16 `[E_loc, T]` routing weight for each local expert (`0` when unrouted)
        - `wg`, `wu`: uint8 `[npg, E_loc, M, 128, H]` (viewed as `nl.float8_e4m3`)
        - `wd`: uint8 `[npg, E_loc, C, 128, M * 128]` (viewed as `nl.float8_e4m3`)
        - `sg`, `su`: float32 `[npg, E_loc, M, 128, C]`
        - `sd`: float32 `[npg, E_loc, C, 128, M]`
        Returns: `float32 [npg, T, H]` per-program partials (caller sums across `npg` in FP32).
        """
        T, H = x.shape
        E_loc = wg.shape[1]
        M = wg.shape[2]
        C = H // P
        bf16, f32, i32 = nl.bfloat16, nl.float32, nl.int32
        VE = nisa.vector_engine
        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
        assert T <= P and H % P == 0 and wg.shape[3] == P and wg.shape[4] == H
        assert E_loc <= P and mask_w.shape[0] == E_loc and mask_w.shape[1] == T

        out = nl.ndarray((npg, T, H), dtype=f32, buffer=nl.shared_hbm)

        # Build [P, P] and [T, T] BF16 identity matrices and [1, P] BF16 ones vector via iota/memset.
        ip_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=ip_i, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        ip = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ip, src=ip_i, engine=VE)

        jfi = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=jfi, pattern=[[1, P]], offset=0, channel_multiplier=0)
        dd = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=dd, src=jfi, engine=VE)
        nisa.tensor_scalar(dst=dd, data=dd, op0=nl.subtract, operand0=ip, engine=VE)
        idn = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=idn, data=dd, op0=nl.equal, operand0=0.0, engine=VE)

        ones_1p = nl.ndarray((1, P), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones_1p, value=1.0)

        # Load x [T, H] bf16 and relay into k-major x_k [P, C, T] bf16 (x_k[i, c, t] = x[t, c*P + i]).
        x_sb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        SH.dma_static(dst=x_sb, src=x)
        x_k = nl.ndarray((P, C, T), dtype=bf16, buffer=nl.sbuf)
        for c in range(C):
            px_in = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=px_in, stationary=x_sb[:, c * P:(c + 1) * P], moving=idn[0:T, 0:T], accumulate=False)
            nisa.tensor_copy(dst=x_k[:, c, :], src=px_in, engine=VE)

        mw_sb = nl.ndarray((E_loc, T), dtype=bf16, buffer=nl.sbuf)
        SH.dma_static(dst=mw_sb, src=mask_w)

        y_acc = nl.ndarray((P, C, T), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=y_acc, value=0.0)

        # Double buffers allocated once outside loops (total ~2.4 MB SBUF -> 0 spills).
        wg_buf = (
            nl.ndarray((P, H), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, H), dtype=nl.uint8, buffer=nl.sbuf),
        )
        wu_buf = (
            nl.ndarray((P, H), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, H), dtype=nl.uint8, buffer=nl.sbuf),
        )
        wd_buf = (
            nl.ndarray((P, M * P), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, M * P), dtype=nl.uint8, buffer=nl.sbuf),
        )
        sg_sb = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
        su_sb = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
        sd_sb = nl.ndarray((P, M), dtype=f32, buffer=nl.sbuf)
        a_all = nl.ndarray((P, M, T), dtype=bf16, buffer=nl.sbuf)
        x_sc_g = (
            nl.ndarray((P, T), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((P, T), dtype=bf16, buffer=nl.sbuf),
        )
        x_sc_u = (
            nl.ndarray((P, T), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((P, T), dtype=bf16, buffer=nl.sbuf),
        )
        g_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
        u_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
        sl_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
        mw_p = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
        d_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)

        gu_stride_e = M * P * H
        dn_stride_e = C * P * M * P
        sgu_stride_e = M * P * C
        sd_stride_e = C * P * M

        for e in range(E_loc):
            e_idx = pid * E_loc + e
            gu_base = e_idx * gu_stride_e
            sgu_base = e_idx * sgu_stride_e

            # Pass 1: Gate + Up + clamped SwiGLU -> a_all [P, M, T] bf16
            SH.dma_static(dst=wg_buf[0], src=wg.ap(pattern=[[H, P], [1, H]], offset=gu_base))
            SH.dma_static(dst=wu_buf[0], src=wu.ap(pattern=[[H, P], [1, H]], offset=gu_base))
            for m in range(M):
                if m + 1 < M:
                    nxt_off = gu_base + (m + 1) * P * H
                    SH.dma_static(dst=wg_buf[(m + 1) % 2], src=wg.ap(pattern=[[H, P], [1, H]], offset=nxt_off))
                    SH.dma_static(dst=wu_buf[(m + 1) % 2], src=wu.ap(pattern=[[H, P], [1, H]], offset=nxt_off))

                s_off = sgu_base + m * P * C
                SH.dma_static(dst=sg_sb, src=sg.ap(pattern=[[C, P], [1, C]], offset=s_off))
                SH.dma_static(dst=su_sb, src=su.ap(pattern=[[C, P], [1, C]], offset=s_off))

                wg_fp8 = wg_buf[m % 2].view(nl.float8_e4m3)
                wu_fp8 = wu_buf[m % 2].view(nl.float8_e4m3)

                ps_g = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                ps_u = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                for c in range(C):
                    nisa.tensor_scalar(dst=x_sc_g[c % 2], data=x_k[:, c, :], op0=nl.multiply, operand0=sg_sb[:, c:c + 1],
                                       engine=VE)
                    nisa.nc_matmul(dst=ps_g, stationary=wg_fp8[:, c * P:(c + 1) * P], moving=x_sc_g[c % 2])
                    nisa.tensor_scalar(dst=x_sc_u[c % 2], data=x_k[:, c, :], op0=nl.multiply, operand0=su_sb[:, c:c + 1],
                                       engine=VE)
                    nisa.nc_matmul(dst=ps_u, stationary=wu_fp8[:, c * P:(c + 1) * P], moving=x_sc_u[c % 2])

                nisa.tensor_scalar(dst=g_sb, data=ps_g, op0=nl.minimum, operand0=limit, engine=VE)
                nisa.tensor_scalar(dst=u_sb, data=ps_u, op0=nl.maximum, operand0=-limit, op1=nl.minimum,
                                   operand1=limit, engine=VE)
                nisa.activation(dst=sl_sb, op=nl.silu, data=g_sb)
                nisa.tensor_tensor(dst=sl_sb, data1=sl_sb, data2=u_sb, op=nl.multiply, engine=VE)
                nisa.tensor_copy(dst=a_all[:, m, :], src=sl_sb, engine=VE)

            # Broadcast mask_w[e, :] -> mw_p [P, T] fp32
            ps_mw = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_mw, stationary=ones_1p, moving=mw_sb[e:e + 1, :], accumulate=False)
            nisa.tensor_copy(dst=mw_p, src=ps_mw, engine=VE)

            # Pass 2: Down projection -> weighted accumulate into y_acc [P, C, T] fp32
            dn_base = e_idx * dn_stride_e
            sd_base = e_idx * sd_stride_e
            SH.dma_static(dst=wd_buf[0], src=wd.ap(pattern=[[M * P, P], [1, M * P]], offset=dn_base))
            for c in range(C):
                if c + 1 < C:
                    nxt_dn = dn_base + (c + 1) * P * M * P
                    SH.dma_static(dst=wd_buf[(c + 1) % 2], src=wd.ap(pattern=[[M * P, P], [1, M * P]], offset=nxt_dn))

                SH.dma_static(dst=sd_sb, src=sd.ap(pattern=[[M, P], [1, M]], offset=sd_base + c * P * M))
                wd_fp8 = wd_buf[c % 2].view(nl.float8_e4m3)

                ps_d = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                for m in range(M):
                    nisa.tensor_scalar(dst=x_sc_g[m % 2], data=a_all[:, m, :], op0=nl.multiply, operand0=sd_sb[:, m:m + 1],
                                       engine=VE)
                    nisa.nc_matmul(dst=ps_d, stationary=wd_fp8[:, m * P:(m + 1) * P], moving=x_sc_g[m % 2])

                nisa.tensor_tensor(dst=d_sb, data1=ps_d, data2=mw_p, op=nl.multiply, engine=VE)
                nisa.tensor_tensor(dst=y_acc[:, c, :], data1=y_acc[:, c, :], data2=d_sb, op=nl.add, engine=VE)

        y_out = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)
        for c in range(C):
            ps_out = nl.ndarray((T, P), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_out, data=y_acc[:, c, :], engine=nisa.tensor_engine)
            nisa.tensor_copy(dst=y_out[:, c * P:(c + 1) * P], src=ps_out, engine=VE)

        SH.dma_static(dst=out.ap(pattern=[[H, T], [1, H]], offset=pid * T * H), src=y_out)
        if npg > 1:
            nisa.core_barrier(data=out, cores=(0, 1))
        return out
else:
    moe_ep32_kernel = None


REV = SH.kernel_rev(__file__, "# -- the kernel source", "    moe_ep32_kernel = None")


def run_ep32(
    x: torch.Tensor,
    mask_w: torch.Tensor,
    packed: dict[str, torch.Tensor],
    *,
    limit: float = 10.0,
    simulate: bool = False,
    grid: int | None = None,
) -> torch.Tensor:
    """Execute `moe_ep32_kernel` (chunking `T > 128` if needed) and return `x.dtype [T, H]`."""
    if moe_ep32_kernel is None:
        raise RuntimeError("moe_ep32 requires the nki package (Neuron venv)")
    if grid is None:
        from .. import platform

        grid = 1 if simulate else platform.nki_grid()

    mw_bf16 = mask_w.to(BF16) if mask_w.dtype != BF16 else mask_w
    T = int(x.shape[0])
    outs = []
    for start in range(0, T, P):
        end = min(start + P, T)
        xc = x[start:end].contiguous()
        mc = mw_bf16[:, start:end].contiguous()
        if simulate:
            partials = nki.simulate(moe_ep32_kernel[grid])(
                xc, mc, packed["wg"], packed["wu"], packed["wd"], packed["sg"], packed["su"], packed["sd"],
                float(limit), int(REV),
            )
        else:
            partials = moe_ep32_kernel[grid](
                xc, mc, packed["wg"], packed["wu"], packed["wd"], packed["sg"], packed["su"], packed["sd"],
                float(limit), int(REV),
            )
        outs.append(partials.sum(dim=0).to(x.dtype))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
