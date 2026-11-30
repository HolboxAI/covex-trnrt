"""COVEX TrnRT adapter for portable EP=8xTP=4 / EP=32 block-128 FP8 MoE NKI kernels.

Prefers `nkilib.experimental.covex.moe_ep_fp8` when `nki-library` is installed on PYTHONPATH and keeps a
self-contained fallback mirror of the exact same kernels & packing helpers so TrnRT's pinned SDK 2.32
Docker container runs standalone with zero external package dependencies.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import shell as SH

P = 128
FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
F32 = torch.float32
U8 = torch.uint8

try:  # Prefer HolboxAI nki-library fork when installed on PYTHONPATH.
    from nkilib.experimental.covex.moe_ep_fp8 import (
        build_active_slots,
        emulate_ep_fp8,
        fit_e4m3_block128,
        moe_ep_fp8_kernel,
        moe_ep_fp8_prefill_kernel,
        pack_ep_fp8,
        run_ep_fp8,
    )

    USING_NKILIB = True
except ImportError:
    USING_NKILIB = False

    try:  # the Neuron venv
        import nki
        import nki.isa as nisa
        import nki.language as nl
    except ImportError:
        nki = None

    def fit_e4m3_block128(
        w: torch.Tensor,
        scale: torch.Tensor,
        max_finite: float = 240.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit FP8 `e4m3fn` block-128 weights onto Trainium2 finite `e4m3` max (240.0) per 128x128 tile."""
        from ..models.quant import fit_e4m3_max

        return fit_e4m3_max(w.to(FP8), scale.float(), max_finite, row_group=P)

    def _normalize_gu_scales(s_gu: torch.Tensor, E_loc: int, I_rank: int, C: int) -> torch.Tensor:
        M_full = I_rank // P
        if tuple(s_gu.shape) == (E_loc, 2 * M_full, C):
            return s_gu.float().contiguous()
        if tuple(s_gu.shape) == (E_loc, 2 * I_rank, C):
            s_blk = s_gu.float().view(E_loc, 2 * M_full, P, C)
            if not bool(torch.equal(s_blk, s_blk[:, :, :1, :].expand_as(s_blk))):
                raise ValueError("moe_ep_fp8 requires constant 128x128 block scales along gate/up output rows")
            return s_blk[:, :, 0, :].contiguous()
        raise ValueError(f"unexpected s_gu shape {tuple(s_gu.shape)} for E_loc={E_loc}, I_rank={I_rank}, C={C}")

    def _normalize_down(w_down: torch.Tensor, s_down: torch.Tensor, E_loc: int, H: int, I_rank: int, down_t: bool):
        C = H // P
        M_full = I_rank // P
        if down_t:
            if tuple(w_down.shape) != (E_loc, I_rank, H):
                raise ValueError(f"unexpected transposed w_down shape {tuple(w_down.shape)}")
            w_out = w_down.permute(0, 2, 1).contiguous()
            if tuple(s_down.shape) == (E_loc, M_full, H):
                s_blk = s_down.float().view(E_loc, M_full, C, P).permute(0, 2, 1, 3)
                if not bool(torch.equal(s_blk, s_blk[:, :, :, :1].expand_as(s_blk))):
                    raise ValueError("moe_ep_fp8 requires constant 128x128 block scales along down output rows")
                return w_out, s_blk[:, :, :, 0].contiguous()
            if tuple(s_down.shape) == (E_loc, M_full, C):
                return w_out, s_down.float().permute(0, 2, 1).contiguous()
            raise ValueError(f"unexpected transposed s_down shape {tuple(s_down.shape)}")

        if tuple(w_down.shape) != (E_loc, H, I_rank):
            raise ValueError(f"unexpected w_down shape {tuple(w_down.shape)}")
        if tuple(s_down.shape) == (E_loc, C, M_full):
            return w_down.contiguous(), s_down.float().contiguous()
        if tuple(s_down.shape) == (E_loc, H, M_full):
            s_blk = s_down.float().view(E_loc, C, P, M_full)
            if not bool(torch.equal(s_blk, s_blk[:, :, :1, :].expand_as(s_blk))):
                raise ValueError("moe_ep_fp8 requires constant 128x128 block scales along down output rows")
            return w_down.contiguous(), s_blk[:, :, 0, :].contiguous()
        raise ValueError(f"unexpected s_down shape {tuple(s_down.shape)}")

    def pack_ep_fp8(
        w_gu: torch.Tensor,
        s_gu: torch.Tensor,
        w_down: torch.Tensor,
        s_down: torch.Tensor,
        *,
        npg: int = 2,
        down_t: bool = False,
        fp8_max: float = 240.0,
    ) -> dict[str, torch.Tensor]:
        """Pack `E_loc` local FP8 experts into `[E_loc, 128, F]` HWDGE-compatible tensors."""
        if w_gu.ndim != 3:
            raise ValueError(f"w_gu must be 3D [E_loc, 2*I_rank, H], got {tuple(w_gu.shape)}")
        E_loc, two_I, H = map(int, w_gu.shape)
        if two_I % 2 != 0 or H % P != 0:
            raise ValueError(f"bad w_gu shape {tuple(w_gu.shape)}")
        I_rank = two_I // 2
        C = H // P
        if I_rank % (npg * P) != 0:
            raise ValueError(f"I_rank={I_rank} must be divisible by npg*128={npg * P}")
        M = I_rank // (npg * P)

        s_gu_blk = _normalize_gu_scales(s_gu, E_loc, I_rank, C)
        w_dn, s_dn_blk = _normalize_down(w_down, s_down, E_loc, H, I_rank, down_t)

        w_gu_fit, s_gu_fit = fit_e4m3_block128(
            w_gu.to(FP8),
            s_gu_blk.unsqueeze(2).expand(E_loc, 2 * (I_rank // P), P, C).reshape(E_loc, 2 * I_rank, C),
            fp8_max,
        )
        s_gu_blk = s_gu_fit.view(E_loc, 2 * (I_rank // P), P, C)[:, :, 0, :]

        w_dn_fit, s_dn_fit = fit_e4m3_block128(
            w_dn.to(FP8),
            s_dn_blk.unsqueeze(2).expand(E_loc, C, P, I_rank // P).reshape(E_loc, H, I_rank // P),
            fp8_max,
        )
        s_dn_blk = s_dn_fit.view(E_loc, C, P, I_rank // P)[:, :, 0, :]

        w_g_bytes = w_gu_fit[:, :I_rank, :].view(U8).view(E_loc, npg, M, P, C, P)
        w_u_bytes = w_gu_fit[:, I_rank:, :].view(U8).view(E_loc, npg, M, P, C, P)
        wg = w_g_bytes.permute(0, 5, 1, 2, 4, 3).reshape(E_loc, P, npg * M * H).contiguous()
        wu = w_u_bytes.permute(0, 5, 1, 2, 4, 3).reshape(E_loc, P, npg * M * H).contiguous()

        w_d_bytes = w_dn_fit.view(U8).view(E_loc, C, P, npg, M, P)
        wd = w_d_bytes.permute(0, 5, 3, 1, 4, 2).reshape(E_loc, P, npg * C * M * P).contiguous()

        sg_blk = s_gu_blk[:, : I_rank // P, :].view(E_loc, npg, M, C)
        su_blk = s_gu_blk[:, I_rank // P :, :].view(E_loc, npg, M, C)
        sd_blk = s_dn_blk.view(E_loc, C, npg, M).permute(0, 2, 1, 3)

        sg = sg_blk.unsqueeze(1).expand(E_loc, P, npg, M, C).reshape(E_loc, P, npg * M * C).contiguous()
        su = su_blk.unsqueeze(1).expand(E_loc, P, npg, M, C).reshape(E_loc, P, npg * M * C).contiguous()
        sd = sd_blk.unsqueeze(1).expand(E_loc, P, npg, C, M).reshape(E_loc, P, npg * C * M).contiguous()
        return {"wg": wg, "wu": wu, "wd": wd, "sg": sg, "su": su, "sd": sd}

    def build_active_slots(
        topi: torch.Tensor,
        topv: torch.Tensor,
        e_start: int | torch.Tensor,
        E_loc: int,
        *,
        dtype: torch.dtype = BF16,
        compact: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-shape XLA/PyTorch helper returning `(slot_e [E_loc] int32, slot_w [E_loc, T] bf16)`."""
        if topi.ndim != 2 or topv.shape != topi.shape:
            raise ValueError(f"topi {tuple(topi.shape)} and topv {tuple(topv.shape)} must match 2D [T, K]")
        if isinstance(e_start, torch.Tensor):
            base = e_start.to(device=topi.device, dtype=topi.dtype).reshape(1)
        else:
            base = torch.full((1,), int(e_start), device=topi.device, dtype=topi.dtype)

        local_ids = base + torch.arange(E_loc, device=topi.device, dtype=topi.dtype)
        matches = topi.unsqueeze(0) == local_ids[:, None, None]
        mask_w = (matches.to(F32) * topv.to(F32).unsqueeze(0)).sum(dim=-1).to(dtype)

        has_tok = mask_w.abs().sum(dim=-1) > 0
        ids_i32 = torch.arange(E_loc, device=topi.device, dtype=torch.int32)
        oob_i32 = torch.full((E_loc,), E_loc, device=topi.device, dtype=torch.int32)
        slot_e = torch.where(has_tok, ids_i32, oob_i32)
        if compact:
            key = has_tok.to(F32) * float(2 * E_loc) - torch.arange(E_loc, device=topi.device, dtype=F32)
            order = torch.topk(key.unsqueeze(0), k=E_loc, dim=-1, largest=True, sorted=True).indices.squeeze(0)
            slot_e = slot_e.index_select(0, order).contiguous()
            mask_w = mask_w.index_select(0, order).contiguous()
        else:
            slot_e = slot_e.contiguous()
            mask_w = mask_w.contiguous()
        return slot_e, mask_w

    def emulate_ep_fp8(
        x: torch.Tensor,
        slot_e: torch.Tensor,
        slot_w: torch.Tensor,
        w_gu: torch.Tensor,
        s_gu: torch.Tensor,
        w_down: torch.Tensor,
        s_down: torch.Tensor,
        *,
        limit: float = 10.0,
        down_t: bool = False,
    ) -> torch.Tensor:
        """Exact PyTorch FP32 reference for one EP/TP rank's active slots -> `x.dtype [T, H]`."""
        from ..models.quant import dequant

        E_loc, two_I, H = map(int, w_gu.shape)
        I_rank = two_I // 2
        C = H // P
        s_gu_blk = _normalize_gu_scales(s_gu, E_loc, I_rank, C)
        s_gu_rows = s_gu_blk.unsqueeze(2).expand(E_loc, 2 * (I_rank // P), P, C).reshape(E_loc, 2 * I_rank, C)
        w_dn, s_dn_blk = _normalize_down(w_down, s_down, E_loc, H, I_rank, down_t)
        s_dn_rows = s_dn_blk.unsqueeze(2).expand(E_loc, C, P, I_rank // P).reshape(E_loc, H, I_rank // P)

        xf = x.float()
        sw = slot_w.to(BF16).float()
        se = slot_e.long().tolist()
        acc = torch.zeros_like(xf)
        for s_idx, e in enumerate(se):
            if e < 0 or e >= E_loc:
                continue
            we = sw[s_idx].unsqueeze(-1)
            gu = dequant(w_gu[e], s_gu_rows[e], F32)
            g_lin = F.linear(xf, gu[:I_rank])
            u_lin = F.linear(xf, gu[I_rank:])
            act = (F.silu(g_lin.clamp(max=limit)) * u_lin.clamp(min=-limit, max=limit)).to(BF16).float()
            dn = dequant(w_dn[e], s_dn_rows[e], F32)
            acc = acc + F.linear(act, dn) * we
        return acc.to(x.dtype)

    # -- the kernel source (REV covers from here to moe_ep_fp8_kernel = None) -------------------------------------------

    if nki is not None:
        def _ep_run_slot(st, s_idx):
            VE = nisa.vector_engine
            f32 = nl.float32
            S = st["S"]
            T = st["T"]
            M = st["M"]
            C = st["C"]
            CB = st["CB"]
            H = st["H"]
            F_gu = st["F_gu"]
            F_sgu = st["F_sgu"]
            F_dn = st["F_dn"]
            F_sdn = st["F_sdn"]
            pid_gu_off = st["pid_gu_off"]
            pid_sgu_off = st["pid_sgu_off"]
            pid_dn_off = st["pid_dn_off"]
            pid_sdn_off = st["pid_sdn_off"]
            limit = st["limit"]
            se_sb = st["se_sb"]
            sw_sb = st["sw_sb"]
            wg = st["wg"]
            wu = st["wu"]
            wd = st["wd"]
            sg = st["sg"]
            su = st["su"]
            sd = st["sd"]
            wg_buf = st["wg_buf"]
            wu_buf = st["wu_buf"]
            wd_buf = st["wd_buf"]
            sg_sb = st["sg_sb"]
            su_sb = st["su_sb"]
            sd_all = st["sd_all"]
            x_k = st["x_k"]
            x_sc_g = st["x_sc_g"]
            x_sc_u = st["x_sc_u"]
            a_all = st["a_all"]
            a_sc = st["a_sc"]
            g_sb = st["g_sb"]
            u_sb = st["u_sb"]
            sl_sb = st["sl_sb"]
            ones_1p = st["ones_1p"]
            mw_p = st["mw_p"]
            y_acc = st["y_acc"]

            e_idx = se_sb.ap(pattern=[[S, 1], [1, 1]], offset=s_idx)

            nisa.dma_copy(
                dst=wg_buf[0],
                src=wg.ap(pattern=[[F_gu, P], [1, H]], offset=pid_gu_off, scalar_offset=e_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=wu_buf[0],
                src=wu.ap(pattern=[[F_gu, P], [1, H]], offset=pid_gu_off, scalar_offset=e_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )

            for m in range(M):
                if m + 1 < M:
                    nxt_gu = pid_gu_off + (m + 1) * H
                    nisa.dma_copy(
                        dst=wg_buf[(m + 1) % 2],
                        src=wg.ap(pattern=[[F_gu, P], [1, H]], offset=nxt_gu, scalar_offset=e_idx, indirect_dim=0),
                        oob_mode=nisa.oob_mode.skip,
                        dge_mode=nisa.dge_mode.hwdge,
                    )
                    nisa.dma_copy(
                        dst=wu_buf[(m + 1) % 2],
                        src=wu.ap(pattern=[[F_gu, P], [1, H]], offset=nxt_gu, scalar_offset=e_idx, indirect_dim=0),
                        oob_mode=nisa.oob_mode.skip,
                        dge_mode=nisa.dge_mode.hwdge,
                    )

                s_off = pid_sgu_off + m * C
                nisa.dma_copy(
                    dst=sg_sb,
                    src=sg.ap(pattern=[[F_sgu, P], [1, C]], offset=s_off, scalar_offset=e_idx, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.hwdge,
                )
                nisa.dma_copy(
                    dst=su_sb,
                    src=su.ap(pattern=[[F_sgu, P], [1, C]], offset=s_off, scalar_offset=e_idx, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.hwdge,
                )

                nisa.tensor_tensor(
                    dst=x_sc_g,
                    data1=x_k,
                    data2=sg_sb.ap(pattern=[[C, P], [1, C], [0, T]], offset=0),
                    op=nl.multiply,
                    engine=VE,
                )
                nisa.tensor_tensor(
                    dst=x_sc_u,
                    data1=x_k,
                    data2=su_sb.ap(pattern=[[C, P], [1, C], [0, T]], offset=0),
                    op=nl.multiply,
                    engine=VE,
                )

                wg_fp8 = wg_buf[m % 2].view(nl.float8_e4m3)
                wu_fp8 = wu_buf[m % 2].view(nl.float8_e4m3)

                ps_g = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                ps_u = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                for c in range(C):
                    nisa.nc_matmul(dst=ps_g, stationary=wg_fp8[:, c * P:(c + 1) * P], moving=x_sc_g[:, c, :])
                    nisa.nc_matmul(dst=ps_u, stationary=wu_fp8[:, c * P:(c + 1) * P], moving=x_sc_u[:, c, :])

                nisa.tensor_scalar(dst=g_sb, data=ps_g, op0=nl.minimum, operand0=limit, engine=VE)
                nisa.tensor_scalar(dst=u_sb, data=ps_u, op0=nl.maximum, operand0=-limit, op1=nl.minimum,
                                   operand1=limit, engine=VE)
                nisa.activation(dst=sl_sb, op=nl.silu, data=g_sb)
                nisa.tensor_tensor(dst=sl_sb, data1=sl_sb, data2=u_sb, op=nl.multiply, engine=VE)
                nisa.tensor_copy(dst=a_all[:, m, :], src=sl_sb, engine=VE)

            ps_mw = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=ps_mw,
                stationary=ones_1p,
                moving=sw_sb.ap(pattern=[[S * T, 1], [1, T]], offset=s_idx * T),
                accumulate=False,
            )
            nisa.tensor_copy(dst=mw_p, src=ps_mw, engine=VE)
            nisa.tensor_tensor(
                dst=a_all,
                data1=a_all,
                data2=mw_p.ap(pattern=[[T, P], [0, M], [1, T]], offset=0),
                op=nl.multiply,
                engine=VE,
            )

            nisa.dma_copy(
                dst=sd_all,
                src=sd.ap(pattern=[[F_sdn, P], [1, C * M]], offset=pid_sdn_off, scalar_offset=e_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=wd_buf[0],
                src=wd.ap(pattern=[[F_dn, P], [1, M * P]], offset=pid_dn_off, scalar_offset=e_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )

            for c0 in range(0, C, CB):
                nisa.tensor_tensor(
                    dst=a_sc,
                    data1=a_all.ap(pattern=[[M * T, P], [0, CB], [T, M], [1, T]], offset=0),
                    data2=sd_all.ap(pattern=[[C * M, P], [M, CB], [1, M], [0, T]], offset=c0 * M),
                    op=nl.multiply,
                    engine=VE,
                )
                for dc in range(CB):
                    c = c0 + dc
                    if c + 1 < C:
                        nxt_dn = pid_dn_off + (c + 1) * M * P
                        nisa.dma_copy(
                            dst=wd_buf[(c + 1) % 2],
                            src=wd.ap(pattern=[[F_dn, P], [1, M * P]], offset=nxt_dn, scalar_offset=e_idx,
                                      indirect_dim=0),
                            oob_mode=nisa.oob_mode.skip,
                            dge_mode=nisa.dge_mode.hwdge,
                        )
                    wd_fp8 = wd_buf[c % 2].view(nl.float8_e4m3)
                    ps_d = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                    for m in range(M):
                        nisa.nc_matmul(dst=ps_d, stationary=wd_fp8[:, m * P:(m + 1) * P], moving=a_sc[:, dc, m, :])
                    nisa.tensor_tensor(dst=y_acc[:, c, :], data1=y_acc[:, c, :], data2=ps_d, op=nl.add, engine=VE)

        def _ep_run_block(st, b_idx):
            VE = nisa.vector_engine
            f32 = nl.float32
            M = st["M"]
            C = st["C"]
            CB = st["CB"]
            H = st["H"]
            F_gu = st["F_gu"]
            F_sgu = st["F_sgu"]
            F_dn = st["F_dn"]
            F_sdn = st["F_sdn"]
            pid = st["pid"]
            pid_gu_off = st["pid_gu_off"]
            pid_sgu_off = st["pid_sgu_off"]
            pid_dn_off = st["pid_dn_off"]
            pid_sdn_off = st["pid_sdn_off"]
            limit = st["limit"]
            blk_load_e = st["blk_load_e"]
            le_idx = st["le_idx"]
            wg = st["wg"]
            wu = st["wu"]
            wd = st["wd"]
            sg = st["sg"]
            su = st["su"]
            sd = st["sd"]
            wg_e = st["wg_e"]
            wu_e = st["wu_e"]
            wd_e = st["wd_e"]
            sg_e = st["sg_e"]
            su_e = st["su_e"]
            sd_e = st["sd_e"]
            blk_tok = st["blk_tok"]
            blk_w = st["blk_w"]
            x = st["x"]
            tok_b = st["tok_b"]
            bw_sb = st["bw_sb"]
            x_sb = st["x_sb"]
            idn = st["idn"]
            x_k = st["x_k"]
            x_sc_g = st["x_sc_g"]
            x_sc_u = st["x_sc_u"]
            a_all = st["a_all"]
            a_sc = st["a_sc"]
            g_sb = st["g_sb"]
            u_sb = st["u_sb"]
            sl_sb = st["sl_sb"]
            ones_1p = st["ones_1p"]
            mw_p = st["mw_p"]
            y_acc = st["y_acc"]
            y_out = st["y_out"]
            out = st["out"]

            nisa.dma_copy(dst=le_idx, src=blk_load_e.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=b_idx, indirect_dim=0))
            nisa.dma_copy(
                dst=wg_e,
                src=wg.ap(pattern=[[F_gu, P], [1, M * H]], offset=pid_gu_off, scalar_offset=le_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=wu_e,
                src=wu.ap(pattern=[[F_gu, P], [1, M * H]], offset=pid_gu_off, scalar_offset=le_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=sg_e,
                src=sg.ap(pattern=[[F_sgu, P], [1, M * C]], offset=pid_sgu_off, scalar_offset=le_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=su_e,
                src=su.ap(pattern=[[F_sgu, P], [1, M * C]], offset=pid_sgu_off, scalar_offset=le_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=wd_e,
                src=wd.ap(pattern=[[F_dn, P], [1, C * M * P]], offset=pid_dn_off, scalar_offset=le_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )
            nisa.dma_copy(
                dst=sd_e,
                src=sd.ap(pattern=[[F_sdn, P], [1, C * M]], offset=pid_sdn_off, scalar_offset=le_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.hwdge,
            )

            nisa.dma_copy(dst=tok_b, src=blk_tok.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=b_idx, indirect_dim=0))
            nisa.dma_copy(dst=bw_sb, src=blk_w.ap(pattern=[[P, 1], [1, P]], offset=0, scalar_offset=b_idx, indirect_dim=0))
            nisa.memset(dst=x_sb, value=0.0)
            nisa.dma_copy(
                dst=x_sb,
                src=x.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=tok_b, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.unknown,
            )

            for c in range(C):
                px_in = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=px_in, stationary=x_sb[:, c * P:(c + 1) * P], moving=idn, accumulate=False)
                nisa.tensor_copy(dst=x_k[:, c, :], src=px_in, engine=VE)

            wg_fp8 = wg_e.view(nl.float8_e4m3)
            wu_fp8 = wu_e.view(nl.float8_e4m3)
            for m in range(M):
                nisa.tensor_tensor(
                    dst=x_sc_g,
                    data1=x_k,
                    data2=sg_e.ap(pattern=[[M * C, P], [1, C], [0, P]], offset=m * C),
                    op=nl.multiply,
                    engine=VE,
                )
                nisa.tensor_tensor(
                    dst=x_sc_u,
                    data1=x_k,
                    data2=su_e.ap(pattern=[[M * C, P], [1, C], [0, P]], offset=m * C),
                    op=nl.multiply,
                    engine=VE,
                )
                ps_g = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
                ps_u = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
                for c in range(C):
                    col_gu = m * H + c * P
                    nisa.nc_matmul(dst=ps_g, stationary=wg_fp8[:, col_gu:col_gu + P], moving=x_sc_g[:, c, :])
                    nisa.nc_matmul(dst=ps_u, stationary=wu_fp8[:, col_gu:col_gu + P], moving=x_sc_u[:, c, :])
                nisa.tensor_scalar(dst=g_sb, data=ps_g, op0=nl.minimum, operand0=limit, engine=VE)
                nisa.tensor_scalar(dst=u_sb, data=ps_u, op0=nl.maximum, operand0=-limit, op1=nl.minimum,
                                   operand1=limit, engine=VE)
                nisa.activation(dst=sl_sb, op=nl.silu, data=g_sb)
                nisa.tensor_tensor(dst=sl_sb, data1=sl_sb, data2=u_sb, op=nl.multiply, engine=VE)
                nisa.tensor_copy(dst=a_all[:, m, :], src=sl_sb, engine=VE)

            ps_mw = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_mw, stationary=ones_1p, moving=bw_sb, accumulate=False)
            nisa.tensor_copy(dst=mw_p, src=ps_mw, engine=VE)
            nisa.tensor_tensor(
                dst=a_all,
                data1=a_all,
                data2=mw_p.ap(pattern=[[P, P], [0, M], [1, P]], offset=0),
                op=nl.multiply,
                engine=VE,
            )

            nisa.memset(dst=y_acc, value=0.0)
            wd_fp8 = wd_e.view(nl.float8_e4m3)
            for c0 in range(0, C, CB):
                nisa.tensor_tensor(
                    dst=a_sc,
                    data1=a_all.ap(pattern=[[M * P, P], [0, CB], [P, M], [1, P]], offset=0),
                    data2=sd_e.ap(pattern=[[C * M, P], [M, CB], [1, M], [0, P]], offset=c0 * M),
                    op=nl.multiply,
                    engine=VE,
                )
                for dc in range(CB):
                    c = c0 + dc
                    ps_d = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
                    for m in range(M):
                        col_dn = (c * M + m) * P
                        nisa.nc_matmul(dst=ps_d, stationary=wd_fp8[:, col_dn:col_dn + P], moving=a_sc[:, dc, m, :])
                    nisa.tensor_copy(dst=y_acc[:, c, :], src=ps_d, engine=VE)

            for c in range(C):
                ps_out = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_out, data=y_acc[:, c, :], engine=nisa.tensor_engine)
                nisa.tensor_copy(dst=y_out[:, c * P:(c + 1) * P], src=ps_out, engine=VE)

            nisa.dma_copy(dst=out.ap(pattern=[[H, P], [1, H]], offset=pid * P * H, scalar_offset=b_idx, indirect_dim=0), src=y_out)

        @nki.jit
        def moe_ep_fp8_kernel(x, slot_e, slot_w, wg, wu, wd, sg, su, sd, limit: float, skip_mode: int, rev: int):
            """Evaluate `S = slot_w.shape[0]` local FP8 experts on `x [T, H]` (`hwdge + oob_mode=skip`)."""
            T, H = x.shape
            S = slot_w.shape[0]
            E_loc = wg.shape[0]
            F_gu = wg.shape[2]
            F_dn = wd.shape[2]
            F_sgu = sg.shape[2]
            F_sdn = sd.shape[2]
            C = H // P
            bf16, f32, i32 = nl.bfloat16, nl.float32, nl.int32
            VE = nisa.vector_engine
            npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
            M = F_gu // (npg * H)

            assert T <= P and H % P == 0 and wg.shape[1] == P and F_gu == npg * M * H
            assert E_loc <= P and S <= P and slot_e.shape[0] == S and slot_w.shape[1] == T

            CB = min(C, max(1, 8 // max(M, 1)))
            while C % CB != 0:
                CB -= 1

            out = nl.ndarray((npg, T, H), dtype=f32, buffer=nl.shared_hbm)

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

            x_sb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
            SH.dma_static(dst=x_sb, src=x)
            x_k = nl.ndarray((P, C, T), dtype=bf16, buffer=nl.sbuf)
            for c in range(C):
                px_in = nl.ndarray((P, T), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=px_in, stationary=x_sb[:, c * P:(c + 1) * P], moving=idn[0:T, 0:T],
                               accumulate=False)
                nisa.tensor_copy(dst=x_k[:, c, :], src=px_in, engine=VE)

            se_sb = nl.ndarray((1, S), dtype=i32, buffer=nl.sbuf)
            SH.dma_static(dst=se_sb, src=slot_e.ap(pattern=[[S, 1], [1, S]], offset=0))
            sw_sb = nl.ndarray((1, S * T), dtype=bf16, buffer=nl.sbuf)
            SH.dma_static(dst=sw_sb, src=slot_w.ap(pattern=[[S * T, 1], [1, S * T]], offset=0))

            se_f = nl.ndarray((1, S), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=se_f, src=se_sb, engine=VE)
            act_f = nl.ndarray((1, S), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=act_f, data=se_f, op0=nl.less, operand0=float(E_loc), engine=VE)
            fli = nl.ndarray((1, S), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=fli, src=act_f, engine=VE)

            y_acc = nl.ndarray((P, C, T), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=y_acc, value=0.0)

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
            for bi in range(2):
                nisa.memset(dst=wg_buf[bi], value=0)
                nisa.memset(dst=wu_buf[bi], value=0)
                nisa.memset(dst=wd_buf[bi], value=0)

            sg_sb = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
            su_sb = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)
            sd_all = nl.ndarray((P, C * M), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=sg_sb, value=0.0)
            nisa.memset(dst=su_sb, value=0.0)
            nisa.memset(dst=sd_all, value=0.0)

            a_all = nl.ndarray((P, M, T), dtype=bf16, buffer=nl.sbuf)
            x_sc_g = nl.ndarray((P, C, T), dtype=bf16, buffer=nl.sbuf)
            x_sc_u = nl.ndarray((P, C, T), dtype=bf16, buffer=nl.sbuf)
            a_sc = nl.ndarray((P, CB, M, T), dtype=bf16, buffer=nl.sbuf)
            g_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
            u_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
            sl_sb = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
            mw_p = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)

            pid_gu_off = pid * M * H
            pid_sgu_off = pid * M * C
            pid_dn_off = pid * C * M * P
            pid_sdn_off = pid * C * M

            st = {
                "S": S, "T": T, "M": M, "C": C, "CB": CB, "H": H,
                "F_gu": F_gu, "F_sgu": F_sgu, "F_dn": F_dn, "F_sdn": F_sdn,
                "pid_gu_off": pid_gu_off, "pid_sgu_off": pid_sgu_off,
                "pid_dn_off": pid_dn_off, "pid_sdn_off": pid_sdn_off,
                "limit": limit, "se_sb": se_sb, "sw_sb": sw_sb,
                "wg": wg, "wu": wu, "wd": wd, "sg": sg, "su": su, "sd": sd,
                "wg_buf": wg_buf, "wu_buf": wu_buf, "wd_buf": wd_buf,
                "sg_sb": sg_sb, "su_sb": su_sb, "sd_all": sd_all,
                "x_k": x_k, "x_sc_g": x_sc_g, "x_sc_u": x_sc_u,
                "a_all": a_all, "a_sc": a_sc, "g_sb": g_sb, "u_sb": u_sb,
                "sl_sb": sl_sb, "ones_1p": ones_1p, "mw_p": mw_p, "y_acc": y_acc,
            }

            for s in range(S):
                if skip_mode:
                    rk = nisa.register_alloc()
                    nisa.register_load(rk, fli.ap(pattern=[[S, 1], [1, 1]], offset=s))

                    def _slot_body(_it, _s=s):
                        _ep_run_slot(st, _s)

                    nl.fori_loop(0, rk, _slot_body)
                else:
                    _ep_run_slot(st, s)

            y_out = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)
            for c in range(C):
                ps_out = nl.ndarray((T, P), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_out, data=y_acc[:, c, :], engine=nisa.tensor_engine)
                nisa.tensor_copy(dst=y_out[:, c * P:(c + 1) * P], src=ps_out, engine=VE)

            SH.dma_static(dst=out.ap(pattern=[[H, T], [1, H]], offset=pid * T * H), src=y_out)
            if npg > 1:
                nisa.core_barrier(data=out, cores=(0, 1))
            return out

        @nki.jit
        def moe_ep_fp8_prefill_kernel(
            x, blk_e, blk_load_e, blk_tok, blk_w, wg, wu, wd, sg, su, sd, limit: float, rev: int
        ):
            """Evaluate packed expert-grouped `[NB, 128]` token blocks reading each active expert ONCE."""
            T_in, H = x.shape
            NB = blk_e.shape[0]
            E_loc = wg.shape[0]
            F_gu = wg.shape[2]
            F_dn = wd.shape[2]
            F_sgu = sg.shape[2]
            F_sdn = sd.shape[2]
            C = H // P
            bf16, f32, i32 = nl.bfloat16, nl.float32, nl.int32
            VE = nisa.vector_engine
            npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
            M = F_gu // (npg * H)

            assert H % P == 0 and wg.shape[1] == P and F_gu == npg * M * H
            assert E_loc <= P and blk_load_e.shape[0] == NB
            assert blk_tok.shape[0] == NB and blk_tok.shape[1] == P and blk_w.shape[0] == NB and blk_w.shape[1] == P

            CB = min(C, max(1, 8 // max(M, 1)))
            while C % CB != 0:
                CB -= 1

            out = nl.ndarray((NB, npg, P, H), dtype=bf16, buffer=nl.shared_hbm)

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

            be_sb = nl.ndarray((1, NB), dtype=i32, buffer=nl.sbuf)
            SH.dma_static(dst=be_sb, src=blk_e.ap(pattern=[[NB, 1], [1, NB]], offset=0))
            be_f = nl.ndarray((1, NB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=be_f, src=be_sb, engine=VE)
            act_f = nl.ndarray((1, NB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=act_f, data=be_f, op0=nl.less, operand0=float(E_loc), engine=VE)
            nblk_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=nblk_f, op=nl.add, data=act_f, axis=1)
            nblk_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=nblk_i, src=nblk_f, engine=VE)
            r_nb = nisa.register_alloc()
            nisa.register_load(r_nb, nblk_i)
            le_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)

            wg_e = nl.ndarray((P, M * H), dtype=nl.uint8, buffer=nl.sbuf)
            wu_e = nl.ndarray((P, M * H), dtype=nl.uint8, buffer=nl.sbuf)
            wd_e = nl.ndarray((P, C * M * P), dtype=nl.uint8, buffer=nl.sbuf)
            sg_e = nl.ndarray((P, M * C), dtype=f32, buffer=nl.sbuf)
            su_e = nl.ndarray((P, M * C), dtype=f32, buffer=nl.sbuf)
            sd_e = nl.ndarray((P, C * M), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=wg_e, value=0)
            nisa.memset(dst=wu_e, value=0)
            nisa.memset(dst=wd_e, value=0)
            nisa.memset(dst=sg_e, value=0.0)
            nisa.memset(dst=su_e, value=0.0)
            nisa.memset(dst=sd_e, value=0.0)

            tok_b = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
            bw_sb = nl.ndarray((1, P), dtype=bf16, buffer=nl.sbuf)
            x_sb = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)
            x_k = nl.ndarray((P, C, P), dtype=bf16, buffer=nl.sbuf)
            x_sc_g = nl.ndarray((P, C, P), dtype=bf16, buffer=nl.sbuf)
            x_sc_u = nl.ndarray((P, C, P), dtype=bf16, buffer=nl.sbuf)
            a_all = nl.ndarray((P, M, P), dtype=bf16, buffer=nl.sbuf)
            a_sc = nl.ndarray((P, CB, M, P), dtype=bf16, buffer=nl.sbuf)
            g_sb = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            u_sb = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            sl_sb = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            mw_p = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            y_acc = nl.ndarray((P, C, P), dtype=f32, buffer=nl.sbuf)
            y_out = nl.ndarray((P, H), dtype=bf16, buffer=nl.sbuf)

            pid_gu_off = pid * M * H
            pid_sgu_off = pid * M * C
            pid_dn_off = pid * C * M * P
            pid_sdn_off = pid * C * M

            st = {
                "M": M, "C": C, "CB": CB, "H": H,
                "F_gu": F_gu, "F_sgu": F_sgu, "F_dn": F_dn, "F_sdn": F_sdn,
                "pid": pid, "pid_gu_off": pid_gu_off, "pid_sgu_off": pid_sgu_off,
                "pid_dn_off": pid_dn_off, "pid_sdn_off": pid_sdn_off,
                "limit": limit, "blk_load_e": blk_load_e, "le_idx": le_idx,
                "wg": wg, "wu": wu, "wd": wd, "sg": sg, "su": su, "sd": sd,
                "wg_e": wg_e, "wu_e": wu_e, "wd_e": wd_e, "sg_e": sg_e, "su_e": su_e, "sd_e": sd_e,
                "blk_tok": blk_tok, "blk_w": blk_w, "x": x,
                "tok_b": tok_b, "bw_sb": bw_sb, "x_sb": x_sb, "idn": idn,
                "x_k": x_k, "x_sc_g": x_sc_g, "x_sc_u": x_sc_u,
                "a_all": a_all, "a_sc": a_sc, "g_sb": g_sb, "u_sb": u_sb,
                "sl_sb": sl_sb, "ones_1p": ones_1p, "mw_p": mw_p,
                "y_acc": y_acc, "y_out": y_out, "out": out,
            }

            def _blk_body(b_it):
                _ep_run_block(st, b_it)

            nl.fori_loop(0, r_nb, _blk_body)

            if npg > 1:
                nisa.core_barrier(data=out, cores=(0, 1))
            return out
    else:
        moe_ep_fp8_kernel = None
        moe_ep_fp8_prefill_kernel = None

    REV = SH.kernel_rev(__file__, "# -- the kernel source", "    moe_ep_fp8_kernel = None")

    def _build_prefill_schedule(
        slot_e: torch.Tensor,
        slot_w: torch.Tensor,
        E_loc: int,
        T: int,
        NB: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack active `(slot, token)` pairs into contiguous expert-grouped `128`-token blocks."""
        dev = slot_w.device
        S = int(slot_w.shape[0])
        act = (slot_w != 0) & (slot_e[:, None] < E_loc)
        act_i32 = act.to(torch.int32)
        cnt = act_i32.sum(dim=1)
        nblk = (cnt + (P - 1)) // P
        cum_blk = torch.cumsum(nblk, dim=0)
        boff = cum_blk - nblk
        total_blk = cum_blk[-1:]

        b_ids = torch.arange(NB, device=dev, dtype=torch.int32)
        slot_of_blk = (b_ids.unsqueeze(1) >= cum_blk.unsqueeze(0)).to(torch.int32).sum(dim=1).clamp(max=S - 1)
        valid_blk = b_ids < total_blk
        oob_e = torch.full_like(b_ids, E_loc)
        blk_e = torch.where(valid_blk, slot_e[slot_of_blk], oob_e)
        same_prev = torch.zeros_like(valid_blk)
        if NB > 1:
            same_prev = torch.cat([same_prev[:1], valid_blk[1:] & (blk_e[1:] == blk_e[:-1])], dim=0)
        blk_load_e = torch.where(same_prev, oob_e, blk_e)

        within = torch.cumsum(act_i32, dim=1) - 1
        flat_slots = NB * P
        dst_pos = torch.where(act, boff[:, None] * P + within, torch.full_like(within, flat_slots)).reshape(-1)
        tok_src = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(0).expand(S, T).reshape(-1)
        w_src = slot_w.to(BF16).reshape(-1)

        idx64 = dst_pos.to(torch.int64)
        tok_buf = torch.full((flat_slots + 1,), T, device=dev, dtype=torch.int32).scatter(0, idx64, tok_src)
        w_buf = torch.zeros((flat_slots + 1,), device=dev, dtype=BF16).scatter(0, idx64, w_src)
        return (
            blk_e.contiguous(),
            blk_load_e.contiguous(),
            tok_buf[:flat_slots].view(NB, P).contiguous(),
            w_buf[:flat_slots].view(NB, P).contiguous(),
        )

    def _call_nki(kern, grid: int, simulate: bool, **kwargs):
        if simulate:
            return nki.simulate(kern[grid])(**kwargs)
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        return wrap_nki(kern)[grid](**kwargs)

    def run_ep_fp8(
        x: torch.Tensor,
        slot_e: torch.Tensor,
        slot_w: torch.Tensor,
        packed: dict[str, torch.Tensor],
        *,
        limit: float = 10.0,
        skip_mode: int = 1,
        simulate: bool = False,
        grid: int | None = None,
        max_blocks: int | None = None,
    ) -> torch.Tensor:
        """Execute `moe_ep_fp8` (`moe_ep_fp8_kernel` for `T <= 128`, single-weight-read prefill for `T > 128`)."""
        if moe_ep_fp8_kernel is None:
            raise RuntimeError("moe_ep_fp8 requires the nki package (Neuron venv)")
        if grid is None:
            from .. import platform

            grid = 1 if simulate else platform.nki_grid()

        sw_bf16 = slot_w.to(BF16) if slot_w.dtype != BF16 else slot_w
        se_i32 = slot_e.to(torch.int32) if slot_e.dtype != torch.int32 else slot_e
        T, H = int(x.shape[0]), int(x.shape[1])

        if T <= P:
            partials = _call_nki(
                moe_ep_fp8_kernel,
                grid,
                simulate,
                x=x.contiguous(),
                slot_e=se_i32.contiguous(),
                slot_w=sw_bf16.contiguous(),
                wg=packed["wg"],
                wu=packed["wu"],
                wd=packed["wd"],
                sg=packed["sg"],
                su=packed["su"],
                sd=packed["sd"],
                limit=float(limit),
                skip_mode=int(skip_mode),
                rev=int(REV),
            )
            return partials.sum(dim=0).to(x.dtype)

        E_loc = int(packed["wg"].shape[0])
        S = int(sw_bf16.shape[0])
        NB = int(max_blocks) if max_blocks is not None else S * ((T + P - 1) // P)
        if NB >= 8:
            NB = ((NB + 3) // 4) * 4

        blk_e, blk_load_e, blk_tok, blk_w = _build_prefill_schedule(se_i32, sw_bf16, E_loc, T, NB)
        partials = _call_nki(
            moe_ep_fp8_prefill_kernel,
            grid,
            simulate,
            x=x.contiguous(),
            blk_e=blk_e,
            blk_load_e=blk_load_e,
            blk_tok=blk_tok,
            blk_w=blk_w,
            wg=packed["wg"],
            wu=packed["wu"],
            wd=packed["wd"],
            sg=packed["sg"],
            su=packed["su"],
            sd=packed["sd"],
            limit=float(limit),
            rev=int(REV),
        )
        y_blk = partials.float().sum(dim=1)
        valid_lane = (blk_tok < T).unsqueeze(-1)
        y_clean = torch.where(valid_lane, y_blk, torch.zeros_like(y_blk))
        out_pad = torch.zeros((T + 1, H), device=x.device, dtype=F32).index_add(
            0, blk_tok.reshape(-1).to(torch.int64), y_clean.reshape(NB * P, H)
        )
        return out_pad[:T].to(x.dtype)
