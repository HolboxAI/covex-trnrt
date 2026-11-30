"""COVEX Lever 3 (`dsa_verify_union_q3`) TrnRT adapter for Q=3 Exact-Union Shared-KV DSA speculative verify.

Imports the portable kernel from `nkilib.experimental.covex.dsa_verify_union_q3` when `nki-library` is on
`PYTHONPATH`, with an identical standalone SDK 2.32 container fallback when running inside a stock Neuron image.

Fixes included:
1. Passes `kc` (`float8_e4m3fn` or `bfloat16`) directly without `.view(torch.uint8)` (SDK 2.32 XLA trace-clean),
   using native `KD = nl.float8_e4m3 if fp8_kv else nl.bfloat16` SBUF double-buffering across sequences `bi`.
2. Gates execution via `n_en` (`int32 [1, 1]`, `nl.fori_loop` trip count `0` or `1`) and delegates overflow on
   `NS % 128 == 0` inputs to `dsa_slots_n.attend(..., n_f, fallback="c")` (`0 us` cost on the inactive arm).
3. `build_union_slots_q3` is 100% sort-free (`0` `torch.topk` / `argsort`) and `< 1 MB` temporary memory at
   `B = 32, Q = 3, NS_in = 640, K_union = 128`.
4. All `wrap_nki(kern)[grid](**kwargs)` calls pass explicit keyword arguments.
"""

from __future__ import annotations

import inspect
import zlib

import torch

try:
    from nkilib.experimental.covex.dsa_verify_union_q3 import (
        BF16,
        F32,
        I32,
        KP,
        NEG_INF,
        P,
        REV,
        build_union_slots_q3,
        dsa_attend_union_q3_kernel,
        dsa_index_q3_kernel,
        emulate_dsa_attend_union_q3,
        emulate_dsa_index_q3,
        emulate_dsa_verify_ungrouped,
        run_dsa_attend_union_q3,
        run_dsa_index_q3,
        run_dsa_verify_union_q3,
    )
except ImportError:
    P = 128
    KP = 4
    NEG_INF = -1.0e30
    BF16 = torch.bfloat16
    F32 = torch.float32
    I32 = torch.int32

    try:
        import nki
        import nki.isa as nisa
        import nki.language as nl
    except ImportError:
        nki = None

    def emulate_dsa_index_q3(
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        pkc: torch.Tensor,
        prow: torch.Tensor,
        cand: torch.Tensor,
    ) -> torch.Tensor:
        k_pools = pkc[prow.long()].to(BF16).float()
        qf = q_idx.to(BF16).float()
        dots = torch.einsum("bqhd,bpd->bqhp", qf, k_pools)
        return torch.einsum("bqh,bqhp->bqp", w_idx.float(), torch.relu(dots)) + cand.float()

    def build_union_slots_q3(
        sel_rows: torch.Tensor,
        sel_bias: torch.Tensor,
        num_cache_pools: int,
        K_union: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if K_union <= 0 or K_union % P != 0:
            raise ValueError(f"K_union={K_union} must be a positive multiple of {P}")
        B, Q, NS_in = map(int, sel_rows.shape)
        if tuple(sel_bias.shape) != (B, Q, NS_in, KP):
            raise ValueError(f"sel_bias shape {tuple(sel_bias.shape)} != {(B, Q, NS_in, KP)}")

        sentinel_i = int(num_cache_pools)
        dev = sel_rows.device

        vis = sel_bias > torch.full_like(sel_bias, NEG_INF * 0.5)
        sr_i32 = sel_rows.to(I32)
        in_b = (sr_i32 >= 0) & (sr_i32 < sentinel_i) & vis.any(dim=-1)

        K_q = min(NS_in, K_union)
        live_i32 = in_b.to(I32)
        row_cnt = live_i32.sum(dim=-1)
        pos_q = torch.cumsum(live_i32, dim=-1) - 1
        dst_q = torch.where(in_b & (pos_q < K_q), pos_q, torch.full_like(pos_q, K_q)).long()

        pad_r = torch.full((B, Q, K_q + 1), sentinel_i, dtype=I32, device=dev)
        c_rows = torch.scatter(pad_r, 2, dst_q, sr_i32)[:, :, :K_q]

        pad_v = torch.zeros((B, Q, K_q + 1, KP), dtype=torch.bool, device=dev)
        c_vis = torch.scatter(pad_v, 2, dst_q.unsqueeze(-1).expand(B, Q, NS_in, KP), vis)[:, :, :K_q, :]

        idx_k = torch.arange(K_q, device=dev)
        strict_upper = (idx_k.unsqueeze(1) < idx_k.unsqueeze(0)).unsqueeze(0)

        u_rows = torch.full((B, K_union), sentinel_i, dtype=I32, device=dev)
        u_cnt = torch.zeros((B,), dtype=I32, device=dev)
        dedup_rows_per_q: list[torch.Tensor] = []
        dedup_vis_per_q: list[torch.Tensor] = []

        for qi in range(Q):
            rq = c_rows[:, qi, :]
            vt = c_vis[:, qi, :, :]
            vq = (rq < sentinel_i) & vt.any(dim=-1)

            same_q = (rq.unsqueeze(2) == rq.unsqueeze(1)) & vq.unsqueeze(2) & vq.unsqueeze(1)
            dup_prev = (same_q & strict_upper).any(dim=1)
            vq_uniq = vq & (~dup_prev)
            vt_merged = torch.stack([(same_q & vt[:, :, t].unsqueeze(1)).any(dim=2) for t in range(KP)], dim=-1)
            dedup_rows_per_q.append(torch.where(vq_uniq, rq, torch.full_like(rq, sentinel_i)))
            dedup_vis_per_q.append(vt_merged & vq_uniq.unsqueeze(-1))

            if qi == 0:
                is_new = vq_uniq
            else:
                in_u = ((u_rows.unsqueeze(2) == rq.unsqueeze(1)) & (u_rows.unsqueeze(2) < sentinel_i)).any(dim=1)
                is_new = vq_uniq & (~in_u)

            new_i32 = is_new.to(I32)
            pos_u = u_cnt.unsqueeze(1) + torch.cumsum(new_i32, dim=-1) - 1
            dst_u = torch.where(is_new & (pos_u < K_union), pos_u, torch.full_like(pos_u, K_union)).long()
            u_pad = torch.cat([u_rows, torch.full((B, 1), sentinel_i, dtype=I32, device=dev)], dim=1)
            u_rows = torch.scatter(u_pad, 1, dst_u, rq)[:, :K_union]
            u_cnt = u_cnt + new_i32.sum(dim=-1)

        u_valid = u_rows < sentinel_i
        ub_vis_list: list[torch.Tensor] = []
        for qi in range(Q):
            rq = dedup_rows_per_q[qi]
            vt = dedup_vis_per_q[qi]
            eq_u = (u_rows.unsqueeze(2) == rq.unsqueeze(1)) & u_valid.unsqueeze(2)
            vis_u = torch.stack([(eq_u & vt[:, :, t].unsqueeze(1)).any(dim=2) for t in range(KP)], dim=-1)
            ub_vis_list.append(vis_u)

        ub_vis = torch.stack(ub_vis_list, dim=1)
        zero_f = torch.zeros((B, Q, K_union, KP), dtype=F32, device=sel_bias.device)
        neg_f = torch.full((B, Q, K_union, KP), NEG_INF, dtype=F32, device=sel_bias.device)
        ub = torch.where(ub_vis, zero_f, neg_f)

        rc_f = row_cnt.to(F32).reshape(1, B * Q)
        uc_f = u_cnt.to(F32).reshape(1, B)
        over_q = (rc_f > torch.full_like(rc_f, float(K_union))).to(F32).amax(dim=1, keepdim=True)
        over_u = (uc_f > torch.full_like(uc_f, float(K_union))).to(F32).amax(dim=1, keepdim=True)
        fits_all = (over_q + over_u) == torch.zeros_like(over_q)

        NCH = K_union // P
        ub_packed = ub.view(B, Q, NCH, P, KP).permute(0, 1, 2, 4, 3).reshape(B, Q, K_union * KP).contiguous()
        return u_rows.contiguous(), ub_packed, fits_all

    def emulate_dsa_verify_ungrouped(
        q_lat: torch.Tensor,
        kc: torch.Tensor,
        sel_rows: torch.Tensor,
        sel_bias: torch.Tensor,
        scale: float,
        want_lse: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        B, Q, H, R = map(int, q_lat.shape)
        NS = int(sel_rows.shape[2])
        kc2 = kc.reshape(-1, R)
        N_tok_cache = int(kc2.shape[0])

        rnd = (lambda t: t.to(BF16).float()) if kc2.dtype != F32 else (lambda t: t.float())
        kc_host = kc2.to(BF16) if kc2.dtype == torch.float8_e4m3fn else kc2
        ql = rnd(q_lat).reshape(B * Q, H, R)
        sr = sel_rows.reshape(B * Q, NS).long()
        sb = sel_bias.reshape(B * Q, NS, KP).float()

        tok = (sr.unsqueeze(-1) * KP + torch.arange(KP, device=q_lat.device)).reshape(B * Q, NS * KP)
        in_bounds = (tok >= 0) & (tok < N_tok_cache)
        tok_safe = tok.clamp(0, max(N_tok_cache - 1, 0))
        K_g = rnd(kc_host[tok_safe]) * in_bounds.unsqueeze(-1).to(F32)

        s = torch.einsum("nhr,ntr->nht", ql, K_g) * float(scale) + sb.reshape(B * Q, 1, NS * KP)
        mx = s.amax(dim=-1)
        ex = torch.exp(s - mx.unsqueeze(-1))
        den = ex.sum(dim=-1)
        p = rnd(ex / den.unsqueeze(-1))
        o = torch.einsum("nht,ntr->nhr", p, K_g).reshape(B, Q, H, R)
        if not want_lse:
            return o
        lse = (mx + torch.log(den)).reshape(B, Q, H)
        return o, lse

    def emulate_dsa_attend_union_q3(
        q_lat: torch.Tensor,
        kc: torch.Tensor,
        union_rows: torch.Tensor,
        union_bias_packed: torch.Tensor,
        scale: float,
        want_lse: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        B, Q, H, R = map(int, q_lat.shape)
        K_union = int(union_rows.shape[1])
        NCH = K_union // P
        ub = union_bias_packed.view(B, Q, NCH, KP, P).permute(0, 1, 2, 4, 3).reshape(B, Q, K_union, KP)
        ur_exp = union_rows.unsqueeze(1).expand(B, Q, K_union)
        return emulate_dsa_verify_ungrouped(q_lat, kc, ur_exp, ub, scale=scale, want_lse=want_lse)

    if nki is not None:
        @nki.jit
        def dsa_index_q3_kernel(q_flat, wb, pkc, ppg, cand, identb, rev: int):
            BQH, Dk = q_flat.shape
            B, Q, P_pools = cand.shape
            QH = BQH // B
            Hi = QH // Q
            NG = ppg.shape[2]
            PPP = pkc.shape[1] // Dk
            NT = NG * PPP
            f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
            VE = nisa.vector_engine
            GP = nisa.gpsimd_engine

            npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
            assert Dk == P and PPP % 4 == 0 and P_pools == NT * P and 4 * Hi <= 512
            assert B % npg == 0
            B_loc = B // npg
            b_lo = pid * B_loc
            H_CHUNK = min(QH, P)
            N_QCH = (QH + P - 1) // P

            out = nl.ndarray((B, Q, P_pools), dtype=f32, buffer=nl.shared_hbm)
            IB = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=IB, src=identb, dge_mode=nisa.dge_mode.none)

            qr_idx = nl.ndarray((H_CHUNK, Dk), dtype=bf16, buffer=nl.sbuf)
            qt_seq = nl.ndarray((Dk, QH), dtype=bf16, buffer=nl.sbuf)
            of_sb = nl.ndarray((P, NG), dtype=i32, buffer=nl.sbuf)
            wb_sb = nl.ndarray((P, Q, 4 * Hi), dtype=f32, buffer=nl.sbuf)
            sc_sb = nl.ndarray((P, Q, NT), dtype=f32, buffer=nl.sbuf)
            cd_sb = nl.ndarray((P, NT), dtype=f32, buffer=nl.sbuf)
            kk_sb = nl.ndarray((P, PPP * Dk), dtype=bf16, buffer=nl.sbuf)
            kt_sb = nl.ndarray((P, 512), dtype=bf16, buffer=nl.sbuf)
            r_sb = nl.ndarray((P, 4 * Hi), dtype=f32, buffer=nl.sbuf)

            pt_ps = nl.ndarray((P, 512), dtype=f32, buffer=nl.psum)
            ps_ps = nl.ndarray((P, 4 * Hi), dtype=f32, buffer=nl.psum)

            for bi in range(B_loc):
                b = b_lo + bi
                for qc in range(N_QCH):
                    c_lo = qc * P
                    c_len = min(P, QH - c_lo)
                    nisa.dma_copy(
                        dst=qr_idx[0:c_len, :],
                        src=q_flat.ap(pattern=[[Dk, c_len], [1, Dk]], offset=(b * QH + c_lo) * Dk),
                        dge_mode=nisa.dge_mode.none,
                    )
                    pq_idx = nl.ndarray((Dk, c_len), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=pq_idx,
                        stationary=qr_idx[0:c_len, :],
                        moving=IB[0:c_len, 0:c_len],
                        accumulate=False,
                    )
                    nisa.tensor_copy(dst=qt_seq[:, c_lo:c_lo + c_len], src=pq_idx, engine=VE)

                nisa.dma_copy(
                    dst=of_sb,
                    src=ppg.ap(pattern=[[B * NG, P], [1, NG]], offset=b * NG),
                    dge_mode=nisa.dge_mode.none,
                )
                for qi in range(Q):
                    nisa.dma_copy(
                        dst=wb_sb[:, qi, :],
                        src=wb.ap(pattern=[[0, P], [1, 4 * Hi]], offset=(b * Q + qi) * 4 * Hi),
                        dge_mode=nisa.dge_mode.none,
                    )

                for g in range(NG):
                    nisa.memset(dst=kk_sb, value=0.0, engine=GP)
                    nisa.dma_copy(
                        dst=kk_sb,
                        src=pkc.ap(
                            pattern=[[PPP * Dk, P], [1, PPP * Dk]],
                            offset=0,
                            vector_offset=of_sb.ap(pattern=[[NG, P], [1, 1]], offset=g),
                            indirect_dim=0,
                        ),
                        oob_mode=nisa.oob_mode.skip,
                        dge_mode=nisa.dge_mode.unknown,
                    )

                    for h4 in range(PPP // 4):
                        for j in range(4):
                            c0 = (4 * h4 + j) * Dk
                            nisa.nc_matmul(
                                dst=pt_ps[:, j * P:(j + 1) * P],
                                stationary=kk_sb[:, c0:c0 + Dk],
                                moving=IB,
                                accumulate=False,
                            )
                        nisa.activation(dst=kt_sb, op=nl.copy, data=pt_ps)

                        col_s = g * PPP + 4 * h4
                        for qi in range(Q):
                            q_col0 = qi * Hi
                            for j in range(4):
                                nisa.nc_matmul(
                                    dst=ps_ps[:, j * Hi:(j + 1) * Hi],
                                    stationary=kt_sb[:, j * P:(j + 1) * P],
                                    moving=qt_seq[:, q_col0:q_col0 + Hi],
                                    accumulate=False,
                                )
                            nisa.scalar_tensor_tensor(
                                dst=r_sb,
                                data=ps_ps,
                                op0=nl.maximum,
                                operand0=0.0,
                                op1=nl.multiply,
                                operand1=wb_sb[:, qi, :],
                            )
                            nisa.tensor_reduce(
                                dst=sc_sb[:, qi, col_s:col_s + 4],
                                op=nl.add,
                                data=r_sb.reshape((P, 4, Hi)),
                                axis=2,
                            )

                for qi in range(Q):
                    nisa.dma_copy(
                        dst=cd_sb,
                        src=cand.ap(pattern=[[NT, P], [1, NT]], offset=(b * Q + qi) * P_pools),
                        dge_mode=nisa.dge_mode.none,
                    )
                    nisa.tensor_tensor(dst=sc_sb[:, qi, :], data1=sc_sb[:, qi, :], data2=cd_sb, op=nl.add, engine=VE)
                    nisa.dma_copy(
                        dst=out.ap(pattern=[[NT, P], [1, NT]], offset=(b * Q + qi) * P_pools),
                        src=sc_sb[:, qi, :],
                        dge_mode=nisa.dge_mode.none,
                    )

            if npg > 1:
                nisa.core_barrier(data=out, cores=(0, 1))
            return out

        def _dsa_issue_kv_gather(
            rs_ring, kv_ring, union_rows, kc, par, b_idx, NCH, K_union, KP, R
        ):
            rs_cur = rs_ring[par]
            for ch in range(NCH):
                nisa.dma_copy(
                    dst=rs_cur[:, ch:ch + 1],
                    src=union_rows.ap(pattern=[[1, P], [1, 1]], offset=b_idx * K_union + ch * P),
                    dge_mode=nisa.dge_mode.none,
                )
            for ch in range(NCH):
                nisa.dma_copy(
                    dst=kv_ring[par][ch],
                    src=kc.ap(
                        pattern=[[KP * R, P], [1, KP * R]],
                        offset=0,
                        vector_offset=rs_cur.ap(pattern=[[NCH, P], [1, 1]], offset=ch),
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.unknown,
                )

        @nki.jit
        def dsa_attend_union_q3_kernel(
            q_lat, kc, union_rows, union_bias, identb, n_en, scale: float, fp8_kv: int, want_lse: int, rev: int
        ):
            B, Q, H, R = q_lat.shape
            K_union = union_rows.shape[1]
            NCH = K_union // P
            LC = R // P
            N_BLK = NCH * KP
            T_kv = N_BLK * P
            f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
            KD = nl.float8_e4m3 if fp8_kv else nl.bfloat16
            VE = nisa.vector_engine
            GP = nisa.gpsimd_engine

            npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
            assert K_union == NCH * P and R == LC * P and R <= 512 and 1 <= Q <= 4 and LC == 4
            assert B % npg == 0

            H_max = P // Q
            H_blk = H if H <= H_max else (32 if H % 32 == 0 and 32 <= H_max else 16)
            assert H % H_blk == 0 and Q * H_blk <= P
            N_HBLK = H // H_blk
            QH = Q * H_blk

            B_loc = B // npg
            b_lo = pid * B_loc

            o_out = nl.ndarray((B, Q, H, R), dtype=f32, buffer=nl.shared_hbm)
            lse_out = nl.ndarray((B, Q, H), dtype=f32, buffer=nl.shared_hbm) if want_lse else None

            IB = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=IB, src=identb, dge_mode=nisa.dge_mode.none)

            kv_ring = []
            for par in range(2):
                par_list = []
                for ch in range(NCH):
                    tile = nl.ndarray((P, KP * R), dtype=KD, buffer=nl.sbuf)
                    nisa.memset(dst=tile, value=0.0, engine=GP)
                    par_list.append(tile)
                kv_ring.append(par_list)
            rs_ring = []
            for par in range(2):
                rs_ring.append(nl.ndarray((P, NCH), dtype=i32, buffer=nl.sbuf))

            kta = nl.ndarray((P, LC, T_kv), dtype=bf16, buffer=nl.sbuf)
            qr_sb = nl.ndarray((QH, R), dtype=bf16, buffer=nl.sbuf)
            qt_sb = nl.ndarray((P, LC, QH), dtype=bf16, buffer=nl.sbuf)
            bias_sb = nl.ndarray((QH, T_kv), dtype=f32, buffer=nl.sbuf)
            S_all = nl.ndarray((QH, T_kv), dtype=f32, buffer=nl.sbuf)
            P_prob = nl.ndarray((QH, T_kv), dtype=bf16, buffer=nl.sbuf)
            pT_all = nl.ndarray((P, N_BLK, QH), dtype=bf16, buffer=nl.sbuf)
            mx_sb = nl.ndarray((QH, 1), dtype=f32, buffer=nl.sbuf)
            nmx_sb = nl.ndarray((QH, 1), dtype=f32, buffer=nl.sbuf)
            den_sb = nl.ndarray((QH, 1), dtype=f32, buffer=nl.sbuf)
            rden_sb = nl.ndarray((QH, 1), dtype=f32, buffer=nl.sbuf)
            lse_sb = nl.ndarray((QH, 1), dtype=f32, buffer=nl.sbuf) if want_lse else None
            ob_out = nl.ndarray((QH, R), dtype=f32, buffer=nl.sbuf)

            en_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=en_sb, src=n_en, dge_mode=nisa.dge_mode.none)
            rc = nisa.register_alloc()
            nisa.register_load(rc, en_sb)

            def _run_enabled(_it):
                if B_loc > 0:
                    _dsa_issue_kv_gather(rs_ring, kv_ring, union_rows, kc, 0, b_lo, NCH, K_union, KP, R)

                for bi in range(B_loc):
                    b = b_lo + bi
                    cur = bi % 2
                    if bi + 1 < B_loc:
                        _dsa_issue_kv_gather(
                            rs_ring, kv_ring, union_rows, kc, (bi + 1) % 2, b_lo + bi + 1, NCH, K_union, KP, R
                        )

                    for ch in range(NCH):
                        for t_tok in range(KP):
                            blk = ch * KP + t_tok
                            pt_ps = nl.ndarray((P, LC, P), dtype=f32, buffer=nl.psum)
                            for lc in range(LC):
                                c0 = t_tok * R + lc * P
                                nisa.nc_matmul(
                                    dst=pt_ps[:, lc, :],
                                    stationary=kv_ring[cur][ch][:, c0:c0 + P],
                                    moving=IB,
                                    accumulate=False,
                                )
                            nisa.tensor_copy(dst=kta[:, :, blk * P:(blk + 1) * P], src=pt_ps, engine=VE)

                    for hb in range(N_HBLK):
                        h0 = hb * H_blk
                        for qi in range(Q):
                            q_off = ((b * Q + qi) * H + h0) * R
                            nisa.dma_copy(
                                dst=qr_sb[qi * H_blk:(qi + 1) * H_blk, :],
                                src=q_lat.ap(pattern=[[R, H_blk], [1, R]], offset=q_off),
                                dge_mode=nisa.dge_mode.none,
                            )
                            b_off = (b * Q + qi) * T_kv
                            nisa.dma_copy(
                                dst=bias_sb[qi * H_blk:(qi + 1) * H_blk, :],
                                src=union_bias.ap(pattern=[[0, H_blk], [1, T_kv]], offset=b_off),
                                dge_mode=nisa.dge_mode.none,
                            )

                        pq_ps = nl.ndarray((P, LC, QH), dtype=f32, buffer=nl.psum)
                        for lc in range(LC):
                            nisa.nc_matmul(
                                dst=pq_ps[:, lc, :],
                                stationary=qr_sb[:, lc * P:(lc + 1) * P],
                                moving=IB[0:QH, 0:QH],
                                accumulate=False,
                            )
                        nisa.tensor_copy(dst=qt_sb, src=pq_ps, engine=VE)

                        for ch in range(NCH):
                            j0 = ch * 512
                            ps_score = nl.ndarray((QH, 512), dtype=f32, buffer=nl.psum)
                            for lc in range(LC):
                                nisa.nc_matmul(
                                    dst=ps_score,
                                    stationary=qt_sb[:, lc, :],
                                    moving=kta[:, lc, j0:j0 + 512],
                                )
                            nisa.scalar_tensor_tensor(
                                dst=S_all[:, j0:j0 + 512],
                                data=ps_score,
                                op0=nl.multiply,
                                operand0=scale,
                                op1=nl.add,
                                operand1=bias_sb[:, j0:j0 + 512],
                            )

                        nisa.tensor_reduce(dst=mx_sb, op=nl.maximum, data=S_all, axis=1)
                        nisa.tensor_scalar(dst=nmx_sb, data=mx_sb, op0=nl.multiply, operand0=-1.0, engine=VE)
                        nisa.activation(
                            dst=P_prob,
                            op=nl.exp,
                            data=S_all,
                            bias=nmx_sb,
                            scale=1.0,
                            reduce_op=nl.add,
                            reduce_res=den_sb,
                            reduce_cmd=nisa.reduce_cmd.reset_reduce,
                        )

                        for blk in range(N_BLK):
                            j_blk = blk * P
                            pp_ps = nl.ndarray((P, QH), dtype=f32, buffer=nl.psum)
                            nisa.nc_matmul(
                                dst=pp_ps,
                                stationary=P_prob[:, j_blk:j_blk + P],
                                moving=IB[0:QH, 0:QH],
                                accumulate=False,
                            )
                            nisa.activation(dst=pT_all[:, blk, :], op=nl.copy, data=pp_ps)

                        po_ps = nl.ndarray((QH, R), dtype=f32, buffer=nl.psum)
                        for ch in range(NCH):
                            for t_tok in range(KP):
                                blk = ch * KP + t_tok
                                nisa.nc_matmul(
                                    dst=po_ps,
                                    stationary=pT_all[:, blk, :],
                                    moving=kv_ring[cur][ch][:, t_tok * R:(t_tok + 1) * R],
                                )

                        nisa.reciprocal(dst=rden_sb, data=den_sb)
                        nisa.tensor_scalar(dst=ob_out, data=po_ps, op0=nl.multiply, operand0=rden_sb, engine=VE)

                        if want_lse:
                            nisa.activation(dst=lse_sb, op=nl.log, data=den_sb)
                            nisa.tensor_tensor(dst=lse_sb, data1=lse_sb, data2=mx_sb, op=nl.add, engine=VE)

                        for qi in range(Q):
                            o_off = ((b * Q + qi) * H + h0) * R
                            nisa.dma_copy(
                                dst=o_out.ap(pattern=[[R, H_blk], [1, R]], offset=o_off),
                                src=ob_out[qi * H_blk:(qi + 1) * H_blk, :],
                                dge_mode=nisa.dge_mode.none,
                            )
                            if want_lse:
                                l_off = (b * Q + qi) * H + h0
                                nisa.dma_copy(
                                    dst=lse_out.ap(pattern=[[1, H_blk], [1, 1]], offset=l_off),
                                    src=lse_sb[qi * H_blk:(qi + 1) * H_blk, :],
                                    dge_mode=nisa.dge_mode.none,
                                )

            nl.fori_loop(0, rc, _run_enabled)

            if npg > 1:
                nisa.core_barrier(data=o_out, cores=(0, 1))
                if want_lse:
                    nisa.core_barrier(data=lse_out, cores=(0, 1))
            if want_lse:
                return o_out, lse_out
            return o_out
    else:
        dsa_index_q3_kernel = None
        dsa_attend_union_q3_kernel = None

    def _compute_rev() -> int:
        if dsa_attend_union_q3_kernel is None:
            return 0
        s0 = inspect.getsource(_dsa_issue_kv_gather)
        s1 = inspect.getsource(dsa_index_q3_kernel)
        s2 = inspect.getsource(dsa_attend_union_q3_kernel)
        return zlib.crc32((s0 + s1 + s2).encode("utf-8")) & 0x7FFFFFFF

    REV = _compute_rev()

    def run_dsa_index_q3(
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        pkc: torch.Tensor,
        ppg: torch.Tensor,
        cand: torch.Tensor,
        *,
        simulate: bool = False,
        grid: int | None = None,
    ) -> torch.Tensor:
        if dsa_index_q3_kernel is None:
            raise RuntimeError("dsa_index_q3 requires the nki package (Neuron venv)")
        B, Q, Hi, Dk = map(int, q_idx.shape)
        if grid is None:
            from .. import platform

            g_def = 2 if (B % 2 == 0) else 1
            grid = g_def if simulate else (platform.nki_grid() if B % platform.nki_grid() == 0 else 1)

        q_flat = q_idx.to(BF16).reshape(B * Q * Hi, Dk).contiguous()
        wb = w_idx.float().reshape(B * Q, Hi).repeat(1, 4).contiguous()
        identb = torch.eye(P, dtype=BF16, device=q_idx.device)
        kwargs = dict(
            q_flat=q_flat,
            wb=wb,
            pkc=pkc.to(BF16).contiguous(),
            ppg=ppg.to(I32).contiguous(),
            cand=cand.to(F32).contiguous(),
            identb=identb,
            rev=int(REV),
        )
        if simulate:
            return nki.simulate(dsa_index_q3_kernel[grid])(**kwargs)

        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        return wrap_nki(dsa_index_q3_kernel)[grid](**kwargs)

    def run_dsa_attend_union_q3(
        q_lat: torch.Tensor,
        kc: torch.Tensor,
        union_rows: torch.Tensor,
        union_bias_packed: torch.Tensor,
        scale: float,
        *,
        n_en: torch.Tensor | None = None,
        want_lse: bool = True,
        simulate: bool = False,
        grid: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if dsa_attend_union_q3_kernel is None:
            raise RuntimeError("dsa_attend_union_q3 requires the nki package (Neuron venv)")
        B, Q, H, R = map(int, q_lat.shape)
        if grid is None:
            from .. import platform

            g_def = 2 if (B % 2 == 0) else 1
            grid = g_def if simulate else (platform.nki_grid() if B % platform.nki_grid() == 0 else 1)

        kc_flat = kc.reshape(-1, KP * R)
        is_fp8 = kc_flat.dtype == torch.float8_e4m3fn
        kc_arg = kc_flat.contiguous() if is_fp8 else kc_flat.to(BF16).contiguous()
        identb = torch.eye(P, dtype=BF16, device=q_lat.device)
        if n_en is None:
            n_en_i32 = torch.ones((1, 1), dtype=I32, device=q_lat.device)
        else:
            n_en_i32 = n_en.to(I32).reshape(1, 1).contiguous()

        kwargs = dict(
            q_lat=q_lat.to(BF16).contiguous(),
            kc=kc_arg,
            union_rows=union_rows.to(I32).contiguous(),
            union_bias=union_bias_packed.to(F32).contiguous(),
            identb=identb,
            n_en=n_en_i32,
            scale=float(scale),
            fp8_kv=1 if is_fp8 else 0,
            want_lse=1 if want_lse else 0,
            rev=int(REV),
        )
        if simulate:
            return nki.simulate(dsa_attend_union_q3_kernel[grid])(**kwargs)

        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        return wrap_nki(dsa_attend_union_q3_kernel)[grid](**kwargs)

    def run_dsa_verify_union_q3(
        q_lat: torch.Tensor,
        kc: torch.Tensor,
        sel_rows: torch.Tensor,
        sel_bias: torch.Tensor,
        scale: float,
        *,
        K_union: int = 128,
        fallback_K_union: int = 0,
        want_lse: bool = True,
        simulate: bool = False,
        grid: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        R = int(q_lat.shape[-1])
        num_pools = int(kc.reshape(-1, KP * R).shape[0])
        u_rows, u_bias, fits = build_union_slots_q3(sel_rows, sel_bias, num_pools, K_union=K_union)
        if fallback_K_union <= K_union:
            return run_dsa_attend_union_q3(
                q_lat, kc, u_rows, u_bias, scale, want_lse=want_lse, simulate=simulate, grid=grid
            )

        fits_i32 = fits.to(I32).reshape(1, 1)
        not_fits_i32 = torch.ones_like(fits_i32) - fits_i32

        if simulate:
            if bool(fits.item()):
                return run_dsa_attend_union_q3(
                    q_lat, kc, u_rows, u_bias, scale, n_en=fits_i32, want_lse=want_lse, simulate=True, grid=grid
                )
            u_fb, b_fb, _ = build_union_slots_q3(sel_rows, sel_bias, num_pools, K_union=fallback_K_union)
            return run_dsa_attend_union_q3(
                q_lat, kc, u_fb, b_fb, scale, n_en=not_fits_i32, want_lse=want_lse, simulate=True, grid=grid
            )

        fast_out = run_dsa_attend_union_q3(
            q_lat, kc, u_rows, u_bias, scale, n_en=fits_i32, want_lse=want_lse, simulate=False, grid=grid
        )
        u_fb, b_fb, _ = build_union_slots_q3(sel_rows, sel_bias, num_pools, K_union=fallback_K_union)
        fb_out = run_dsa_attend_union_q3(
            q_lat, kc, u_fb, b_fb, scale, n_en=not_fits_i32, want_lse=want_lse, simulate=False, grid=grid
        )
        take_fast = fits.reshape(1, 1, 1, 1)
        if want_lse:
            o_fast, lse_fast = fast_out
            o_fb, lse_fb = fb_out
            return torch.where(take_fast, o_fast, o_fb), torch.where(fits.reshape(1, 1, 1), lse_fast, lse_fb)
        return torch.where(take_fast, fast_out, fb_out)


def takes(B: int, Q: int, R: int) -> bool:
    """Whether a speculative verify batch `(B, Q)` with latent width `R` can run `dsa_verify_union_q3`."""
    return B >= 1 and 1 <= Q <= 4 and R == 512


def attend_verify_union(
    q_lat: torch.Tensor,
    kc: torch.Tensor,
    srows: torch.Tensor,
    sbias: torch.Tensor,
    scale: float,
    *,
    B: int,
    Q: int = 3,
    K_union: int = 128,
    fallback_K_union: int = 384,
    lse: bool = True,
    simulate: bool = False,
    grid: int | None = None,
):
    """Drop-in NKI replacement for `dsa_slots_c.attend` on flattened `[B * Q, ...]` speculative verify rows.

    On Neuron device with `NS % 128 == 0` (`NS = 640` under `CP=8`) and `fallback_K_union > K_union`:
    - Builds ONLY the `K_union=128` union (`< 1 MB`, zero sort).
    - Gates `dsa_attend_union_q3_kernel` on `n_en = fits` (`0` iterations on overflow) and gates
      `dsa_slots_n.attend(..., n_f, fallback="c")` on `n_f = (1 - fits) * (B * Q)` (`0` iterations when `fits`),
      matching `dsa_slots_c.attend`'s exact zero-overhead overflow contract without building a 384-pool union!
    """
    N_flat, H, R = map(int, q_lat.shape)
    NS_in = int(srows.shape[-1])
    if N_flat != B * Q:
        raise ValueError(f"q_lat rows {N_flat} != B*Q={B * Q}")

    q4 = q_lat.view(B, Q, H, R)
    sr3 = srows.view(B, Q, NS_in)
    sb4 = sbias.view(B, Q, NS_in, KP)

    if not simulate and fallback_K_union > K_union and NS_in % P == 0:
        from . import dsa_slots_n

        kc2 = kc.reshape(kc.shape[0], -1)
        num_pools = int(kc2.shape[0] // KP)
        u_rows, u_bias, fits = build_union_slots_q3(sr3, sb4, num_pools, K_union=K_union)
        fits_i32 = fits.to(I32).reshape(1, 1)
        fast_out = run_dsa_attend_union_q3(
            q4, kc2, u_rows, u_bias, scale, n_en=fits_i32, want_lse=lse, simulate=False, grid=grid
        )
        over_f = torch.ones((1, 1), dtype=F32, device=q_lat.device) - fits.to(F32).reshape(1, 1)
        n_f = (over_f.reshape(1) * N_flat).to(torch.int64)
        full_out = dsa_slots_n.attend(q_lat, kc2, srows, sbias, scale, n_f, lse=lse, fallback="c")
        take_fast = fits.reshape(1, 1, 1)
        if lse:
            o_f, lse_f = fast_out
            o_fast_flat = o_f.reshape(N_flat, H, R)
            lse_fast_flat = lse_f.reshape(N_flat, H)
            return (
                torch.where(take_fast, o_fast_flat, full_out[0]),
                torch.where(fits.reshape(1, 1), lse_fast_flat, full_out[1]),
            )
        return torch.where(take_fast, fast_out.reshape(N_flat, H, R), full_out)

    out_u = run_dsa_verify_union_q3(
        q4,
        kc,
        sr3,
        sb4,
        scale,
        K_union=K_union,
        fallback_K_union=fallback_K_union,
        want_lse=lse,
        simulate=simulate,
        grid=grid,
    )
    if lse:
        o4, lse3 = out_u
        return o4.reshape(N_flat, H, R), lse3.reshape(N_flat, H)
    return out_u.reshape(N_flat, H, R)
