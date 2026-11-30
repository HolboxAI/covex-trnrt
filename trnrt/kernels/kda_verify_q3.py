"""COVEX TrnRT adapter for portable BatchKDA Q=3 in-SBUF speculative verify (`kda_verify_q3`).

Prefers `nkilib.experimental.covex.kda_verify_q3` when `nki-library` is on `PYTHONPATH` and carries a
self-contained fallback mirror of the exact same NKI kernel & PyTorch helpers so TrnRT's pinned SDK 2.32
Docker container runs standalone with zero external package dependencies.
"""

from __future__ import annotations

import inspect
import zlib

import torch

P = 128
F32 = torch.float32
I32 = torch.int32
CH = 4
PD = 2
RING = 16

try:  # Prefer HolboxAI nki-library fork when installed on PYTHONPATH.
    from nkilib.experimental.covex.kda_verify_q3 import (
        build_verify_slots,
        emulate_kda_verify_q3,
        kda_verify_q3_kernel,
        run_kda_verify_q3,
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

    def build_verify_slots(
        state_slot: torch.Tensor,
        keep: torch.Tensor | None,
        pool_rows: int,
    ) -> torch.Tensor:
        """Pack `state_slot [B, 1 + Q]` and optional `keep [B]` bool into `slots [1 + Q, B]` int32."""
        if state_slot.ndim != 2 or state_slot.shape[1] < 2:
            raise ValueError(f"state_slot must have shape [B, 1 + Q] with Q >= 1, got {tuple(state_slot.shape)}")
        B = int(state_slot.shape[0])
        rd = state_slot[:, 0]
        if keep is not None:
            keep_b = keep.reshape(B).to(torch.bool)
            rd = torch.where(keep_b, rd, torch.full_like(rd, int(pool_rows)))
        wr = state_slot[:, 1:]
        return torch.cat([rd.unsqueeze(1), wr], dim=1).transpose(0, 1).contiguous().to(I32)

    def _recurrent_step_fp32(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        S: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.exp(g)
        r = torch.stack([q * e, k * e], dim=2) @ S
        delta = (v - r[:, :, 1]) * beta.unsqueeze(-1)
        o = r[:, :, 0] + (q * k).sum(dim=-1, keepdim=True) * delta
        S_next = S * e.unsqueeze(-1) + k.unsqueeze(-1) * delta.unsqueeze(-2)
        return o, S_next

    def emulate_kda_verify_q3(
        pool: torch.Tensor,
        slots: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact FP32 reference matching `trnrt.models.linear_attn.verify_scan` with in-place pool writes."""
        R, nv, Dk, Dv = map(int, pool.shape)
        B, Q, nv_q, D_q = map(int, q.shape)
        if Dk != P or Dv != P or D_q != P or nv != nv_q:
            raise ValueError(f"Incompatible shapes pool={tuple(pool.shape)}, q={tuple(q.shape)}")
        if tuple(slots.shape) != (1 + Q, B):
            raise ValueError(f"slots must be {(1 + Q, B)}, got {tuple(slots.shape)}")

        S = torch.zeros((B, nv, P, P), dtype=F32, device=pool.device)
        rd = slots[0].long()
        ok = (rd >= 0) & (rd < R)
        if bool(ok.any()):
            S[ok] = pool[rd[ok]].float()

        qf, kf, vf, gf, bf = q.float(), k.float(), v.float(), g.float(), beta.float()
        outs = []
        states = []
        for qi in range(Q):
            o_q, S = _recurrent_step_fp32(qf[:, qi], kf[:, qi], vf[:, qi], gf[:, qi], bf[:, qi], S)
            outs.append(o_q)
            states.append(S)

        out_o = torch.stack(outs, dim=1)
        out_pool = pool.float().clone()
        for b_idx in range(B):
            for qi in range(Q):
                w_row = int(slots[1 + qi, b_idx].item())
                if 0 <= w_row < R:
                    out_pool[w_row] = states[qi][b_idx]
        return out_o, out_pool

    # -- the kernel source -----------------------------------------------------------------------------------------

    if nki is not None:
        @nki.jit
        def kda_verify_q3_kernel(pool, slots, q, k, v, g, beta, ident, rev: int):
            """Advance `B` sequences across `Q` speculative verify positions inside SBUF."""
            R, nv, D, D2 = pool.shape
            B, Q, nv_q, Dq = q.shape
            f32, i32 = nl.float32, nl.int32
            VE = nisa.vector_engine
            GP = nisa.gpsimd_engine

            npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
            assert D == P and D2 == P and Dq == P and nv == nv_q and 1 <= Q <= 4
            assert nv % npg == 0, "nv must be divisible by LNC program count"
            H_loc = nv // npg
            h_lo = pid * H_loc
            assert H_loc in (1, 2, 4)

            o_out = nl.ndarray((B, Q, nv, D), dtype=f32, buffer=nl.shared_hbm)

            n_sl = (1 + Q) * B
            sl = nl.ndarray((1, n_sl), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sl, src=slots.reshape((1, n_sl)), dge_mode=nisa.dge_mode.none)

            I_mat = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=I_mat, src=ident, dge_mode=nisa.dge_mode.none)
            ones_col = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=ones_col, value=1.0, engine=GP)
            ones_row = nl.ndarray((1, P), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=ones_row, value=1.0, engine=GP)

            BQ = B * Q
            M_tot = BQ * H_loc
            QE = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.sbuf)
            KEN = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.sbuf)
            KT = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.sbuf)
            E_dec = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.sbuf)
            BR = nl.ndarray((1, M_tot), dtype=f32, buffer=nl.sbuf)
            NBR = nl.ndarray((1, M_tot), dtype=f32, buffer=nl.sbuf)

            nisa.dma_copy(
                dst=BR,
                src=beta.ap(pattern=[[M_tot, 1], [nv, BQ], [1, H_loc]], offset=h_lo),
                dge_mode=nisa.dge_mode.none,
            )
            nisa.tensor_scalar(dst=NBR, data=BR, op0=nl.multiply, operand0=-1.0, engine=VE)

            t_q = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
            t_k = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
            t_g = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
            qkp = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
            pq4 = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.psum)
            nisa.memset(dst=pq4, value=0.0)
            pt_3 = nl.ndarray((P, 3, P), dtype=f32, buffer=nl.psum)
            pb_ps = nl.ndarray((P, P), dtype=f32, buffer=nl.psum)

            bq_step = P // H_loc
            for m0 in range(0, BQ, bq_step):
                nbq = min(bq_step, BQ - m0)
                n = nbq * H_loc
                c0 = m0 * H_loc
                off_h = m0 * nv * D + h_lo * D
                nisa.memset(dst=t_q, value=0.0, engine=GP)
                nisa.memset(dst=t_k, value=0.0, engine=GP)
                nisa.memset(dst=t_g, value=0.0, engine=GP)
                nisa.dma_copy(
                    dst=t_q[0:n, :],
                    src=q.ap(pattern=[[nv * D, nbq], [D, H_loc], [1, D]], offset=off_h),
                    dge_mode=nisa.dge_mode.none,
                )
                nisa.dma_copy(
                    dst=t_k[0:n, :],
                    src=k.ap(pattern=[[nv * D, nbq], [D, H_loc], [1, D]], offset=off_h),
                    dge_mode=nisa.dge_mode.none,
                )
                nisa.dma_copy(
                    dst=t_g[0:n, :],
                    src=g.ap(pattern=[[nv * D, nbq], [D, H_loc], [1, D]], offset=off_h),
                    dge_mode=nisa.dge_mode.none,
                )
                nisa.nc_matmul(dst=pt_3[:, 0, 0:n], stationary=t_q[0:n, :], moving=I_mat[0:n, 0:n], accumulate=False)
                nisa.nc_matmul(dst=pt_3[:, 1, 0:n], stationary=t_k[0:n, :], moving=I_mat[0:n, 0:n], accumulate=False)
                nisa.nc_matmul(dst=pt_3[:, 2, 0:n], stationary=t_g[0:n, :], moving=I_mat[0:n, 0:n], accumulate=False)

                nisa.activation(dst=E_dec[:, c0:c0 + n], op=nl.exp, data=pt_3[:, 2, 0:n])
                nisa.tensor_tensor(dst=QE[:, c0:c0 + n], data1=pt_3[:, 0, 0:n], data2=E_dec[:, c0:c0 + n], op=nl.multiply)
                nisa.tensor_tensor(dst=KT[:, c0:c0 + n], data1=pt_3[:, 1, 0:n], data2=E_dec[:, c0:c0 + n], op=nl.multiply)

                nisa.nc_matmul(dst=pb_ps[:, 0:n], stationary=ones_row, moving=NBR[:, c0:c0 + n], accumulate=False)
                nisa.tensor_tensor(dst=KEN[:, c0:c0 + n], data1=pb_ps[:, 0:n], data2=KT[:, c0:c0 + n], op=nl.multiply)

                nisa.activation(dst=KT[:, c0:c0 + n], op=nl.copy, data=pt_3[:, 1, 0:n])
                nisa.tensor_tensor(dst=qkp[:, 0:n], data1=pt_3[:, 0, 0:n], data2=KT[:, c0:c0 + n], op=nl.multiply)
                for ch in range(CH):
                    a = 32 * ch
                    nisa.nc_matmul(dst=pq4[a:a + 1, c0:c0 + n], stationary=ones_col, moving=qkp[:, 0:n], accumulate=False)

            B_GRP = CH // H_loc
            N_GRP = -(-B // B_GRP)

            BR_quad = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=BR_quad, value=0.0, engine=GP)
            QK_quad = nl.ndarray((P, M_tot), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=QK_quad, src=pq4, engine=VE)
            for ch in range(CH):
                a = 32 * ch
                nisa.tensor_copy(dst=BR_quad[a:a + 1, :], src=BR, engine=VE)

            S_ring_a = []
            S_ring_b = []
            for _ in range(RING):
                S_ring_a.append(nl.ndarray((P, H_loc, D), dtype=f32, buffer=nl.sbuf))
                S_ring_b.append(nl.ndarray((P, H_loc, D), dtype=f32, buffer=nl.sbuf))

            Vq_step = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
            Kq_step = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
            Bq_step = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            Qq_step = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            dl_sb = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)
            orow_sb = nl.ndarray((P, D), dtype=f32, buffer=nl.sbuf)

            p0_ps = nl.ndarray((P, D), dtype=f32, buffer=nl.psum)
            p1_ps = nl.ndarray((P, D), dtype=f32, buffer=nl.psum)
            nisa.memset(dst=p0_ps, value=0.0)
            nisa.memset(dst=p1_ps, value=0.0)
            po_ps = (
                nl.ndarray((P, D), dtype=f32, buffer=nl.psum),
                nl.ndarray((P, D), dtype=f32, buffer=nl.psum),
                nl.ndarray((P, D), dtype=f32, buffer=nl.psum),
                nl.ndarray((P, D), dtype=f32, buffer=nl.psum),
            )

            pf_b_init = min(B, (1 + PD) * B_GRP)
            for b_pf in range(pf_b_init):
                S_init = S_ring_a[b_pf % RING]
                nisa.memset(dst=S_init, value=0.0, engine=GP)
                ridx = sl.ap(pattern=[[n_sl, 1], [1, 1]], offset=b_pf)
                nisa.dma_copy(
                    dst=S_init,
                    src=pool.ap(
                        pattern=[[D, P], [D * D, H_loc], [1, D]],
                        offset=h_lo * D * D,
                        scalar_offset=ridx,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.hwdge,
                )

            o_flat = o_out.reshape((1, B * Q * nv * D))

            for gg in range(N_GRP):
                pf_grp = gg + PD
                if gg >= 1 and pf_grp < N_GRP:
                    b_pf_lo = pf_grp * B_GRP
                    b_pf_hi = min(B, (pf_grp + 1) * B_GRP)
                    for b_pf in range(b_pf_lo, b_pf_hi):
                        S_pf = S_ring_a[b_pf % RING]
                        nisa.memset(dst=S_pf, value=0.0, engine=GP)
                        ridx = sl.ap(pattern=[[n_sl, 1], [1, 1]], offset=b_pf)
                        nisa.dma_copy(
                            dst=S_pf,
                            src=pool.ap(
                                pattern=[[D, P], [D * D, H_loc], [1, D]],
                                offset=h_lo * D * D,
                                scalar_offset=ridx,
                                indirect_dim=0,
                            ),
                            oob_mode=nisa.oob_mode.skip,
                            dge_mode=nisa.dge_mode.hwdge,
                        )

                b0 = gg * B_GRP
                nb = min(B_GRP, B - b0)
                nh = nb * H_loc
                n_lanes = 32 * (nh - 1) + 1

                for qi in range(Q):
                    nisa.memset(dst=Vq_step, value=0.0, engine=GP)
                    nisa.memset(dst=Kq_step, value=0.0, engine=GP)
                    nisa.memset(dst=Bq_step, value=0.0, engine=GP)
                    nisa.memset(dst=Qq_step, value=0.0, engine=GP)

                    for ch in range(nh):
                        b_cur = b0 + (ch // H_loc)
                        hl = ch % H_loc
                        a = 32 * ch
                        col = (b_cur * Q + qi) * H_loc + hl
                        hbm_row_off = ((b_cur * Q + qi) * nv + (h_lo + hl)) * D

                        nisa.dma_copy(
                            dst=Vq_step[a:a + 1, :],
                            src=v.ap(pattern=[[D, 1], [1, D]], offset=hbm_row_off),
                            dge_mode=nisa.dge_mode.hwdge,
                        )
                        nisa.dma_copy(
                            dst=Kq_step[a:a + 1, :],
                            src=k.ap(pattern=[[D, 1], [1, D]], offset=hbm_row_off),
                            dge_mode=nisa.dge_mode.hwdge,
                        )
                        nisa.tensor_copy(dst=Bq_step[a:a + 1, :], src=BR_quad[a:a + 1, col:col + 1], engine=VE)
                        nisa.tensor_copy(dst=Qq_step[a:a + 1, :], src=QK_quad[a:a + 1, col:col + 1], engine=VE)

                        S_cur = S_ring_a[b_cur % RING] if (qi % 2 == 0) else S_ring_b[b_cur % RING]
                        nisa.nc_matmul(
                            dst=p0_ps[a:a + 1, :],
                            stationary=QE[:, col:col + 1],
                            moving=S_cur[:, hl, :],
                            accumulate=False,
                        )
                        nisa.nc_matmul(
                            dst=p1_ps[a:a + 1, :],
                            stationary=KEN[:, col:col + 1],
                            moving=S_cur[:, hl, :],
                            accumulate=False,
                        )

                    nisa.scalar_tensor_tensor(
                        dst=dl_sb[0:n_lanes, :],
                        data=Vq_step[0:n_lanes, :],
                        op0=nl.multiply,
                        operand0=Bq_step[0:n_lanes, :],
                        op1=nl.add,
                        operand1=p1_ps[0:n_lanes, :],
                    )
                    nisa.scalar_tensor_tensor(
                        dst=orow_sb[0:n_lanes, :],
                        data=dl_sb[0:n_lanes, :],
                        op0=nl.multiply,
                        operand0=Qq_step[0:n_lanes, :],
                        op1=nl.add,
                        operand1=p0_ps[0:n_lanes, :],
                    )

                    for ch in range(nh):
                        b_cur = b0 + (ch // H_loc)
                        hl = ch % H_loc
                        a = 32 * ch
                        col = (b_cur * Q + qi) * H_loc + hl
                        out_off = ((b_cur * Q + qi) * nv + (h_lo + hl)) * D
                        nisa.dma_copy(
                            dst=o_flat[:, out_off:out_off + D],
                            src=orow_sb[a:a + 1, :],
                            dge_mode=nisa.dge_mode.hwdge,
                        )

                        S_cur = S_ring_a[b_cur % RING] if (qi % 2 == 0) else S_ring_b[b_cur % RING]
                        S_nxt = S_ring_b[b_cur % RING] if (qi % 2 == 0) else S_ring_a[b_cur % RING]
                        nisa.nc_matmul(
                            dst=po_ps[ch],
                            stationary=Kq_step[a:a + 1, :],
                            moving=dl_sb[a:a + 1, :],
                            accumulate=False,
                        )
                        nisa.scalar_tensor_tensor(
                            dst=S_nxt[:, hl, :],
                            data=S_cur[:, hl, :],
                            op0=nl.multiply,
                            operand0=E_dec[:, col:col + 1],
                            op1=nl.add,
                            operand1=po_ps[ch],
                        )
                        if hl == H_loc - 1:
                            widx = sl.ap(pattern=[[n_sl, 1], [1, 1]], offset=(1 + qi) * B + b_cur)
                            nisa.dma_copy(
                                dst=pool.ap(
                                    pattern=[[D, P], [D * D, H_loc], [1, D]],
                                    offset=h_lo * D * D,
                                    scalar_offset=widx,
                                    indirect_dim=0,
                                ),
                                src=S_nxt,
                                oob_mode=nisa.oob_mode.skip,
                                dge_mode=nisa.dge_mode.hwdge,
                            )

            if npg > 1:
                nisa.core_barrier(data=o_out, cores=(0, 1))
                nisa.core_barrier(data=pool, cores=(0, 1))
            return o_out, pool
    else:
        kda_verify_q3_kernel = None

    def _compute_rev() -> int:
        if kda_verify_q3_kernel is None:
            return 0
        src = inspect.getsource(kda_verify_q3_kernel)
        return zlib.crc32(repr((CH, PD, RING)).encode(), zlib.crc32(src.encode("utf-8"))) & 0x7FFFFFFF

    REV = _compute_rev()

    def run_kda_verify_q3(
        pool: torch.Tensor,
        slots: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        simulate: bool = False,
        grid: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kda_verify_q3_kernel is None:
            raise RuntimeError("kda_verify_q3 requires the nki package (Neuron venv)")
        nv = int(pool.shape[1])
        if grid is None:
            from .. import platform

            grid = (2 if nv % 2 == 0 else 1) if simulate else (platform.nki_grid() if nv % platform.nki_grid() == 0 else 1)
        sim_pool = pool.float().contiguous().clone() if simulate else pool
        slots_i32 = slots.to(I32).contiguous()
        ident = torch.eye(P, dtype=F32, device=q.device)
        kwargs = dict(
            pool=sim_pool,
            slots=slots_i32,
            q=q.float().contiguous(),
            k=k.float().contiguous(),
            v=v.float().contiguous(),
            g=g.float().contiguous(),
            beta=beta.float().contiguous(),
            ident=ident,
            rev=int(REV),
        )
        if simulate:
            return nki.simulate(kda_verify_q3_kernel[grid])(**kwargs)

        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        return wrap_nki(kda_verify_q3_kernel)[grid](**kwargs)


def takes(x: torch.Tensor, Dk: int, Dv: int, kda: bool, nv: int, Q: int) -> bool:
    """Whether a speculative verify call (`[B, Q, nv, 128]`) can execute via `kda_verify_q3_kernel`."""
    return x.device.type != "cpu" and kda and Dk == P and Dv == P and nv in (2, 4) and 1 <= Q <= 4


def verify_step(
    pool: torch.Tensor,
    state_slot: torch.Tensor,
    keep: torch.Tensor | None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    simulate: bool = False,
    grid: int | None = None,
) -> torch.Tensor:
    """Drop-in NKI replacement for `trnrt.models.linear_attn.verify_scan` updating `pool` in-place.

    Accepts `q, k, v, g` shaped `[B, Q, nv, 128]`, `beta [B, Q, nv]`, and `state_slot [B, 1 + Q]`
    (`keep [B]` bool), updates `pool` at `state_slot[:, 1:]` in-place, and returns `o [B, Q, nv, 128]` fp32.
    """
    R = int(pool.shape[0])
    slots = build_verify_slots(state_slot, keep, R)
    if q.device.type == "cpu" and not simulate:
        o_out, pool_out = emulate_kda_verify_q3(pool, slots, q, k, v, g, beta)
        pool.copy_(pool_out)
        return o_out
    o_out, pool_out = run_kda_verify_q3(pool, slots, q, k, v, g, beta, simulate=simulate, grid=grid)
    if simulate:
        pool.copy_(pool_out)
    return o_out
