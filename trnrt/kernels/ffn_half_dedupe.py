"""GLM-5.3-Flash's FFN half of a decode/verify step (up to T = 128 rows) as ONE fused deduplicated NKI kernel.

Combines ffn_half_pb's front (stream mix-in, mHC front + chunked Sinkhorn inside MoE, RMSNorm in XLA arithmetic,
row isolation, router top-8, shared expert) with moe_dedupe_v8's expert-deduplicated routed MoE pipeline so each
selected expert blob is DMA-loaded once per block/slot instead of once per (token, expert) pair.

Also exports ``ffn_half_dedupe_body`` (matching ``ffn_half_shared.ffn_half_body``) so ``kernels/dsa_satwfc_dedupe.py``
traces the exact same deduplicated FFN-half inside the 11 fused DSA layers.
"""

from __future__ import annotations

import zlib

import torch

from . import ffn_half as FH
from . import ffn_half_pb as FB
from . import mhc_pre as MP
from . import mhc_split as MS
from . import moe_dedupe as mdd
from . import moe_half as MH
from . import rowiso as RI
from . import shell as SH
from .moe_half import KTOP

P = 128
BF16, F32 = torch.bfloat16, torch.float32
RING = mdd.RING

try:  # the Neuron venv
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None


def dedupe_group_size(lanes: int, H: int) -> int:
    """Slots per pipeline group, capped so pg (Q x C x L) stays <= 1,024 B/partition in PSUM."""
    C = max(1, H // P)
    return max(1, min(mdd.group_size(lanes), 256 // (lanes * C)))


def dedupe_n_slots(T: int, K: int, E: int, lanes: int, H: int) -> tuple[int, int, int]:
    """Return ``(slots, block, group)`` for deduplicated FFN-half at ``(T, K, E, lanes, H)``."""
    N = T * K
    q = dedupe_group_size(lanes, H)
    s = -(-((N + min(E, N) * (lanes - 1)) // lanes) // q) * q
    if s * lanes <= P:
        return s, s * lanes, q
    per = P // lanes
    return -(-s // per) * per, P, q


# -- the kernel source (REV covers from here to ffn_half_dedupe_kernel = None) -------------------------------------

if nki is not None:
    def ffn_half_dedupe_body(S, post_p, comb_p, Yp, fnb, base, scale, pnorm, bb, bf, wb, hc: int, iters: int,
                             eps: float, rms_eps: float, sig: int, skf: int, Is: int, K: int, rsc: float,
                             lanes: int, group: int, ring: int, slots: int, block: int, keep: int, limit: float,
                             rsp: int, o_rt: int, o_gu: int, o_dn: int, o_rb: int, dbg: int, fin: int):
        """Fused decode/verify FFN half body with in-kernel deduplicated MoE slot planning and expert DMA loads."""
        bf16, f32, i32, u32 = nl.bfloat16, nl.float32, nl.int32, nl.uint32
        VE = nisa.vector_engine
        T, F_in = S.shape
        H = F_in // hc
        W = H // P
        C = H // P
        DW = H // 2
        C2 = DW // P
        G32 = H // P
        NH = G32 // 4
        E = wb.shape[0]
        NE = (E + P - 1) // P
        F_blob = wb.shape[2]
        SB = (F_blob - H - DW) // (2 * C)
        o_dw, o_sg, o_sd = H, H + DW, H + DW + C * SB
        sdt = nl.bfloat16 if SB == 2 else nl.float32
        L = lanes
        LOG2L = 1 if L == 2 else 2 if L == 4 else 3 if L == 8 else 4 if L == 16 else 0
        Q = group
        BL = block
        NSLOTS = slots
        N = T * K
        NR = ring
        PD = NR - 2
        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
        NBK = NSLOTS * L // BL
        QB_ = BL // (L * Q)
        assert K == KTOP and H % 512 == 0 and T <= P and E <= 4 * P and N <= 1024 and NSLOTS <= 512
        assert rsp in (0, 1, 2)
        split = npg == 2 and NBK >= 2
        b_lo, b_hi = (0, NBK) if not split else ((0, (NBK + 1) // 2) if pid == 0 else ((NBK + 1) // 2, NBK))
        g_lo, g_hi = b_lo * QB_, b_hi * QB_
        mine = split or pid == 0
        n_hk = (NBK // 2) * QB_ if split else 0
        step = (2 * iters - 1 + 3 + n_hk - 1) // (3 + n_hk)

        ih = Is // npg
        J = 2 * ih
        Eh = E // npg
        rsp_on = rsp != 0 and npg == 2
        ER = Eh if rsp_on else E
        e0 = pid * Eh if rsp_on else 0
        o_gup = o_gu + pid * P * C * J
        o_dnp = o_dn + pid * ih * H

        # Outputs allocated first cleanly across both programs
        S_out = nl.ndarray((T, F_in), dtype=bf16, buffer=nl.shared_hbm)
        post_out = None
        rp = nl.ndarray((npg, T, H), dtype=f32, buffer=nl.shared_hbm)
        sp = nl.ndarray((npg, T, H), dtype=f32, buffer=nl.shared_hbm)
        if rsp_on:  # identical SBUF allocation order across programs for sendrecv
            rcv = nl.ndarray((T, 3 * KTOP), dtype=f32, buffer=nl.sbuf)
        if dbg:
            xn_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
            ti_out = nl.ndarray((T, K), dtype=i32, buffer=nl.shared_hbm)
            tv_out = nl.ndarray((T, K), dtype=bf16, buffer=nl.shared_hbm)

        # 1. Stream mix-in + mHC front + RMSNorm + row isolation -> xc [P, C, T]
        sh = nl.ndarray((P, hc, T, W), dtype=bf16, buffer=nl.sbuf)
        SH.mix_in_h(sh, S, post_p, comb_p, Yp, S_out, hc, T, H, npg)
        s_pv = nl.ndarray((T, F_in), dtype=bf16, buffer=nl.private_hbm)
        for n in range(hc):
            SH.dma_static(dst=s_pv.ap(pattern=[[W, P], [F_in, T], [1, W]], offset=n * H), src=sh[:, n, :, :])

        _, post_out, comb_out, cp, xb = MS.front_body(s_pv, fnb, base, scale, hc, iters, eps, rms_eps, sig, skf)
        xn, xc = FB._norm_xc(xb, pnorm, rms_eps, fin, T, H)

        # 2. Load router + shared expert weights
        r_sb = nl.ndarray((P, C, ER), dtype=bf16, buffer=nl.sbuf)
        if rsp_on:
            SH.dma_static(
                dst=r_sb,
                src=bb.ap(pattern=[[C * Eh, P], [Eh, C], [1, Eh]], offset=o_rt + pid * P * C * Eh),
            )
        else:
            for q in range(npg):
                SH.dma_static(
                    dst=r_sb[:, :, q * Eh:(q + 1) * Eh],
                    src=bb.ap(pattern=[[C * Eh, P], [Eh, C], [1, Eh]], offset=o_rt + q * P * C * Eh),
                )
        g_sb = nl.ndarray((P, C, J), dtype=bf16, buffer=nl.sbuf)
        SH.dma_static(dst=g_sb, src=bb.ap(pattern=[[C * J, P], [J, C], [1, J]], offset=o_gup))
        d_sb = nl.ndarray((ih, H), dtype=bf16, buffer=nl.sbuf)
        SH.dma_static(dst=d_sb, src=bb.ap(pattern=[[H, ih], [1, H]], offset=o_dnp))
        rb = nl.ndarray((T, ER), dtype=f32, buffer=nl.sbuf)
        SH.dma_static(dst=rb, src=bf.ap(pattern=[[0, T], [1, ER]], offset=o_rb + e0))

        # 3. Constants
        ipi = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=ipi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        ip = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ip, src=ipi)
        jti = nl.ndarray((P, T), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=jti, pattern=[[1, T]], offset=0, channel_multiplier=0)
        eye = nl.ndarray((P, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eye, src=jti)
        nisa.tensor_scalar(dst=eye, data=eye, op0=nl.equal, operand0=ip)
        eyeb = nl.ndarray((P, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eyeb, src=eye)
        ioei = nl.ndarray((P, ER), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=ioei, pattern=[[1, ER]], offset=0, channel_multiplier=0)
        ioe = nl.ndarray((P, ER), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ioe, src=ioei)

        # 4. Router logits + Sinkhorn H0 + top-8 (optional RSPLIT across LNC pair) + weight normalization
        pl = nl.ndarray((T, ER), dtype=f32, buffer=nl.psum)
        for c in range(C):
            nisa.nc_matmul(dst=pl, stationary=xc[:, c, :], moving=r_sb[:, c, :])
        FB._piece(cp, comb_out, hc, iters, eps, skf, 0, step)  # H0
        ex = nl.ndarray((T, ER), dtype=f32, buffer=nl.sbuf)
        sc = nl.ndarray((T, ER), dtype=f32, buffer=nl.sbuf)
        SH.sigmoid_exp(dst=sc, src=pl, e=ex)
        ch = nl.ndarray((T, ER), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ch, data1=sc, data2=rb, op=nl.add, engine=VE)
        nisa.tensor_scalar(dst=ch, data=ch, op0=nl.maximum, operand0=-3.0e38, engine=VE)
        v8 = nl.ndarray((T, KTOP), dtype=f32, buffer=nl.sbuf)
        nisa.max8(dst=v8, src=ch)
        i8 = nl.ndarray((T, KTOP), dtype=u32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=i8, data=ch, vals=v8)
        i8f = nl.ndarray((T, KTOP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=i8f, src=i8)
        nisa.tensor_scalar(dst=i8f, data=i8f, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(ER - 1),
                           engine=VE)

        tv = nl.ndarray((T, KTOP), dtype=f32, buffer=nl.sbuf)
        mk = nl.ndarray((T, ER), dtype=f32, buffer=nl.sbuf)
        for j in range(KTOP):
            nisa.tensor_scalar(dst=mk, data=ioe[0:T, :], op0=nl.equal, operand0=i8f[:, j:j + 1], engine=VE)
            nisa.tensor_tensor(dst=mk, data1=mk, data2=sc, op=nl.multiply, engine=VE)
            nisa.tensor_reduce(dst=tv[:, j:j + 1], op=nl.add, data=mk, axis=1)
        if rsp_on:
            cand = nl.ndarray((T, 3 * KTOP), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cand[:, 0:KTOP], src=v8, engine=VE)
            nisa.tensor_scalar(dst=cand[:, KTOP:2 * KTOP], data=i8f, op0=nl.add, operand0=float(e0), engine=VE)
            nisa.tensor_copy(dst=cand[:, 2 * KTOP:3 * KTOP], src=tv, engine=VE)
            if rsp == 2:
                nisa.sendrecv(src=cand, dst=rcv, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0,
                              dma_engine=nisa.dma_engine.gpsimd_dma)
            else:
                nisa.sendrecv(src=cand, dst=rcv, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            mg = nl.ndarray((T, 3, 2 * KTOP), dtype=f32, buffer=nl.sbuf)
            for k3 in range(3):
                if pid == 0:
                    nisa.tensor_copy(dst=mg[:, k3, 0:KTOP], src=cand[:, k3 * KTOP:(k3 + 1) * KTOP])
                    nisa.tensor_copy(dst=mg[:, k3, KTOP:2 * KTOP], src=rcv[:, k3 * KTOP:(k3 + 1) * KTOP])
                else:
                    nisa.tensor_copy(dst=mg[:, k3, 0:KTOP], src=rcv[:, k3 * KTOP:(k3 + 1) * KTOP])
                    nisa.tensor_copy(dst=mg[:, k3, KTOP:2 * KTOP], src=cand[:, k3 * KTOP:(k3 + 1) * KTOP])
            nisa.max8(dst=v8, src=mg[:, 0, :])
            p8 = nl.ndarray((T, KTOP), dtype=u32, buffer=nl.sbuf)
            nisa.nc_find_index8(dst=p8, data=mg[:, 0, :], vals=v8)
            p8f = nl.ndarray((T, KTOP), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p8f, src=p8)
            io16i = nl.ndarray((P, 2 * KTOP), dtype=i32, buffer=nl.sbuf)
            nisa.iota(dst=io16i, pattern=[[1, 2 * KTOP]], offset=0, channel_multiplier=0)
            io16 = nl.ndarray((P, 2 * KTOP), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=io16, src=io16i)
            m16 = nl.ndarray((T, 2 * KTOP), dtype=f32, buffer=nl.sbuf)
            g16 = nl.ndarray((T, 2 * KTOP), dtype=f32, buffer=nl.sbuf)
            for j in range(KTOP):
                nisa.tensor_scalar(dst=m16, data=io16[0:T, :], op0=nl.equal, operand0=p8f[:, j:j + 1], engine=VE)
                nisa.tensor_tensor(dst=g16, data1=m16, data2=mg[:, 1, :], op=nl.multiply, engine=VE)
                nisa.tensor_reduce(dst=i8f[:, j:j + 1], op=nl.add, data=g16, axis=1)
                nisa.tensor_tensor(dst=g16, data1=m16, data2=mg[:, 2, :], op=nl.multiply, engine=VE)
                nisa.tensor_reduce(dst=tv[:, j:j + 1], op=nl.add, data=g16, axis=1)
        ssum = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssum, op=nl.add, data=tv, axis=1)
        nisa.tensor_scalar(dst=ssum, data=ssum, op0=nl.add, operand0=1e-20, engine=VE)
        rs_inv = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs_inv, data=ssum)
        pv = nl.ndarray((T, KTOP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pv, data=tv, op0=nl.multiply, operand0=rs_inv, op1=nl.multiply, operand1=rsc,
                           engine=VE)
        pvb = nl.ndarray((T, KTOP), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pvb, src=pv)

        # 5. Shared expert + Sinkhorn H1, H2
        gps = nl.ndarray((T, J), dtype=f32, buffer=nl.psum)
        for c in range(C):
            nisa.nc_matmul(dst=gps, stationary=xc[:, c, :], moving=g_sb[:, c, :])
        FB._piece(cp, comb_out, hc, iters, eps, skf, 1, step)  # H1
        gub = nl.ndarray((T, J), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gub, src=gps, engine=VE)
        gcl = nl.ndarray((T, ih), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gcl, data=gub[:, 0:ih], op0=nl.minimum, operand0=limit, engine=VE)
        ucl = nl.ndarray((T, ih), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ucl, data=gub[:, ih:J], op0=nl.maximum, operand0=-limit, op1=nl.minimum,
                           operand1=limit, engine=VE)
        slf = nl.ndarray((T, ih), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=slf, op=nl.silu, data=gcl)
        slb = nl.ndarray((T, ih), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=slb, src=slf, engine=VE)
        ab = nl.ndarray((T, ih), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ab, data1=slb, data2=ucl, op=nl.multiply, engine=VE)
        aps = nl.ndarray((ih, T), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=aps, stationary=ab, moving=eyeb[0:T, 0:T], accumulate=False)
        FB._piece(cp, comb_out, hc, iters, eps, skf, 2, step)  # H2
        at = nl.ndarray((ih, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=at, src=aps, engine=VE)
        ssb = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)
        dps = nl.ndarray((T, 512), dtype=f32, buffer=nl.psum)
        for h0 in range(0, H, 512):
            nisa.nc_matmul(dst=dps, stationary=at, moving=d_sb[:, h0:h0 + 512], accumulate=False)
            nisa.tensor_copy(dst=ssb[:, h0:h0 + 512], src=dps, engine=VE)
        SH.dma_static(dst=sp.ap(pattern=[[H, T], [1, H]], offset=pid * T * H), src=ssb)

        # 6. Deduplicated routing constants and in-kernel plan (no HBM roundtrip)
        jfi = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=jfi, pattern=[[1, P]], offset=0, channel_multiplier=0)
        dd = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=dd, src=jfi)
        nisa.tensor_scalar(dst=dd, data=dd, op0=nl.subtract, operand0=ip)
        idn = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=idn, data=dd, op0=nl.equal, operand0=0.0)
        up = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=up, data=dd, op0=nl.greater, operand0=0.0)
        f1 = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=f1, data=dd, op0=nl.equal, operand0=64.0)
        f2 = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=f2, data=dd, op0=nl.equal, operand0=-64.0)
        fd = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=fd, data1=idn, data2=f1, op=nl.add)
        nisa.tensor_tensor(dst=fd, data1=fd, data2=f2, op=nl.add)
        mh = nl.ndarray((P, 2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mh[:, 0:1], data=ip, op0=nl.less, operand0=64.0)
        nisa.tensor_scalar(dst=mh[:, 1:2], data=ip, op0=nl.greater_equal, operand0=64.0)

        ones_f = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones_f, value=1.0)
        ones_b = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones_b, value=1.0)
        zero_n = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=zero_n, value=0.0)
        isi = nl.ndarray((P, NSLOTS), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=isi, pattern=[[1, NSLOTS]], offset=0, channel_multiplier=0)
        iota_s = nl.ndarray((P, NSLOTS), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=iota_s, src=isi)

        # Reconstruct row-major x_sb [T, H] bf16 from xc [P, C, T] bf16
        x_sb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        for c in range(C):
            px_t = nl.ndarray((T, P), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=px_t, stationary=xc[:, c, :], moving=idn, accumulate=False)
            nisa.tensor_copy(dst=x_sb[:, c * P:(c + 1) * P], src=px_t)

        # Flatten i8f [T, K] and pvb [T, K] into broadcast [P, N] matrices in chunks of <= 64 tokens (<= 512 cols)
        eb = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
        rwb = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            tc = t1 - t0
            n0, n1 = t0 * K, t1 * K
            nc_ = tc * K
            mi_c = nl.ndarray((tc, tc, K), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=mi_c,
                data1=i8f[t0:t1, :].expand_dim(1).broadcast(1, tc),
                data2=eye[0:tc, 0:tc].expand_dim(2).broadcast(2, K),
                op=nl.multiply,
            )
            pe_c = nl.ndarray((P, nc_), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pe_c, stationary=ones_f[0:tc, :], moving=mi_c.flatten_dims(1, 2), accumulate=False)
            nisa.tensor_copy(dst=eb[:, n0:n1], src=pe_c)

            mv_c = nl.ndarray((tc, tc, K), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=mv_c,
                data1=pvb[t0:t1, :].expand_dim(1).broadcast(1, tc),
                data2=eyeb[0:tc, 0:tc].expand_dim(2).broadcast(2, K),
                op=nl.multiply,
            )
            pw_c = nl.ndarray((P, nc_), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pw_c, stationary=ones_b[0:tc, :], moving=mv_c.flatten_dims(1, 2), accumulate=False)
            nisa.tensor_copy(dst=rwb[:, n0:n1], src=pw_c)

        # Per expert tile of 128 on partitions: slot counts, exclusive prefix sums, lane mapping, slot->expert table
        ns_t = (nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf),
                nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf))
        nb_t = (nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf),
                nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf))
        pe_t = (nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf),
                nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf))
        bs_t = (nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf),
                nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf))
        lb_t = (nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf),
                nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf))
        for et in range(NE):
            nisa.tensor_scalar(dst=pe_t[et], data=ip, op0=nl.add, operand0=128.0 * et)
            cnt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            oh = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=oh, data=eb, op0=nl.equal, operand0=pe_t[et], reduce_op=nl.add,
                                      reduce_res=cnt)
            if L == 1:
                nisa.tensor_copy(dst=ns_t[et], src=cnt)
            else:
                ci = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ci, src=cnt)
                nisa.tensor_scalar(dst=ci, data=ci, op0=nl.add, operand0=L - 1)
                nisa.tensor_scalar(dst=ci, data=ci, op0=nl.right_shift, operand0=LOG2L)
                nisa.tensor_copy(dst=ns_t[et], src=ci)
            nisa.tensor_copy(dst=nb_t[et], src=ns_t[et])
        for et in range(NE):
            pbs = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pbs, stationary=up, moving=nb_t[et])
            for t2 in range(et):
                nisa.nc_matmul(dst=pbs, stationary=ones_b, moving=nb_t[t2])
            nisa.tensor_copy(dst=bs_t[et], src=pbs)
            nisa.tensor_scalar(dst=lb_t[et], data=bs_t[et], op0=nl.multiply, operand0=1.0 * L)

        lane_bc = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
        NC_p = (N + 511) // 512
        pls = (nl.ndarray((P, min(N, 512)), dtype=f32, buffer=nl.psum),
               nl.ndarray((P, min(N, 512)), dtype=f32, buffer=nl.psum))
        for et in range(NE):
            oh = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=oh, data=eb, op0=nl.equal, operand0=pe_t[et])
            cs = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor_scan(dst=cs, data0=oh, data1=zero_n, initial=0.0, op0=nl.add, op1=nl.add)
            rk = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=rk, data=cs, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=oh)
            vv = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=vv, data=oh, op0=nl.multiply, operand0=lb_t[et], op1=nl.add, operand1=rk)
            for nc_ in range(NC_p):
                n0 = nc_ * 512
                n1 = min(N, n0 + 512)
                nisa.nc_matmul(dst=pls[nc_][:, 0:n1 - n0], stationary=ones_f, moving=vv[:, n0:n1])
        for nc_ in range(NC_p):
            n0 = nc_ * 512
            n1 = min(N, n0 + 512)
            nisa.tensor_copy(dst=lane_bc[:, n0:n1], src=pls[nc_][:, 0:n1 - n0])

        pse = nl.ndarray((1, NSLOTS), dtype=f32, buffer=nl.psum)
        psr = nl.ndarray((1, NSLOTS), dtype=f32, buffer=nl.psum)
        for et in range(NE):
            m1 = nl.ndarray((P, NSLOTS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=m1, data=iota_s, op0=nl.greater_equal, operand0=bs_t[et])
            bn = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bn, data1=bs_t[et], data2=ns_t[et], op=nl.add)
            mm_ = nl.ndarray((P, NSLOTS), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=mm_, data=iota_s, op0=nl.less, operand0=bn, op1=nl.multiply, operand1=m1)
            nisa.nc_matmul(dst=pse, stationary=pe_t[et], moving=mm_)
            nisa.nc_matmul(dst=psr, stationary=ones_f[:, 0:1], moving=mm_)

        late = nl.ndarray((1, NSLOTS), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=late, data=iota_s[0:1, :], op0=nl.greater_equal, operand0=1.0 * keep)
        if split and g_lo > 0:
            s0 = 1.0 * g_lo * Q
            e2 = nl.ndarray((1, NSLOTS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=e2, data=iota_s[0:1, :], op0=nl.greater_equal, operand0=s0)
            nisa.scalar_tensor_tensor(dst=e2, data=iota_s[0:1, :], op0=nl.less, operand0=s0 + keep,
                                      op1=nl.multiply, operand1=e2)
            nisa.tensor_scalar(dst=e2, data=e2, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            nisa.tensor_tensor(dst=late, data1=late, data2=e2, op=nl.multiply)
        pad = nl.ndarray((1, NSLOTS), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pad, data=psr, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        nisa.scalar_tensor_tensor(dst=pad, data=pad, op0=nl.multiply, operand0=1.0 * E, op1=nl.multiply,
                                  operand1=late)
        sef = nl.ndarray((1, NSLOTS), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sef, data1=pse, data2=pad, op=nl.add)
        e_sb = nl.ndarray((1, NSLOTS), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=e_sb, src=sef)

        # 7. Deduplicated MoE block/slot pipeline (2-slot PSUM/compute ring, <= 6 banks, + Sinkhorn L1..Ln_hk)
        acc = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        bufs = (nl.ndarray((P, Q, F_blob), dtype=nl.uint8, buffer=nl.sbuf),
                nl.ndarray((P, Q, F_blob), dtype=nl.uint8, buffer=nl.sbuf),
                nl.ndarray((P, Q, F_blob), dtype=nl.uint8, buffer=nl.sbuf),
                nl.ndarray((P, Q, F_blob), dtype=nl.uint8, buffer=nl.sbuf),
                nl.ndarray((P, Q, F_blob), dtype=nl.uint8, buffer=nl.sbuf))[:NR]
        gs = (nl.ndarray((T, BL), dtype=bf16, buffer=nl.sbuf), nl.ndarray((T, BL), dtype=bf16, buffer=nl.sbuf))
        rs = (nl.ndarray((BL, T), dtype=bf16, buffer=nl.sbuf), nl.ndarray((BL, T), dtype=bf16, buffer=nl.sbuf))
        xg = (nl.ndarray((P, C, BL), dtype=bf16, buffer=nl.sbuf), nl.ndarray((P, C, BL), dtype=bf16, buffer=nl.sbuf))
        yb = (nl.ndarray((P, G32, BL), dtype=bf16, buffer=nl.sbuf),
              nl.ndarray((P, G32, BL), dtype=bf16, buffer=nl.sbuf))
        mmb = (nl.ndarray((P, Q, L, 2), dtype=bf16, buffer=nl.sbuf),
               nl.ndarray((P, Q, L, 2), dtype=bf16, buffer=nl.sbuf))
        a2b = (nl.ndarray((P, Q, L, 2), dtype=bf16, buffer=nl.sbuf),
               nl.ndarray((P, Q, L, 2), dtype=bf16, buffer=nl.sbuf))
        sg_r = (nl.ndarray((P, Q, C), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, Q, C), dtype=f32, buffer=nl.sbuf))
        sd_r = (nl.ndarray((P, Q, C), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, Q, C), dtype=f32, buffer=nl.sbuf))
        q_r = (nl.ndarray((P, Q, L, C), dtype=f32, buffer=nl.sbuf),
               nl.ndarray((P, Q, L, C), dtype=f32, buffer=nl.sbuf))
        g_r = (nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf))
        sl_r = (nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf))
        au_r = (nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf), nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf))
        pg_r = (nl.ndarray((P, Q, C, L), dtype=f32, buffer=nl.psum),
                nl.ndarray((P, Q, C, L), dtype=f32, buffer=nl.psum))
        pf_r = (nl.ndarray((P, Q, L, 2), dtype=f32, buffer=nl.psum),
                nl.ndarray((P, Q, L, 2), dtype=f32, buffer=nl.psum))
        pd_r = (nl.ndarray((P, Q, C2, L, 2), dtype=f32, buffer=nl.psum),
                nl.ndarray((P, Q, C2, L, 2), dtype=f32, buffer=nl.psum))

        for it in range(g_lo - PD, (g_hi if mine else g_lo) + 1):
            gl = it + PD
            if not mine:
                break
            if g_lo <= gl < g_hi:
                bq = bufs[gl % NR]
                for s in range(Q):
                    e = e_sb.ap(pattern=[[NSLOTS, 1], [1, 1]], offset=gl * Q + s)
                    nisa.dma_copy(dst=bq[:, s, :], src=wb.select(0, e), oob_mode=nisa.oob_mode.skip)
            if g_lo <= it < g_hi and it % QB_ == 0:
                bk = it // QB_
                pa = bk % 2
                g01 = nl.ndarray((BL, T), dtype=bf16, buffer=nl.sbuf)
                lid = nl.ndarray((BL, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=lid, data=ip[0:BL, :], op0=nl.add, operand0=1.0 * bk * BL)
                eq = nl.ndarray((BL, T, K), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=eq.flatten_dims(1, 2), data=lane_bc[0:BL, :], op0=nl.equal, operand0=lid)
                nisa.tensor_reduce(dst=g01, op=nl.add, data=eq, axis=2)
                ew = nl.ndarray((BL, T, K), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ew.flatten_dims(1, 2), data1=eq.flatten_dims(1, 2), data2=rwb[0:BL, :],
                                   op=nl.multiply)
                nisa.tensor_reduce(dst=rs[pa], op=nl.add, data=ew, axis=2)
                pgt = nl.ndarray((T, BL), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pgt, stationary=g01, moving=idn[0:BL, 0:BL], accumulate=False)
                nisa.tensor_copy(dst=gs[pa], src=pgt)
                for c in range(C):
                    px = nl.ndarray((P, BL), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=px, stationary=x_sb[:, c * P:(c + 1) * P], moving=gs[pa], accumulate=False)
                    if c % 2 == 0:
                        nisa.activation(dst=xg[pa][:, c, :], op=nl.copy, data=px)
                    else:
                        nisa.tensor_copy(dst=xg[pa][:, c, :], src=px, engine=VE)
            if g_lo <= it < g_hi:
                gq = it
                pa = (gq // QB_) % 2
                sr = gq % 2
                l0 = (gq % QB_) * Q * L
                bq = bufs[gq % NR]
                pg = pg_r[sr]
                for s in range(Q):
                    wg = bq[:, s, 0:H].view(nl.float8_e4m3)
                    for c in range(C):
                        nisa.nc_matmul(dst=pg[:, s, c, :], stationary=wg[:, c * P:(c + 1) * P],
                                       moving=xg[pa][:, c, l0 + s * L:l0 + (s + 1) * L], accumulate=False)
                nisa.activation(dst=sg_r[sr], op=nl.copy, data=bq[:, :, o_sg:o_sd].view(sdt))
                nisa.activation(dst=sd_r[sr], op=nl.copy, data=bq[:, :, o_sd:F_blob].view(sdt))
                sg = sg_r[sr].expand_dim(3).broadcast(3, L)
                q = q_r[sr]
                nisa.tensor_tensor(dst=q.permute((0, 1, 3, 2)), data1=pg, data2=sg, op=nl.multiply)
                g = g_r[sr]
                nisa.tensor_reduce(dst=g, op=nl.add, data=q, axis=3)
                nisa.tensor_tensor(
                    dst=mmb[sr],
                    data1=g.expand_dim(3).broadcast(3, 2),
                    data2=mh.expand_dim(1).expand_dim(1).broadcast(1, Q).broadcast(2, L),
                    op=nl.multiply,
                )
            if g_lo + 1 <= it <= g_hi:
                gq = it - 1
                bk = (gq * Q * L) // BL
                pa = bk % 2
                sr = gq % 2
                l0 = (gq % QB_) * Q * L
                pf = pf_r[sr]
                nisa.nc_matmul(dst=pf.flatten_dims(1, 3), stationary=fd, moving=mmb[sr].flatten_dims(1, 3),
                               accumulate=False)
                sl = sl_r[sr]
                au = au_r[sr]
                gc = nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=gc, data=pf[:, :, :, 0], op0=nl.minimum, operand0=limit)
                uc = nl.ndarray((P, Q, L), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=uc, data=pf[:, :, :, 1], op0=nl.maximum, operand0=-limit, op1=nl.minimum,
                                   operand1=limit)
                nisa.activation(dst=sl, op=nl.silu, data=gc)
                nisa.tensor_tensor(dst=au, data1=sl, data2=uc, op=nl.multiply)
                nisa.tensor_tensor(
                    dst=a2b[sr],
                    data1=au.expand_dim(3).broadcast(3, 2),
                    data2=mh.expand_dim(1).expand_dim(1).broadcast(1, Q).broadcast(2, L),
                    op=nl.multiply,
                )
                bq = bufs[gq % NR]
                pd = pd_r[sr]
                for s in range(Q):
                    wd = bq[:, s, o_dw:o_sg].view(nl.float8_e4m3)
                    for c in range(C2):
                        nisa.nc_matmul(dst=pd[:, s, c, :, :].flatten_dims(1, 2),
                                       stationary=wd[:, c * P:(c + 1) * P],
                                       moving=a2b[sr][:, s, :, :].flatten_dims(1, 2), accumulate=False)
                step_it = it - g_lo
                if step_it <= n_hk:
                    FB._piece(cp, comb_out, hc, iters, eps, skf, 2 + step_it, step)
                for s in range(Q):
                    sd = sd_r[sr][:, s, :].reshape_dim(1, (C2, 1, 2)).broadcast(2, L)
                    ybv = yb[pa][:, :, l0 + s * L:l0 + (s + 1) * L].reshape_dim(1, (2, C2)).permute((0, 2, 3, 1))
                    nisa.tensor_tensor(dst=ybv, data1=pd[:, s], data2=sd, op=nl.multiply)
                if gq % QB_ == QB_ - 1:
                    yt = nl.ndarray((BL, G32, P), dtype=bf16, buffer=nl.sbuf)
                    for g4 in range(NH):
                        pt = nl.ndarray((BL, 4, P), dtype=f32, buffer=nl.psum)
                        for k4 in range(4):
                            nisa.nc_matmul(dst=pt[:, k4, :], stationary=yb[pa][:, g4 * 4 + k4, :], moving=idn,
                                           accumulate=False)
                        if g4 % 2 == 0:
                            nisa.activation(dst=yt[:, g4 * 4:(g4 + 1) * 4, :], op=nl.copy, data=pt)
                        else:
                            nisa.tensor_copy(dst=yt[:, g4 * 4:(g4 + 1) * 4, :], src=pt, engine=VE)
                    for hc_chunk in range(NH):
                        po = nl.ndarray((T, 512), dtype=f32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=po,
                            stationary=rs[pa],
                            moving=yt[:, hc_chunk * 4:(hc_chunk + 1) * 4, :].flatten_dims(1, 2),
                            accumulate=False,
                        )
                        if bk == b_lo:
                            nisa.tensor_copy(dst=acc[:, hc_chunk * 512:(hc_chunk + 1) * 512], src=po)
                        else:
                            nisa.tensor_tensor(
                                dst=acc[:, hc_chunk * 512:(hc_chunk + 1) * 512],
                                data1=acc[:, hc_chunk * 512:(hc_chunk + 1) * 512],
                                data2=po,
                                op=nl.add,
                            )

        SH.dma_static(dst=rp.ap(pattern=[[H, T], [1, H]], offset=pid * T * H), src=acc)
        if npg > 1:
            nisa.core_barrier(data=rp, cores=(0, 1))
            nisa.core_barrier(data=sp, cores=(0, 1))
        if dbg:
            SH.dma_static(dst=xn_out.ap(pattern=[[1, P], [H, T], [P, W]], offset=0), src=xn)
            ti = nl.ndarray((T, K), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ti, src=i8f, engine=VE)
            SH.dma_static(dst=ti_out, src=ti)
            SH.dma_static(dst=tv_out, src=pvb)
            return S_out, post_out, comb_out, rp, sp, xn_out, ti_out, tv_out
        return S_out, post_out, comb_out, rp, sp

    @nki.jit
    def ffn_half_dedupe_kernel(S, post_p, comb_p, Yp, fnb, base, scale, pnorm, bb, bf, wb, hc: int, iters: int,
                               eps: float, rms_eps: float, sig: int, skf: int, Is: int, K: int, rsc: float,
                               lanes: int, group: int, ring: int, slots: int, block: int, keep: int, limit: float,
                               rsp: int, o_rt: int, o_gu: int, o_dn: int, o_rb: int, dbg: int, fin: int, rev: int):
        """Top-level NKI kernel entrypoint wrapping ffn_half_dedupe_body."""
        return ffn_half_dedupe_body(S, post_p, comb_p, Yp, fnb, base, scale, pnorm, bb, bf, wb, hc, iters, eps,
                                    rms_eps, sig, skf, Is, K, rsc, lanes, group, ring, slots, block, keep, limit,
                                    rsp, o_rt, o_gu, o_dn, o_rb, dbg, fin)
else:
    ffn_half_dedupe_body = None
    ffn_half_dedupe_kernel = None


REV = zlib.crc32(repr((
    SH.kernel_rev(__file__, "# -- the kernel source", "    ffn_half_dedupe_kernel = None"),
    SH.REV, MS.REV, MH.REV, RI.REV, FB.REV, mdd.REV, P,
)).encode()) ^ SH.MIX_REV


def ring_for(pages=None, T=None) -> int:
    """Ring buffer count for the deduplicated FFN half (matches moe_dedupe.RING)."""
    return RING


def run(S, pend_a, blobs: dict, w_blob, *, Is: int, K: int, scale: float, lanes: int | None = None,
        ring: int | None = None, limit: float, rsp: int = 0, hc: int, iters: int, hc_eps: float, rms_eps: float,
        simulate: bool = False, grid: int | None = None, dbg: int = 0, fin: int | None = None,
        build_only: bool = False):
    """Run ffn_half_dedupe_kernel on device or inside the NKI CPU simulator."""
    if fin is None:
        fin = RI.FIN
    if ffn_half_dedupe_kernel is None:
        raise RuntimeError("the NKI deduped FFN half needs the nki package (the Neuron venv)")
    if grid is None:
        from .. import platform

        grid = 1 if simulate else platform.nki_grid()
    T, _, H = S.shape
    E = w_blob.shape[0]
    if not mdd.fits(T, K, E, lanes):
        raise ValueError(f"ffn_half_dedupe takes T <= 128, T*K <= 1024, E <= 512, got T={T} K={K} E={E}")
    L = lanes or mdd.default_lanes(T)
    slots, block, group = dedupe_n_slots(T, K, E, L, H)
    r_cnt = RING if ring is None else int(ring)
    post_a, comb_a, Y_a = pend_a
    args = dict(
        S=S.to(BF16).reshape(T, hc * H),
        post_p=post_a.float(),
        comb_p=comb_a.float().reshape(T, hc * hc),
        Yp=Y_a.to(BF16),
        fnb=blobs["fn"],
        base=blobs["base"],
        scale=blobs["scale"],
        pnorm=blobs["post_norm"],
        bb=blobs[BF16],
        bf=blobs[F32],
        wb=w_blob,
        hc=int(hc),
        iters=int(iters),
        eps=float(hc_eps),
        rms_eps=float(rms_eps),
        sig=MP.SIGMOID,
        skf=MP.SK,
        Is=int(Is),
        K=int(K),
        rsc=float(scale),
        lanes=int(L),
        group=int(group),
        ring=int(r_cnt),
        slots=int(slots),
        block=int(block),
        keep=int(r_cnt * group),
        limit=float(limit),
        rsp=int(rsp),
        dbg=int(dbg),
        fin=int(fin),
        rev=REV ^ SH.mix_rev_term(),
        **MH.offsets(E, H, Is, grid),
    )
    if build_only:
        return args
    k = ffn_half_dedupe_kernel
    if simulate:
        import ml_dtypes
        import numpy as np

        def to_np(t):
            if not isinstance(t, torch.Tensor):
                return t
            return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == BF16 else t.numpy()

        outs = nki.simulate(k[grid] if grid > 1 else k)(**{n: to_np(t) for n, t in args.items()})

        def back(o, dt):
            a = np.asarray(o)
            if dt == torch.int32:
                return torch.from_numpy(a.astype(np.int32))
            return torch.from_numpy(a.astype(np.float32)).to(dt)

        dts = (BF16, F32, F32, F32, F32, BF16, torch.int32, BF16)
        outs = [back(o, dt) for o, dt in zip(outs, dts)]
    else:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        outs = list(wrap_nki(k)[grid](**args))
    Sn, post, comb, rp, sp = outs[:5]
    res = (Sn.view(T, hc, H), post, comb.view(T, hc, hc), rp, sp)
    return res + tuple(outs[5:]) if dbg else res


def decode(model, layer, S, pend_a, pages=None):
    """MoE FFN-half decode/verify step using expert-deduplicated ffn_half_dedupe_kernel."""
    from ..models import hybrid

    if not getattr(layer, "moe", True):
        return FH.decode(model, layer, S, pend_a, pages=pages)
    if hybrid.SHELL_HOST and S.device.type == "cpu":
        return FH._host(model, layer, S, pend_a)
    from .. import platform

    T, hc, H = S.shape
    npg = platform.nki_grid()
    post_a, comb_a, Y_a = pend_a
    if Y_a.shape[0] < npg:
        Y_a = torch.cat([Y_a, Y_a.new_zeros(npg - Y_a.shape[0], T, H)])
    blobs, kw = decode_args(model, layer, hc, pages, T=T)
    Sn, post, comb, rp, sp = run(S, (post_a, comb_a, Y_a), blobs, layer.w_blob, grid=npg, **kw)
    return Sn, post, comb, FH.decode_out(model, rp, sp, S.dtype)


def decode_args(model, layer, hc: int, pages=None, T: int | None = None, *, lanes=None, rsp=None) -> tuple[dict, dict]:
    """Return ``(blobs, kwargs)`` matching ``ffn_half.decode_args`` for standalone or fused DSA callers."""
    from ..models import hybrid

    hy, cfg = model.cfg.hybrid, model.cfg
    blobs = {
        BF16: layer.mh_blob_bf16,
        F32: layer.mh_blob_f32,
        "fn": MS.fn_arg(layer),
        "post_norm": layer.post_norm,
        "base": layer.hc_ffn_base,
        "scale": layer.hc_ffn_scale,
    }
    use_lanes = hybrid.MOE_HALF_DEDUPE_LANES or None if lanes is None else lanes
    use_rsp = int(hybrid.MOE_HALF_DEDUPE_RSPLIT) if rsp is None else int(rsp)
    kw = dict(
        Is=int(layer.shared_gate_up.shape[0] // 2),
        K=int(cfg.num_experts_per_tok),
        scale=float(cfg.routed_scaling_factor),
        lanes=use_lanes,
        ring=ring_for(pages, T),
        limit=float(hy.swiglu_limit),
        rsp=use_rsp,
        hc=hc,
        iters=hy.sinkhorn_iters,
        hc_eps=hy.hc_eps,
        rms_eps=cfg.rms_norm_eps,
    )
    return blobs, kw
