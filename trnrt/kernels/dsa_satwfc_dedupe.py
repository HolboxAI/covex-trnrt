"""The fused DSA decode layer with expert-deduplicated MoE FFN half (`ffn_half_dedupe_body`).

Mirrors `kernels/dsa_satwfc.py` (the selection-attend section, all-to-all tail, world all-reduce, and
chunked attention Sinkhorn) while substituting pair-by-pair `ffn_half_shared.ffn_half_body` with
`ffn_half_dedupe.ffn_half_dedupe_body` across the 11 DSA layers when `hybrid.ffn_half_dedupe_takes` holds.
"""

from __future__ import annotations

import torch

from . import dsa_sat as SAT
from . import dsa_satwf as SATWF
from . import ffn_half_dedupe as FHD
from . import mhc_front as MF
from . import mhc_split as MS
from . import shell as SH

CKP = 3

try:  # the Neuron venv
    import nki
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None

# -- the kernel source
if nki is not None:
    from .cc_tail import LP, POISON_OUT, POISON_RX, TP, _dma, _tail_body, _tail_weights
    from .cc_world import _dma_static, ar_world_alloc, ar_world_back, ar_world_close, ar_world_issue, ar_world_zero1
    from .dsa_sa import _attend, _rows_i32, _sel2, _snd_write
    from .dsa_sat import _snd_write_hbm
    from .dsa_satwf import _cp_groups
    from .dsa_satwfc import _sk_piece, _sk_tile
    from .dsa_sel_s2 import _s2_payload
    from .dsa_shell import F32, I32, _sb
    from .ffn_half_dedupe import ffn_half_dedupe_body

    @nki.jit
    def dsa_satwfc_dedupe_kernel(qT, wb, pkc, ppg, cand, identb, rank, table, pos, q_lat, kc, w_uv_p, o_p, ident, S,
                                 post_p, comb_p, fnb, base, fscale, pnorm, bb, bf, fwb, keep: int, A: int, nbits2: int,
                                 rbits2: int, world: int, nbits: int, rbits: int, kp: int, ns: int, lkp: int, la: int,
                                 scale: float, fp8: int, rev: int, hc: int, iters: int, eps: float, rms_eps: float,
                                 sig: int, skf: int, Is: int, K: int, rsc: float, group: int, ring: int, limit: float,
                                 rsp: int, o_rt: int, o_gu: int, o_dn: int, o_rb: int, fin: int, lanes: int = 1,
                                 slots: int = 0, block: int = 0, fkeep: int = 0, dge: int = 0, nr: int = 4,
                                 qr: int = 4, pf: int = 2, ts: int = 0, il: int = 1, sb: int = 1, st: int = 1,
                                 ss: int = 1, tl: int = 1, fo: int = 1, fq: int = 1, so: int = 1, wu: int = 1,
                                 nf: int = 1, ev: int = 1, pn: int = 0, dbg: int = 0, fz: int = 0, wl: int = 0,
                                 po: int = 1, ob: int = 0, sh: int = 0, rp: int = 1, pw: int = 0, yb: int = 0,
                                 pq: int = 0, cs: int = 0, ckp: int = 3):
        """Fused DSA decode/verify layer kernel executing `ffn_half_dedupe_body` in place of pair-by-pair MoE."""
        B = cand.shape[0]
        _, _, H, R = q_lat.shape
        nh = H // A
        dv = w_uv_p.shape[2]
        Fd = nh * dv
        HID = o_p.shape[1] // (Fd // TP) * 512
        RT, FT, NCH = R // TP, Fd // TP, HID // 512
        Cn = R + LP
        BF = nl.bfloat16
        npg = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
        pid = nl.program_id(axis=0) if npg > 1 else 0

        gv = nl.ndarray((A, B, keep), dtype=F32, buffer=nl.shared_hbm)
        gc = nl.ndarray((A, B, keep), dtype=F32, buffer=nl.shared_hbm)
        if fz:
            s2s0 = nl.ndarray((A * B, 2 * keep), dtype=F32, buffer=nl.shared_hbm)
            s2s1 = nl.ndarray((A * B, 2 * keep), dtype=F32, buffer=nl.shared_hbm)
            s2d0 = nl.ndarray((A * B, 2 * keep), dtype=F32, buffer=nl.shared_hbm)
            s2d1 = nl.ndarray((A * B, 2 * keep), dtype=F32, buffer=nl.shared_hbm)
            s2src, s2dst = (s2s0, s2d0) if pid == 0 else (s2s1, s2d1)
        else:
            s2src = nl.ndarray((A * B, 2 * keep), dtype=F32, buffer=nl.private_hbm)
            s2dst = nl.ndarray((A * B, 2 * keep), dtype=F32, buffer=nl.private_hbm)
        SND = nl.ndarray((H * B, Cn), dtype=F32, buffer=nl.shared_hbm)
        RCV0 = nl.ndarray((H * B, Cn), dtype=F32, buffer=nl.shared_hbm)
        RCV1 = nl.ndarray((H * B, Cn), dtype=F32, buffer=nl.shared_hbm)
        RS = nl.ndarray((B, keep), dtype=I32, buffer=nl.private_hbm)
        Y, S0, S1, Z1 = ar_world_alloc(B, HID, BF)
        Yp = nl.ndarray((npg, B, HID), dtype=BF, buffer=nl.shared_hbm)
        o_out = nl.ndarray((nh, B, R), dtype=BF, buffer=nl.shared_hbm)
        comb_i = nl.ndarray((B, hc * hc), dtype=F32, buffer=nl.private_hbm)
        if not wl:
            wuv_all = nl.ndarray((TP, nh * RT, dv), dtype=BF, buffer=nl.sbuf)
            wo_all = nl.ndarray((TP, NCH * FT, 512), dtype=BF, buffer=nl.sbuf)
            if pid == 0:
                _tail_weights(w_uv_p, o_p, wuv_all, wo_all, nh, RT, dv, NCH, FT)
        ar_world_zero1(S1, B, HID, pid)
        if pid != 0:
            yz = _sb((B, 512), BF)
            nisa.memset(dst=yz, value=0.0)
            for g in range(1, npg):
                for c in range(NCH):
                    _dma_static(dst=Yp.ap(pattern=[[HID, B], [1, 512]], offset=g * B * HID + c * 512), src=yz)
        if not wl:
            idt = nl.ndarray((B, B), dtype=BF, buffer=nl.sbuf)
            _dma(dst=idt, src=ident)

        out = _sel2(qT, wb, pkc, ppg, cand, identb, rank, keep, A, nbits2, rbits2, rev, dge, nr, qr, pf, cs)
        _s2_payload(out, rank, B, keep, A, s2src, pq)
        if fz and npg > 1:
            nisa.core_barrier(data=s2s0, cores=(0, 1))
            nisa.core_barrier(data=s2s1, cores=(0, 1))
        ncc.all_reduce(srcs=[s2src], dsts=[s2dst], replica_group=_cp_groups(world, A), op=nl.add)
        cpa = _sk_tile(comb_p, B, hc, eps, skf)
        _sk_piece(cpa, comb_i, hc, iters, eps, skf, ckp, 0)
        if fz and npg > 1:
            nisa.core_barrier(data=s2d0, cores=(0, 1))
            nisa.core_barrier(data=s2d1, cores=(0, 1))
        if pid == 0:
            nisa.dma_copy(dst=gv.ap(pattern=[[keep, A * B], [1, keep]], offset=0),
                          src=s2dst.ap(pattern=[[2 * keep, A * B], [1, keep]], offset=0))
            nisa.dma_copy(dst=gc.ap(pattern=[[keep, A * B], [1, keep]], offset=0),
                          src=s2dst.ap(pattern=[[2 * keep, A * B], [1, keep]], offset=keep))
        _rows_i32(out, B, keep, RS)
        if npg > 1:
            nisa.core_barrier(data=gv, cores=(0, 1))
            nisa.core_barrier(data=gc, cores=(0, 1))
        if wl:
            wuv_all = nl.ndarray((TP, nh * RT, dv), dtype=BF, buffer=nl.sbuf)
            wo_all = nl.ndarray((TP, NCH * FT, 512), dtype=BF, buffer=nl.sbuf)
            if pid == 0:
                _tail_weights(w_uv_p, o_p, wuv_all, wo_all, nh, RT, dv, NCH, FT)
            idt = nl.ndarray((B, B), dtype=BF, buffer=nl.sbuf)
            _dma(dst=idt, src=ident)
        o, lse, srows, sbias, over = _attend(gv, gc, RS, table, pos, rank, q_lat, kc, keep, A, kp, ns, nbits, rbits,
                                             lkp, la, scale, fp8, rev, ts, il, sb, st, ss, tl, fo, fq)
        if ob and npg > 1:
            nisa.core_barrier(data=o, cores=(0, 1))
            nisa.core_barrier(data=lse, cores=(0, 1))
        if rp:
            pzr = _sb((H * B, Cn))
            nisa.memset(dst=pzr, value=POISON_RX)
            _dma(dst=RCV0 if pid == 0 else RCV1, src=pzr)
            if fz and npg > 1:
                nisa.core_barrier(data=RCV0, cores=(0, 1))
                nisa.core_barrier(data=RCV1, cores=(0, 1))
        split = npg == 2 and B >= 2
        k_lo, k_hi = (0, B) if not split else ((0, (B + 1) // 2) if pid == 0 else ((B + 1) // 2, B))
        rows = []
        if pw:
            if pid == 0:
                for t in range(B):
                    rows.append(t)
        elif split or pid == 0:
            for t in range(k_lo, k_hi):
                rows.append(t)
        if sh or pw:
            _snd_write_hbm(o, lse, SND, B, H, R, rows)
        else:
            _snd_write(o, lse, SND, B, H, R, rows)
        if pn == 1:
            pnn = _sb((H, LP - 1))
            nisa.memset(dst=pnn, value=float("nan"))
            for t in rows:
                _dma(dst=SND.ap(pattern=[[B * Cn, H], [1, LP - 1]], offset=t * Cn + R + 1), src=pnn)
        if pn == 2:
            pnl = _sb((H, 1))
            nisa.memset(dst=pnl, value=float("nan"))
            for t in rows:
                if t == 0:
                    _dma(dst=SND.ap(pattern=[[B * Cn, H], [1, 1]], offset=R), src=pnl)
        if npg > 1:
            nisa.core_barrier(data=SND, cores=(0, 1))
        ncc.all_to_all(srcs=[SND], dsts=[RCV0 if pid == 0 else RCV1], replica_group=_cp_groups(world, A),
                       collective_dim=0)
        _sk_piece(cpa, comb_i, hc, iters, eps, skf, ckp, 1)
        if fz and npg > 1:
            nisa.core_barrier(data=RCV0, cores=(0, 1))
            nisa.core_barrier(data=RCV1, cores=(0, 1))
        if pid == 0:
            if po:
                pzy = _sb((B, 512), BF)
                nisa.memset(dst=pzy, value=POISON_OUT)
                for j in range(nh):
                    _dma(dst=o_out.ap(pattern=[[R, B], [1, R]], offset=j * B * R), src=pzy[:, 0:R])
            _tail_body(RCV0, wuv_all, wo_all, idt, S0, o_out, B, A, nh, R, dv, HID, so, wu, nf, ev, 1)
        ar_world_issue(Y, S0, S1, Z1, world, pid, npg=npg, fence=fz)
        _sk_piece(cpa, comb_i, hc, iters, eps, skf, ckp, 2)
        if (npg == 1 or B % npg == 0) and not yb:
            ar_world_back(Y, Yp, B, HID, pid, npg)
        else:
            ar_world_close(Y, npg)
            if pid == 0:
                y_buf = _sb((B, HID), BF)
                _dma(dst=y_buf, src=Y)
                _dma(dst=Yp.ap(pattern=[[HID, B], [1, HID]], offset=0), src=y_buf)
            if npg > 1:
                nisa.core_barrier(data=Yp, cores=(0, 1))
        if fz and npg > 1:
            nisa.core_barrier(data=Z1, cores=(0, 1))
        if npg > 1:
            nisa.core_barrier(data=o_out, cores=(0, 1))

        fh = ffn_half_dedupe_body(
            S, post_p, comb_i, Yp, fnb, base, fscale, pnorm, bb, bf, fwb, hc, iters, eps, rms_eps, sig, skf,
            Is, K, rsc, lanes, group, ring, slots, block, fkeep, limit, rsp, o_rt, o_gu, o_dn, o_rb, dbg, fin,
        )
        return (gv, gc, out, o, lse, srows, sbias, over, Yp, o_out) + tuple(fh)
else:
    dsa_satwfc_dedupe_kernel = None


REV = SH.kernel_rev(__file__, "# -- the kernel source", "    dsa_satwfc_dedupe_kernel = None") ^ SATWF.REV ^ MS.REV_K ^ FHD.REV


def prepare_args(*args, S, post_a, comb_a, blobs: dict, w_blob, ffn: dict, grid: int | None = None,
                 ckp: int | None = None, rowgroup=None, **kw):
    """Build `(kern, grid, combined_kwargs, T, H, R, hc, Hm)` for `dsa_satwfc_dedupe_kernel` (shared with tests)."""
    del rowgroup
    if not isinstance(comb_a, MF.PendingComb):
        raise TypeError("dsa_satwfc_dedupe.satwf takes the attention block's comb as mhc_front.PendingComb")
    ckp_val = CKP if ckp is None else int(ckp)
    if not 1 <= ckp_val <= 3:
        raise ValueError(f"ckp {ckp_val}: 1, 2 or 3")
    sargs, kern, grid, T, H, R = SAT.sat_args(*args, grid=grid, _kernel=dsa_satwfc_dedupe_kernel, _rev=REV, **kw)
    _, hc, Hm = S.shape
    fargs = FHD.run(S, (post_a, comb_a.c, S.new_zeros(1)), blobs, w_blob, grid=grid, build_only=True, **ffn)
    fargs.pop("Yp")
    fargs.pop("rev")
    sargs["rev"] = int(sargs["rev"]) ^ SH.mix_rev_term()
    fargs["fscale"] = fargs.pop("scale")
    fargs["fwb"] = fargs.pop("wb")
    fargs["fkeep"] = fargs.pop("keep")
    clash = set(fargs) & set(sargs)
    if clash:
        raise ValueError(f"dsa_satwfc_dedupe: FFN args clash with section args: {sorted(clash)}")
    return kern, grid, dict(**sargs, **fargs, ckp=ckp_val), T, H, R, hc, Hm


def satwf(*args, S, post_a, comb_a, blobs: dict, w_blob, ffn: dict, grid: int | None = None, ckp: int | None = None,
          rowgroup=None, **kw):
    """Run the fused DSA decode/verify layer with deduplicated MoE FFN half."""
    kern, grid, call_kw, T, H, R, hc, Hm = prepare_args(
        *args, S=S, post_a=post_a, comb_a=comb_a, blobs=blobs, w_blob=w_blob, ffn=ffn, grid=grid, ckp=ckp,
        rowgroup=rowgroup, **kw
    )
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    outs = wrap_nki(kern)[grid](**call_kw)
    gv, gc, o3, o, ls, _, _, ov, Yp, o_out = outs[:10]
    Sn, post, comb, rp, sp = outs[10:15]
    return ((gv, gc, o3[0], o3[1], o3[2].to(torch.int32), o.view(T, H, R), ls.view(T, H), ov.amax(dim=1), Yp, o_out,
             Sn.view(T, hc, Hm), post, comb.view(T, hc, hc), rp, sp) + tuple(outs[15:]))
