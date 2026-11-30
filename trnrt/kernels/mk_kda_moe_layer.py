"""Whole-layer fused KDA + attention world all-reduce + MoE FFN megakernel (`mk_kda_moe_layer_kernel`).

Replaces two separate kernel launches and exposed XLA HBM all-reduce per KDA+MoE layer with ONE NKI call:
  kda_shell_kernel.func -> cc_world_sbuf (`cc_mode=1` SBUF split-H `split_h=1` default, `cc_mode=2` SBUF full-H `split_h=0`) or cc_world (`cc_mode=0` HBM)
  -> ffn_half_dedupe_body / ffn_half_body -> fused fp32->bf16 output reduction.

Note: Whole-layer serving promotion requires full GSM8K >= 94% real-acceptance verification on Trn2.
"""

from __future__ import annotations

import zlib

from . import cc_world_sbuf as CWS
from . import ffn_half_dedupe as FHD
from . import ffn_half_pb as FB
from . import ffn_half_shared as FS
from . import kda_shell as KS
from . import mk_kda_layer as MK
from . import mhc_split as MS
from . import moe_dedupe as mdd
from . import rowiso as RI
from . import shell as SH

try:  # the Neuron venv
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = None


def layer_takes(model, layer, T: int) -> bool:
    """Return True when the whole-layer KDA+MoE megakernel supports this layer and batch row count."""
    npg = layer.ks_dims[3]
    H = model.cfg.hidden_size
    return T <= 128 and T % npg == 0 and H % 512 == 0 and H // 128 <= 128


# -- the kernel source (REV covers from here to mk_kda_moe_layer_kernel = None) --------------------------------------
if nki is not None:
    _kda_body = KS.kda_shell_kernel.func

    def _reduce_rowmajor_partials(rp, sp):
        """Reduce row-major `[npg, T, H]` fp32 routed & shared partials into `[1, T, H]` bf16 with one rounding."""
        npg, T, H = rp.shape
        yh = nl.ndarray((1, T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        pg = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
        pid = nl.program_id(axis=0) if pg > 1 else 0
        ve = nisa.vector_engine
        chk = 512 if H % 512 == 0 else H
        for c0 in range(pid * chk, H, pg * chk):
            cw = min(chk, H - c0)
            racc = nl.ndarray((T, cw), dtype=nl.float32, buffer=nl.sbuf)
            sacc = nl.ndarray((T, cw), dtype=nl.float32, buffer=nl.sbuf)
            SH.dma_static(dst=racc, src=rp.ap(pattern=[[H, T], [1, cw]], offset=c0))
            SH.dma_static(dst=sacc, src=sp.ap(pattern=[[H, T], [1, cw]], offset=c0))
            if npg > 1:
                r1 = nl.ndarray((T, cw), dtype=nl.float32, buffer=nl.sbuf)
                s1 = nl.ndarray((T, cw), dtype=nl.float32, buffer=nl.sbuf)
                SH.dma_static(dst=r1, src=rp.ap(pattern=[[H, T], [1, cw]], offset=T * H + c0))
                SH.dma_static(dst=s1, src=sp.ap(pattern=[[H, T], [1, cw]], offset=T * H + c0))
                nisa.tensor_tensor(dst=racc, data1=racc, data2=r1, op=nl.add, engine=ve)
                nisa.tensor_tensor(dst=sacc, data1=sacc, data2=s1, op=nl.add, engine=ve)
            y = nl.ndarray((T, cw), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=y, data1=racc, data2=sacc, op=nl.add, engine=ve)
            SH.dma_static(dst=yh.ap(pattern=[[H, T], [1, cw]], offset=c0), src=y)
        if pg > 1:
            nisa.core_barrier(data=yh, cores=(0, 1))
        return yh

    @nki.jit
    def mk_kda_moe_layer_kernel(
        S, post_p, comb_p, Yp_in, k_bb, k_bf, conv_pool, rec_pool, slots, cidx,
        fnb, base, fscale, pnorm, f_bb, f_bf, fwb,
        H: int, nv: int, hc: int, iters: int, hc_eps: float, rms_eps: float, lb: float,
        mix_in: int, k_rev: int, recb: int, cbat: int,
        ko_wp: int, ko_convp: int, ko_fbT: int, ko_gbT: int, ko_outT: int, ko_fnh: int, ko_in_norm: int,
        ko_dtb: int, ko_A_log: int, ko_o_norm: int, ko_base: int, ko_scale: int, ko_ident: int, k_fin: int,
        eps: float, sig: int, skf: int, Is: int, K: int, rsc: float,
        lanes: int, group: int, ring: int, f_slots: int, block: int, fkeep: int, limit: float,
        rsp: int, o_rt: int, o_gu: int, o_dn: int, o_rb: int, fin: int,
        world: int, cc: int = 1, cc_mode: int = 1, ffn_mode: int = 1, rev: int = 0,
    ):
        """Fused KDA + attention world all-reduce + MoE FFN + fp32->bf16 output partial reduction."""
        T = S.shape[0]
        npg = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
        pid = nl.program_id(axis=0) if npg > 1 else 0

        kout = _kda_body(
            S, post_p, comb_p, Yp_in, k_bb, k_bf, conv_pool, rec_pool, slots, cidx,
            H, nv, hc, iters, hc_eps, rms_eps, lb, mix_in, k_rev, recb, cbat,
            ko_wp, ko_convp, ko_fbT, ko_gbT, ko_outT, ko_fnh, ko_in_norm,
            ko_dtb, ko_A_log, ko_o_norm, ko_base, ko_scale, ko_ident, k_fin,
        )
        if mix_in:
            S1, post_a, comb_a, P_out, conv_out, rec_out = kout
        else:
            post_a, comb_a, P_out, conv_out, rec_out = kout
            S1 = S

        Yp_mid = nl.ndarray((npg, T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if cc_mode == 1:
            CWS.ar_world_sbuf_from_pout(P_out, Yp_mid, world, pid, npg=npg, cc=cc, split_h=1)
        elif cc_mode == 2:
            CWS.ar_world_sbuf_from_pout(P_out, Yp_mid, world, pid, npg=npg, cc=cc, split_h=0)
        else:
            CWS.ar_world_hbm_from_pout(P_out, Yp_mid, world, pid, npg=npg, cc=cc)

        if ffn_mode:
            Sn, post_f, comb_f, rp, sp = FHD.ffn_half_dedupe_body(
                S1, post_a, comb_a, Yp_mid, fnb, base, fscale, pnorm, f_bb, f_bf, fwb,
                hc, iters, eps, rms_eps, sig, skf, Is, K, rsc,
                lanes, group, ring, f_slots, block, fkeep, limit, rsp,
                o_rt, o_gu, o_dn, o_rb, 0, fin,
            )
            yh = _reduce_rowmajor_partials(rp, sp)
        else:
            Sn, post_f, comb_f, rp, sp = FS.ffn_half_body(
                S1, post_a, comb_a, Yp_mid, fnb, base, fscale, pnorm, f_bb, f_bf, fwb,
                hc, iters, eps, rms_eps, sig, skf, Is, K, rsc, group, ring, limit, rsp,
                o_rt, o_gu, o_dn, o_rb, 0, fin,
            )
            yh = MK._b5c(rp, sp)
        return Sn, post_f, comb_f, yh, conv_out, rec_out
else:
    mk_kda_moe_layer_kernel = None


REV = zlib.crc32(repr((
    SH.kernel_rev(__file__, "# -- the kernel source", "    mk_kda_moe_layer_kernel = None"),
    KS.REV, FHD.REV, FB.REV, FS.REV, MK.REVC, CWS.REV,
)).encode()) ^ SH.MIX_REV


def run(
    S, kda_blobs: dict, conv_pool, rec_pool, slots,
    ffn_blobs: dict, w_blob,
    *,
    H: int, nv: int, hc: int, iters: int, hc_eps: float, rms_eps: float, lb: float,
    Is: int, K: int, ffn_scale: float, limit: float, rsp: int = 0,
    lanes: int | None = None, pb_group: int | None = None, pb_ring: int = 3,
    pend=None, vq: int = 1, recb: int | None = None, cbat: int | None = None,
    fin: int | None = None, world: int = 32, cc: int = 1, cc_mode: int = 1, ffn_mode: int = 1,
    grid: int | None = None, simulate: bool = False, build_only: bool = False,
):
    """Build or run `mk_kda_moe_layer_kernel` in NKI simulator or on Neuron device."""
    from . import ffn_half as FH
    from . import moe_half as MH

    if mk_kda_moe_layer_kernel is None:
        raise RuntimeError("mk_kda_moe_layer requires the nki package (Neuron venv)")
    if fin is None:
        fin = RI.FIN
    if grid is None:
        from .. import platform

        grid = 1 if simulate else platform.nki_grid()

    kargs = KS.run(
        S, kda_blobs, conv_pool, rec_pool, slots,
        H=H, nv=nv, hc=hc, iters=iters, hc_eps=hc_eps, rms_eps=rms_eps, lb=lb,
        pend=pend, grid=grid, recb=recb, cbat=cbat, fin=fin, build_only=True, vq=vq,
    )

    T = S.shape[0]
    if ffn_mode:
        L = lanes or mdd.default_lanes(T)
        fargs = FHD.run(
            S, (kargs["post_p"], kargs["comb_p"], kargs["Yp"]), ffn_blobs, w_blob,
            Is=Is, K=K, scale=ffn_scale, lanes=L, ring=FHD.RING, limit=limit, rsp=rsp,
            hc=hc, iters=iters, hc_eps=hc_eps, rms_eps=rms_eps, grid=grid, fin=fin, build_only=True,
        )
    else:
        g_pb = mdd.group_size(1) if pb_group is None else int(pb_group)
        fargs = FH.run(
            S, (kargs["post_p"], kargs["comb_p"], kargs["Yp"]), ffn_blobs, w_blob,
            Is=Is, K=K, scale=ffn_scale, group=g_pb, ring=pb_ring, limit=limit, rsp=rsp,
            hc=hc, iters=iters, hc_eps=hc_eps, rms_eps=rms_eps, grid=grid, fin=fin, build_only=True,
        )
        fargs["lanes"] = 1
        fargs["slots"] = 0
        fargs["block"] = 0
        fargs["keep"] = 0

    call_kw = dict(
        S=kargs["S"],
        post_p=kargs["post_p"],
        comb_p=kargs["comb_p"],
        Yp_in=kargs["Yp"],
        k_bb=kargs["bb"],
        k_bf=kargs["bf"],
        conv_pool=kargs["conv_pool"],
        rec_pool=kargs["rec_pool"],
        slots=kargs["slots"],
        cidx=kargs["cidx"],
        fnb=fargs["fnb"],
        base=fargs["base"],
        fscale=fargs["scale"],
        pnorm=fargs["pnorm"],
        f_bb=fargs["bb"],
        f_bf=fargs["bf"],
        fwb=fargs["wb"],
        H=int(H),
        nv=int(nv),
        hc=int(hc),
        iters=int(iters),
        hc_eps=float(hc_eps),
        rms_eps=float(rms_eps),
        lb=float(lb),
        mix_in=kargs["mix_in"],
        k_rev=int(kargs["rev"]),
        recb=int(kargs["recb"]),
        cbat=int(kargs["cbat"]),
        ko_wp=int(kargs["o_wp"]),
        ko_convp=int(kargs["o_convp"]),
        ko_fbT=int(kargs["o_fbT"]),
        ko_gbT=int(kargs["o_gbT"]),
        ko_outT=int(kargs["o_outT"]),
        ko_fnh=int(kargs["o_fnh"]),
        ko_in_norm=int(kargs["o_in_norm"]),
        ko_dtb=int(kargs["o_dtb"]),
        ko_A_log=int(kargs["o_A_log"]),
        ko_o_norm=int(kargs["o_o_norm"]),
        ko_base=int(kargs["o_base"]),
        ko_scale=int(kargs["o_scale"]),
        ko_ident=int(kargs["o_ident"]),
        k_fin=int(kargs["fin"]),
        eps=float(fargs["eps"]),
        sig=int(fargs["sig"]),
        skf=int(fargs["skf"]),
        Is=int(Is),
        K=int(K),
        rsc=float(ffn_scale),
        lanes=int(fargs["lanes"]),
        group=int(fargs["group"]),
        ring=int(fargs["ring"]),
        f_slots=int(fargs["slots"]),
        block=int(fargs["block"]),
        fkeep=int(fargs["keep"]),
        limit=float(limit),
        rsp=int(rsp),
        o_rt=int(fargs["o_rt"]),
        o_gu=int(fargs["o_gu"]),
        o_dn=int(fargs["o_dn"]),
        o_rb=int(fargs["o_rb"]),
        fin=int(fin),
        world=int(world),
        cc=int(cc),
        cc_mode=int(cc_mode),
        ffn_mode=int(ffn_mode),
        rev=int(REV ^ MH.offsets(E=w_blob.shape[0], H=H, Is=Is, npg=grid)["o_rt"] ^ SH.mix_rev_term()),
    )
    if build_only:
        return call_kw

    if simulate:
        import ml_dtypes
        import numpy as np
        import torch

        def to_np(t):
            if not isinstance(t, torch.Tensor):
                return t
            return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.numpy()

        outs = nki.simulate(mk_kda_moe_layer_kernel[grid] if grid > 1 else mk_kda_moe_layer_kernel)(
            **{n: to_np(t) for n, t in call_kw.items()}
        )

        def back(o, bf16):
            return torch.from_numpy(np.asarray(o).astype(np.float32)).to(torch.bfloat16 if bf16 else torch.float32)

        cbf = conv_pool.dtype == torch.bfloat16
        Sn, pf, cf, yh, cpo, rpo = outs
        return (
            back(Sn, True).view(T, hc, H),
            back(pf, False),
            back(cf, False).view(T, hc, hc),
            back(yh, True).view(T, H),
            back(cpo, cbf),
            back(rpo, False),
        )

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    outs = wrap_nki(mk_kda_moe_layer_kernel)[grid](**call_kw)
    Sn, pf, cf, yh, cpo, rpo = outs
    return Sn.view(T, hc, H), pf, cf.view(T, hc, hc), yh.view(T, H), cpo, rpo


def decode_layer(model, layer, S, positions, state_slot, pend=None, pages=None):
    """One fused KDA+MoE layer call on device (with `model._out_reduce` over the fused `[T, H]` BF16 output)."""
    import torch

    from ..models import hybrid
    from . import ffn_half as FH
    from . import moe_dedupe as mdd

    hy, cfg = model.cfg.hybrid, model.cfg
    H, nv, _k_conv, npg, hc = layer.ks_dims
    T = S.shape[0]
    R = layer.rec_state.shape[0]
    if state_slot.dim() == 2:
        B, Q = state_slot.shape[0], state_slot.shape[1] - 1
        pos = positions.view(B, Q)
        st = torch.full_like(state_slot[:, 0], SH.start_row(R))
        rd = torch.stack([torch.where(pos[:, 0] > 0, state_slot[:, 0], st)] + [st] * (Q - 1), 1)
        slots = torch.stack([rd.reshape(B * Q), state_slot[:, 1:].reshape(B * Q)]).to(torch.int32)
        vq = Q
    else:
        slots = SH.slots(state_slot, positions, SH.start_row(R))
        vq = 1

    pend_s = None if pend is None else hybrid._shell_pend(layer, pend)
    kda_blobs = {torch.bfloat16: getattr(layer, KS.PREFIX + "blob_bf16"), torch.float32: getattr(layer, KS.PREFIX + "blob_f32")}
    ffn_blobs = {
        torch.bfloat16: layer.mh_blob_bf16,
        torch.float32: layer.mh_blob_f32,
        "fn": MS.fn_arg(layer),
        "post_norm": layer.post_norm,
        "base": layer.hc_ffn_base,
        "scale": layer.hc_ffn_scale,
    }
    ffn_mode = 1 if hybrid.ffn_half_dedupe_takes(layer, T) else 0
    rsp = hybrid.MOE_HALF_DEDUPE_RSPLIT if ffn_mode else 0
    cc_mode = 1 if hybrid.KDA_WHOLE_CC_SBUF else 0
    world = int(getattr(model, "tp_size", getattr(cfg, "tp", 32)))
    cc = 1 if world > 1 else 0

    Sn, post_f, comb_f, yh, _, _ = run(
        S, kda_blobs, layer.conv_state, layer.rec_state, slots, ffn_blobs, layer.w_blob,
        H=H, nv=nv, hc=hc, iters=hy.sinkhorn_iters, hc_eps=hy.hc_eps, rms_eps=cfg.rms_norm_eps,
        lb=layer.spec.lower_bound, Is=int(layer.shared_gate_up.shape[0] // 2),
        K=int(cfg.num_experts_per_tok), ffn_scale=float(cfg.routed_scaling_factor), limit=float(hy.swiglu_limit),
        rsp=rsp, pb_group=mdd.group_size(1), pb_ring=FH.ring_for(pages, T), pend=pend_s, vq=vq, fin=RI.FIN,
        world=world, cc=cc, cc_mode=cc_mode, ffn_mode=ffn_mode, grid=npg,
    )
    return Sn, post_f, comb_f, model._out_reduce(yh)
