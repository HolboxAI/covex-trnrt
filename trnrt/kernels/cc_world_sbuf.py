"""In-kernel world all-reduce directly on SBUF (`nisa.sendrecv` + `ncc.all_reduce`) vs `cc_world` shared-HBM staging.

Eliminates intermediate `(Y, S0, S1, Z1)` shared-HBM allocations and intermediate cross-core barriers by summing LNC2
program partials directly over SBUF via ONE symmetric `nisa.sendrecv` and ONE `ncc.all_reduce` without 512-column loops.
"""

from __future__ import annotations

import zlib

from . import cc_world as CW

try:  # the Neuron venv
    import nki
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl
except ImportError:
    nki = ncc = nisa = nl = None


if nisa is not None:

    def ar_world_sbuf_from_pout(P_out, Yp, world: int, pid, npg: int = 2, cc: int = 1, split_h: int = 1):
        """Reduce `P_out [npg, T, H]` across LNC2 programs (`sendrecv`) and world (`ncc.all_reduce`) in 1 SBUF shot.

        All SBUF allocations happen unconditionally before any `pid` branch so LNC2 addresses match identically.
        `split_h=1` (default, proven 3200/3200 bit-exact and fastest at world=32 on Trn2) splits `[T, H//2]` across
        LNC2 cores (`_sb2sb_all_reduce_gather`); `split_h=0` uses full `[T, H]` with Core 1 zeros (`cc_world` form).
        """
        T, H = P_out.shape[1], P_out.shape[2]
        dt = P_out.dtype
        f32 = nl.float32
        ve = nisa.vector_engine
        if npg == 1:
            own = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            dst_sb = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            CW._dma_static(dst=own, src=P_out.ap(pattern=[[H, T], [1, H]], offset=0))
            if cc:
                ncc.all_reduce(
                    srcs=[own],
                    dsts=[dst_sb],
                    replica_group=ncc.ReplicaGroup([CW.world_ranks(world)]),
                    op=nl.add,
                )
            else:
                nisa.tensor_copy(dst=dst_sb, src=own, engine=ve)
            CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, H]], offset=0), src=dst_sb)
        elif split_h:
            assert H % 2 == 0 and T <= 128
            Hh = H // 2
            own_mine = nl.ndarray((T, Hh), dtype=dt, buffer=nl.sbuf)
            own_oth = nl.ndarray((T, Hh), dtype=dt, buffer=nl.sbuf)
            rcv = nl.ndarray((T, Hh), dtype=dt, buffer=nl.sbuf)
            src_sb = nl.ndarray((T, Hh), dtype=dt, buffer=nl.sbuf)
            dst_sb = nl.ndarray((T, Hh), dtype=dt, buffer=nl.sbuf)
            z_sb = nl.ndarray((T, Hh), dtype=dt, buffer=nl.sbuf)
            f_sum = nl.ndarray((T, Hh), dtype=f32, buffer=nl.sbuf)
            if pid == 0:
                CW._dma_static(dst=own_mine, src=P_out.ap(pattern=[[H, T], [1, Hh]], offset=0))
                CW._dma_static(dst=own_oth, src=P_out.ap(pattern=[[H, T], [1, Hh]], offset=Hh))
            else:
                CW._dma_static(dst=own_mine, src=P_out.ap(pattern=[[H, T], [1, Hh]], offset=T * H + Hh))
                CW._dma_static(dst=own_oth, src=P_out.ap(pattern=[[H, T], [1, Hh]], offset=T * H))
            nisa.sendrecv(
                src=own_oth,
                dst=rcv,
                send_to_rank=1 - pid,
                recv_from_rank=1 - pid,
                pipe_id=0,
            )
            nisa.tensor_tensor(dst=f_sum, data1=own_mine, data2=rcv, op=nl.add, engine=ve)
            nisa.tensor_copy(dst=src_sb, src=f_sum, engine=ve)
            if cc:
                ncc.all_reduce(
                    srcs=[src_sb],
                    dsts=[dst_sb],
                    replica_group=ncc.ReplicaGroup([CW.world_ranks(world)]),
                    op=nl.add,
                )
            else:
                nisa.tensor_copy(dst=dst_sb, src=src_sb, engine=ve)
            nisa.memset(dst=z_sb, value=0.0)
            if pid == 0:
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, Hh]], offset=0), src=dst_sb)
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, Hh]], offset=T * H), src=z_sb)
            else:
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, Hh]], offset=Hh), src=dst_sb)
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, Hh]], offset=T * H + Hh), src=z_sb)
            nisa.core_barrier(data=Yp, cores=(0, 1))
        else:
            own = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            rcv = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            src_sb = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            dst_sb = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            z_sb = nl.ndarray((T, H), dtype=dt, buffer=nl.sbuf)
            f_sum = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)
            if pid == 0:
                CW._dma_static(dst=own, src=P_out.ap(pattern=[[H, T], [1, H]], offset=0))
            else:
                CW._dma_static(dst=own, src=P_out.ap(pattern=[[H, T], [1, H]], offset=T * H))
            nisa.sendrecv(
                src=own,
                dst=rcv,
                send_to_rank=1 - pid,
                recv_from_rank=1 - pid,
                pipe_id=0,
            )
            if pid == 0:
                nisa.tensor_tensor(dst=f_sum, data1=own, data2=rcv, op=nl.add, engine=ve)
                nisa.tensor_copy(dst=src_sb, src=f_sum, engine=ve)
            else:
                nisa.memset(dst=src_sb, value=0.0)
            if cc:
                ncc.all_reduce(
                    srcs=[src_sb],
                    dsts=[dst_sb],
                    replica_group=ncc.ReplicaGroup([CW.world_ranks(world)]),
                    op=nl.add,
                )
            else:
                if pid == 0:
                    nisa.tensor_copy(dst=dst_sb, src=src_sb, engine=ve)
                else:
                    nisa.memset(dst=dst_sb, value=0.0)
            nisa.memset(dst=z_sb, value=0.0)
            if pid == 0:
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, H]], offset=0), src=dst_sb)
            else:
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, H]], offset=T * H), src=z_sb)
            nisa.core_barrier(data=Yp, cores=(0, 1))

    def ar_world_hbm_from_pout(P_out, Yp, world: int, pid, npg: int = 2, cc: int = 1, fence: int = 1):
        """Reduce `P_out [npg, T, H]` via `cc_world` shared-HBM staging buffers (`fence=0` negative control)."""
        T, H = P_out.shape[1], P_out.shape[2]
        dt = P_out.dtype
        f32 = nl.float32
        ve = nisa.vector_engine
        Y, S0, S1, Z1 = CW.ar_world_alloc(T, H, dt)
        CW.ar_world_zero1(S1, T, H, pid)
        if pid == 0 or npg == 1:
            chk = 512 if H % 512 == 0 else H
            for c0 in range(0, H, chk):
                cw = min(chk, H - c0)
                p0 = nl.ndarray((T, cw), dtype=dt, buffer=nl.sbuf)
                CW._dma_static(dst=p0, src=P_out.ap(pattern=[[H, T], [1, cw]], offset=c0))
                if npg > 1:
                    p1 = nl.ndarray((T, cw), dtype=dt, buffer=nl.sbuf)
                    CW._dma_static(dst=p1, src=P_out.ap(pattern=[[H, T], [1, cw]], offset=T * H + c0))
                    fs = nl.ndarray((T, cw), dtype=f32, buffer=nl.sbuf)
                    pb = nl.ndarray((T, cw), dtype=dt, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=fs, data1=p0, data2=p1, op=nl.add, engine=ve)
                    nisa.tensor_copy(dst=pb, src=fs, engine=ve)
                    CW._dma_static(dst=S0.ap(pattern=[[H, T], [1, cw]], offset=c0), src=pb)
                else:
                    CW._dma_static(dst=S0.ap(pattern=[[H, T], [1, cw]], offset=c0), src=p0)
        CW.ar_world_issue(Y, S0, S1, Z1, world, pid, cc=cc, npg=npg, fence=fence)
        if npg > 1:
            nisa.core_barrier(data=Y, cores=(0, 1))
        chk = 512 if H % 512 == 0 else H
        for c0 in range(0, H, chk):
            cw = min(chk, H - c0)
            yb = nl.ndarray((T, cw), dtype=dt, buffer=nl.sbuf)
            if pid == 0 or npg == 1:
                CW._dma_static(dst=yb, src=Y.ap(pattern=[[H, T], [1, cw]], offset=c0))
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, cw]], offset=c0), src=yb)
            else:
                nisa.memset(dst=yb, value=0.0)
                CW._dma_static(dst=Yp.ap(pattern=[[H, T], [1, cw]], offset=T * H + c0), src=yb)
        if npg > 1:
            nisa.core_barrier(data=Yp, cores=(0, 1))

    @nki.jit
    def ar_world_sbuf_kernel(P_out, world: int, cc: int, mode: int, rev: int = 0):
        """Standalone NKI kernel wrapper for multi-rank collective verification (module-level for SDK 2.32 globals)."""
        npg = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
        pid = nl.program_id(axis=0) if npg > 1 else 0
        Yp = nl.ndarray(P_out.shape, dtype=P_out.dtype, buffer=nl.shared_hbm)
        if mode == 1:
            ar_world_sbuf_from_pout(P_out, Yp, world, pid, npg=npg, cc=cc, split_h=1)
        elif mode == 2:
            ar_world_sbuf_from_pout(P_out, Yp, world, pid, npg=npg, cc=cc, split_h=0)
        elif mode == 3:
            ar_world_hbm_from_pout(P_out, Yp, world, pid, npg=npg, cc=cc, fence=0)
        else:
            ar_world_hbm_from_pout(P_out, Yp, world, pid, npg=npg, cc=cc, fence=1)
        return Yp

else:
    ar_world_sbuf_from_pout = ar_world_hbm_from_pout = ar_world_sbuf_kernel = None


REV = zlib.crc32((CW.REV.to_bytes(4, "little") + open(__file__, "rb").read()))
