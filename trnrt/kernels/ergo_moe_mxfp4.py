"""Trn2 (NeuronCore-v3) NKI MXFP4 MoE kernel + packer for Amazon Ergo at TP=64 (Is=64).

Keeps routed expert weights packed U8 (E2M1 nibbles + E8M0 block-32 scales) in HBM and unpacks
them inside SBUF right before TensorE nc_matmul using a 16-entry E2M1 LUT and exact BF16 E8M0
scale lookup via nisa.nc_n_gather + one-hot TensorE scale broadcast.
"""

from __future__ import annotations

import numpy as np
import torch

from ..models.ergo import _E2M1_TABLE, MXFP4_BLOCK

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:  # pragma: no cover - CPU hosts without nki installed
    nki = None
    nisa = None
    nl = None

P = 128
IS_RANK = 64
HALF_IS = 32
E8M0_TABLE = np.array([2.0 ** (i - 127) if i < 255 else np.nan for i in range(256)], dtype=np.float32)


def pack_rank_mxfp4_weights(shard: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Losslessly repack one TP=64 Ergo MoE shard into contiguous NKI SBUF/TensorE uint8 tiles.

    Input (from ErgoMoELayer.shard_weights_tp64):
      - up_proj:       uint8 [E, 64, H//2]
      - up_proj_scale: uint8 [E, 64, H//32]
      - down_proj:     uint8 [E, H, 32]
      - down_proj_scale: uint8 [E, H, 2]

    Output (exact same byte count, zero re-quantization; 2D per expert for .select(0, e) DMA):
      - up_u8: [E, 128, C * 32]  uint8 (low nibble = j in 0..31, high nibble = j+32 in 32..63)
      - up_sc: [E, 4, C * 64]    uint8 (4 scale blocks of 32 along each 128-row H tile)
      - dn_u8: [E, 32, C * 128]  uint8 (low nibble = j in 0..31, high nibble = j+32 in 32..63)
      - dn_sc: [E, 2, C * 128]   uint8 (blk0 scale for j=0..31, blk1 scale for j=32..63)
    """
    up_p = shard["up_proj"].contiguous()
    up_s = shard["up_proj_scale"].contiguous()
    dn_p = shard["down_proj"].contiguous()
    dn_s = shard["down_proj_scale"].contiguous()
    if bool((up_s == 255).any()) or bool((dn_s == 255).any()):
        raise ValueError("OCP MXFP4 E8M0 scale byte 0xFF (NaN) is not allowed in packed weights")

    e_cnt, i_s, half_h = up_p.shape
    h_dim = half_h * 2
    if i_s != IS_RANK or h_dim % P != 0:
        raise ValueError(f"Expected Is={IS_RANK} and H % 128 == 0, got Is={i_s}, H={h_dim}")
    c_tiles = h_dim // P

    up_even = up_p & 0x0F
    up_odd = (up_p >> 4) & 0x0F
    codes_up = torch.empty((e_cnt, i_s, h_dim), dtype=torch.uint8)
    codes_up[:, :, 0::2] = up_even
    codes_up[:, :, 1::2] = up_odd
    # [E, 64, C, 128] -> [E, 128, C, 64] -> pack nibbles -> [E, 128, C * 32]
    codes_up = codes_up.view(e_cnt, i_s, c_tiles, P).permute(0, 3, 2, 1).contiguous()
    up_u8 = (
        (codes_up[:, :, :, :HALF_IS] | (codes_up[:, :, :, HALF_IS:] << 4))
        .reshape(e_cnt, P, c_tiles * HALF_IS)
        .contiguous()
    )
    # up_s [E, 64, H//32] -> [E, 64, C, 4] -> [E, 4, C * 64]
    up_sc = up_s.view(e_cnt, i_s, c_tiles, 4).permute(0, 3, 2, 1).reshape(e_cnt, 4, c_tiles * i_s).contiguous()

    dn_even = dn_p & 0x0F
    dn_odd = (dn_p >> 4) & 0x0F
    codes_dn = torch.empty((e_cnt, h_dim, i_s), dtype=torch.uint8)
    codes_dn[:, :, 0::2] = dn_even
    codes_dn[:, :, 1::2] = dn_odd
    # [E, C, 128, 64] -> [E, 64, C, 128] -> pack nibbles -> [E, 32, C * 128]
    codes_dn = codes_dn.view(e_cnt, c_tiles, P, i_s).permute(0, 3, 1, 2).contiguous()
    dn_u8 = (
        (codes_dn[:, :HALF_IS, :, :] | (codes_dn[:, HALF_IS:, :, :] << 4))
        .reshape(e_cnt, HALF_IS, c_tiles * P)
        .contiguous()
    )
    # dn_s [E, H, 2] -> [E, 2, C, 128] -> [E, 1, 2 * C * 128] so both halves sit at SBUF partition 0.
    dn_sc = dn_s.view(e_cnt, c_tiles, P, 2).permute(0, 3, 1, 2).reshape(e_cnt, 1, 2 * c_tiles * P).contiguous()

    return {"up_u8": up_u8, "up_sc": up_sc, "dn_u8": dn_u8, "dn_sc": dn_sc}


def make_nki_tables() -> dict[str, np.ndarray]:
    """Static lookup, one-hot broadcast, and upper-half shift tables copied once on kernel entry."""
    oh4 = np.zeros((4, P), dtype=np.float32)
    sh32 = np.zeros((IS_RANK, HALF_IS), dtype=np.float32)
    for b in range(4):
        oh4[b, b * MXFP4_BLOCK : (b + 1) * MXFP4_BLOCK] = 1.0
    for j in range(HALF_IS):
        sh32[HALF_IS + j, j] = 1.0
    return {
        "lut_e2m1": np.broadcast_to(_E2M1_TABLE.numpy()[None, :], (P, 16)).copy(),
        "lut_e8m0": np.broadcast_to(E8M0_TABLE[None, :], (P, 256)).copy(),
        "oh4_bf16": oh4,
        "sh32_bf16": sh32,
    }


def prepare_nki_tables(
    device: torch.device | None = None,
    *,
    simulate: bool = False,
) -> dict[str, np.ndarray | torch.Tensor]:
    """Pre-allocate static NKI LUT and one-hot tables once outside traced forward graphs."""
    raw = make_nki_tables()
    if simulate:
        import ml_dtypes

        return {
            "lut_e2m1": raw["lut_e2m1"],
            "lut_e8m0": raw["lut_e8m0"].astype(ml_dtypes.bfloat16),
            "oh4_bf16": raw["oh4_bf16"].astype(ml_dtypes.bfloat16),
            "sh32_bf16": raw["sh32_bf16"].astype(ml_dtypes.bfloat16),
        }
    dev = device if device is not None else torch.device("cpu")
    return {
        "lut_e2m1": torch.from_numpy(raw["lut_e2m1"]).to(dev),
        "lut_e8m0": torch.from_numpy(raw["lut_e8m0"]).to(dtype=torch.bfloat16, device=dev),
        "oh4_bf16": torch.from_numpy(raw["oh4_bf16"]).to(dtype=torch.bfloat16, device=dev),
        "sh32_bf16": torch.from_numpy(raw["sh32_bf16"]).to(dtype=torch.bfloat16, device=dev),
    }


def ergo_moe_mxfp4_torch_ref(
    x_bf16: torch.Tensor,
    idx_i32: torch.Tensor,
    packed: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Exact Torch reference matching ergo_moe_mxfp4_nki output [T, K, H] (BF16 partials)."""
    tokens, top_k = idx_i32.shape
    e_cnt, _, cu_w = packed["up_u8"].shape
    c_tiles = cu_w // HALF_IS
    h_dim = c_tiles * P
    up_u8_v = packed["up_u8"].view(e_cnt, P, c_tiles, HALF_IS)
    up_sc_v = packed["up_sc"].view(e_cnt, 4, c_tiles, IS_RANK)
    dn_u8_v = packed["dn_u8"].view(e_cnt, HALF_IS, c_tiles, P)
    dn_sc_v = packed["dn_sc"].view(e_cnt, 2, c_tiles, P)

    xf = x_bf16.view(tokens, c_tiles, P).float()
    lut2 = _E2M1_TABLE.to(device=x_bf16.device)
    lut8 = torch.from_numpy(E8M0_TABLE).to(device=x_bf16.device)
    out = torch.zeros(tokens, top_k, h_dim, device=x_bf16.device, dtype=torch.bfloat16)

    for t in range(tokens):
        for slot in range(top_k):
            e = int(idx_i32[t, slot].item())
            acc_u = torch.zeros(IS_RANK, dtype=torch.float32, device=x_bf16.device)
            for c in range(c_tiles):
                pu = up_u8_v[e, :, c, :].to(torch.int64)
                su = up_sc_v[e, :, c, :].to(torch.int64)  # [4, 64]
                sc_exp = lut8[su].repeat_interleave(MXFP4_BLOCK, dim=0)  # [128, 64]
                w_lo = lut2[pu & 0x0F] * sc_exp[:, :HALF_IS]
                w_hi = lut2[(pu >> 4) & 0x0F] * sc_exp[:, HALF_IS:]
                wb = torch.cat((w_lo, w_hi), dim=1).to(torch.bfloat16).float()
                acc_u += xf[t, c] @ wb
            act = torch.relu(acc_u).square().to(torch.bfloat16).float()
            for c in range(c_tiles):
                pd = dn_u8_v[e, :, c, :].to(torch.int64)
                sd = dn_sc_v[e, :, c, :].to(torch.int64)  # [2, 128]
                sc0 = lut8[sd[0:1]].expand(HALF_IS, P)
                sc1 = lut8[sd[1:2]].expand(HALF_IS, P)
                wd0 = (lut2[pd & 0x0F] * sc0).to(torch.bfloat16).float()
                wd1 = (lut2[(pd >> 4) & 0x0F] * sc1).to(torch.bfloat16).float()
                wd = torch.cat((wd0, wd1), dim=0)  # [64, 128]
                out[t, slot, c * P : (c + 1) * P] = (act @ wd).to(torch.bfloat16)
    return out


if nki is not None:

    @nki.jit
    def ergo_moe_mxfp4_kernel(
        x_ct,  # bf16 [128, C * T]
        idx_i32,  # int32 [T, K]
        up_u8,  # uint8 [E, 128, C * 32]
        up_sc,  # uint8 [E, 4, C * 64]
        dn_u8,  # uint8 [E, 32, C * 128]
        dn_sc,  # uint8 [E, 1, 2 * C * 128]
        lut_e2m1,  # float32 [128, 16]
        lut_e8m0,  # bf16 [128, 256]
        oh4_bf16,  # bf16 [4, 128]
        sh32_bf16,  # bf16 [64, 32]
        rev: int = 0,
    ):
        """Compute TP=64 routed MoE down-projection partials [N_pairs, 128, C] from packed U8 MXFP4 weights.

        Each program owns disjoint token/expert pairs and stores one contiguous tile per pair.
        """
        tokens = idx_i32.shape[0]
        top_k = idx_i32.shape[1]
        c_tiles = x_ct.shape[1] // tokens
        n_pairs = tokens * top_k

        out_hbm = nl.ndarray((n_pairs, P, c_tiles), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        l2_sb = nl.ndarray((P, 16), dtype=nl.float32, buffer=nl.sbuf)
        l8_sb = nl.ndarray((P, 256), dtype=nl.bfloat16, buffer=nl.sbuf)
        oh4_sb = nl.ndarray((4, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        sh32_sb = nl.ndarray((IS_RANK, HALF_IS), dtype=nl.bfloat16, buffer=nl.sbuf)
        ones_1x32 = nl.ndarray((1, HALF_IS), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=l2_sb, src=lut_e2m1)
        nisa.dma_copy(dst=l8_sb, src=lut_e8m0)
        nisa.dma_copy(dst=oh4_sb, src=oh4_bf16)
        nisa.dma_copy(dst=sh32_sb, src=sh32_bf16)
        nisa.memset(dst=ones_1x32, value=1.0)

        x_sb = nl.ndarray((P, c_tiles * tokens), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x_ct)

        e_sb = nl.ndarray((1, n_pairs), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=idx_i32.reshape((1, n_pairs)))

        pu_all = nl.ndarray((P, c_tiles * HALF_IS), dtype=nl.uint8, buffer=nl.sbuf)
        su_all = nl.ndarray((4, c_tiles * IS_RANK), dtype=nl.uint8, buffer=nl.sbuf)
        pd_all = nl.ndarray((HALF_IS, c_tiles * P), dtype=nl.uint8, buffer=nl.sbuf)
        sd_all = nl.ndarray((1, 2 * c_tiles * P), dtype=nl.uint8, buffer=nl.sbuf)

        pi = nl.ndarray((P, HALF_IS), dtype=nl.uint32, buffer=nl.sbuf)
        lo = nl.ndarray((P, HALF_IS), dtype=nl.uint32, buffer=nl.sbuf)
        hi = nl.ndarray((P, HALF_IS), dtype=nl.uint32, buffer=nl.sbuf)
        vl = nl.ndarray((P, HALF_IS), dtype=nl.float32, buffer=nl.sbuf)
        vh = nl.ndarray((P, HALF_IS), dtype=nl.float32, buffer=nl.sbuf)
        sui = nl.ndarray((4, IS_RANK), dtype=nl.uint32, buffer=nl.sbuf)
        suf_f = nl.ndarray((4, IS_RANK), dtype=nl.bfloat16, buffer=nl.sbuf)
        sc_p = nl.ndarray((P, IS_RANK), dtype=nl.float32, buffer=nl.psum)
        sc_sb = nl.ndarray((P, IS_RANK), dtype=nl.float32, buffer=nl.sbuf)
        sl_f = nl.ndarray((P, HALF_IS), dtype=nl.float32, buffer=nl.sbuf)
        sh_f = nl.ndarray((P, HALF_IS), dtype=nl.float32, buffer=nl.sbuf)
        wb = nl.ndarray((P, IS_RANK), dtype=nl.bfloat16, buffer=nl.sbuf)

        acc_up = nl.ndarray((IS_RANK, 1), dtype=nl.float32, buffer=nl.psum)
        up_tile_sb = nl.ndarray((IS_RANK, 1), dtype=nl.float32, buffer=nl.sbuf)
        acc_sb = nl.ndarray((IS_RANK, 1), dtype=nl.float32, buffer=nl.sbuf)
        relu_sb = nl.ndarray((IS_RANK, 1), dtype=nl.float32, buffer=nl.sbuf)
        sq_f = nl.ndarray((IS_RANK, 1), dtype=nl.float32, buffer=nl.sbuf)
        sq_sb = nl.ndarray((IS_RANK, 1), dtype=nl.bfloat16, buffer=nl.sbuf)

        pdi = nl.ndarray((HALF_IS, P), dtype=nl.uint32, buffer=nl.sbuf)
        dlo = nl.ndarray((HALF_IS, P), dtype=nl.uint32, buffer=nl.sbuf)
        dhi = nl.ndarray((HALF_IS, P), dtype=nl.uint32, buffer=nl.sbuf)
        vdl = nl.ndarray((HALF_IS, P), dtype=nl.float32, buffer=nl.sbuf)
        vdh = nl.ndarray((HALF_IS, P), dtype=nl.float32, buffer=nl.sbuf)
        sdi = nl.ndarray((1, P), dtype=nl.uint32, buffer=nl.sbuf)
        sdf = nl.ndarray((1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        sd_p = nl.ndarray((HALF_IS, P), dtype=nl.float32, buffer=nl.psum)
        sd_exp = nl.ndarray((HALF_IS, P), dtype=nl.float32, buffer=nl.sbuf)
        sd0 = nl.ndarray((HALF_IS, P), dtype=nl.float32, buffer=nl.sbuf)
        sd1 = nl.ndarray((HALF_IS, P), dtype=nl.float32, buffer=nl.sbuf)
        sd0_bf = nl.ndarray((HALF_IS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        sd1_bf = nl.ndarray((HALF_IS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        sq1_p = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.psum)
        sq1_sb = nl.ndarray((HALF_IS, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        dn_p = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        out_pair_sb = nl.ndarray((P, c_tiles), dtype=nl.bfloat16, buffer=nl.sbuf)

        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() else (1, 0)
        for pair in range(pid, n_pairs, npg):
            t_idx = pair // top_k
            e = e_sb.ap(pattern=[[n_pairs, 1], [1, 1]], offset=pair)
            nisa.dma_copy(dst=pu_all, src=up_u8.select(0, e))
            nisa.dma_copy(dst=su_all, src=up_sc.select(0, e))
            nisa.dma_copy(dst=pd_all, src=dn_u8.select(0, e))
            nisa.dma_copy(dst=sd_all, src=dn_sc.select(0, e))

            nisa.memset(dst=acc_sb, value=0.0)
            for c in range(c_tiles):
                nisa.tensor_copy(dst=pi, src=pu_all[:, c * HALF_IS : (c + 1) * HALF_IS], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=lo, data=pi, op0=nl.bitwise_and, operand0=0xF, engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=hi, data=pi, op0=nl.right_shift, operand0=4, engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=vl, data=l2_sb, indices=lo)
                nisa.nc_n_gather(dst=vh, data=l2_sb, indices=hi)
                nisa.tensor_copy(dst=sui, src=su_all[:, c * IS_RANK : (c + 1) * IS_RANK], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=suf_f, data=l8_sb[:4, :], indices=sui)
                nisa.nc_matmul(dst=sc_p, stationary=oh4_sb, moving=suf_f, accumulate=False)
                nisa.tensor_copy(dst=sc_sb, src=sc_p)
                nisa.tensor_tensor(dst=sl_f, data1=vl, data2=sc_sb[:, :HALF_IS], op=nl.multiply)
                nisa.tensor_tensor(dst=sh_f, data1=vh, data2=sc_sb[:, HALF_IS:], op=nl.multiply)
                nisa.tensor_copy(dst=wb[:, :HALF_IS], src=sl_f)
                nisa.tensor_copy(dst=wb[:, HALF_IS:], src=sh_f)
                xc_col = c * tokens + t_idx
                nisa.nc_matmul(dst=acc_up, stationary=wb, moving=x_sb[:, xc_col : xc_col + 1], accumulate=False)
                nisa.tensor_copy(dst=up_tile_sb, src=acc_up)
                nisa.tensor_tensor(dst=acc_sb, data1=acc_sb, data2=up_tile_sb, op=nl.add)

            nisa.activation(dst=relu_sb, op=nl.relu, data=acc_sb)
            nisa.tensor_tensor(dst=sq_f, data1=relu_sb, data2=relu_sb, op=nl.multiply)
            nisa.tensor_copy(dst=sq_sb, src=sq_f)
            # Extract sq_sb[32:64, 0:1] at SBUF partition offset 0 so down_proj splits cleanly across 2 PSUM passes.
            nisa.nc_matmul(dst=sq1_p, stationary=sh32_sb, moving=sq_sb, accumulate=False)
            nisa.tensor_copy(dst=sq1_sb, src=sq1_p)

            for c in range(c_tiles):
                nisa.tensor_copy(dst=pdi, src=pd_all[:, c * P : (c + 1) * P], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=dlo, data=pdi, op0=nl.bitwise_and, operand0=0xF, engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=dhi, data=pdi, op0=nl.right_shift, operand0=4, engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=vdl, data=l2_sb[:HALF_IS, :], indices=dlo)
                nisa.nc_n_gather(dst=vdh, data=l2_sb[:HALF_IS, :], indices=dhi)

                nisa.tensor_copy(dst=sdi, src=sd_all[:, c * P : (c + 1) * P], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=sdf, data=l8_sb[:1, :], indices=sdi)
                nisa.nc_matmul(dst=sd_p, stationary=ones_1x32, moving=sdf, accumulate=False)
                nisa.tensor_copy(dst=sd_exp, src=sd_p)
                nisa.tensor_tensor(dst=sd0, data1=vdl, data2=sd_exp, op=nl.multiply)
                nisa.tensor_copy(dst=sd0_bf, src=sd0)

                b1_off = c_tiles * P + c * P
                nisa.tensor_copy(dst=sdi, src=sd_all[:, b1_off : b1_off + P], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=sdf, data=l8_sb[:1, :], indices=sdi)
                nisa.nc_matmul(dst=sd_p, stationary=ones_1x32, moving=sdf, accumulate=False)
                nisa.tensor_copy(dst=sd_exp, src=sd_p)
                nisa.tensor_tensor(dst=sd1, data1=vdh, data2=sd_exp, op=nl.multiply)
                nisa.tensor_copy(dst=sd1_bf, src=sd1)

                nisa.nc_matmul(dst=dn_p, stationary=sd0_bf, moving=sq_sb[:HALF_IS, :], accumulate=False)
                nisa.nc_matmul(dst=dn_p, stationary=sd1_bf, moving=sq1_sb, accumulate=True)
                nisa.tensor_copy(dst=out_pair_sb[:, c : c + 1], src=dn_p)

            nisa.dma_copy(dst=out_hbm[pair, :, :], src=out_pair_sb)

        return out_hbm

else:
    ergo_moe_mxfp4_kernel = None


def run_ergo_moe_mxfp4(
    x_bf16: torch.Tensor,
    idx_i32: torch.Tensor,
    packed: dict[str, torch.Tensor],
    *,
    simulate: bool = False,
    tables: dict[str, np.ndarray | torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute one TP=64 Ergo MXFP4 MoE rank pass (NKI simulation or Neuron device)."""
    tokens, top_k = idx_i32.shape
    c_tiles = packed["up_u8"].shape[2] // HALF_IS
    h_dim = c_tiles * P
    x_ct = (
        x_bf16.detach().view(tokens, c_tiles, P).permute(2, 1, 0).reshape(P, c_tiles * tokens).contiguous()
    )  # [128, C * T]

    if nki is None:
        raise RuntimeError(
            "nki package is required for run_ergo_moe_mxfp4; refusing silent fallback to torch reference"
        )

    tbl = tables if tables is not None else prepare_nki_tables(x_bf16.device, simulate=simulate)
    if simulate:
        import ml_dtypes

        args = (
            x_ct.float().numpy().astype(ml_dtypes.bfloat16),
            idx_i32.detach().to(torch.int32).numpy(),
            packed["up_u8"].detach().numpy(),
            packed["up_sc"].detach().numpy(),
            packed["dn_u8"].detach().numpy(),
            packed["dn_sc"].detach().numpy(),
            tbl["lut_e2m1"],
            tbl["lut_e8m0"],
            tbl["oh4_bf16"],
            tbl["sh32_bf16"],
        )
        raw = nki.simulate(ergo_moe_mxfp4_kernel)(*args)
        out = torch.from_numpy(raw.astype(np.float32)).to(torch.bfloat16)
        return out.permute(0, 2, 1).contiguous().view(tokens, top_k, h_dim)

    args = (
        x_ct,
        idx_i32.to(torch.int32),
        packed["up_u8"],
        packed["up_sc"],
        packed["dn_u8"],
        packed["dn_sc"],
        tbl["lut_e2m1"],
        tbl["lut_e8m0"],
        tbl["oh4_bf16"],
        tbl["sh32_bf16"],
    )
    out = ergo_moe_mxfp4_kernel(*args)
    return out.permute(0, 2, 1).contiguous().view(tokens, top_k, h_dim)
