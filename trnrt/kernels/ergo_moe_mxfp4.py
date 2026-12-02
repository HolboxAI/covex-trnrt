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
E4M3_MAX = 240.0
V2_GROUP_DEFAULT = 2
V2_RING_DEFAULT = 5


def _decode_e2m1_pair(packed: torch.Tensor) -> torch.Tensor:
    """Decode uint8 packed MXFP4 pairs [..., K//2] into float32 [..., K] values."""
    lut = _E2M1_TABLE.to(device=packed.device)
    p_int = packed.to(torch.int64)
    out = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=torch.float32, device=packed.device)
    out[..., 0::2] = lut[p_int & 0x0F]
    out[..., 1::2] = lut[(p_int >> 4) & 0x0F]
    return out


def _rebase_e2m1_to_fp8(w_f32: torch.Tensor, k_exp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Re-base block-32 E2M1 weights onto one power-of-two tile scale K for float8_e4m3fn."""
    wf = w_f32.float()
    a = wf.abs()
    nz = a > 0.0
    big = a.amax(dim=-1)
    iv = torch.round(a * 512.0).to(torch.int64)
    low = torch.where(nz, torch.log2((iv & -iv).clamp(min=1).double()).to(torch.int64) - 9, 10**6)
    lsb = low.amin(dim=-1)

    has = nz.any(dim=-1)
    neg = -(10**6)
    up = torch.where(
        has,
        k_exp + torch.ceil(torch.log2(big.double().clamp(min=1e-30) / E4M3_MAX)).to(torch.int64),
        neg,
    )
    lo = up.amax(dim=-1)
    hi = torch.where(has, k_exp + lsb + 9, 10**6).amin(dim=-1)

    exact_mask = (lo <= hi) | (~has.any(dim=-1))
    k_tile = torch.where(
        lo <= hi,
        torch.maximum(torch.minimum(torch.where(has, k_exp, neg).amax(dim=-1), hi), lo),
        lo,
    )
    k_tile = torch.where(has.any(dim=-1), k_tile, k_exp.amax(dim=-1))
    sh = (k_exp - k_tile.unsqueeze(-1)).clamp(-200, 200)
    out_fp8 = (wf * torch.exp2(sh.double()).unsqueeze(-1).float()).to(torch.float8_e4m3fn)
    return out_fp8, k_tile, int(exact_mask.sum().item()), int(k_tile.numel())


def pack_rank_mxfp4_weights_v2(
    shard: dict[str, torch.Tensor],
    *,
    return_stats: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack one TP=64 Ergo MoE shard into the v2 contiguous FP8-rebased 2D-per-expert blob [E, 128, F].

    Blob layout per expert (F = H + 4 * C, where C = H // 128, C2 = C // 2):
      - [0, H//2):        up_proj FP8 [128, C * 64] (contracting H on 128 partitions, 64 rows inner)
      - [H//2, H):        down_proj FP8 [128, C2 * 128] (partitions 0..63 = h<H//2, 64..127 = h>=H//2)
      - [H, H + 2*C):     up_proj BF16 tile scales padded to [128, C] (rows 0..63 populated)
      - [H + 2*C, F):     down_proj BF16 tile scales [128, C] (col 2*c2 + half for h = half*H//2 + c2*128 + p)
    """
    up_p = shard["up_proj"].contiguous()
    up_s = shard["up_proj_scale"].contiguous()
    dn_p = shard["down_proj"].contiguous()
    dn_s = shard["down_proj_scale"].contiguous()
    if bool((up_s == 255).any()) or bool((dn_s == 255).any()):
        raise ValueError("OCP MXFP4 E8M0 scale byte 0xFF (NaN) is not allowed in packed weights")

    e_cnt, i_s, half_h = up_p.shape
    h_dim = half_h * 2
    if i_s != IS_RANK or h_dim % (2 * P) != 0:
        raise ValueError(f"Expected Is={IS_RANK} and H % 256 == 0, got Is={i_s}, H={h_dim}")
    c_tiles = h_dim // P
    c2_tiles = c_tiles // 2

    up_f32 = _decode_e2m1_pair(up_p).view(e_cnt, i_s, c_tiles, 4, MXFP4_BLOCK)
    k_up = up_s.to(torch.int64).view(e_cnt, i_s, c_tiles, 4) - 127
    wu_fp8, ku_tile, up_exact, up_total = _rebase_e2m1_to_fp8(up_f32, k_up)
    wu_fp8 = wu_fp8.reshape(e_cnt, i_s, c_tiles, P)
    su_bf16 = torch.exp2(ku_tile.double()).to(torch.bfloat16)

    dn_f32 = _decode_e2m1_pair(dn_p).view(e_cnt, h_dim, 2, MXFP4_BLOCK)
    k_dn = dn_s.to(torch.int64).view(e_cnt, h_dim, 2) - 127
    wd_fp8, kd_tile, dn_exact, dn_total = _rebase_e2m1_to_fp8(dn_f32, k_dn)
    wd_fp8 = wd_fp8.reshape(e_cnt, h_dim, i_s)
    sd_bf16 = torch.exp2(kd_tile.double()).to(torch.bfloat16)

    wu_blob = wu_fp8.permute(0, 3, 2, 1).reshape(e_cnt, P, h_dim // 2).contiguous().view(torch.uint8)
    wd_blob = (
        wd_fp8.view(e_cnt, 2, h_dim // 2, i_s)
        .permute(0, 1, 3, 2)
        .reshape(e_cnt, P, h_dim // 2)
        .contiguous()
        .view(torch.uint8)
    )
    su_pad = torch.zeros((e_cnt, P, c_tiles), dtype=torch.bfloat16, device=up_p.device)
    su_pad[:, :i_s, :] = su_bf16
    su_blob = su_pad.contiguous().view(torch.uint8)
    sd_blob = (
        sd_bf16.view(e_cnt, 2, c2_tiles, P)
        .permute(0, 3, 2, 1)
        .reshape(e_cnt, P, c_tiles)
        .contiguous()
        .view(torch.uint8)
    )
    blob_u8 = torch.cat((wu_blob, wd_blob, su_blob, sd_blob), dim=-1).contiguous()
    if return_stats:
        return {
            "blob_u8": blob_u8,
            "exact_tiles": torch.tensor([up_exact + dn_exact, up_total + dn_total], dtype=torch.int64),
        }
    return {"blob_u8": blob_u8}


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

    @nki.jit
    def ergo_moe_mxfp4_v2_kernel(
        x_tc,  # bf16 [128, T, C]
        idx_i32,  # int32 [T, K]
        blob_u8,  # uint8 [E, 128, F]
        group: int = V2_GROUP_DEFAULT,
        ring: int = V2_RING_DEFAULT,
        gather_hw: int = 1,
        rev: int = 0,
    ):
        """Compute TP=64 routed MoE down-projection partials [N_pairs, 128, C] using FP8-rebased blobs.

        Uses a skewed 5-slot SBUF DMA prefetch ring, hardware DGE (dge_mode.hwdge), grouped pairs (Q=2),
        and all 128 TensorE/VectorE partitions active on both halves of H for down_proj.
        """
        _, tokens, c_tiles = x_tc.shape
        top_k = idx_i32.shape[1]
        n_pairs = tokens * top_k
        h_dim = c_tiles * P
        c2_tiles = c_tiles // 2
        frame_bytes = blob_u8.shape[2]
        o_dn = h_dim // 2
        o_su = h_dim
        o_sd = h_dim + 2 * c_tiles

        q_sz = group
        nq = (n_pairs + q_sz - 1) // q_sz
        n_pad = nq * q_sz
        nr = ring
        pd = nr - 2

        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        out_hbm = nl.ndarray((n_pairs, P, c_tiles), dtype=bf16, buffer=nl.shared_hbm)

        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() else (1, 0)
        split = npg == 2 and nq >= 2
        q_lo, q_hi = (0, nq) if not split else ((0, (nq + 1) // 2) if pid == 0 else ((nq + 1) // 2, nq))
        n_local = q_hi - q_lo

        x_sb = nl.ndarray((P, tokens, c_tiles), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x_tc)
        e_sb = nl.ndarray((1, n_pad), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=e_sb, value=0)
        nisa.dma_copy(dst=e_sb[:, 0:n_pairs], src=idx_i32.reshape((1, n_pairs)))

        # Constant masks built directly inside SBUF (partition offset 0 for every operand).
        ipi = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=ipi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        ip = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ip, src=ipi)
        mh = nl.ndarray((P, 2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mh[:, 0:1], data=ip, op0=nl.less, operand0=64.0)
        nisa.tensor_scalar(dst=mh[:, 1:2], data=ip, op0=nl.greater_equal, operand0=64.0)

        row64_i = nl.ndarray((IS_RANK, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=row64_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        row64 = nl.ndarray((IS_RANK, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row64, src=row64_i)
        col64_i = nl.ndarray((IS_RANK, P), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=col64_i, pattern=[[1, P]], offset=0, channel_multiplier=0)
        dd64 = nl.ndarray((IS_RANK, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=dd64, src=col64_i)
        nisa.tensor_scalar(dst=dd64, data=dd64, op0=nl.subtract, operand0=row64)
        d0 = nl.ndarray((IS_RANK, P), dtype=bf16, buffer=nl.sbuf)
        d1 = nl.ndarray((IS_RANK, P), dtype=bf16, buffer=nl.sbuf)
        dup64 = nl.ndarray((IS_RANK, P), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=d0, data=dd64, op0=nl.equal, operand0=0.0)
        nisa.tensor_scalar(dst=d1, data=dd64, op0=nl.equal, operand0=64.0)
        nisa.tensor_tensor(dst=dup64, data1=d0, data2=d1, op=nl.add)

        bufs = (
            nl.ndarray((P, q_sz, frame_bytes), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, frame_bytes), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, frame_bytes), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, frame_bytes), dtype=nl.uint8, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, frame_bytes), dtype=nl.uint8, buffer=nl.sbuf),
        )[:nr]
        sg_r = (
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
        )
        sd_r = (
            nl.ndarray((P, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
        )
        q_r = (
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.sbuf),
        )
        g_r = (
            nl.ndarray((IS_RANK, q_sz), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz), dtype=f32, buffer=nl.sbuf),
        )
        rel_r = (
            nl.ndarray((IS_RANK, q_sz), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz), dtype=f32, buffer=nl.sbuf),
        )
        act_r = (
            nl.ndarray((IS_RANK, q_sz), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((IS_RANK, q_sz), dtype=bf16, buffer=nl.sbuf),
        )
        adup_r = (
            nl.ndarray((P, q_sz), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((P, q_sz), dtype=f32, buffer=nl.sbuf),
            nl.ndarray((P, q_sz), dtype=f32, buffer=nl.sbuf),
        )
        a2_r = (
            nl.ndarray((P, q_sz, 2), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, 2), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, 2), dtype=bf16, buffer=nl.sbuf),
        )
        y_r = (
            nl.ndarray((P, q_sz, c_tiles), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, c_tiles), dtype=bf16, buffer=nl.sbuf),
            nl.ndarray((P, q_sz, c_tiles), dtype=bf16, buffer=nl.sbuf),
        )

        pu_r = (
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.psum),
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.psum),
            nl.ndarray((IS_RANK, q_sz, c_tiles), dtype=f32, buffer=nl.psum),
        )
        pdup_r = (
            nl.ndarray((P, q_sz), dtype=f32, buffer=nl.psum),
            nl.ndarray((P, q_sz), dtype=f32, buffer=nl.psum),
            nl.ndarray((P, q_sz), dtype=f32, buffer=nl.psum),
        )
        pd_r = (
            nl.ndarray((P, q_sz, c2_tiles, 2), dtype=f32, buffer=nl.psum),
            nl.ndarray((P, q_sz, c2_tiles, 2), dtype=f32, buffer=nl.psum),
            nl.ndarray((P, q_sz, c2_tiles, 2), dtype=f32, buffer=nl.psum),
        )

        for it in range(-pd, n_local + 1):
            gl = it + pd
            if 0 <= gl < n_local:
                bq = bufs[gl % nr]
                for s in range(q_sz):
                    e = e_sb.ap(pattern=[[n_pad, 1], [1, 1]], offset=(q_lo + gl) * q_sz + s)
                    if gather_hw:
                        nisa.dma_copy(
                            dst=bq[:, s, :],
                            src=blob_u8.ap(
                                pattern=[[frame_bytes, P], [1, frame_bytes]],
                                offset=0,
                                scalar_offset=e,
                                indirect_dim=0,
                            ),
                            dge_mode=nisa.dge_mode.hwdge,
                        )
                    else:
                        nisa.dma_copy(dst=bq[:, s, :], src=blob_u8.select(0, e))

            if 0 <= it < n_local:
                gq = it
                slot3 = gq % 3
                bq = bufs[gq % nr]
                pu = pu_r[slot3]
                for s in range(q_sz):
                    u = (q_lo + gq) * q_sz + s
                    t_idx = min(tokens - 1, u // top_k)
                    wu = bq[:, s, 0:o_dn].view(nl.float8_e4m3)
                    for c in range(c_tiles):
                        nisa.nc_matmul(
                            dst=pu[:, s, c : c + 1],
                            stationary=wu[:, c * IS_RANK : (c + 1) * IS_RANK],
                            moving=x_sb[:, t_idx, c : c + 1],
                            accumulate=False,
                        )
                nisa.activation(dst=sg_r[slot3], op=nl.copy, data=bq[0:IS_RANK, :, o_su:o_sd].view(bf16))
                nisa.activation(dst=sd_r[slot3], op=nl.copy, data=bq[:, :, o_sd:frame_bytes].view(bf16))
                nisa.tensor_tensor(dst=q_r[slot3], data1=pu, data2=sg_r[slot3], op=nl.multiply)
                nisa.tensor_reduce(dst=g_r[slot3], op=nl.add, data=q_r[slot3], axis=2)
                nisa.activation(dst=rel_r[slot3], op=nl.relu, data=g_r[slot3])
                nisa.tensor_tensor(dst=act_r[slot3], data1=rel_r[slot3], data2=rel_r[slot3], op=nl.multiply)

            if 1 <= it <= n_local:
                gq = it - 1
                slot3 = gq % 3
                nisa.nc_matmul(dst=pdup_r[slot3], stationary=dup64, moving=act_r[slot3], accumulate=False)
                nisa.tensor_copy(dst=adup_r[slot3], src=pdup_r[slot3])
                nisa.tensor_tensor(
                    dst=a2_r[slot3],
                    data1=adup_r[slot3].expand_dim(2).broadcast(2, 2),
                    data2=mh.expand_dim(1).broadcast(1, q_sz),
                    op=nl.multiply,
                )
                bq = bufs[gq % nr]
                pd_psum = pd_r[slot3]
                for s in range(q_sz):
                    wd = bq[:, s, o_dn:o_su].view(nl.float8_e4m3)
                    for c2 in range(c2_tiles):
                        nisa.nc_matmul(
                            dst=pd_psum[:, s, c2, :],
                            stationary=wd[:, c2 * P : (c2 + 1) * P],
                            moving=a2_r[slot3][:, s, :],
                            accumulate=False,
                        )
                nisa.tensor_tensor(
                    dst=y_r[slot3],
                    data1=pd_psum.flatten_dims(2, 3),
                    data2=sd_r[slot3],
                    op=nl.multiply,
                )
                for s in range(q_sz):
                    u = (q_lo + gq) * q_sz + s
                    if (split or pid == 0) and u < n_pairs:
                        nisa.dma_copy(dst=out_hbm[u, :, :], src=y_r[slot3][:, s, :])

        if npg > 1:
            nisa.core_barrier(data=out_hbm, cores=(0, 1))
        return out_hbm

else:
    ergo_moe_mxfp4_kernel = None
    ergo_moe_mxfp4_v2_kernel = None


def from_v2_partials(out_n: torch.Tensor, tokens: int, top_k: int) -> torch.Tensor:
    """Convert v2 kernel output [N, 128, C] (col 2*c2 + half) into [T, K, H] BF16 partials."""
    n_pairs, _, c_tiles = out_n.shape
    c2_tiles = c_tiles // 2
    h_dim = c_tiles * P
    if n_pairs != tokens * top_k:
        raise ValueError(f"Expected {tokens * top_k} pairs, got {n_pairs}")
    return out_n.view(tokens, top_k, P, c2_tiles, 2).permute(0, 1, 4, 3, 2).reshape(tokens, top_k, h_dim).contiguous()


def _h_dim_from_frame_bytes(frame_bytes: int) -> int:
    """Recover H from per-expert v2 blob width F = H + 4 * (H // 128) = 33 * H // 32."""
    if (frame_bytes * 32) % 33 != 0:
        raise ValueError(f"Unexpected v2 blob frame width F={frame_bytes}")
    h_dim = (frame_bytes * 32) // 33
    if h_dim % (2 * P) != 0:
        raise ValueError(f"Expected H % 256 == 0 from v2 blob frame width F={frame_bytes}, got H={h_dim}")
    return h_dim


def ergo_moe_mxfp4_v2_torch_ref(
    x_bf16: torch.Tensor,
    idx_i32: torch.Tensor,
    blob_u8: torch.Tensor,
) -> torch.Tensor:
    """Exact Torch reference matching ergo_moe_mxfp4_v2_kernel arithmetic [T, K, H]."""
    tokens, top_k = idx_i32.shape
    e_cnt, _, frame_bytes = blob_u8.shape
    h_dim = _h_dim_from_frame_bytes(frame_bytes)
    c_tiles = h_dim // P
    c2_tiles = c_tiles // 2
    o_dn = h_dim // 2
    o_su = h_dim
    o_sd = h_dim + 2 * c_tiles

    wu = blob_u8[:, :, 0:o_dn].view(torch.float8_e4m3fn).view(e_cnt, P, c_tiles, IS_RANK)
    wd = blob_u8[:, :, o_dn:o_su].view(torch.float8_e4m3fn).view(e_cnt, 2, IS_RANK, h_dim // 2)
    su = blob_u8[:, 0:IS_RANK, o_su:o_sd].view(torch.bfloat16)  # [E, 64, C]
    sd = blob_u8[:, :, o_sd:frame_bytes].view(torch.bfloat16)  # [E, 128, C]

    xf = x_bf16.view(tokens, c_tiles, P).float()
    out = torch.zeros((tokens, top_k, h_dim), device=x_bf16.device, dtype=torch.bfloat16)
    for t in range(tokens):
        for slot in range(top_k):
            e = int(idx_i32[t, slot].item())
            acc_u = torch.zeros(IS_RANK, dtype=torch.float32, device=x_bf16.device)
            for c in range(c_tiles):
                part = xf[t, c] @ wu[e, :, c, :].float()  # [64]
                acc_u += part * su[e, :, c].float()
            act = torch.relu(acc_u).square().to(torch.bfloat16).float()  # [64]
            for half in range(2):
                w_half = wd[e, half].float()  # [64, H//2]
                y_half = act @ w_half  # [H//2]
                for c2 in range(c2_tiles):
                    col = c2 * 2 + half
                    y_tile = y_half[c2 * P : (c2 + 1) * P] * sd[e, :, col].float()
                    h0 = half * (h_dim // 2) + c2 * P
                    out[t, slot, h0 : h0 + P] = y_tile.to(torch.bfloat16)
    return out


def run_ergo_moe_mxfp4_v2(
    x_bf16: torch.Tensor,
    idx_i32: torch.Tensor,
    packed_v2: dict[str, torch.Tensor],
    *,
    simulate: bool = False,
    group: int | None = None,
    ring: int = V2_RING_DEFAULT,
    gather_hw: int = 1,
) -> torch.Tensor:
    """Execute one TP=64 Ergo v2 FP8-rebased skewed-ring MoE rank pass."""
    tokens, top_k = idx_i32.shape
    blob_u8 = packed_v2["blob_u8"]
    frame_bytes = blob_u8.shape[2]
    h_dim = _h_dim_from_frame_bytes(frame_bytes)
    c_tiles = h_dim // P
    x_tc = x_bf16.detach().view(tokens, c_tiles, P).permute(2, 0, 1).contiguous()
    q_sz = group if group is not None else (V2_GROUP_DEFAULT if tokens * top_k >= 4 else 1)

    if nki is None:
        raise RuntimeError(
            "nki package is required for run_ergo_moe_mxfp4_v2; refusing silent fallback to torch reference"
        )

    if simulate:
        import ml_dtypes

        raw = nki.simulate(ergo_moe_mxfp4_v2_kernel)(
            x_tc.float().numpy().astype(ml_dtypes.bfloat16),
            idx_i32.detach().to(torch.int32).numpy(),
            blob_u8.detach().numpy(),
            q_sz,
            ring,
            gather_hw,
        )
        out = torch.from_numpy(raw.astype(np.float32)).to(torch.bfloat16)
        return from_v2_partials(out, tokens, top_k)

    out = ergo_moe_mxfp4_v2_kernel(
        x_tc,
        idx_i32.to(torch.int32),
        blob_u8,
        group=q_sz,
        ring=ring,
        gather_hw=gather_hw,
    )
    return from_v2_partials(out, tokens, top_k)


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
