"""Expert-parallel routed MoE: each tensor-parallel rank holds WHOLE experts (E / tp of them, every one of their
intermediate rows) instead of a 1 / tp slice of every expert, and computes only the (token, expert) pairs routed to
its own experts, as one NKI kernel for trn2. Opt-in: nothing imports this module by default, and the kernels have not
been run on a device yet (check_moe_ep.py in tools/ compares them with emulate() on a NeuronCore).

Why it exists: kernels/moe_dedupe.py needs 2 x moe_intermediate / tp = 128 gate and up rows per rank, which a model
with a small expert width (2048) at tp=64 does not give (64). Whole experts keep every matmul at full width.

Why no all-to-all: at the MoE input every rank already holds every row of the batch, and the block's output is summed
over the ranks anyway (the shared experts stay tensor-parallel). So a rank's routed output is the sum over ITS
experts' pairs, zero for every other pair, and the block's existing all-reduce adds the ranks' outputs.

Layout (pack(), per local expert e, from whole experts as the loader holds them: w_gu [El, 2 I, H] fp8 with the gate
rows first, fp32 scales [El, 2 I, H / 128] per (row, 128 input columns); w_down [El, I, H] fp8 stored input
dimension first, fp32 scales [El, I / 128, H] per (128 input rows, output column)):
  gu  uint8 [El, 128 p, M, 2, CT, 128 i]: gu[e, p, m, g, c, i] = w_gu[e, g I + m 128 + i, c 128 + p], the stationary
      [h, i] tiles of I-chunk m (M = I / 128 chunks), gate (g 0) and up (g 1), h-tile c (CT = H / 128 of them);
  dn  uint8 [El, 128 p, M, H]: dn[e, p, m, h] = w_down[e, m 128 + p, h], the moving [i, h] rows of I-chunk m;
  dsg fp32 [El, 2, M, 128 i, CT]: the gate_up scales with the intermediate row on the partitions, as stored;
  dsd fp32 [El, 128, CT, M]: dsd[e, h % 128, h // 128, m], the down scales with the output column on the partitions;
  tsg fp32 [El, M, 2, CT], tsd fp32 [El, M, CT]: ONE scale per kernel tile, present when the scales are constant
      over each 128 x 128 block (a block-scaled checkpoint whose experts were fitted per block): gate_up tile
      (m, g, c) and the down tile of I-chunk m and output columns b 128 .. b 128 + 127;
  sgu bf16 [El, M, 2, CT / 4, 3, 512], sdn bf16 [El, H / 512, M, 3, 512]: only without tile scales, the per-row
      scales as three bf16 parts hi + mid + lo that add up to the fp32 value exactly (split3), one 512-column row of
      scales per part triple.
The kernel dequantizes a [128, 128] tile with one per-partition scalar when it has tile scales; otherwise each
512-column scale row is broadcast to the 128 partitions by a matmul with a 0/1 stationary (the three parts summed
exactly in PSUM) and the vector engine multiplies the fp8 tile by it.

Two kernels, chosen by the row count (moe_ep()):
- moe_ep_kernel, for more than 128 rows, dequantize-first. A PASS is one local expert over up to LW lanes (rows of
  its pairs): the x rows are gathered by token id and transposed on the tensor engine; per I-chunk m the gate and up
  tiles are dequantized to bf16 (fp8 code times scale in fp32, rounded once), accumulated over the h-tiles in PSUM
  with x^T moving, g and u are rounded to bf16 and a = silu(min(g, lim)) clamp(u, -lim, lim) is rounded to bf16 (the
  transposed activation a^T [i, lane] of chunk m); then per 512-column chunk q of the output the down tiles of every
  m are dequantized and y = sum_m a_m W_down,m accumulates in PSUM over the whole intermediate dimension. The drain
  scales each lane by its routing weight, rounds once to bf16 and adds the row into the output at the lane's token
  (a scatter read-modify-write). Each local expert has one static pass for its first LW pairs, then a device loop runs
  the overflow passes of an expert with more (the trip count is data, so any routing runs exactly).
- moe_ep_small_kernel, for at most 128 rows (decode, verification). A local expert with at most SMALL_LW pairs runs a
  small-lane pass that skips dequantization: per 128-column tile, the fp32 products of the stored fp8 codes with the
  lanes' x^T are scaled by that tile's per-row scale and summed. An expert with more pairs runs one dequantize-first
  pass of 128 lanes. An expert with no pair is not run at all.
Both kernels first compute the routing plan on the device (which local expert each pair belongs to, each pair's rank
among its expert's pairs, the pass tables), so the graph is the same for every routing and every rank (the local
expert map is data). At LNC 2 the two physical cores of a logical core each trace the kernel (grid 2): when I / 128
and H / 512 are even the passes are split between them (each core computes half of the I-chunks for gate_up, the two
halves of a^T are exchanged, each core computes half of the output columns for down from the whole a^T), the same
arithmetic as the unsplit kernel by construction (not yet compared on a device); otherwise both cores run the whole
kernel and only program 0 writes.

emulate() is the arithmetic of both kernels in torch, pass by pass in the order the kernels run them.
"""

from __future__ import annotations

import torch

from .shell import kernel_rev

P = 128
FP8 = torch.float8_e4m3fn
SMALL_ROWS = 128  # a call of at most this many rows (after padding to a multiple of 128) runs the small-lane kernel
SMALL_LW = 16  # lanes of a small-lane pass


def _dequant(w: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """w [N, K] fp8, scale [N, K / bk] fp32 -> dtype [N, K]: the fp32 product rounded once."""
    K = w.shape[-1]
    bk = -(-K // scale.shape[-1])
    s = scale.repeat_interleave(bk, dim=-1)[..., :K]
    return (w.to(torch.float32) * s).to(dtype)


def _dequant_t(w: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """_dequant for a weight stored input dimension first: w [K, N], scale [K / bk, N]."""
    K, nb = w.shape[-2], scale.shape[-2]
    if nb > 1:
        scale = scale.repeat_interleave(-(-K // nb), dim=-2)[..., :K, :]
    return (w.to(torch.float32) * scale.to(torch.float32)).to(dtype)


def split3(s: torch.Tensor) -> torch.Tensor:
    """fp32 s [...] -> bf16 [..., 3] (hi, mid, lo) with hi + mid + lo == s exactly when summed in that order in fp32
    (hi + mid has at most 17 significant bits, and the last sum's exact result is s itself)."""
    s = s.float()
    hi = s.bfloat16()
    r1 = s - hi.float()
    mid = r1.bfloat16()
    lo = (r1 - mid.float()).bfloat16()
    if not torch.equal((hi.float() + mid.float()) + lo.float(), s):
        raise ValueError("an fp32 scale does not split into three bf16 parts exactly")
    return torch.stack([hi, mid, lo], dim=-1)


def supports(w_gu, s_gu, w_down, s_down, down_t: bool) -> bool:
    """The shapes pack() takes: FP8 whole experts with fp32 128 x 128 block scales as the loader keeps them (per row
    and 128 input columns for gate_up, per 128 input rows and output column for down, stored [E, I, H]), I a multiple
    of 128 and H of 512. The small-lane pass stacks I-chunks 512 / SMALL_LW at a time in PSUM and takes only stacks
    that divide them, so M = I / 128 is at most 32 or a multiple of 32."""
    if w_gu.dtype != FP8 or w_down.dtype != FP8 or s_gu is None or s_down is None or not down_t:
        return False
    El, R, H = w_gu.shape
    I = R // 2
    M = I // P
    return (R % 256 == 0 and H % 512 == 0 and (M <= 512 // SMALL_LW or M % (512 // SMALL_LW) == 0)
            and tuple(w_down.shape) == (El, I, H) and s_gu.dtype == torch.float32
            and s_down.dtype == torch.float32 and tuple(s_gu.shape) == (El, R, H // P)
            and tuple(s_down.shape) == (El, I // P, H))


def pack(w_gu: torch.Tensor, s_gu: torch.Tensor, w_down: torch.Tensor, s_down: torch.Tensor,
         tiles: bool = False) -> dict:
    """The kernels' layout (module docstring) of El whole experts as the loader holds them under expert parallelism.

    tiles: the scales are constant over every 128 x 128 block (a block-scaled checkpoint fitted per block). It is
    decided from the checkpoint's format, never from the values, so a capture on zero weights packs as the device
    run does. The tile scales tsg / tsd are added and checked against the values (a ValueError if a tile's scales
    differ), and the per-row split scales, which the kernels then never read, are left out."""
    El, R, H = w_gu.shape
    I = R // 2
    M, CT = I // P, H // P
    if w_gu.dtype != FP8 or w_down.dtype != FP8 or s_gu.dtype != torch.float32 or s_down.dtype != torch.float32:
        raise ValueError("moe_ep.pack takes FP8 experts with fp32 128-block scales")
    if tuple(w_down.shape) != (El, I, H) or tuple(s_gu.shape) != (El, R, CT) or tuple(s_down.shape) != (El, M, H):
        raise ValueError(f"moe_ep.pack: shapes {tuple(w_gu.shape)} {tuple(s_gu.shape)} {tuple(w_down.shape)} "
                         f"{tuple(s_down.shape)} are not whole experts with 128-block scales")
    gu = w_gu.view(torch.uint8).view(El, 2, M, P, CT, P).permute(0, 5, 2, 1, 4, 3).contiguous()
    sg = s_gu.view(El, 2, M, P, CT).permute(0, 2, 1, 4, 3).reshape(El, M, 2, CT // 4, 4 * P)
    sgu = split3(sg).permute(0, 1, 2, 3, 5, 4).contiguous()  # [El, M, 2, CT / 4, 3, 512]
    dn = w_down.view(torch.uint8).view(El, M, P, H).permute(0, 2, 1, 3).contiguous()
    sd = s_down.view(El, M, H // 512, 512).permute(0, 2, 1, 3)  # [El, Q, M, 512]
    sdn = split3(sd).permute(0, 1, 2, 4, 3).contiguous()  # [El, Q, M, 3, 512]
    # The small-lane scales, fp32, with the rows / columns they scale on the partitions:
    # dsg[e, g, m, i, c] = s_gu[e, g I + m 128 + i, c], dsd[e, h % 128, h // 128, m].
    dsg = s_gu.reshape(El, 2, M, P, CT).contiguous()
    dsd = s_down.view(El, M, CT, P).permute(0, 3, 2, 1).contiguous()
    blob = {"gu": gu, "sgu": sgu, "dn": dn, "sdn": sdn, "dsg": dsg, "dsd": dsd}
    if tiles:
        sg5 = s_gu.view(El, 2, M, P, CT)
        sd4 = s_down.view(El, M, CT, P)
        if not (torch.equal(sg5, sg5[:, :, :, :1].expand_as(sg5)) and torch.equal(sd4, sd4[..., :1].expand_as(sd4))):
            raise ValueError("moe_ep.pack(tiles=True): the experts' scales are not constant over each 128 x 128 tile")
        blob["tsg"] = sg5[:, :, :, 0].permute(0, 2, 1, 3).contiguous()  # [El, M, 2, CT]
        blob["tsd"] = sd4[..., 0].contiguous()  # [El, M, CT]
        del blob["sgu"], blob["sdn"]
    return blob


def unpack(blob: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(w_gu, s_gu, w_down, s_down) back from pack()'s layout (the CPU check of the layout)."""
    gu, dn = blob["gu"], blob["dn"]
    El, _, M, _, CT, _ = gu.shape
    H = CT * P
    w_gu = gu.permute(0, 3, 2, 5, 4, 1).reshape(El, 2 * M * P, H).contiguous().view(FP8)
    w_down = dn.permute(0, 2, 1, 3).reshape(El, M * P, H).contiguous().view(FP8)
    if "sgu" not in blob:  # the tile-scale form: the per-row scales are the small-lane copies
        s_gu = blob["dsg"].reshape(El, 2 * M * P, CT).contiguous()
        s_down = blob["dsd"].permute(0, 3, 2, 1).reshape(El, M, H).contiguous()
        if not (torch.equal(blob["tsg"].permute(0, 2, 1, 3).unsqueeze(3).expand(El, 2, M, P, CT).reshape(s_gu.shape),
                            s_gu)
                and torch.equal(blob["tsd"].unsqueeze(-1).expand(El, M, CT, P).reshape(El, M, H), s_down)):
            raise ValueError("moe_ep blob: the tile scales differ from the small-lane ones")
        return w_gu, s_gu, w_down, s_down
    sgu, sdn = blob["sgu"], blob["sdn"]
    s3 = (sgu[..., 0, :].float() + sgu[..., 1, :].float()) + sgu[..., 2, :].float()
    s_gu = s3.view(El, M, 2, CT, P).permute(0, 2, 1, 4, 3).reshape(El, 2 * M * P, CT).contiguous()
    d3 = (sdn[..., 0, :].float() + sdn[..., 1, :].float()) + sdn[..., 2, :].float()  # [El, Q, M, 512]
    s_down = d3.permute(0, 2, 1, 3).reshape(El, M, H).contiguous()
    if not (torch.equal(blob["dsg"].reshape(El, 2 * M * P, CT), s_gu)
            and torch.equal(blob["dsd"].permute(0, 3, 2, 1).reshape(El, M, H), s_down)):
        raise ValueError("moe_ep blob: the small-lane scales differ from the split ones")
    return w_gu, s_gu, w_down, s_down


def tile_scales(blob: dict) -> bool:
    """Whether the blob carries one scale per kernel tile (pack(tiles=True))."""
    return "tsg" in blob


# --- the arithmetic in torch ------------------------------------------------------------------------------------

def glu(g: torch.Tensor, u: torch.Tensor, act: int, lim: float) -> torch.Tensor:
    """The gated activation: act 0 is silu(g) u, act 1 clamps g from above and u on both sides at lim first."""
    import torch.nn.functional as F

    if act == 0:
        return F.silu(g) * u
    if act != 1:
        raise ValueError(f"moe_ep: activation {act} is not implemented (0: silu, 1: clamped silu)")
    return F.silu(g.clamp(max=lim)) * u.clamp(min=-lim, max=lim)


def expert_out(x: torch.Tensor, w_gu, s_gu, w_down, s_down, act: int = 1, lim: float = 10.0,
               rounded: bool = True) -> torch.Tensor:
    """One whole expert on rows x [n, H] with the dequantize-first arithmetic: gate_up and down dequantized to bf16,
    g = bf16(x W_g^T) and u likewise (fp32 sums), a = bf16(glu(g, u)), y = a W_down with the sum over the whole
    intermediate dimension in fp32, rounded to bf16 (rounded=False: left in fp32). fp32 [n, H]."""
    I = w_gu.shape[0] // 2
    wg = _dequant(w_gu, s_gu, torch.bfloat16).float()
    wd = _dequant_t(w_down, s_down, torch.bfloat16).float()
    gu = x.float() @ wg.T
    g, u = gu[:, :I].bfloat16().float(), gu[:, I:].bfloat16().float()
    a = glu(g, u, act, lim).bfloat16().float()
    y = a @ wd
    return y.bfloat16().float() if rounded else y


def expert_out_small(x: torch.Tensor, w_gu, s_gu, w_down, s_down, act: int = 1, lim: float = 10.0) -> torch.Tensor:
    """One whole expert with the small-lane arithmetic: per 128-column tile of each weight the fp32 dot product of
    the codes as stored, times that tile's per-row scale, summed in fp32 (as moe_dedupe does); g and u rounded to
    bf16, a = bf16(glu), y likewise over the down tiles (one per 128 input rows), rounded to bf16. fp32 [n, H]
    holding bf16 values."""
    R, H = w_gu.shape
    I = R // 2
    CT, M = H // P, I // P
    xp = x.float().view(-1, CT, P)
    part = torch.einsum("ncp,ocp->noc", xp, w_gu.float().view(R, CT, P))  # [n, 2I, CT]
    gu = (part * s_gu.float().unsqueeze(0)).sum(-1)
    g, u = gu[:, :I].bfloat16().float(), gu[:, I:].bfloat16().float()
    a = glu(g, u, act, lim).bfloat16().float().view(-1, M, P)
    dp = torch.einsum("nmp,mph->nhm", a, w_down.float().view(M, P, H))  # [n, H, M]
    return (dp * s_down.float().t().unsqueeze(0)).sum(-1).bfloat16().float()


def uses_small(T: int) -> bool:
    """Whether a call of T rows runs the small-lane kernel."""
    return -(-T // P) * P <= SMALL_ROWS


def lanes(C: int) -> int:
    """Lanes of a dequantize-first pass for a call of C rows: 128, or 256 from 2048 rows on."""
    return 256 if C >= 2048 else 128


def overflow_lanes(LW: int, M: int, H: int) -> int:
    """Lanes of an overflow pass (moe_ep_kernel's LW2): 512 for experts of at most 16 I-chunks (2048 intermediate
    rows) at hidden size at most 4096, else the first pass's lanes. A pass keeps its x rows, x^T and outputs
    in SBUF, which grows with its lanes and with H, so the wide pass is kept to the shape it was sized for;
    larger shapes take LW until a device run says more fits."""
    return 512 if M <= 16 and H <= 4096 else LW


def max_passes(C: int, K: int, El: int, LW: int) -> int:
    """The static pass bound: every routing of C tokens x K experts over El local experts fits, an expert with n
    pairs taking ceil(n / LW) passes and at most C min(K, El) pairs being local."""
    N = C * min(K, El)
    return (N + min(El, N) * (LW - 1)) // LW


def _passes(n: list[int], small: bool, LW: int, LW2: int) -> list[tuple[int, int, int]]:
    """(local expert, first rank, end rank) of every pass, in the order the kernel runs them; n[le] is the number of
    pairs of local expert le, its pairs ranked in token order.
    small: the experts with 1 .. SMALL_LW pairs in local-expert order, then those with more.
    Otherwise each expert's first LW ranks in local-expert order, then the overflow passes: the passes of LW2 lanes
    (expert by expert; an expert's rest r = n - LW takes r // LW2 of them, one more when what is left after those
    exceeds LW), then the passes of LW lanes that take a rest of 1 .. LW ranks."""
    El = len(n)
    if small:
        order = [le for le in range(El) if 0 < n[le] <= SMALL_LW] + [le for le in range(El) if n[le] > SMALL_LW]
        return [(le, 0, n[le]) for le in order]
    first = [(le, 0, min(n[le], LW)) for le in range(El) if n[le] > 0]
    big: list[tuple[int, int, int]] = []
    last: list[tuple[int, int, int]] = []
    for le in range(El):
        r = max(n[le] - LW, 0)
        q, rem = divmod(r, LW2)
        nb = q + (rem > LW)
        big += [(le, LW + o * LW2, min(LW + (o + 1) * LW2, n[le])) for o in range(nb)]
        if 0 < rem <= LW:
            last.append((le, LW + nb * LW2, n[le]))
    return first + big + last


def emulate(x, topv, topi, lmap, w_gu, s_gu, w_down, s_down, act: int = 1, lim: float = 10.0,
            small: bool | None = None) -> torch.Tensor:
    """The kernels' output in torch: for every token, its pairs whose expert is local (lmap[e] < El, the local
    index; w_* are the El local experts) added in the kernel's pass order (_passes), each as
    out = bf16(out + bf16(w y)) with y the expert's output. small (default: the kernel moe_ep() runs for this many
    rows): the small-lane kernel's arithmetic, y = expert_out_small (bf16) for an expert with at most SMALL_LW
    pairs and expert_out (fp32) for one with more; otherwise expert_out. [T, H] in x's dtype."""
    El = w_gu.shape[0]
    T, H = x.shape
    if small is None:
        small = uses_small(T)
    topv = topv.to(torch.bfloat16)  # the kernels take bf16 routing weights
    out = torch.zeros(T, H, dtype=torch.bfloat16)
    loc = lmap.view(-1)[topi.long()]  # [T, k] local index or El
    pairs = [(loc == le).nonzero(as_tuple=True) for le in range(El)]  # (token, k) of each local expert, token order
    n = [int(t.numel()) for t, _ in pairs]
    C = -(-T // P) * P
    lw = lanes(C)
    ys = {}
    for le, lo, hi in _passes(n, bool(small), lw, overflow_lanes(lw, w_down.shape[1] // P, H)):
        t, k = pairs[le]
        if le not in ys:  # rows are independent: an expert's output over all its pairs, sliced by pass
            args = (x[t], w_gu[le], s_gu[le], w_down[le], s_down[le], act, lim)
            ys[le] = expert_out_small(*args) if small and n[le] <= SMALL_LW else expert_out(*args, rounded=False)
        tt, kk = t[lo:hi], k[lo:hi]
        v = (ys[le][lo:hi] * topv[tt, kk].float().unsqueeze(1)).bfloat16()
        out[tt] = (out[tt].float() + v.float()).bfloat16()
    return out.to(x.dtype)


# --- which experts a rank holds ---------------------------------------------------------------------------------

def expert_owner(E: int, tp: int) -> torch.Tensor:
    """int64 [E]: the rank that holds each expert, E / tp consecutive experts per rank."""
    if tp < 1 or E % tp:
        raise ValueError(f"moe_ep: tp={tp} does not divide the {E} routed experts")
    return torch.arange(E) // (E // tp)


def rank_experts(E: int, tp: int, rank: int) -> range:
    """The experts rank `rank` holds, in expert order (the order of its pack() experts)."""
    expert_owner(E, tp)
    per = E // tp
    return range(rank * per, (rank + 1) * per)


def local_map(owner: torch.Tensor, rank: int) -> torch.Tensor:
    """lmap int32 [1, E + 1]: expert e's index among `rank`'s experts (in expert order) where owner[e] == rank,
    else the rank's expert count El (owner: [E] the rank of each expert); entry E (El everywhere) is the expert
    padding rows are routed to, which no rank holds."""
    mine = owner.cpu() == rank
    El = int(mine.sum())
    idx = torch.cumsum(mine.to(torch.int64), 0) - 1
    m = torch.where(mine, idx, torch.full_like(idx, El))
    return torch.cat([m, torch.full((1,), El, dtype=m.dtype, device="cpu")]).to(torch.int32).view(1, -1)


def rank_map(E: int, tp: int, rank: int) -> torch.Tensor:
    """local_map for the layout rank_experts describes."""
    return local_map(expert_owner(E, tp), rank)


def route_ep(x, topv, topi, blob, lmap, act: int = 1, lim: float = 10.0) -> torch.Tensor:
    """This rank's share of the routed experts' output for x [T, H], routing topv / topi [T, K] over all E experts:
    on the host (x on the CPU) emulate() over the blob's experts, on a NeuronCore the kernel in the caller's graph.
    The block's all-reduce adds the ranks' shares."""
    if x.device.type == "cpu":
        return emulate(x, topv, topi, lmap, *unpack(blob), act=act, lim=lim)
    return moe_ep(x, topv, topi, blob, lmap, act, lim)


# --- kernels (NKI) ----------------------------------------------------------------------------------------------

try:  # the Neuron venv; elsewhere (CPU tests, a laptop) there is no kernel to build
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
except ImportError:
    nki = None


if nki is not None:
    DGU = nisa.dge_mode.unknown  # the compiler picks the DMA descriptor mode

    def _consts():
        """The scale broadcast's 0/1 stationary [3, 128] (a list of one): all ones, so that one matmul adds the three
        bf16 parts of a scale (hi + mid + lo, exact) onto every output partition."""
        one = nl.ndarray((3, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=one, value=1.0)
        return [one]

    def _bcast(sels, s3, j0, f32):
        """PSUM [128, 512] fp32 holding the scale row j0 of s3 (an SBUF tile [3, n, 512] of three bf16 parts on
        partitions 0-2) on every partition."""
        ps = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
        for r in range(len(sels)):
            nisa.nc_matmul(dst=ps, stationary=sels[r], moving=s3[:, j0, :], accumulate=(r > 0))
        return ps

    def _x_rows(S, io, sb):
        """The x rows of 128-lane sub-block sb of a pass, gathered from io["x"] by the lanes' token ids
        io["ts"][:, sb] into the SBUF tile io["xr"][sb] [128, H] bf16. An empty lane holds the out-of-range id C and
        is skipped; the tile is zeroed beforehand so such a lane keeps finite values (the transposes sum over lanes,
        so one NaN lane would reach every lane)."""
        H = S["H"]
        xr = io["xr"][sb]
        nisa.dma_copy(dst=xr, src=io["x"].ap(pattern=[[H, 128], [1, H]], offset=0,
                                              vector_offset=io["ts"].ap(pattern=[[S["NS"], 128], [1, 1]], offset=sb),
                                              indirect_dim=0), oob_mode=oob_mode.skip, dge_mode=DGU)
        return xr

    def _wsrc(S, io, name, m_off, pattern):
        """Expert tensor S[name]'s source view for a weight DMA: expert io["e"] (a static int) at element offset m_off,
        or the SBUF scalar io["e_sb"] as a dynamic offset (a pass inside a device loop)."""
        t = S[name]
        if io["ekind"] == "static":
            H, M, CT = S["H"], S["M"], S["CT"]
            if S["tsc"]:  # tile scales in the sgu / sdn slots: tsg [El, M, 2, CT], tsd [El, M, CT]
                per = {"gu": 128 * M * 2 * CT * 128, "sgu": M * 2 * CT, "dn": 128 * M * H, "sdn": M * CT}[name]
            else:
                per = {"gu": 128 * M * 2 * CT * 128, "sgu": M * 2 * (CT // 4) * 3 * 512, "dn": 128 * M * H,
                       "sdn": (H // 512) * M * 3 * 512}[name]  # elements per expert (pack()'s layout)
            return t.ap(pattern=pattern, offset=io["e"] * per + m_off)
        return t.ap(pattern=pattern, offset=m_off, scalar_offset=io["e_sb"], indirect_dim=0)

    def _dq_tile(dst, src, sc, eng: int):
        """One [128, 128] fp8 tile times its scale sc (fp32 [128, 1], the same on every partition) into bf16, rounded
        once, on the vector engine (eng 0) or the scalar engine (eng 1). A run of tiles alternates the two engines, so
        that both can work at once (not measured)."""
        if eng == 0:
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.multiply, operand0=sc, engine=nisa.vector_engine)
        else:
            nisa.activation(dst=dst, op=nl.copy, data=src, scale=sc)

    def _lnc_setup(spl: int, M: int, H: int, lws):
        """The LNC layout of a kernel call: dict(npg, pid, sp, wr, rcv). At LNC 2 every kernel of this module is
        launched with grid 2 and traced once per program (so npg and pid are Python ints in the trace), as the other
        LNC-2 kernels of this repository are; a grid-1 launch is not used.
        sp: the split (spl 1 and two programs): each program takes half of the I-chunks and half of the output columns
        (_pass), and the receive buffers of the a^T exchange are allocated here, before anything else and in the same
        order in both traces, so that they sit at the same SBUF address on both cores (the peer's sendrecv writes
        there). Two programs without the split both run the whole kernel (the same device loops on both cores) and
        only program 0 writes the output (wr), since every write is a read-modify-write add that a second program
        would repeat. One program (nothing launched at grid 2, as in the simulator): the plain kernel."""
        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() != 0 else (1, 0)
        sp = spl == 1 and npg == 2  # moe_ep() passes spl only when M and H // 512 are even
        rcv = {}  # str keys: the NKI tracer takes no other dict keys
        if sp:
            for lw in lws:
                if str(lw) not in rcv:
                    rcv[str(lw)] = nl.ndarray((128, M // 2, lw), dtype=nl.bfloat16, buffer=nl.sbuf)
        return dict(npg=npg, pid=pid, sp=sp, wr=sp or pid == 0, rcv=rcv)

    def _rcv(rcv, lw):
        """The exchange buffer of passes of lw lanes, or None (unsplit)."""
        return rcv[str(lw)] if str(lw) in rcv else None

    def _zero_out(out, C, H, L):
        """out = 0, written by the programs that write it (L: _lnc_setup), each its own columns when split."""
        h_lo, hw = (L["pid"] * (H // 2), H // 2) if L["sp"] else (0, H)
        zt = nl.ndarray((128, hw), dtype=out.dtype, buffer=nl.sbuf)
        nisa.memset(dst=zt, value=0.0)
        if L["wr"]:
            for t in range(C // 128):
                nisa.dma_copy(dst=out[t * 128:(t + 1) * 128, h_lo:h_lo + hw], src=zt)

    def _lnc_end(out, L):
        """With two programs, both wait until out is whole before either kernel ends: whatever runs next on either
        physical core reads it (a barrier on the shared HBM tensor)."""
        if L["npg"] == 2:
            nisa.core_barrier(data=out, cores=(0, 1))

    def _dummy_lanes(tf, C: int, n: int):
        """With two programs, an empty lane's token C (tf, fp32 [n, 1], one lane per partition) becomes the dummy row
        C + lane, so that every index of the scatter read-modify-write (dma_compute with a vector_offset destination)
        is in range and distinct: the kernels then allocate out with 128 rows past C, which no caller reads. The
        scatter takes no out-of-range index at LNC 2 and requires distinct indices; the gathers keep the
        out-of-range token (C + lane is past C) and their skip."""
        pi = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)  # the lane (partition) index
        pf = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pf, src=pi, engine=nisa.vector_engine)
        em = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf)  # [token == C] times the lane index
        nisa.scalar_tensor_tensor(dst=em, data=tf, op0=nl.greater_equal, operand0=float(C), op1=nl.multiply,
                                  operand1=pf)
        nisa.tensor_tensor(dst=tf, data1=tf, data2=em, op=nl.add, engine=nisa.vector_engine)

    def _pass(S, io):
        """One dequantize-first pass of a local expert over its LW lanes: x rows from _x_rows; outputs y bf16
        [128, H] per 128-lane sub-block, scaled by each lane's routing weight io["w"][:, sb] in the PSUM drain and
        added into io["out"] at the lanes' tokens by a scatter read-modify-write DMA (dma_compute; empty lanes
        skipped). S: the constants of the call."""
        H, M, CT, LW, NS = S["H"], S["M"], S["CT"], S["LW"], S["NS"]
        one, act, lim = S["sels"], S["act"], S["lim"]
        f32, bf16, fp8, u8 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.uint8
        Q = H // 512
        # Split between the two physical cores (S["sp"]): program pid computes gate_up for its half of the I-chunks,
        # the two halves of a^T are exchanged (nisa.sendrecv into S["rcv"]), and each program computes the down
        # projection for its half of the output columns from the whole a^T, accumulated over all I-chunks in one PSUM
        # tile in the unsplit order, so every value is the unsplit kernel's. Each program read-modify-writes only
        # its own columns of out.
        sp, pid, wr = S.get("sp", False), S.get("pid", 0), S.get("wr", True)
        Mh, Qh = M // 2, Q // 2
        m_lo, m_hi = (pid * Mh, (pid + 1) * Mh) if sp else (0, M)
        q_lo, q_hi = (pid * Qh, (pid + 1) * Qh) if sp else (0, Q)
        xT = nl.ndarray((128, CT, LW), dtype=bf16, buffer=nl.sbuf)  # x^T [h, c, lane]
        for sb in range(NS):
            xr = _x_rows(S, io, sb)
            for c4 in range(CT // 4):
                px = nl.ndarray((128, 4, 128), dtype=f32 if nisa.get_nc_version() == nisa.nc_version.gen2
                                else bf16, buffer=nl.psum)
                for j in range(4):
                    c = c4 * 4 + j
                    nisa.nc_transpose(dst=px[:, j, :], data=xr[:, c * 128:(c + 1) * 128], engine=nisa.tensor_engine)
                nisa.activation(dst=xT[:, c4 * 4:(c4 + 1) * 4, sb * 128:(sb + 1) * 128], op=nl.copy, data=px)
        aT = nl.ndarray((128, M, LW), dtype=bf16, buffer=nl.sbuf)  # a^T [i, m, lane]
        for m in range(m_lo, m_hi):
            wq = nl.ndarray((128, 2, CT * 128), dtype=u8, buffer=nl.sbuf)
            nisa.dma_copy(dst=wq, src=_wsrc(S, io, "gu", m * 2 * CT * 128,
                                            [[M * 2 * CT * 128, 128], [1, 2 * CT * 128]]))
            if S["tsc"]:  # chunk m's 2 CT tile scales on every partition
                s3 = nl.ndarray((128, 2 * CT), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=s3, src=_wsrc(S, io, "sgu", m * 2 * CT, [[0, 128], [1, 2 * CT]]))
            else:
                s3 = nl.ndarray((3, 2 * (CT // 4), 512), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=s3, src=_wsrc(S, io, "sgu", m * 2 * (CT // 4) * 3 * 512,
                                                [[512, 3], [3 * 512, 2 * (CT // 4)], [1, 512]]))
            wd = nl.ndarray((128, 2, CT * 128), dtype=bf16, buffer=nl.sbuf)
            if S["tsc"]:  # one scale per [128, 128] tile, the vector and the scalar engine alternating
                for g in range(2):
                    for c in range(CT):
                        _dq_tile(wd[:, g, c * 128:(c + 1) * 128], wq[:, g, c * 128:(c + 1) * 128].view(fp8),
                                 s3[:, g * CT + c:g * CT + c + 1], c % 2)
            else:
                for g in range(2):
                    for cq in range(CT // 4):
                        ps = _bcast(one, s3, g * (CT // 4) + cq, f32)
                        nisa.tensor_tensor(dst=wd[:, g, cq * 512:(cq + 1) * 512],
                                           data1=wq[:, g, cq * 512:(cq + 1) * 512].view(fp8), data2=ps,
                                           op=nl.multiply, engine=nisa.vector_engine)
            pg = nl.ndarray((128, LW), dtype=f32, buffer=nl.psum)
            pu = nl.ndarray((128, LW), dtype=f32, buffer=nl.psum)
            for c in range(CT):
                nisa.nc_matmul(dst=pg, stationary=wd[:, 0, c * 128:(c + 1) * 128], moving=xT[:, c, :],
                               accumulate=(c > 0))
            for c in range(CT):
                nisa.nc_matmul(dst=pu, stationary=wd[:, 1, c * 128:(c + 1) * 128], moving=xT[:, c, :],
                               accumulate=(c > 0))
            # g and u are rounded to bf16 (a clamp commutes with the rounding: bf16(min(v, lim)) = min(bf16(v), lim)
            # for a bf16 limit), a = silu(g) u is computed in fp32 and rounded once into a^T.
            gc = nl.ndarray((128, LW), dtype=bf16, buffer=nl.sbuf)
            uc = nl.ndarray((128, LW), dtype=bf16, buffer=nl.sbuf)
            if act == 1:
                nisa.tensor_scalar(dst=gc, data=pg, op0=nl.minimum, operand0=lim, engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=uc, data=pu, op0=nl.minimum, operand0=lim, op1=nl.maximum, operand1=-lim,
                                   engine=nisa.vector_engine)
            else:
                nisa.tensor_copy(dst=gc, src=pg, engine=nisa.vector_engine)
                nisa.tensor_copy(dst=uc, src=pu, engine=nisa.vector_engine)
            sl = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sl, op=nl.silu, data=gc)
            nisa.tensor_tensor(dst=aT[:, m, :], data1=sl, data2=uc, op=nl.multiply, engine=nisa.vector_engine)
        # (no inner function for "which half holds chunk m": the NKI tracer refuses a direct call of one inside a
        # device-loop body)
        rcv = S["rcv"] if sp else aT
        if sp:  # the other program's half of a^T, I-chunks (1 - pid) Mh .., lands in rcv
            nisa.sendrecv(src=aT[:, m_lo:m_hi, :], dst=rcv, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
        o_lo = (1 - pid) * Mh if sp else 0  # the first I-chunk rcv holds

        ys = []
        for sb in range(NS):
            ys.append(nl.ndarray((128, H), dtype=bf16, buffer=nl.sbuf))
        for q in range(q_lo, q_hi):
            dq8 = nl.ndarray((128, M, 512), dtype=u8, buffer=nl.sbuf)
            nisa.dma_copy(dst=dq8, src=_wsrc(S, io, "dn", q * 512, [[M * H, 128], [H, M], [1, 512]]))
            dd = nl.ndarray((128, M, 512), dtype=bf16, buffer=nl.sbuf)
            if S["tsc"]:  # the scales of (m, output block 4 q + j) on every partition, one per [128, 128] tile
                s3 = nl.ndarray((128, M, 4), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=s3, src=_wsrc(S, io, "sdn", q * 4, [[0, 128], [CT, M], [1, 4]]))
                for m in range(M):
                    for j in range(4):
                        _dq_tile(dd[:, m, j * 128:(j + 1) * 128], dq8[:, m, j * 128:(j + 1) * 128].view(fp8),
                                 s3[:, m, j:j + 1], (m * 4 + j) % 2)
            else:
                s3 = nl.ndarray((3, M, 512), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=s3, src=_wsrc(S, io, "sdn", q * M * 3 * 512, [[512, 3], [3 * 512, M], [1, 512]]))
                for m in range(M):
                    ps = _bcast(one, s3, m, f32)
                    nisa.tensor_tensor(dst=dd[:, m, :], data1=dq8[:, m, :].view(fp8), data2=ps, op=nl.multiply,
                                       engine=nisa.vector_engine)
            for sb in range(NS):
                py = nl.ndarray((128, 512), dtype=f32, buffer=nl.psum)
                for m in range(M):
                    a_src, a_m = (aT, m) if (not sp or m_lo <= m < m_hi) else (rcv, m - o_lo)
                    nisa.nc_matmul(dst=py, stationary=a_src[:, a_m, sb * 128:(sb + 1) * 128], moving=dd[:, m, :],
                                   accumulate=(m > 0))
                # y times the lane's routing weight, rounded once
                nisa.activation(dst=ys[sb][:, q * 512:(q + 1) * 512], op=nl.copy, data=py, scale=io["w"][:, sb:sb + 1])
        h_lo, hw = (pid * (H // 2), H // 2) if sp else (0, H)  # this program's output columns
        for sb in range(NS if wr else 0):  # unsplit with two programs: program 0 alone writes
            dst = io["out"].ap(pattern=[[H, 128], [1, hw]], offset=h_lo,
                               vector_offset=io["ts"].ap(pattern=[[NS, 128], [1, 1]], offset=sb), indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, ys[sb][:, h_lo:h_lo + hw]], reduce_op=nl.add, oob_mode=oob_mode.skip)

    def _lane_tokens(S, P, ngi, nt0, sb, ts):
        """ts[:, sb] (int32 [128, NS]) = the token of each lane of sub-block sb: lane j of a pass of expert e starting
        at rank j0 holds the (j0 + j + 1)-th token with a pair on e, which is #{t : incl_e(t) <= j0 + j} for the
        inclusive token-order prefix count incl_e (non-decreasing), and C past the expert's last pair (an empty
        lane). Counted on the scalar and tensor engines: per token tile T, sign(j0 + j + 0.5 - incl_e(t)) as an
        activation over P["jrow"][sb] (j = sb 128 + 0 .. 127 on every partition) with the per-token bias column
        ngi[:, nt0 + T] = j0 + 0.5 - incl_e(t) (+-1 in bf16: exact), summed over the tokens by a ones matmul into
        PSUM [128 lanes, 1]; count = (C + sum) / 2, exact in fp32."""
        NT, C = P["NT"], P["C"]
        cn = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
        for T in range(NT):
            sg = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=sg, op=nl.sign, data=P["jrow"][sb], bias=ngi[:, nt0 + T:nt0 + T + 1], scale=1.0)
            nisa.nc_matmul(dst=cn, stationary=sg, moving=P["ones1"], accumulate=(T > 0))
        tf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tf, data=cn, op0=nl.add, operand0=float(C), op1=nl.multiply, operand1=0.5,
                           engine=nisa.vector_engine)
        if S.get("dmy", False):
            _dummy_lanes(tf, C, 128)
        nisa.tensor_copy(dst=ts[:, sb:sb + 1], src=tf, engine=nisa.vector_engine)

    def _lane_weights(S, P, ts, e_cmp, w):
        """w[:, sb] (fp32 [128, NS]) = each lane's routing weight: the token's (gathered) loc row compared with the
        pass's local expert e_cmp (a float, or a per-partition [128, 1] tile), times its wts row, summed over k
        (a token has at most one pair per expert). Empty lanes (token C) are skipped: their weight is whatever the
        tile held, and their output is never stored."""
        K, NS = P["K"], S["NS"]
        for sb in range(NS):
            lr = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lr, src=P["loc_h"].ap(pattern=[[K, 128], [1, K]], offset=0,
                                                    vector_offset=ts.ap(pattern=[[NS, 128], [1, 1]], offset=sb),
                                                    indirect_dim=0), oob_mode=oob_mode.skip, dge_mode=DGU)
            wr = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wr, src=P["wts"].ap(pattern=[[K, 128], [1, K]], offset=0,
                                                  vector_offset=ts.ap(pattern=[[NS, 128], [1, 1]], offset=sb),
                                                  indirect_dim=0), oob_mode=oob_mode.skip, dge_mode=DGU)
            mk = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mk, data=lr, op0=nl.equal, operand0=e_cmp, engine=nisa.vector_engine)
            pr = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pr, data1=mk, data2=wr, op=nl.multiply, engine=nisa.vector_engine)
            nisa.tensor_reduce(dst=w[:, sb:sb + 1], op=nl.add, data=pr, axis=1)

    def _ovtable(ov, b, Lp, El, PMAX):
        """The table of a run of passes: ov [1, El] passes per local expert (fp32 integers), b [1, El + 1] the
        first rank of each expert's first pass of this run (anything in column El), Lp lanes per pass, PMAX entries:
        pass o's expert e_o = #{e : incl_e <= o} (El past the end) and first rank b[e_o] + (o - excl[e_o]) Lp, in
        HBM (int32 and fp32 expert, fp32 rank), and the pass count (an int32 SBUF scalar)."""
        f32, i32 = nl.float32, nl.int32
        oi = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)  # inclusive prefix
        nisa.tensor_copy(dst=oi, src=ov, engine=nisa.vector_engine)
        sh = 1
        while sh < El:
            prev = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=prev, src=oi, engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=oi[:, sh:El], data1=prev[:, sh:El], data2=prev[:, 0:El - sh], op=nl.add,
                               engine=nisa.vector_engine)
            sh *= 2
        ox = nl.ndarray((1, El + 1), dtype=f32, buffer=nl.sbuf)  # exclusive prefix, 0 past the end
        nisa.memset(dst=ox, value=0.0)
        nisa.tensor_tensor(dst=ox[:, 0:El], data1=oi, data2=ov, op=nl.subtract, engine=nisa.vector_engine)
        jj = nl.ndarray((1, PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=jj, pattern=[[1, PMAX]], offset=0, channel_multiplier=0)
        jf = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=jf, src=jj, engine=nisa.vector_engine)
        ejf = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ejf, value=0.0)
        for e in range(El):
            ge = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ge, data=jf, op0=nl.greater_equal, operand0=oi[:, e:e + 1],
                               engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=ejf, data1=ejf, data2=ge, op=nl.add, engine=nisa.vector_engine)
        eju = nl.ndarray((1, PMAX), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eju, src=ejf, engine=nisa.vector_engine)
        oxg = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=oxg, data=ox, indices=eju)
        bg = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=bg, data=b, indices=eju)
        j0f = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=j0f, data1=jf, data2=oxg, op=nl.subtract, engine=nisa.vector_engine)
        nisa.scalar_tensor_tensor(dst=j0f, data=j0f, op0=nl.multiply, operand0=float(Lp), op1=nl.add, operand1=bg)
        eji = nl.ndarray((1, PMAX), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eji, src=ejf, engine=nisa.vector_engine)
        etab = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=etab.ap(pattern=[[PMAX, 1], [1, PMAX]], offset=0), src=eji)
        eftab = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=eftab.ap(pattern=[[PMAX, 1], [1, PMAX]], offset=0), src=ejf)
        jtab = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=jtab.ap(pattern=[[PMAX, 1], [1, PMAX]], offset=0), src=j0f)
        nov = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nov, src=oi[:, El - 1:El], engine=nisa.vector_engine)
        return dict(e=etab, ef=eftab, j0=jtab, n=nov)

    def _ep_overflow_pass(S, Pd, T_, it):
        """Overflow pass `it` (a device-loop register): its expert and first rank from the table, the expert's
        lane-token bias row (0.5 - incl_e) shifted by the first rank, then as a static pass."""
        NT, NS = Pd["NT"], S["NS"]
        e_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=T_["etab"].ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=it, indirect_dim=0))
        ef = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)  # on every partition
        nisa.dma_copy(dst=ef, src=T_["eftab"].ap(pattern=[[0, 128], [1, 1]], offset=0, scalar_offset=it,
                                                 indirect_dim=0))
        j0 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=j0, src=T_["jtab"].ap(pattern=[[0, 128], [1, 1]], offset=0, scalar_offset=it, indirect_dim=0))
        ng = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ng, src=T_["ngi_h"].ap(pattern=[[NT, 128], [1, NT]], offset=0, scalar_offset=e_sb,
                                                 indirect_dim=0))
        nisa.tensor_scalar(dst=ng, data=ng, op0=nl.add, operand0=j0, engine=nisa.vector_engine)
        ts = nl.ndarray((128, NS), dtype=nl.int32, buffer=nl.sbuf)
        for sb in range(NS):
            _lane_tokens(S, Pd, ng, 0, sb, ts)
        w = nl.ndarray((128, NS), dtype=nl.float32, buffer=nl.sbuf)
        _lane_weights(S, Pd, ts, ef, w)
        _pass(S, dict(ekind="dyn", e_sb=e_sb, x=T_["x"], ts=ts, xr=T_["xrs"], w=w, out=T_["out"]))

    def _membership_plan(topi, lmap, C, K, E, El):
        """The routing plan common to both kernels, in exact integers held in fp32. Returns dict(loc_h, ngi, ngi_h,
        inc): loc_h [C, K] in private HBM: each pair's local expert (lmap gathered per partition, El if another rank's);
        ngi [128, El NT] = 0.5 - incl_e(t), where incl_e(t) is the inclusive token-order prefix count of the
        tokens with a pair on local expert e (a token has at most one pair per expert), computed from the
        membership mem_e(t) by a strictly-lower-triangular matmul within each token tile plus the earlier tiles'
        totals; ngi_h the same in HBM, [El, 128, NT], for a device loop's dynamic expert; inc [128, El, NT] the
        inclusive prefix over the tiles, whose last column is each expert's pair count n_e."""
        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        NT = C // 128
        tk = nl.ndarray((128, NT, K), dtype=i32, buffer=nl.sbuf)  # topi[T 128 + p, k]
        nisa.dma_copy(dst=tk, src=topi.ap(pattern=[[K, 128], [128 * K, NT], [1, K]], offset=0))
        tku = nl.ndarray((128, NT, K), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tku, src=tk, engine=nisa.vector_engine)
        lmi = nl.ndarray((128, E), dtype=i32, buffer=nl.sbuf)  # lmap on every partition
        nisa.dma_copy(dst=lmi, src=lmap.ap(pattern=[[0, 128], [1, E]], offset=0))
        lmf = nl.ndarray((128, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lmf, src=lmi, engine=nisa.vector_engine)
        loc = nl.ndarray((128, NT, K), dtype=f32, buffer=nl.sbuf)  # local expert of each pair, El if not here
        nisa.nc_n_gather(dst=loc, data=lmf, indices=tku)
        loc_h = nl.ndarray((C, K), dtype=f32, buffer=nl.private_hbm)  # for the lanes' weights
        nisa.dma_copy(dst=loc_h.ap(pattern=[[K, 128], [128 * K, NT], [1, K]], offset=0), src=loc)
        EN = El * NT
        mem = nl.ndarray((128, EN), dtype=bf16, buffer=nl.sbuf)  # mem[p, e NT + T] = [token T 128 + p has e]
        for e in range(El):
            eq = nl.ndarray((128, NT, K), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=loc, op0=nl.equal, operand0=float(e), engine=nisa.vector_engine)
            nisa.tensor_reduce(dst=mem[:, e * NT:(e + 1) * NT], op=nl.add, data=eq, axis=2)
        uu = nl.ndarray((128, 128), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=uu, pattern=[[1, 128]], offset=0, channel_multiplier=-1)  # q - p
        uuf = nl.ndarray((128, 128), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=uuf, src=uu, engine=nisa.vector_engine)
        lt = nl.ndarray((128, 128), dtype=bf16, buffer=nl.sbuf)  # [p < q]
        nisa.tensor_scalar(dst=lt, data=uuf, op0=nl.greater, operand0=0.0, engine=nisa.vector_engine)
        on128 = nl.ndarray((128, 128), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=on128, value=1.0)
        wit = nl.ndarray((128, EN), dtype=f32, buffer=nl.sbuf)  # earlier tokens of the same tile with e
        tot = nl.ndarray((128, EN), dtype=f32, buffer=nl.sbuf)  # the tile's tokens with e, on every partition
        for c0 in range(0, EN, 512):
            cw = min(512, EN - c0)
            pw = nl.ndarray((128, cw), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pw, stationary=lt, moving=mem[:, c0:c0 + cw], accumulate=False)
            nisa.tensor_copy(dst=wit[:, c0:c0 + cw], src=pw, engine=nisa.vector_engine)
            pt = nl.ndarray((128, cw), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pt, stationary=on128, moving=mem[:, c0:c0 + cw], accumulate=False)
            nisa.tensor_copy(dst=tot[:, c0:c0 + cw], src=pt, engine=nisa.vector_engine)
        inc = nl.ndarray((128, El, NT), dtype=f32, buffer=nl.sbuf)  # inclusive prefix over the tiles, per expert
        nisa.tensor_copy(dst=inc, src=tot.ap(pattern=[[EN, 128], [NT, El], [1, NT]], offset=0),
                         engine=nisa.vector_engine)
        sh = 1
        while sh < NT:
            prev = nl.ndarray((128, El, NT), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=prev, src=inc, engine=nisa.vector_engine)
            nisa.tensor_tensor(dst=inc[:, :, sh:NT], data1=prev[:, :, sh:NT], data2=prev[:, :, 0:NT - sh], op=nl.add,
                               engine=nisa.vector_engine)
            sh *= 2
        # ngi = 0.5 - incl_e(t), incl = rank + mem, rank = wit + (inc - tot): the lane-token bias (_lane_tokens).
        ngi = nl.ndarray((128, EN), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ngi, data1=inc.ap(pattern=[[EN, 128], [1, EN]], offset=0), data2=tot, op=nl.subtract,
                           engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=ngi, data1=ngi, data2=wit, op=nl.add, engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=ngi, data1=ngi, data2=mem, op=nl.add, engine=nisa.vector_engine)
        nisa.tensor_scalar(dst=ngi, data=ngi, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=0.5,
                           engine=nisa.vector_engine)
        ngi_h = nl.ndarray((El, 128, NT), dtype=f32, buffer=nl.private_hbm)  # for the loop's dynamic expert
        nisa.dma_copy(dst=ngi_h.ap(pattern=[[NT, 128], [128 * NT, El], [1, NT]], offset=0), src=ngi)
        return dict(loc_h=loc_h, ngi=ngi, ngi_h=ngi_h, inc=inc)

    @nki.jit
    def moe_ep_kernel(x, topi, wts, lmap, gu, sgu, dn, sdn, LW: int, LW2: int, PMAX: int, act: int, lim: float,
                      rev: int, tsc: int = 0, spl: int = 0):
        """The dequantize-first kernel. x bf16 [C, H] (C a multiple of 128); topi int32 [C, K] each token's experts and
        wts bf16 [C, K] their routing weights; lmap int32 [1, E + 1]: each expert's index among this rank's El local
        experts, El for another rank's and for the padding expert E (local_map; data, so every rank traces the same
        graph); gu, sgu, dn, sdn: the local experts (pack(); sgu / sdn are the tile scales tsg / tsd when tsc is 1);
        LW lanes per first pass (128 or 256), LW2 per big overflow pass (128 .. 512): an expert's pairs past its
        first LW take passes of LW2 lanes and a last one of LW lanes when what is left fits it; PMAX = max_passes(C,
        K, El, LW2), the big overflow table's length; rev: the source revision, so that the compile-cache key sees
        an edited kernel.
        Returns bf16 [C, H] (with 128 more rows at LNC 2): per token the sum over its pairs whose expert is local of
        bf16(w expert(x)), added in the kernel's pass order (bf16 read-modify-writes), 0 for a token with none.

        0. The plan (_membership_plan): per-expert counts n_e, the passes ceil(n_e / LW), and the overflow passes past
           each expert's first (their table: expert and first rank).
        1. out is zeroed.
        2. Each local expert's first pass, static (all El of them run, also an expert with no pair here: its lanes are
           all empty), then a device loop over the overflow passes (trip count from the plan, so any routing runs
           exactly). A pass: its lanes' tokens (_lane_tokens), their routing weights (_lane_weights), the x rows
           gathered, _pass, its outputs times the weights added into out at the lanes' tokens."""
        C, H = x.shape
        K = topi.shape[1]
        E = lmap.shape[1]
        El = gu.shape[0]
        M = gu.shape[2]
        CT = H // 128
        NS = LW // 128
        NT = C // 128
        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        NS2 = LW2 // 128
        LB2 = 7  # LW2 = 2 ** LB2 (128, 256 or 512)
        while (1 << LB2) < LW2:
            LB2 += 1
        L = _lnc_setup(spl, M, H, [LW, LW2])  # first: the exchange buffers at the same address on both cores
        sels = _consts()
        # (dict literals with explicit keys: the NKI tracer does not expand **)
        S = dict(H=H, M=M, CT=CT, LW=LW, NS=NS, gu=gu, sgu=sgu, dn=dn, sdn=sdn, sels=sels, act=act, lim=lim, tsc=tsc,
                 rcv=_rcv(L["rcv"], LW), sp=L["sp"], pid=L["pid"], wr=L["wr"])
        S2 = dict(H=H, M=M, CT=CT, LW=LW2, NS=NS2, gu=gu, sgu=sgu, dn=dn, sdn=sdn, sels=sels, act=act, lim=lim,
                  tsc=tsc, rcv=_rcv(L["rcv"], LW2), sp=L["sp"], pid=L["pid"], wr=L["wr"])
        S["dmy"] = L["npg"] == 2
        S2["dmy"] = L["npg"] == 2

        # 0. The plan.
        plan = _membership_plan(topi, lmap, C, K, E, El)
        loc_h, ngi, ngi_h, inc = plan["loc_h"], plan["ngi"], plan["ngi_h"], plan["inc"]
        # Overflow passes per expert (partition 0), n_e = inc[:, e, NT - 1], past its first LW ranks r = max(n_e - LW,
        # 0): nb = floor(r / LW2) + [r mod LW2 > LW] passes of LW2 lanes, then ns = [what is left > 0] one of LW lanes.
        cnt = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt, src=inc[0:1, :, NT - 1], engine=nisa.vector_engine)
        rf = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rf, data=cnt, op0=nl.add, operand0=float(-LW), op1=nl.maximum, operand1=0.0,
                           engine=nisa.vector_engine)
        ri = nl.ndarray((1, El), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ri, src=rf, engine=nisa.vector_engine)
        qi = nl.ndarray((1, El), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qi, data=ri, op0=nl.right_shift, operand0=LB2)
        qf = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qf, src=qi, engine=nisa.vector_engine)
        rem = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)  # r - q LW2
        nisa.scalar_tensor_tensor(dst=rem, data=qf, op0=nl.multiply, operand0=float(-LW2), op1=nl.add, operand1=rf)
        big = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)  # [rem > LW]
        nisa.tensor_scalar(dst=big, data=rem, op0=nl.greater, operand0=float(LW), engine=nisa.vector_engine)
        nb = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=nb, data1=qf, data2=big, op=nl.add, engine=nisa.vector_engine)
        nsm = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)  # [rem > 0] - [rem > LW]
        nisa.tensor_scalar(dst=nsm, data=rem, op0=nl.greater, operand0=0.0, engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=nsm, data1=nsm, data2=big, op=nl.subtract, engine=nisa.vector_engine)
        nisa.tensor_scalar(dst=nsm, data=nsm, op0=nl.maximum, operand0=0.0, engine=nisa.vector_engine)
        b0 = nl.ndarray((1, El + 1), dtype=f32, buffer=nl.sbuf)  # first rank of each expert's big passes: LW
        nisa.memset(dst=b0, value=float(LW))
        b1 = nl.ndarray((1, El + 1), dtype=f32, buffer=nl.sbuf)  # ... of its small pass: LW + nb LW2
        nisa.memset(dst=b1, value=float(LW))
        nisa.scalar_tensor_tensor(dst=b1[:, 0:El], data=nb, op0=nl.multiply, operand0=float(LW2), op1=nl.add,
                                  operand1=b0[:, 0:El])
        tb = _ovtable(nb, b0, LW2, El, PMAX)
        ts_ = _ovtable(nsm, b1, LW, El, El)
        # Constants of the lane-token count.
        jrow = []
        for sb in range(max(NS, NS2)):
            ji = nl.ndarray((128, 128), dtype=i32, buffer=nl.sbuf)
            nisa.iota(dst=ji, pattern=[[1, 128]], offset=sb * 128, channel_multiplier=0)
            jr = nl.ndarray((128, 128), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=jr, src=ji, engine=nisa.vector_engine)
            jrow.append(jr)
        ones1 = nl.ndarray((128, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones1, value=1.0)
        Pd = dict(NT=NT, C=C, K=K, jrow=jrow, ones1=ones1, loc_h=loc_h, wts=wts)

        # 1. out = 0 (with two programs, 128 dummy rows past C: _dummy_lanes).
        if L["npg"] == 2:
            C = C + 128
        out = nl.ndarray((C, H), dtype=x.dtype, buffer=nl.shared_hbm)
        _zero_out(out, C, H, L)

        # 2. Each local expert's first pass (static), then the overflow passes in device loops.
        for e in range(El):
            ts = nl.ndarray((128, NS), dtype=i32, buffer=nl.sbuf)
            for sb in range(NS):
                _lane_tokens(S, Pd, ngi, e * NT, sb, ts)
            w = nl.ndarray((128, NS), dtype=f32, buffer=nl.sbuf)
            _lane_weights(S, Pd, ts, float(e), w)
            xrj = []
            for sb in range(NS):
                xb = nl.ndarray((128, H), dtype=bf16, buffer=nl.sbuf)
                nisa.memset(dst=xb, value=0.0, engine=nisa.gpsimd_engine)
                xrj.append(xb)
            _pass(S, dict(ekind="static", e=e, x=x, ts=ts, xr=xrj, w=w, out=out))
        xrs = []  # the loops' x rows, zeroed once: a skipped (empty) lane keeps finite values
        for sb in range(NS2):
            xb = nl.ndarray((128, H), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=xb, value=0.0)
            xrs.append(xb)
        xrs1 = []  # the second loop's
        for sb in range(NS):
            xb = nl.ndarray((128, H), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=xb, value=0.0)
            xrs1.append(xb)
        rp = nisa.register_alloc()
        nisa.register_load(rp, tb["n"])
        T_ = dict(etab=tb["e"], eftab=tb["ef"], jtab=tb["j0"], ngi_h=ngi_h, x=x, xrs=xrs, out=out)

        def body(it):
            _ep_overflow_pass(S2, Pd, T_, it)

        nl.fori_loop(0, rp, body)
        rq = nisa.register_alloc()
        nisa.register_load(rq, ts_["n"])
        T1 = dict(etab=ts_["e"], eftab=ts_["ef"], jtab=ts_["j0"], ngi_h=ngi_h, x=x, xrs=xrs1, out=out)

        def body1(it):
            _ep_overflow_pass(S, Pd, T1, it)

        nl.fori_loop(0, rq, body1)
        _lnc_end(out, L)
        return out

    def _plan_small(topi, wts, lmap, C, K, E, El, LW):
        """The small-lane kernel's plan: _membership_plan, and two pass tables, one pass per expert and each in
        local-expert order (_ovtable with first rank 0): the experts with 1 .. LW pairs (a small-lane pass each) and
        the experts with more (a dequantize-first pass of 128 lanes each; C <= 128 rows, so no expert has more than
        128 pairs). Each table's count is an int32 SBUF scalar for a device loop, so an expert with no pair costs
        nothing and none is loaded twice."""
        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        NT = C // 128
        plan = _membership_plan(topi, lmap, C, K, E, El)
        loc_h, ngi_h, inc = plan["loc_h"], plan["ngi_h"], plan["inc"]
        cnt = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt, src=inc[0:1, :, NT - 1], engine=nisa.vector_engine)
        big = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)  # [n_e > LW]
        nisa.tensor_scalar(dst=big, data=cnt, op0=nl.greater, operand0=float(LW), engine=nisa.vector_engine)
        sml = nl.ndarray((1, El), dtype=f32, buffer=nl.sbuf)  # [n_e > 0] - [n_e > LW]
        nisa.tensor_scalar(dst=sml, data=cnt, op0=nl.greater, operand0=0.0, engine=nisa.vector_engine)
        nisa.tensor_tensor(dst=sml, data1=sml, data2=big, op=nl.subtract, engine=nisa.vector_engine)
        b0 = nl.ndarray((1, El + 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=b0, value=0.0)
        tsm = _ovtable(sml, b0, LW, El, El)
        tbg = _ovtable(big, b0, 128, El, El)
        ji = nl.ndarray((128, LW), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=ji, pattern=[[1, LW]], offset=0, channel_multiplier=0)
        jr = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=jr, src=ji, engine=nisa.vector_engine)
        jb = nl.ndarray((128, 128), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=jb, pattern=[[1, 128]], offset=0, channel_multiplier=0)
        jbf = nl.ndarray((128, 128), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=jbf, src=jb, engine=nisa.vector_engine)
        ones1 = nl.ndarray((128, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones1, value=1.0)
        return dict(NT=NT, C=C, K=K, loc_h=loc_h, wts=wts, ngi_h=ngi_h, tsm=tsm, tbg=tbg, jrow=jr, jrow_b=[jbf],
                    ones1=ones1)

    def _lanes_small(P, ngi, nt0, LW, ts):
        """ts [LW, 1] int32: the lanes' tokens (as _lane_tokens, on LW partitions)."""
        NT, C = P["NT"], P["C"]
        cn = nl.ndarray((LW, 1), dtype=nl.float32, buffer=nl.psum)
        for T in range(NT):
            sg = nl.ndarray((128, LW), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=sg, op=nl.sign, data=P["jrow"], bias=ngi[:, nt0 + T:nt0 + T + 1], scale=1.0)
            nisa.nc_matmul(dst=cn, stationary=sg, moving=P["ones1"], accumulate=(T > 0))
        tf = nl.ndarray((LW, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tf, data=cn, op0=nl.add, operand0=float(C), op1=nl.multiply, operand1=0.5,
                           engine=nisa.vector_engine)
        if P.get("dmy", False):
            _dummy_lanes(tf, C, LW)
        nisa.tensor_copy(dst=ts, src=tf, engine=nisa.vector_engine)

    def _weights_small(P, ts, e_cmp, LW, w):
        """w [LW, 1] fp32: the lanes' routing weights (as _lane_weights, on LW partitions)."""
        K = P["K"]
        lr = nl.ndarray((LW, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lr, src=P["loc_h"].ap(pattern=[[K, LW], [1, K]], offset=0,
                                                vector_offset=ts.ap(pattern=[[1, LW], [1, 1]], offset=0),
                                                indirect_dim=0), oob_mode=oob_mode.skip)
        wr = nl.ndarray((LW, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wr, src=P["wts"].ap(pattern=[[K, LW], [1, K]], offset=0,
                                              vector_offset=ts.ap(pattern=[[1, LW], [1, 1]], offset=0),
                                              indirect_dim=0), oob_mode=oob_mode.skip)
        mk = nl.ndarray((LW, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mk, data=lr, op0=nl.equal, operand0=e_cmp, engine=nisa.vector_engine)
        pr = nl.ndarray((LW, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pr, data1=mk, data2=wr, op=nl.multiply, engine=nisa.vector_engine)
        nisa.tensor_reduce(dst=w, op=nl.add, data=pr, axis=1)

    def _pass_small(S, e_dma, ts, w, xr, out):
        """One small-lane pass of a local expert over LW lanes (LW partitions): the lanes' x rows gathered into the
        pre-zeroed xr and transposed; per I-chunk m and for gate and up, the h-tile partial sums of the fp8 weights
        as stored (stationary [h, i]) with x^T moving, stacked in PSUM [i, c, lane], times their per-row tile scales
        (dsg, i on the partitions: a stride-0 read over the lanes), summed over c, rounded to bf16; the clamped SiLU
        product rounded to bf16 is a^T [i, m, lane]. Per 128-column tile of the output the I-chunk partial sums of
        the down weights as stored (stationary [i, h]) with a^T moving, times their scales (dsd, h on the
        partitions), summed over m, rounded to bf16, transposed back to [lane, h], multiplied by the lanes' routing
        weights in the drain (rounded once) and added into out at the lanes' tokens (dma_compute). e_dma: the SBUF
        int32 scalar of the expert's weight offset. The stacks of h-tiles (CG per PSUM tile, 2 KB per partition) and
        of I-chunks (MG) end at CT and M when their width does not divide them: at H = 6144 and 16 lanes CT = 48 is
        32 + 16."""
        H, M, CT, LW = S["H"], S["M"], S["CT"], S["LW"]
        gu, dsg, dn, dsd, act, lim = S["gu"], S["dsg"], S["dn"], S["dsd"], S["act"], S["lim"]
        f32, bf16, fp8, u8 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.uint8
        CG = min(CT, 512 // LW)  # h-tiles per PSUM stack
        # Split between the two physical cores as in _pass: gate_up over this program's half of the I-chunks, the
        # halves of a^T exchanged, down for its half of the 512-column output chunks from the whole a^T.
        sp, pid, wr = S.get("sp", False), S.get("pid", 0), S.get("wr", True)
        Mh, Q = M // 2, H // 512
        m_lo, m_hi = (pid * Mh, (pid + 1) * Mh) if sp else (0, M)
        q_lo, q_hi = (pid * (Q // 2), (pid + 1) * (Q // 2)) if sp else (0, Q)
        wom = oob_mode.error
        nisa.dma_copy(dst=xr, src=S["x"].ap(pattern=[[H, LW], [1, H]], offset=0,
                                             vector_offset=ts.ap(pattern=[[1, LW], [1, 1]], offset=0), indirect_dim=0),
                      oob_mode=oob_mode.skip)
        xT = nl.ndarray((128, CT, LW), dtype=bf16, buffer=nl.sbuf)
        for c4 in range(CT // 4):
            px = nl.ndarray((128, 4, LW), dtype=f32 if nisa.get_nc_version() == nisa.nc_version.gen2 else bf16,
                            buffer=nl.psum)
            for j in range(4):
                c = c4 * 4 + j
                nisa.nc_transpose(dst=px[:, j, :], data=xr[:, c * 128:(c + 1) * 128], engine=nisa.tensor_engine)
            nisa.activation(dst=xT[:, c4 * 4:(c4 + 1) * 4, :], op=nl.copy, data=px)
        aT = nl.ndarray((128, M, LW), dtype=bf16, buffer=nl.sbuf)
        for m in range(m_lo, m_hi):
            wq = nl.ndarray((128, 2, CT * 128), dtype=u8, buffer=nl.sbuf)
            nisa.dma_copy(dst=wq, src=gu.ap(pattern=[[M * 2 * CT * 128, 128], [1, 2 * CT * 128]],
                                            offset=m * 2 * CT * 128, scalar_offset=e_dma, indirect_dim=0),
                          oob_mode=wom)
            sc = nl.ndarray((128, 2, CT), dtype=f32, buffer=nl.sbuf)  # [i, g, c]
            nisa.dma_copy(dst=sc, src=dsg.ap(pattern=[[CT, 128], [M * 128 * CT, 2], [1, CT]], offset=m * 128 * CT,
                                             scalar_offset=e_dma, indirect_dim=0), oob_mode=wom)
            gs = []
            for g in range(2):
                acc = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
                for h0 in range(0, CT, CG):
                    cw = min(CG, CT - h0)  # the last stack is narrower when CG does not divide CT
                    pp = nl.ndarray((128, cw, LW), dtype=f32, buffer=nl.psum)
                    for c in range(h0, h0 + cw):
                        nisa.nc_matmul(dst=pp[:, c - h0, :], stationary=wq[:, g, c * 128:(c + 1) * 128].view(fp8),
                                       moving=xT[:, c, :], accumulate=False)
                    prod = nl.ndarray((128, cw, LW), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod, data1=pp, data2=sc.ap(pattern=[[2 * CT, 128], [1, cw], [0, LW]],
                                                                       offset=g * CT + h0),
                                       op=nl.multiply, engine=nisa.vector_engine)
                    if h0 == 0:
                        nisa.tensor_reduce(dst=acc, op=nl.add,
                                           data=prod.ap(pattern=[[cw * LW, 128], [1, LW], [LW, cw]], offset=0), axis=2)
                    else:
                        part = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=part, op=nl.add,
                                           data=prod.ap(pattern=[[cw * LW, 128], [1, LW], [LW, cw]], offset=0), axis=2)
                        nisa.tensor_tensor(dst=acc, data1=acc, data2=part, op=nl.add, engine=nisa.vector_engine)
                gs.append(acc)
            gc = nl.ndarray((128, LW), dtype=bf16, buffer=nl.sbuf)
            uc = nl.ndarray((128, LW), dtype=bf16, buffer=nl.sbuf)
            if act == 1:
                nisa.tensor_scalar(dst=gc, data=gs[0], op0=nl.minimum, operand0=lim, engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=uc, data=gs[1], op0=nl.minimum, operand0=lim, op1=nl.maximum, operand1=-lim,
                                   engine=nisa.vector_engine)
            else:
                nisa.tensor_copy(dst=gc, src=gs[0], engine=nisa.vector_engine)
                nisa.tensor_copy(dst=uc, src=gs[1], engine=nisa.vector_engine)
            sl = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sl, op=nl.silu, data=gc)
            nisa.tensor_tensor(dst=aT[:, m, :], data1=sl, data2=uc, op=nl.multiply, engine=nisa.vector_engine)
        rcv = S["rcv"] if sp else aT  # (no inner function: see _pass)
        if sp:  # the other program's half of a^T into rcv
            nisa.sendrecv(src=aT[:, m_lo:m_hi, :], dst=rcv, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
        o_lo = (1 - pid) * Mh if sp else 0

        ys = nl.ndarray((LW, H), dtype=bf16, buffer=nl.sbuf)
        for q in range(q_lo, q_hi):
            dq8 = nl.ndarray((128, M, 512), dtype=u8, buffer=nl.sbuf)
            nisa.dma_copy(dst=dq8, src=dn.ap(pattern=[[M * H, 128], [H, M], [1, 512]], offset=q * 512,
                                             scalar_offset=e_dma, indirect_dim=0), oob_mode=wom)
            sd = nl.ndarray((128, 4, M), dtype=f32, buffer=nl.sbuf)  # [h, the chunk's 4 h-tiles, m]
            nisa.dma_copy(dst=sd, src=dsd.ap(pattern=[[CT * M, 128], [M, 4], [1, M]], offset=q * 4 * M,
                                             scalar_offset=e_dma, indirect_dim=0), oob_mode=wom)
            # The transposes write py: fp32 PSUM on gen2, the input's bf16 from gen3 on (a transpose's destination
            # dtype must match its input there); the same bf16 values.
            py = nl.ndarray((LW, 512), dtype=f32 if nisa.get_nc_version() == nisa.nc_version.gen2 else bf16,
                            buffer=nl.psum)
            MG = min(M, 512 // LW)  # I-chunks per PSUM stack
            for hh in range(4):
                yt = nl.ndarray((128, LW), dtype=bf16, buffer=nl.sbuf)
                ya = None
                for m0 in range(0, M, MG):
                    pd = nl.ndarray((128, MG, LW), dtype=f32, buffer=nl.psum)
                    for m in range(m0, m0 + MG):
                        a_src, a_m = (aT, m) if (not sp or m_lo <= m < m_hi) else (rcv, m - o_lo)
                        nisa.nc_matmul(dst=pd[:, m - m0, :], stationary=dq8[:, m, hh * 128:(hh + 1) * 128].view(fp8),
                                       moving=a_src[:, a_m, :], accumulate=False)
                    prod = nl.ndarray((128, MG, LW), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod, data1=pd, data2=sd.ap(pattern=[[4 * M, 128], [1, MG], [0, LW]],
                                                                       offset=hh * M + m0),
                                       op=nl.multiply, engine=nisa.vector_engine)
                    red = prod.ap(pattern=[[MG * LW, 128], [1, LW], [LW, MG]], offset=0)
                    if MG == M:  # one stack: reduced straight to bf16
                        nisa.tensor_reduce(dst=yt, op=nl.add, data=red, axis=2)
                    elif m0 == 0:
                        ya = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=ya, op=nl.add, data=red, axis=2)
                    else:
                        part = nl.ndarray((128, LW), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=part, op=nl.add, data=red, axis=2)
                        if m0 + MG < M:
                            nisa.tensor_tensor(dst=ya, data1=ya, data2=part, op=nl.add, engine=nisa.vector_engine)
                        else:  # the last stack: the fp32 sum rounded once
                            nisa.tensor_tensor(dst=yt, data1=ya, data2=part, op=nl.add, engine=nisa.vector_engine)
                nisa.nc_transpose(dst=py[:, hh * 128:(hh + 1) * 128], data=yt, engine=nisa.tensor_engine)
            nisa.activation(dst=ys[:, q * 512:(q + 1) * 512], op=nl.copy, data=py, scale=w)
        h_lo, hw = (pid * (H // 2), H // 2) if sp else (0, H)  # this program's output columns
        if wr:  # unsplit with two programs: program 0 alone writes
            dst = out.ap(pattern=[[H, LW], [1, hw]], offset=h_lo,
                         vector_offset=ts.ap(pattern=[[1, LW], [1, 1]], offset=0), indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, ys[:, h_lo:h_lo + hw]], reduce_op=nl.add, oob_mode=oob_mode.skip)

    def _table_pass(P, tab, it, LWp):
        """Pass `it` of a two-table plan: its expert (int32 SBUF scalar, and fp32 on LWp partitions) and the expert's
        lane-token bias rows (its first rank is 0)."""
        e_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=tab["e"].ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=it, indirect_dim=0))
        ef = nl.ndarray((LWp, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ef, src=tab["ef"].ap(pattern=[[0, LWp], [1, 1]], offset=0, scalar_offset=it, indirect_dim=0))
        ng = nl.ndarray((128, P["NT"]), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ng, src=P["ngi_h"].ap(pattern=[[P["NT"], 128], [1, P["NT"]]], offset=0, scalar_offset=e_sb,
                                                indirect_dim=0))
        return e_sb, ef, ng

    @nki.jit
    def moe_ep_small_kernel(x, topi, wts, lmap, gu, dsg, dn, dsd, sgu, sdn, LW: int, act: int, lim: float, rev: int,
                            tsc: int = 1, spl: int = 0):
        """The small-lane kernel, for C <= 128 rows with moe_ep_kernel's contract (x, topi, wts, lmap, the output),
        every local expert with pairs run exactly once and nothing run for one without: experts with 1 .. LW pairs
        by a small-lane pass (_pass_small: the per-row scales dsg / dsd, the fp8 weights as stored, no
        dequantization), experts with more by one dequantize-first pass of 128 lanes (_pass: the scales sgu / sdn,
        the tile scales when tsc is 1), each kind in its own device loop over the plan's table (_plan_small). Per
        token the pairs are added small passes first, then the dequantized ones, each in local-expert order
        (emulate with small=True)."""
        C, H = x.shape
        K = topi.shape[1]
        E = lmap.shape[1]
        El = gu.shape[0]
        M = gu.shape[2]
        CT = H // 128
        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        L = _lnc_setup(spl, M, H, [LW, 128])  # first: the exchange buffers at the same address on both cores
        P = _plan_small(topi, wts, lmap, C, K, E, El, LW)
        S = dict(H=H, M=M, CT=CT, LW=LW, gu=gu, dsg=dsg, dn=dn, dsd=dsd, act=act, lim=lim, x=x, rcv=_rcv(L["rcv"], LW),
                 sp=L["sp"], pid=L["pid"], wr=L["wr"])
        SB = dict(H=H, M=M, CT=CT, LW=128, NS=1, gu=gu, sgu=sgu, dn=dn, sdn=sdn, sels=_consts(), act=act, lim=lim,
                  tsc=tsc, rcv=_rcv(L["rcv"], 128), sp=L["sp"], pid=L["pid"], wr=L["wr"])
        Pd = dict(NT=P["NT"], C=C, K=K, jrow=P["jrow_b"], ones1=P["ones1"], loc_h=P["loc_h"], wts=wts)
        P["dmy"] = L["npg"] == 2
        SB["dmy"] = L["npg"] == 2
        if L["npg"] == 2:  # 128 dummy rows past C (_dummy_lanes)
            C = C + 128
        out = nl.ndarray((C, H), dtype=x.dtype, buffer=nl.shared_hbm)
        _zero_out(out, C, H, L)
        xrs = nl.ndarray((LW, H), dtype=bf16, buffer=nl.sbuf)  # the small loop's x rows, zeroed once
        nisa.memset(dst=xrs, value=0.0)
        xrb = nl.ndarray((128, H), dtype=bf16, buffer=nl.sbuf)  # the dequantize-first loop's
        nisa.memset(dst=xrb, value=0.0)
        rs = nisa.register_alloc()
        nisa.register_load(rs, P["tsm"]["n"])

        def body_s(it):
            e_sb, ef, ng = _table_pass(P, P["tsm"], it, LW)
            ts = nl.ndarray((LW, 1), dtype=i32, buffer=nl.sbuf)
            _lanes_small(P, ng, 0, LW, ts)
            w = nl.ndarray((LW, 1), dtype=f32, buffer=nl.sbuf)
            _weights_small(P, ts, ef, LW, w)
            _pass_small(S, e_sb, ts, w, xrs, out)

        nl.fori_loop(0, rs, body_s)
        rb = nisa.register_alloc()
        nisa.register_load(rb, P["tbg"]["n"])

        def body_b(it):
            e_sb, ef, ng = _table_pass(P, P["tbg"], it, 128)
            ts = nl.ndarray((128, 1), dtype=i32, buffer=nl.sbuf)
            _lane_tokens(SB, Pd, ng, 0, 0, ts)
            w = nl.ndarray((128, 1), dtype=f32, buffer=nl.sbuf)
            _lane_weights(SB, Pd, ts, ef, w)
            _pass(SB, dict(ekind="dyn", e_sb=e_sb, x=x, ts=ts, xr=[xrb], w=w, out=out))

        nl.fori_loop(0, rb, body_b)
        _lnc_end(out, L)
        return out

else:
    moe_ep_kernel = moe_ep_small_kernel = None

# -- end of the kernels

# The kernels' source revision, passed to them as the static `rev`: the compile-cache key ignores kernel source, so an
# edited kernel would otherwise reuse a stale compiled graph. Computed at import, so a traced caller reads a constant.
REV = kernel_rev(__file__, "if nki is not None:\n    DGU = ", "# -- end of the kernels")


def kernel():
    """The dequantize-first NKI kernel (raises where the NKI package is missing)."""
    if moe_ep_kernel is None:
        raise RuntimeError("the expert-parallel MoE kernel needs the nki package (the Neuron venv)")
    return moe_ep_kernel


def small_kernel():
    """The small-lane NKI kernel (raises where the NKI package is missing)."""
    if moe_ep_small_kernel is None:
        raise RuntimeError("the expert-parallel MoE kernel needs the nki package (the Neuron venv)")
    return moe_ep_small_kernel


# --- calling the kernels ----------------------------------------------------------------------------------------

def grid() -> int:
    """The grid every kernel of this module is launched at: the runtime's LNC (platform.nki_grid, 2 on trn2). At LNC 2
    the kernels see two programs (_lnc_setup), as the other LNC-2 kernels of this repository do."""
    from .. import platform

    return platform.nki_grid()


def _lnc2() -> bool:
    """The kernels launch at grid 2 (trn2), where they return 128 dummy rows past their input's (_dummy_lanes);
    False on a host with no runtime configured (tests)."""
    try:
        return grid() == 2
    except RuntimeError:
        return False


def split(M: int | None = None, H: int | None = None) -> int:
    """1 when the kernels split their work over the two physical cores of an LNC 2 logical core (platform.LNC_SPLIT
    names moe_ep): each program computes gate_up for half of the I-chunks and the down projection for half of the
    output columns, with the two halves of a^T exchanged between the cores (_pass), the unsplit arithmetic bit for
    bit. Part of the graph key (the kernels' `spl` argument). M (I-chunks) and H: the split needs both halves whole
    (M and H / 512 even); otherwise the call runs unsplit."""
    from .. import platform

    try:
        lnc = platform.nki_grid()
    except RuntimeError:  # no runtime configured (host tests, emulation): nothing is launched
        return 0
    if M is not None and (M % 2 or (H // 512) % 2):
        return 0
    return int(lnc == 2 and platform.lnc_split("moe_ep"))


def kernel_inputs(x, topv, topi, blob, lmap, act: int = 1, lim: float = 10.0, LW: int | None = None,
                  LW2: int | None = None, tsc: bool | None = None) -> dict:
    """moe_ep_kernel's arguments for x [C, H] (C a multiple of 128), routing [C, K], the local experts' pack() blob
    and lmap int32 [1, E + 1] (local_map). tsc (default tile_scales(blob)): the tile-scale form."""
    C, K = topi.shape
    El = blob["gu"].shape[0]
    LW = LW or lanes(C)
    LW2 = LW2 or overflow_lanes(LW, blob["gu"].shape[2], x.shape[1])
    PM = max_passes(C, K, El, LW2)
    tsc = tile_scales(blob) if tsc is None else tsc
    sg, sd = (blob["tsg"], blob["tsd"]) if tsc else (blob["sgu"], blob["sdn"])
    args = dict(x=x, topi=topi.to(torch.int32), wts=topv.to(torch.bfloat16), lmap=lmap.to(torch.int32),
                gu=blob["gu"], sgu=sg, dn=blob["dn"], sdn=sd, LW=LW, LW2=LW2, PMAX=PM,
                act=act, lim=float(lim), rev=REV, tsc=int(tsc))
    if split(blob["gu"].shape[2], x.shape[1]):  # only then, so an unsplit call's arguments are the plain ones
        args["spl"] = 1
    return args


def small_inputs(x, topv, topi, blob, lmap, act: int = 1, lim: float = 10.0) -> dict:
    """moe_ep_small_kernel's arguments (the same inputs as kernel_inputs, x at most 128 rows after padding)."""
    tsc = tile_scales(blob)
    sg, sd = (blob["tsg"], blob["tsd"]) if tsc else (blob["sgu"], blob["sdn"])
    args = dict(x=x, topi=topi.to(torch.int32), wts=topv.to(torch.bfloat16), lmap=lmap.to(torch.int32),
                gu=blob["gu"], dsg=blob["dsg"], dn=blob["dn"], dsd=blob["dsd"], sgu=sg, sdn=sd, LW=SMALL_LW,
                act=act, lim=float(lim), rev=REV, tsc=int(tsc))
    if split(blob["gu"].shape[2], x.shape[1]):
        args["spl"] = 1
    return args


def moe_ep(x, topv, topi, blob, lmap, act: int = 1, lim: float = 10.0) -> torch.Tensor:
    """This rank's share of the routed experts' output for x [T, H] inside the caller's graph (one kernel call: the
    small-lane kernel for at most 128 rows, else the dequantize-first one). The rows are padded to a multiple of 128
    and routed to expert E, lmap's no-rank entry, with weight 0."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    T = x.shape[0]
    pad = -T % P
    if pad:
        x = torch.cat([x, x.new_zeros(pad, x.shape[1])])
        topi = torch.cat([topi, topi.new_full((pad, topi.shape[1]), lmap.shape[1] - 1)])
        topv = torch.cat([topv, topv.new_zeros(pad, topv.shape[1])])
    if uses_small(T):
        out = wrap_nki(small_kernel())[grid()](**small_inputs(x, topv, topi, blob, lmap, act, lim))
    else:
        out = wrap_nki(kernel())[grid()](**kernel_inputs(x, topv, topi, blob, lmap, act, lim))
    if _lnc2():  # 128 dummy rows past the input's (_dummy_lanes)
        return out[:T]
    return out[:T] if pad else out
