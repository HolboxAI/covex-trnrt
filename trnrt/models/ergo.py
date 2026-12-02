"""Amazon Ergo (ErgoForCausalLM) MXFP4 reference model and TP=64 sharding math.

Implements exact mathematical semantics from config.json and published checkpoint shapes:
- Hybrid attention: 48 local sliding-window (W=512, GPT-J complex RoPE) + 16 global NoPE
  layers (`(layer_idx + 1) % global_attention_every_n_layers == 0`), GQA 64Q / 8KV, d=128.
- FP32 residual stream with variance-preserving ErgoResidual gates (sigmoid beta, sqrt(1-beta^2) alpha).
- Layer 0 dense non-gated ReLU^2 FFN; layers 1..63 MoE (256 routed experts, top-8 sigmoid_topk with
  router_bias and scaling factor sqrt(8), non-gated ReLU^2, per-expert F32 RMSNorm, BF16 shared expert).
- Packed U8 OCP MXFP4 (E2M1 nibbles + E8M0 block-32 scales) supporting exact TP=64 sharding (Is=64).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

MXFP4_BLOCK = 32
E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_POS = torch.tensor(E2M1_VALUES[:8], dtype=torch.float32)
_E2M1_TABLE = torch.tensor(E2M1_VALUES, dtype=torch.float32)


def pack_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a floating-point weight [..., K] (K % 32 == 0) into packed U8 MXFP4 and E8M0 scales.

    Byte layout matches OCP MXFP4 / AWS NKI: low nibble (bits 0..3) is even index, high nibble (bits 4..7)
    is odd index. Scale byte `s` represents 2^(s - 127).
    """
    if weight.shape[-1] % MXFP4_BLOCK != 0:
        raise ValueError(f"Last dimension {weight.shape[-1]} must be divisible by {MXFP4_BLOCK}")
    wf = weight.detach().float()
    orig_prefix = wf.shape[:-1]
    k_dim = wf.shape[-1]
    blocks = wf.reshape(*orig_prefix, k_dim // MXFP4_BLOCK, MXFP4_BLOCK)

    amax = blocks.abs().amax(dim=-1)
    # Choose E8M0 exponent so max block magnitude maps <= 6.0 (max representable E2M1 value).
    exp_f = torch.where(amax > 0.0, torch.ceil(torch.log2(amax / 6.0)), torch.full_like(amax, -127.0))
    exp_i = (exp_f + 127.0).clamp(0, 254).to(torch.int64)
    scale_val = torch.exp2((exp_i - 127).float()).unsqueeze(-1)
    scaled = torch.where(scale_val > 0.0, blocks / scale_val, torch.zeros_like(blocks))

    sign = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs()
    pos_lut = _E2M1_POS.to(device=mag.device)
    # Nearest E2M1 magnitude code in 0..7.
    mag_code = (mag.unsqueeze(-1) - pos_lut).abs().argmin(dim=-1).to(torch.uint8)
    codes = (sign | mag_code).reshape(*orig_prefix, k_dim)
    even = codes[..., 0::2]
    odd = codes[..., 1::2]
    packed = (even | (odd << 4)).contiguous()
    return packed, exp_i.to(torch.uint8).contiguous()


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize packed U8 [..., K//2] and E8M0 scale U8 [..., K//32] -> floating tensor [..., K]."""
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed/scale, got {packed.dtype}/{scale.dtype}")
    prefix = packed.shape[:-1]
    half_k = packed.shape[-1]
    k_dim = half_k * 2
    if k_dim % MXFP4_BLOCK != 0 or scale.shape != (*prefix, k_dim // MXFP4_BLOCK):
        raise ValueError(f"Shape mismatch: packed={tuple(packed.shape)}, scale={tuple(scale.shape)}")

    lut = _E2M1_TABLE.to(device=packed.device)
    p_int = packed.to(torch.int64)
    even = lut[p_int & 0x0F]
    odd = lut[(p_int >> 4) & 0x0F]
    unpacked = torch.stack((even, odd), dim=-1).reshape(*prefix, k_dim // MXFP4_BLOCK, MXFP4_BLOCK)

    # E8M0 byte s -> float32 2^(s - 127); byte 255 represents NaN per OCP MX spec.
    s_i32 = scale.to(torch.int32)
    sc = torch.where(
        s_i32 == 255,
        torch.full_like(s_i32, float("nan"), dtype=torch.float32),
        torch.exp2((s_i32 - 127).float()),
    )
    return (unpacked * sc.unsqueeze(-1)).reshape(*prefix, k_dim).to(dtype)


@dataclass(frozen=True)
class ErgoConfig:
    """Model hyperparameters matching Amazon-FMR/Ergo config.json."""

    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_dense_blocks: int = 1
    first_dense_intermediate_size: int = 32768
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 2.8284271247461903
    moe_expert_output_rms_norm: bool = True
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    global_attention_every_n_layers: int = 4
    local_attention_window: int = 512
    global_attention_scale: float | None = None
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1000000.0
    quant_method: str = "mxfp4"

    @classmethod
    def from_json(cls, path: str | Path) -> ErgoConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        qcfg = raw.get("quantization_config") or {}
        return cls(
            vocab_size=int(raw.get("vocab_size", 262144)),
            hidden_size=int(raw.get("hidden_size", 8192)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 64)),
            num_dense_blocks=int(raw.get("num_dense_blocks", 1)),
            first_dense_intermediate_size=int(raw.get("first_dense_intermediate_size", 32768)),
            moe_intermediate_size=int(raw.get("moe_intermediate_size", 4096)),
            shared_intermediate_size=int(raw.get("shared_intermediate_size", 8192)),
            num_experts=int(raw.get("num_experts", 256)),
            num_experts_per_tok=int(raw.get("num_experts_per_tok", 8)),
            moe_routed_scaling_factor=float(raw.get("moe_routed_scaling_factor", math.sqrt(8.0))),
            moe_expert_output_rms_norm=bool(raw.get("moe_expert_output_rms_norm", True)),
            num_attention_heads=int(raw.get("num_attention_heads", 64)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 128)),
            global_attention_every_n_layers=int(raw.get("global_attention_every_n_layers", 4)),
            local_attention_window=int(raw.get("local_attention_window", 512)),
            global_attention_scale=raw.get("global_attention_scale"),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-12)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            quant_method=str(qcfg.get("quant_method", "mxfp4")),
        )

    def is_local_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.num_dense_blocks


class ErgoRMSNorm(nn.Module):
    """FP32 RMSNorm keeping FP32 output (residual stream precision)."""

    def __init__(self, dim: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.weight.shape, self.weight.float(), self.eps)


class ErgoComputeRMSNorm(nn.Module):
    """FP32-scaled RMSNorm preserving input compute dtype."""

    def __init__(self, dim: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight.float(), self.eps).to(x.dtype)


class ErgoResidual(nn.Module):
    """Variance-preserving residual gate in FP32 matching NeMo/SGLang Ergo."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        scale = self.scale.float()
        beta = torch.sigmoid(scale)
        small_beta = torch.sigmoid(scale.clamp(max=1.0))
        direct = torch.sqrt(1.0 - small_beta * small_beta)
        src_scale = scale.clamp(min=1.0, max=80.0)
        src_tail = beta * torch.sqrt(2.0 * torch.exp(-src_scale) + torch.exp(-2.0 * src_scale))
        tail_exp = torch.exp(-0.5 * scale.clamp(min=80.0))
        ext_tail = beta * tail_exp * torch.sqrt(2.0 + tail_exp * tail_exp)
        tail = torch.where(scale <= 80.0, src_tail, ext_tail)
        alpha = torch.where(scale < 1.0, direct, tail)
        return beta * branch.float() + alpha * residual.float()


class ErgoRotaryTable(nn.Module):
    """Interleaved adjacent-pair RoPE built in FP64 on CPU and cached as complex64."""

    def __init__(self, head_dim: int, max_positions: int, theta: float) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_positions = int(max_positions)
        self.theta = float(theta)
        self._table_len = 0
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        if self._cos is None or max_pos > self._table_len:
            n = max(max_pos, 4096)
            channels = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
            inv = 1.0 / (self.theta ** (channels / self.head_dim))
            idx = torch.arange(n, dtype=torch.int64)
            angles = torch.outer(idx.double(), inv.double())
            freqs = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
            self._cos = freqs.real.contiguous()
            self._sin = freqs.imag.contiguous()
            self._table_len = n
        dev = positions.device
        if self._cos.device != dev:
            self._cos = self._cos.to(dev)
            self._sin = self._sin.to(dev)
            assert self._sin is not None
        return self._cos[positions], self._sin[positions]  # type: ignore[index]


def apply_gptj_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply complex adjacent-pair rotation to x [..., heads, head_dim]."""
    c = cos.unsqueeze(-2)
    s = sin.unsqueeze(-2)
    xf = x.float()
    even = xf[..., 0::2]
    odd = xf[..., 1::2]
    out_even = even * c - odd * s
    out_odd = even * s + odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(x.dtype)


class ErgoAttention(nn.Module):
    """Unsharded GQA reference matching Amazon-FMR/Ergo published weights."""

    def __init__(self, cfg: ErgoConfig, layer_idx: int, rotary: ErgoRotaryTable | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.is_local = cfg.is_local_layer(layer_idx)
        self.scaling = float(cfg.head_dim) ** -0.5
        if not self.is_local and cfg.global_attention_scale is not None:
            self.scaling *= float(cfg.global_attention_scale)
        self.q_width = cfg.num_attention_heads * cfg.head_dim
        self.kv_width = cfg.num_key_value_heads * cfg.head_dim
        self.wqkv = nn.Linear(cfg.hidden_size, self.q_width + 2 * self.kv_width, bias=False, dtype=torch.bfloat16)
        self.wo = nn.Linear(self.q_width, cfg.hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = ErgoComputeRMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = ErgoComputeRMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.rotary = rotary or ErgoRotaryTable(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Forward pass on [B, S, H]."""
        bsz, seq, _ = x.shape
        qkv = self.wqkv(x.to(torch.bfloat16))
        q, k, v = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        q = self.q_norm(q.view(bsz, seq, self.cfg.num_attention_heads, self.cfg.head_dim))
        k = self.k_norm(k.view(bsz, seq, self.cfg.num_key_value_heads, self.cfg.head_dim))
        v = v.view(bsz, seq, self.cfg.num_key_value_heads, self.cfg.head_dim)
        if self.is_local:
            cos, sin = self.rotary.cos_sin(positions)
            q = apply_gptj_rope(q, cos, sin)
            k = apply_gptj_rope(k, cos, sin)
        rep = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        k_rep = k.repeat_interleave(rep, dim=2)
        v_rep = v.repeat_interleave(rep, dim=2)

        idx = torch.arange(seq, device=x.device)
        dist = idx[:, None] - idx[None, :]
        mask = dist >= 0
        if self.is_local:
            mask = mask & (dist < self.cfg.local_attention_window)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k_rep.transpose(1, 2),
            v_rep.transpose(1, 2),
            attn_mask=mask,
            scale=self.scaling,
            is_causal=False,
        )
        return self.wo(attn_out.transpose(1, 2).contiguous().view(bsz, seq, self.q_width))

    def shard_weights_tp64(self, rank: int) -> dict[str, torch.Tensor]:
        """Extract TP=64 weights for one rank: 1 Q head, 1 replicated KV head."""
        if not 0 <= rank < 64:
            raise ValueError(f"rank must be in 0..63, got {rank}")
        if self.cfg.num_attention_heads != 64 or self.cfg.num_key_value_heads != 8:
            raise ValueError("TP=64 expects 64 Q heads and 8 KV heads")
        d = self.cfg.head_dim
        kv_idx = rank // 8
        q_w = self.wqkv.weight[rank * d : (rank + 1) * d]
        k_w = self.wqkv.weight[self.q_width + kv_idx * d : self.q_width + (kv_idx + 1) * d]
        v_off = self.q_width + self.kv_width
        v_w = self.wqkv.weight[v_off + kv_idx * d : v_off + (kv_idx + 1) * d]
        wo_w = self.wo.weight[:, rank * d : (rank + 1) * d]
        return {
            "wqkv": torch.cat((q_w, k_w, v_w), dim=0).detach().contiguous(),
            "wo": wo_w.detach().contiguous(),
            "q_norm": self.q_norm.weight.detach().float().contiguous(),
            "k_norm": self.k_norm.weight.detach().float().contiguous(),
        }


class ErgoDenseFFN(nn.Module):
    """Layer-0 dense non-gated ReLU^2 FFN."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.up(x.to(torch.bfloat16))
        act = F.relu(u.float()).square().to(u.dtype)
        return self.down(act)


def route_ergo_topk(
    x: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ergo sigmoid_topk routing in FP32 matching HF/SGLang rounding."""
    logits = x.float() @ gate_kernel.float()
    scores = torch.sigmoid(logits)
    choice = scores + router_bias.float()
    _, idx = torch.topk(choice, k=top_k, dim=-1, largest=True, sorted=True)
    w = torch.gather(scores, -1, idx)
    w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * float(scale)
    return w.to(torch.bfloat16).float(), idx


class ErgoMoELayer(nn.Module):
    """Reference Ergo MoE layer holding packed U8 MXFP4 routed experts + BF16 shared expert."""

    def __init__(self, cfg: ErgoConfig) -> None:
        super().__init__()
        self.cfg = cfg
        e, h, i_m, i_s = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, cfg.shared_intermediate_size
        # Published layout: gate_kernel [H, E], up_proj [E, I, H//2], down_proj [E, H, I//2].
        self.gate_kernel = nn.Parameter(torch.zeros(h, e, dtype=torch.bfloat16), requires_grad=False)
        self.router_bias = nn.Parameter(torch.zeros(e, dtype=torch.float32), requires_grad=False)
        self.up_proj = nn.Parameter(torch.zeros(e, i_m, h // 2, dtype=torch.uint8), requires_grad=False)
        self.up_proj_scale = nn.Parameter(
            torch.full((e, i_m, h // MXFP4_BLOCK), 127, dtype=torch.uint8), requires_grad=False
        )
        self.down_proj = nn.Parameter(torch.zeros(e, h, i_m // 2, dtype=torch.uint8), requires_grad=False)
        self.down_proj_scale = nn.Parameter(
            torch.full((e, h, i_m // MXFP4_BLOCK), 127, dtype=torch.uint8), requires_grad=False
        )
        self.expert_output_norm_scale = nn.Parameter(torch.ones(e, h, dtype=torch.float32), requires_grad=False)
        # Published shared_up_proj & shared_down_proj are [in, out].
        self.shared_up_proj = nn.Parameter(torch.zeros(h, i_s, dtype=torch.bfloat16), requires_grad=False)
        self.shared_down_proj = nn.Parameter(torch.zeros(i_s, h, dtype=torch.bfloat16), requires_grad=False)
        self.shared_norm = ErgoComputeRMSNorm(h, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact unsharded MoE output on [..., H]."""
        orig_shape = x.shape
        flat = x.reshape(-1, self.cfg.hidden_size).to(torch.bfloat16)
        weights, idx = route_ergo_topk(
            flat,
            self.gate_kernel,
            self.router_bias,
            self.cfg.num_experts_per_tok,
            self.cfg.moe_routed_scaling_factor,
        )
        routed = torch.zeros(flat.shape[0], self.cfg.hidden_size, device=flat.device, dtype=torch.float32)
        for t in range(flat.shape[0]):
            xt = flat[t : t + 1]
            for slot in range(self.cfg.num_experts_per_tok):
                e = int(idx[t, slot].item())
                w_up = dequant_mxfp4(self.up_proj[e], self.up_proj_scale[e], dtype=torch.bfloat16)
                w_dn = dequant_mxfp4(self.down_proj[e], self.down_proj_scale[e], dtype=torch.bfloat16)
                act = F.relu(F.linear(xt, w_up).float()).square().to(torch.bfloat16)
                out_e = F.linear(act, w_dn)
                if self.cfg.moe_expert_output_rms_norm:
                    out_e = F.rms_norm(
                        out_e,
                        (self.cfg.hidden_size,),
                        self.expert_output_norm_scale[e].float(),
                        self.cfg.rms_norm_eps,
                    ).to(torch.bfloat16)
                routed[t] += weights[t, slot] * out_e[0].float()

        su = flat @ self.shared_up_proj.to(torch.bfloat16)
        sa = F.relu(su.float()).square().to(torch.bfloat16)
        sd = sa @ self.shared_down_proj.to(torch.bfloat16)
        shared = self.shared_norm(sd).to(torch.bfloat16)
        return (routed + shared.float()).to(torch.bfloat16).reshape(orig_shape)

    def shard_weights_tp64(self, rank: int) -> dict[str, torch.Tensor]:
        """Shard packed MXFP4 routed experts + BF16 shared expert at TP=64 (Is=I/64).

        Because moe_intermediate_size=4096 -> Is=64 is a multiple of MXFP4_BLOCK=32, down_proj splits
        cleanly with 2 complete scale blocks per rank and zero partial blocks.
        """
        if not 0 <= rank < 64:
            raise ValueError(f"rank must be in 0..63, got {rank}")
        i_s_r = self.cfg.moe_intermediate_size // 64
        i_sh_r = self.cfg.shared_intermediate_size // 64
        r0, r1 = rank * i_s_r, (rank + 1) * i_s_r
        b0, b1 = r0 // 2, r1 // 2
        s0, s1 = r0 // MXFP4_BLOCK, r1 // MXFP4_BLOCK
        sh0, sh1 = rank * i_sh_r, (rank + 1) * i_sh_r
        return {
            "gate_kernel": self.gate_kernel.detach().contiguous(),
            "router_bias": self.router_bias.detach().contiguous(),
            "up_proj": self.up_proj[:, r0:r1, :].detach().contiguous(),
            "up_proj_scale": self.up_proj_scale[:, r0:r1, :].detach().contiguous(),
            "down_proj": self.down_proj[:, :, b0:b1].detach().contiguous(),
            "down_proj_scale": self.down_proj_scale[:, :, s0:s1].detach().contiguous(),
            "expert_output_norm_scale": self.expert_output_norm_scale.detach().contiguous(),
            "shared_up_proj": self.shared_up_proj[:, sh0:sh1].detach().contiguous(),
            "shared_down_proj": self.shared_down_proj[sh0:sh1, :].detach().contiguous(),
            "shared_norm": self.shared_norm.weight.detach().contiguous(),
        }


def forward_moe_tp64_sharded(
    flat_x: torch.Tensor,
    rank_shards: list[dict[str, torch.Tensor]],
    cfg: ErgoConfig,
) -> torch.Tensor:
    """Reference TP=64 execution over 64 rank weight shards simulating AllReduce + per-expert RMSNorm."""
    w0 = rank_shards[0]
    weights, idx = route_ergo_topk(
        flat_x,
        w0["gate_kernel"],
        w0["router_bias"],
        cfg.num_experts_per_tok,
        cfg.moe_routed_scaling_factor,
    )
    tokens = flat_x.shape[0]
    # Reduce down_proj partial outputs across 64 ranks BEFORE per-expert RMSNorm.
    expert_partials = torch.zeros(
        tokens, cfg.num_experts_per_tok, cfg.hidden_size, device=flat_x.device, dtype=torch.float32
    )
    shared_partial = torch.zeros(tokens, cfg.hidden_size, device=flat_x.device, dtype=torch.float32)
    flat_bf16 = flat_x.to(torch.bfloat16)

    for shard in rank_shards:
        su_r = flat_bf16 @ shard["shared_up_proj"]
        sa_r = F.relu(su_r.float()).square().to(torch.bfloat16)
        shared_partial += (sa_r @ shard["shared_down_proj"]).float()

        for t in range(tokens):
            xt = flat_bf16[t : t + 1]
            for slot in range(cfg.num_experts_per_tok):
                e = int(idx[t, slot].item())
                w_up = dequant_mxfp4(shard["up_proj"][e], shard["up_proj_scale"][e], dtype=torch.bfloat16)
                w_dn = dequant_mxfp4(shard["down_proj"][e], shard["down_proj_scale"][e], dtype=torch.bfloat16)
                act = F.relu(F.linear(xt, w_up).float()).square().to(torch.bfloat16)
                expert_partials[t, slot] += F.linear(act, w_dn)[0].float()

    routed = torch.zeros(tokens, cfg.hidden_size, device=flat_x.device, dtype=torch.float32)
    scale_tbl = w0["expert_output_norm_scale"].float()
    for t in range(tokens):
        for slot in range(cfg.num_experts_per_tok):
            e = int(idx[t, slot].item())
            vec = expert_partials[t, slot].to(torch.bfloat16)
            if cfg.moe_expert_output_rms_norm:
                vec = F.rms_norm(vec, (cfg.hidden_size,), scale_tbl[e], cfg.rms_norm_eps).to(torch.bfloat16)
            routed[t] += weights[t, slot] * vec.float()

    shared = F.rms_norm(
        shared_partial.to(torch.bfloat16),
        (cfg.hidden_size,),
        w0["shared_norm"].float(),
        cfg.rms_norm_eps,
    ).to(torch.bfloat16)
    return (routed + shared.float()).to(torch.bfloat16)


class ErgoBlock(nn.Module):
    """Single Amazon-FMR/Ergo decoder block (attention + dense or MoE FFN with variance-preserving residuals)."""

    def __init__(self, cfg: ErgoConfig, layer_idx: int, rotary: ErgoRotaryTable | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        h = cfg.hidden_size
        self.attention_norm = ErgoComputeRMSNorm(h, cfg.rms_norm_eps)
        self.attention = ErgoAttention(cfg, layer_idx, rotary=rotary)
        self.post_attention_norm = ErgoRMSNorm(h, cfg.rms_norm_eps)
        self.post_attention_residual = ErgoResidual(h)
        self.ffn_norm = ErgoComputeRMSNorm(h, cfg.rms_norm_eps)
        if cfg.is_moe_layer(layer_idx):
            self.feed_forward: nn.Module = ErgoMoELayer(cfg)
        else:
            self.feed_forward = ErgoDenseFFN(h, cfg.first_dense_intermediate_size)
        self.post_ffn_norm = ErgoRMSNorm(h, cfg.rms_norm_eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Run pre-norm attention + post-norm residual + pre-norm FFN + post-norm residual in FP32 residual precision."""
        attn_in = self.attention_norm(x.to(torch.bfloat16))
        attn_out = self.attention(attn_in, positions)
        h = self.post_attention_residual(self.post_attention_norm(attn_out), x)
        ffn_in = self.ffn_norm(h.to(torch.bfloat16))
        ffn_out = self.feed_forward(ffn_in)
        return self.post_ffn_residual(self.post_ffn_norm(ffn_out), h)


def estimate_hbm_per_core_gib(cfg: ErgoConfig, *, tp: int = 64, seq_tokens_total: int = 3_200_000) -> dict[str, float]:
    """Compute exact per-core HBM weight and KV footprint on trn2.48xlarge (64 cores x 24 GiB)."""
    h = cfg.hidden_size
    dense_bytes = (
        h * cfg.first_dense_intermediate_size * 2 * 2  # up + down BF16
        + (h * (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim) * 2
        + h * h * 2
    )
    attn_bytes_per_layer = (
        h * cfg.num_attention_heads * cfg.head_dim * 2
        + h * h * 2
        + 2 * (h * cfg.num_key_value_heads * cfg.head_dim * 2) * 8  # replicated KV across 8 ranks/KV-head
    )
    routed_bytes_per_layer = cfg.num_experts * (
        cfg.moe_intermediate_size * (h // 2 + h // MXFP4_BLOCK)
        + h * (cfg.moe_intermediate_size // 2 + cfg.moe_intermediate_size // MXFP4_BLOCK)
    )
    shared_bytes_per_layer = h * cfg.shared_intermediate_size * 2 * 2
    # Embeddings are F32 in the released checkpoint; the untied LM head is BF16.
    embed_lm_bytes = cfg.vocab_size * h * (4 + 2)
    n_moe = cfg.num_hidden_layers - cfg.num_dense_blocks
    total_sharded = (
        dense_bytes
        + (cfg.num_hidden_layers - 1) * attn_bytes_per_layer
        + n_moe * (routed_bytes_per_layer + shared_bytes_per_layer)
        + embed_lm_bytes
    )
    weights_gib_per_core = (total_sharded / tp) / (1024**3)
    # 16 global layers store full context KV; 48 local layers store min(ctx, 512) tokens.
    # At TP=64 (1 KV head of dim 128 per core in FP8/BF16=1B or 2B), global KV per token = 16 * 2 * 128 * 1 B = 4 KiB/core.
    global_layers = cfg.num_hidden_layers // cfg.global_attention_every_n_layers
    kv_fp8_bytes_per_tok_per_core = global_layers * 2 * cfg.head_dim * 1
    kv_gib_per_core = (seq_tokens_total * kv_fp8_bytes_per_tok_per_core) / (1024**3)
    return {
        "weights_gib_per_core": round(weights_gib_per_core, 2),
        "kv_fp8_gib_per_core": round(kv_gib_per_core, 2),
        "headroom_gib_per_core": round(24.0 - weights_gib_per_core - kv_gib_per_core, 2),
    }


def required_checkpoint_keys(cfg: ErgoConfig) -> set[str]:
    """Return every expected tensor name in Amazon-FMR/Ergo model.safetensors.index.json."""
    keys = {"tok_embeddings.weight", "norm.weight", "output.weight"}
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        keys.update(
            {
                f"{p}.attention_norm.weight",
                f"{p}.attention.wqkv.weight",
                f"{p}.attention.wo.weight",
                f"{p}.attention.q_norm.weight",
                f"{p}.attention.k_norm.weight",
                f"{p}.post_attention_norm.weight",
                f"{p}.post_attention_residual.scale",
                f"{p}.ffn_norm.weight",
                f"{p}.post_ffn_norm.weight",
                f"{p}.post_ffn_residual.scale",
            }
        )
        if cfg.is_moe_layer(i):
            keys.update(
                {
                    f"{p}.feed_forward.gate_kernel",
                    f"{p}.feed_forward.router_bias",
                    f"{p}.feed_forward.up_proj",
                    f"{p}.feed_forward.up_proj_scale",
                    f"{p}.feed_forward.down_proj",
                    f"{p}.feed_forward.down_proj_scale",
                    f"{p}.feed_forward.expert_output_norm.scale",
                    f"{p}.feed_forward.shared_up_proj",
                    f"{p}.feed_forward.shared_down_proj",
                    f"{p}.feed_forward.shared_expert_output_norm.scale",
                }
            )
        else:
            keys.update({f"{p}.feed_forward.up.weight", f"{p}.feed_forward.down.weight"})
    return keys


class ErgoForCausalLM(nn.Module):
    """Full Amazon Ergo model: embeddings, 64 decoder blocks, final norm, and an untied LM head.

    The residual stream is FP32 (see ``ErgoBlock``); embeddings and the final norm are F32, and the
    untied LM head is BF16, matching the released checkpoint. This is the CPU reference the NKI
    kernels are validated against; it is not the serving path.
    """

    def __init__(self, cfg: ErgoConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32)
        rotary = ErgoRotaryTable(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.layers = nn.ModuleList([ErgoBlock(cfg, i, rotary=rotary) for i in range(cfg.num_hidden_layers)])
        self.norm = ErgoRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.output = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(input_ids)
        positions = torch.arange(x.shape[1], device=x.device)
        for layer in self.layers:
            x = layer(x, positions)
        x = self.norm(x)
        return self.output(x.to(torch.bfloat16))
