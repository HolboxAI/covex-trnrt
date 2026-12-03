"""Amazon Ergo (`ergo`, ErgoForCausalLM): the config.json parser, the decoder and the loader. Experimental.

64 pre-norm blocks over one fp32 residual stream. Every 4th layer (3, 7, ..., 63; global_attention_every_n_layers)
attends to the whole context without position embeddings; the others attend to the last `sliding_window` (512) keys,
the current one included, with rotary embeddings over interleaved pairs (rope_theta 1e6). The attention is grouped-query
(64 query heads, 8 KV heads of 128, one fused wqkv) with an RMSNorm over each query and key head before RoPE. Layer 0
has a dense MLP (8192 -> 32768 -> 8192), the others a mixture of 256 routed experts (top 8: sigmoid scores, chosen on
score + router_bias, weighted by the score renormalised over the 8 and scaled by sqrt(8)) plus one shared expert. Every
MLP is ungated with relu^2, and each routed expert's output, and the shared expert's, is RMS-normalised with its own
learned scale before the routing weight is applied. Each block is wrapped in an RMSNorm before and after, and adds its
output to the residual stream through a learned gate per hidden dimension w: sigmoid(w) * branch +
sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * residual. The embedding, the norms and the gates are fp32 (the residual
stream is fp32 end to end); the attention and the MLPs run in the model dtype.

Numerics follow Hugging Face transformers 5.25.1, src/transformers/models/ergo/modeling_ergo.py (ErgoRMSNorm,
ErgoRotaryEmbedding, ErgoAttention, ErgoMLP, ErgoSharedExpert, ErgoExperts, ErgoTopkRouter, ErgoResidualGate,
ErgoDecoderLayer, ErgoForCausalLM) and configuration_ergo.py, with the checkpoint's own tensor names as
conversion_mapping.py's "ergo" entry maps them. Checkpoint: Amazon-FMR/Ergo (MXFP4 experts) at revision
746d7568105afa62f08e88f7632cef007897e1be; Amazon-FMR/Ergo-bf16 stores the same names with bf16 experts.

Where this differs from the reference, and why:
- Rotary angles. The reference computes position * inv_freq in float64, which a NeuronCore lacks, and fp32 loses the
  phase at the positions a long context reaches (~0.06 rad at position 1e6). Here the position is split into
  p = hi * 1024 + lo and cos / sin of hi * 1024 * f and of lo * f come from two small tables built in float64 on the host,
  joined by the angle-sum formulas in fp32: within ~1e-7 of the reference's values at every position.
- Expert weights. MXFP4 experts (e2m1 values, one e8m0 scale per 32 inputs) are decoded exactly and, when the engine
  keeps quantized weights (keep_fp8, a NeuronCore), re-encoded as FP8 with one power-of-two scale per output row
  (refit_rows). That is exact for every row whose blocks span at most 13 binades; in the release's rows that span more,
  the values more than 2^13 below the row's largest round to e4m3's finest step, at most ~8e-6 of the row's largest
  value (measured on the release: see refit_rows). Decoded without keep_fp8 they are exactly the reference's weights.
- Summation order. The routed experts' outputs are summed per rank and then over the ranks, in fp32.

Parallelism over tp ranks (models/plain.py's Megatron layout): the query heads split over the ranks; the KV heads split
too while tp <= 8, and from tp > 8 each rank keeps the one KV head its query heads read. The dense MLP and the shared
expert split their intermediate dimension. The routed experts are EXPERT-parallel: each rank holds E / tp whole experts
(all of their intermediate rows), because each expert's output RMSNorm needs that expert's full output row; a rank
computes its own experts and the block's all-reduce adds the ranks' shares (the shared expert's partial sum rides the
same all-reduce). Every rank routes every row (the router is replicated).

First-support simplifications, each correct but not fast:
- Sliding layers keep a KV entry for every position and mask the keys outside the window, so their cache and their
  decode reads grow with the context like a global layer's.
- The routed experts run as dense XLA einsums: a rank computes each of its experts over every row and the routing
  weights zero the rows not routed to it, so every step reads all of the rank's expert weights.
Speculative decoding (the DSpark draft model) and a global_attention_scale are not served; a quantization other than
MXFP4 experts is refused.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import AttnSpec, ModelConfig
from .plain import PlainDecoder, _LayerView, part

ARCHITECTURES = ("ErgoForCausalLM",)
# Rotary angles are split at this many positions (a power of two: the split is a shift and a mask, exact on a device).
ROPE_SPLIT_BITS = 10
MX_BLOCK = 32  # MXFP4: e2m1 values per e8m0 scale, along the input dimension


@dataclass(frozen=True)
class ErgoConfig(ModelConfig):
    """ModelConfig plus what only this family reads. attn_layers holds every layer's AttnSpec (rope_dim 0 for the global
    layers); `windows` its sliding window in keys (0: the whole context)."""

    windows: tuple[int, ...] = ()
    shared_intermediate_size: int = 0
    expert_quant: str | None = None  # "mxfp4", or None for unquantized experts

    def truncated(self, n: int) -> "ErgoConfig":
        base = ModelConfig.truncated(self, n)
        return dataclasses.replace(base, windows=self.windows[:n])  # type: ignore[return-value]


def _rope_theta(c: dict) -> float:
    """The sliding layers' rope_theta from a released config (flat rope_theta) or a transformers-saved one
    (rope_parameters per layer type, or one flat dict). Only the default rotary type is served."""
    rp = c.get("rope_parameters")
    if isinstance(rp, dict) and "sliding_attention" in rp:
        rp = rp["sliding_attention"]
    if isinstance(rp, dict):
        if rp.get("rope_type", "default") != "default":
            raise NotImplementedError(f"rope_type {rp.get('rope_type')!r}: only the default rotary embedding is served")
        if "rope_theta" in rp:
            return float(rp["rope_theta"])
    if c.get("rope_scaling"):
        raise NotImplementedError("rope_scaling: only the default rotary embedding is served")
    return float(c.get("rope_theta", 1_000_000.0))


def config_from_hf(cls: type[ModelConfig], c: dict, eos_ids: tuple[int, ...] = ()) -> ErgoConfig:
    """ErgoConfig of a config.json already read (configuration_ergo.py's keys and defaults; the released config names the
    window local_attention_window)."""
    n = int(c.get("num_hidden_layers", 64))
    H = int(c.get("hidden_size", 8192))
    heads = int(c.get("num_attention_heads", 64))
    kv_heads = int(c.get("num_key_value_heads", 8))
    hd = H // heads  # ErgoAttention.head_dim
    if c.get("head_dim") not in (None, hd):
        raise NotImplementedError(f"head_dim {c['head_dim']} != hidden_size / num_attention_heads = {hd}")
    every = int(c.get("global_attention_every_n_layers", 4))
    types = c.get("layer_types") or [
        "sliding_attention" if (i + 1) % every else "full_attention" for i in range(n)
    ]
    window = int(c.get("sliding_window", c.get("local_attention_window", 512)))
    dense = int(c.get("num_dense_blocks", 1))
    mlp_types = c.get("mlp_layer_types") or ["dense" if i < dense else "sparse" for i in range(n)]
    if len(types) != n or len(mlp_types) != n:
        raise ValueError("layer_types and mlp_layer_types must name every layer")
    if c.get("global_attention_scale") is not None:
        raise NotImplementedError("global_attention_scale (a context-extended checkpoint) is not served yet")
    if c.get("moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
        raise NotImplementedError(f"moe_routing_method {c.get('moe_routing_method')!r}")
    if not c.get("moe_expert_output_rms_norm", True):
        raise NotImplementedError("experts without their output RMSNorm")
    if c.get("moe_latent_size", 0):
        raise NotImplementedError("moe_latent_size > 0")
    if c.get("tie_word_embeddings", False):
        raise NotImplementedError("tied word embeddings (the released model has its own output.weight)")
    q = c.get("quantization_config") or None
    quant = None
    if q is not None:
        if q.get("quant_method") != "mxfp4":
            raise NotImplementedError(f"quantization {q.get('quant_method')!r}: only MXFP4 experts are served")
        quant = "mxfp4"
    theta = _rope_theta(c)
    specs, windows = [], []
    for t in types:
        if t == "sliding_attention":
            specs.append(AttnSpec(heads, kv_heads, hd, hd, rope_dim=hd, rope_theta=theta))
            windows.append(window)
        elif t == "full_attention":
            specs.append(AttnSpec(heads, kv_heads, hd, hd, rope_dim=0, rope_theta=theta))
            windows.append(0)
        else:
            raise NotImplementedError(f"layer type {t!r}")
    eos = c.get("eos_token_id", 1)
    eos = eos_ids or (tuple(eos) if isinstance(eos, list) else (eos,))
    experts = int(c.get("num_experts", 256))
    return ErgoConfig(
        architecture=ARCHITECTURES[0], vocab_size=int(c.get("vocab_size", 262144)), hidden_size=H,
        intermediate_size=int(c.get("first_dense_intermediate_size", 32768)), num_layers=n, num_heads=heads,
        num_kv_heads=kv_heads, head_dim=hd, rms_norm_eps=float(c.get("rms_norm_eps", 1e-12)), rope_theta=theta,
        max_position_embeddings=int(c.get("max_position_embeddings", 524288)), tie_word_embeddings=False,
        eos_token_ids=tuple(eos), num_experts=experts, num_experts_per_tok=int(c.get("num_experts_per_tok", 8)),
        moe_intermediate_size=int(c.get("moe_intermediate_size", 4096)), norm_topk_prob=True,
        moe_layers=tuple(i for i in range(n) if mlp_types[i] == "sparse"), attn_layers=tuple(specs),
        router_scoring="sigmoid", router_bias=True,
        routed_scaling_factor=float(c.get("moe_routed_scaling_factor", 8**0.5)),
        # The engine keeps a checkpoint's quantized weights quantized on the device (engine.build_shard's keep_fp8 reads
        # this field): MXFP4 experts become per-row FP8 there.
        quant_expert_block=MX_BLOCK if quant else None,
        windows=tuple(windows), shared_intermediate_size=int(c.get("shared_intermediate_size", 8192)),
        expert_quant=quant,
    )  # fmt: skip


# -- arithmetic ------------------------------------------------------------------------------------------------------


def ergo_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """ErgoRMSNorm: normalise and scale by w in fp32, then cast back to x's dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """transformers' "relu2" activation: relu, then the square, in x's dtype."""
    return torch.square(F.relu(x))


def residual_gates(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ErgoResidualGate's (branch, residual) multipliers of a stored gate w, in fp32 with the reference's own ops."""
    w = w.float()
    branch = w.sigmoid()
    return branch, torch.sqrt(1.0 + branch) * torch.exp(-0.5 * F.softplus(w))


def rope_tables(head_dim: int, theta: float, max_positions: int) -> torch.Tensor:
    """fp32 [2, rows, 2, head_dim / 2]: [0] cos / sin of hi * 2^ROPE_SPLIT_BITS * f for hi < rows, [1] cos / sin of
    lo * f for lo < 2^ROPE_SPLIT_BITS, with the reference's fp32 inverse frequencies f and float64 angles."""
    inv = (1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim))).double()
    S = 1 << ROPE_SPLIT_BITS
    rows = max(S, -(-max_positions // S) + 1)
    hi = torch.arange(rows, dtype=torch.float64, device="cpu").unsqueeze(-1) * S * inv
    lo = torch.arange(S, dtype=torch.float64, device="cpu").unsqueeze(-1) * inv
    hi_cs = torch.stack([hi.cos(), hi.sin()], dim=1)
    lo_cs = torch.zeros_like(hi_cs)
    lo_cs[:S] = torch.stack([lo.cos(), lo.sin()], dim=1)
    return torch.stack([hi_cs, lo_cs]).float()


def rope_cos_sin(tables: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin fp32 [T, head_dim / 2] of integer positions [T] from rope_tables: cos(a + b) and sin(a + b) of the high
    and low parts' angles. The split is fp32 arithmetic, exact below 2^24 positions (a power-of-two division and a
    floor), not int64 shifts or integer division, whose lowering neuronx-cc has got wrong (models/decoder.py _head)."""
    p = positions.to(torch.float32)
    S = float(1 << ROPE_SPLIT_BITS)
    hi = torch.floor(p / S)
    lo = p - hi * S
    a, b = tables[0].index_select(0, hi.long()), tables[1].index_select(0, lo.long())  # [T, 2, D / 2]
    ca, sa, cb, sb = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    return ca * cb - sa * sb, sa * cb + ca * sb


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [T, heads, D] rotated over its interleaved pairs (2i, 2i + 1) in fp32 (the reference's rotate_half), back in
    x's dtype. cos, sin [T, D / 2]."""
    xf = x.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).flatten(-2).to(x.dtype)


def kv_heads_per_rank(num_kv_heads: int, tp: int) -> int:
    """KV heads on one rank: split while tp <= num_kv_heads, else the one head this rank's query heads read."""
    return num_kv_heads // tp if tp <= num_kv_heads else 1


def kv_head_offset(num_kv_heads: int, tp: int, rank: int) -> int:
    """The first KV head rank `rank` holds."""
    return rank * kv_heads_per_rank(num_kv_heads, tp) if tp <= num_kv_heads else rank * num_kv_heads // tp


# -- layers ---------------------------------------------------------------------------------------------------------


class ErgoLayer(nn.Module):
    """One decoder layer as a flat module (models/plain.py): its spec, its window, its weights for one rank."""

    def __init__(self, cfg: ErgoConfig, i: int, dtype: torch.dtype, tp: int, keep_fp8: bool):
        super().__init__()
        sp = (cfg.attn_layers or ())[i]
        assert isinstance(sp, AttnSpec), sp
        self.spec: AttnSpec = sp
        self.moe = i in cfg.moe_layers
        self.window = cfg.windows[i]  # 0: the whole context, no RoPE
        H, d = cfg.hidden_size, sp.head_dim
        nkv = sp.num_kv_heads
        if sp.num_heads % tp or ((nkv % tp) if tp <= nkv else (tp % nkv)):
            raise ValueError(f"tp={tp} does not fit {sp.num_heads} query and {nkv} KV heads (it must divide the query "
                             "heads, and divide the KV heads or be a multiple of them)")
        self.nh, self.nkv = sp.num_heads // tp, kv_heads_per_rank(nkv, tp)

        def p(*shape, dt=dtype):
            return nn.Parameter(torch.empty(*shape, dtype=dt), requires_grad=False)

        f32 = torch.float32
        self.in_norm, self.post_attn_norm = p(H, dt=f32), p(H, dt=f32)
        self.pre_ffn_norm, self.post_ffn_norm = p(H, dt=f32), p(H, dt=f32)
        self.attn_gate_b, self.attn_gate_r = p(H, dt=f32), p(H, dt=f32)  # residual_gates of the attention block
        self.ffn_gate_b, self.ffn_gate_r = p(H, dt=f32), p(H, dt=f32)
        self.q_norm, self.k_norm = p(d, dt=f32), p(d, dt=f32)
        self.wqkv = p((self.nh + 2 * self.nkv) * d, H)
        self.wo = p(H, self.nh * d)
        if not self.moe:
            if cfg.intermediate_size % tp:
                raise ValueError(f"tp={tp} does not divide the dense MLP's {cfg.intermediate_size}")
            Id = cfg.intermediate_size // tp
            self.up, self.down = p(Id, H), p(H, Id)
            return
        E, Im = cfg.num_experts, cfg.moe_intermediate_size
        if E % tp:
            raise ValueError(f"tp={tp} does not divide the {E} routed experts (each rank holds whole experts)")
        if cfg.shared_intermediate_size % tp:
            raise ValueError(f"tp={tp} does not divide the shared expert's {cfg.shared_intermediate_size}")
        El, Is = E // tp, cfg.shared_intermediate_size // tp
        self.router = p(E, H)
        self.router_bias = p(E, dt=f32)
        # This rank's experts' global ids: data, so every rank traces the same graph.
        self.ep_ids = p(El, dt=torch.int64)
        quant = keep_fp8 and cfg.expert_quant is not None
        wdt = torch.float8_e4m3fn if quant else dtype
        self.w_up = p(El, Im, H, dt=wdt)  # [out, in] per expert
        self.w_down = p(El, H, Im, dt=wdt)
        self.w_up_scale = p(El, Im, 1, dt=f32) if quant else None  # one power-of-two scale per output row
        self.w_down_scale = p(El, H, 1, dt=f32) if quant else None
        self.expert_norm = p(El, H, dt=f32)
        self.shared_up, self.shared_down = p(Is, H), p(H, Is)
        self.shared_norm = p(H, dt=f32)

    def kv_shape(self):
        d = self.spec.head_dim
        return (self.nkv, d), (self.nkv, d)


class ErgoForCausalLM(PlainDecoder):
    """ErgoForCausalLM on the single-stream decoder base (models/plain.py), the residual stream in fp32."""

    def __init__(self, cfg: ErgoConfig, dtype: torch.dtype, max_positions: int, tp_rank: int = 0, tp_size: int = 1,
                 tp_group=None, keep_fp8: bool = False, vocab_parallel: bool = False, moe_kernel: str = "xla",
                 attn_tp: int | None = None, attn_group=None, mtp: bool = False):
        super().__init__(cfg, dtype, max_positions, tp_rank, tp_size, tp_group, keep_fp8=keep_fp8,
                         vocab_parallel=vocab_parallel, moe_kernel=moe_kernel, attn_tp=attn_tp, attn_group=attn_group,
                         mtp=mtp)
        H = cfg.hidden_size
        # The embedding and the final norm are fp32 (ErgoPreTrainedModel._keep_in_fp32_modules_strict); the lm_head
        # stays in the model dtype.
        self.embed = nn.Parameter(torch.empty(self.vocab_rows, H, dtype=torch.float32), requires_grad=False)
        self.norm = nn.Parameter(torch.empty(H, dtype=torch.float32), requires_grad=False)
        wins = {w for w in cfg.windows if w}
        if len(wins) > 1:
            raise NotImplementedError(f"sliding layers with different windows {sorted(wins)}")
        # The sliding layers' window: the runner builds one more bias for it (model_runner._piecewise's windows).
        self.window = wins.pop() if wins else None
        self.register_buffer("rope", rope_tables(cfg.head_dim, cfg.rope_theta, max_positions), persistent=False)

    def build_layer(self, i: int) -> nn.Module:
        return ErgoLayer(self.cfg, i, self.dtype, self.tp_size, self.keep_fp8)  # type: ignore[arg-type]

    def rank_buffers(self, device=None) -> None:
        """The rotary tables on `device` (built on the host: a model made on the meta device has none)."""
        cfg = self.cfg
        self.register_buffer("rope", rope_tables(cfg.head_dim, cfg.rope_theta, self.max_positions).to(device),
                             persistent=False)

    # -- the block ------------------------------------------------------------------------------------------------

    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return ergo_norm(x, w, self.cfg.rms_norm_eps)

    def _layer(self, layer, h, positions, slot_mapping, table, bias, state_slot=None, bias_w=None):
        """ErgoDecoderLayer over the fp32 residual stream h [T, H]; bias_w: the sliding layers' visibility."""
        dt = self.dtype
        b = bias_w if layer.window else bias
        a = self.mixer(layer, self._norm(h, layer.in_norm).to(dt), positions, slot_mapping, table, b, state_slot)
        h = layer.attn_gate_b * self._norm(a.float(), layer.post_attn_norm) + layer.attn_gate_r * h
        y = self.mlp(layer, self._norm(h, layer.pre_ffn_norm).to(dt))
        return layer.ffn_gate_b * self._norm(y.float(), layer.post_ffn_norm) + layer.ffn_gate_r * h

    def mixer(self, layer, x, positions, slot_mapping, table, bias, state_slot=None):
        """ErgoAttention on a normalised x [T, H] over the paged cache; returns o_proj's output, all-reduced."""
        T, d, nh, nkv = x.shape[0], layer.spec.head_dim, layer.nh, layer.nkv
        qkv = F.linear(x, layer.wqkv)
        q = self._norm(qkv[:, : nh * d].reshape(T, nh, d), layer.q_norm)  # explicit slices, not torch.split
        k = self._norm(qkv[:, nh * d : (nh + nkv) * d].reshape(T, nkv, d), layer.k_norm)
        v = qkv[:, (nh + nkv) * d :].reshape(T, nkv, d)
        if layer.spec.rope_dim:
            cos, sin = rope_cos_sin(self.rope, positions)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        self._store(layer.k_cache, slot_mapping, k)
        self._store(layer.v_cache, slot_mapping, v)
        kc = self._load(layer.k_cache, table)  # [(B,) L, nkv, d]
        vc = self._load(layer.v_cache, table)
        G, scale = nh // nkv, d**-0.5
        if table.dim() == 1:  # one sequence's chunk of C rows: bias [1, 1, C, L]
            s = torch.einsum("chgd,lhd->hgcl", q.view(T, nkv, G, d), kc).float() * scale + bias
            o = torch.einsum("hgcl,lhd->chgd", torch.softmax(s, dim=-1).to(x.dtype), vc)
        else:  # B sequences, one row each: bias [B, 1, 1, L]
            s = torch.einsum("bhgd,blhd->bhgl", q.view(T, nkv, G, d), kc).float() * scale + bias
            o = torch.einsum("bhgl,blhd->bhgd", torch.softmax(s, dim=-1).to(x.dtype), vc)
        return self._all_reduce(F.linear(o.reshape(T, nh * d), layer.wo))

    def mlp(self, layer, x):
        """The dense MLP (layer 0) or the MoE on a normalised x [T, H], all-reduced, in the model dtype."""
        if not layer.moe:
            return self._all_reduce(F.linear(relu2(F.linear(x, layer.up)), layer.down))
        cfg = self.cfg
        H = cfg.hidden_size
        # ErgoTopkRouter: fp32 logits of the model-dtype router weight, sigmoid, chosen on score + bias.
        scores = F.linear(x.float(), layer.router.float()).sigmoid()
        from .dsa_select import topk_ids

        ids = topk_ids(scores + layer.router_bias, cfg.num_experts_per_tok)
        w = torch.gather(scores, 1, ids)
        w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor).to(self.dtype).float()
        # The weight of each row for each of this rank's experts (0 where the row is not routed there): a comparison,
        # not a scatter.
        wl = ((ids.unsqueeze(-1) == layer.ep_ids.view(1, 1, -1)).to(torch.float32) * w.unsqueeze(-1)).sum(dim=1)
        a = self._expert_mm("th,eih->eti", x, layer.w_up, layer.w_up_scale)  # [El, T, Im]
        y = self._expert_mm("eti,ehi->eth", relu2(a), layer.w_down, layer.w_down_scale)  # [El, T, H]
        y = self._norm(y, layer.expert_norm.unsqueeze(1))
        routed = torch.einsum("eth,te->th", y.float(), wl)
        shared = F.linear(relu2(F.linear(x, layer.shared_up)), layer.shared_down)
        both = self._all_reduce(torch.cat([routed, shared.float()], dim=-1))  # one all-reduce for both
        shared = self._norm(both[:, H:].to(self.dtype), layer.shared_norm)
        return both[:, :H].to(self.dtype) + shared

    def _expert_mm(self, eq: str, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        """einsum(eq, x, the experts' weights w [El, out, in]) in the model dtype. FP8 weights are cast (exact) and their
        per-row scale s [El, out, 1] multiplies the output columns instead of the weights: a power of two commutes with
        every rounding of the sums, so the result is bit for bit that of the dequantized weights, without an fp32 or
        scaled copy of [El, out, in] (~1 GB a layer at tp 64)."""
        y = torch.einsum(eq, x, w.to(self.dtype))
        if s is None:
            return y
        return y * s.to(self.dtype).view(s.shape[0], 1, s.shape[1])

    # -- the model's ends --------------------------------------------------------------------------------------

    def _final(self, h: torch.Tensor) -> torch.Tensor:
        return self._norm(h, self.norm)

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        """fp32 logits of the fp32 final hidden states rounded to the lm_head's dtype (ErgoLinearWithFP32Output with
        cast_input_to_weight_dtype). Vocab-parallel: PlainDecoder._head's one-hot placement and sum."""
        w = self.lm_head if self.lm_head is not None else self.embed
        local = F.linear(h.to(w.dtype), w).float()
        if not self.vocab_parallel:
            return local
        T, Vr = h.shape[0], self.vocab_rows
        mine = (torch.arange(self.tp_size, device=h.device) * Vr == self.vocab_start_t).to(local.dtype)
        full = (local.unsqueeze(1) * mine.view(1, -1, 1)).reshape(T, self.tp_size * Vr)
        return self._all_reduce(full)[:, : self.cfg.vocab_size]

    # -- attention inputs: the whole context and the window ----------------------------------------------------------

    def _ergo_attn(self, vis: torch.Tensor, qpos: torch.Tensor, block_table, shape):
        """{None: (bias, table), window: (bias, table)}: vis [R, L] the causal visibility of R query rows at positions
        qpos [R]; the window keeps keys j > position - window (ErgoAttention's sliding_window mask)."""
        attn: dict[int | None, tuple[torch.Tensor, torch.Tensor]] = {
            None: (self._bias(vis).view(*shape, -1), block_table)
        }
        if self.window is not None:
            j = torch.arange(vis.shape[-1], device=vis.device).unsqueeze(0)
            vis_w = vis & (j > qpos.unsqueeze(1) - self.window)
            attn[self.window] = (self._bias(vis_w).view(*shape, -1), block_table)
        return attn

    def prep_decode(self, input_ids, positions, block_table, context_lens, board, read_slot,
                    swa_table=None, swa_first=None, ngram_ids=None):
        input_ids = torch.where(read_slot >= 0, board[read_slot.clamp(min=0)].long(), input_ids)
        B = input_ids.shape[0]
        j = torch.arange(block_table.shape[1] * self.page_size, device=block_table.device).unsqueeze(0)
        attn = self._ergo_attn(j < context_lens.unsqueeze(1), positions, block_table, (B, 1, 1))
        return self._hidden_in(input_ids), attn

    def prep_prefill(self, input_ids, positions, block_table, swa_table=None, swa_first=None, ngram_ids=None):
        C = input_ids.shape[0]
        j = torch.arange(block_table.shape[0] * self.page_size, device=block_table.device).unsqueeze(0)
        attn = self._ergo_attn(j <= positions.unsqueeze(1), positions, block_table, (1, 1, C))
        return self._hidden_in(input_ids), attn

    def _run_layers(self, h, positions, slot_mapping, attn, state_slot=None):
        bias, table = attn[None]
        bias_w = attn[self.window][0] if self.window is not None else None
        for layer in self.layers:
            h = self._layer(layer, h, positions, slot_mapping, table, bias, state_slot, bias_w)
        return h

    def group_fn(self, idxs):
        """PlainDecoder.group_fn's contract, with bias_w (the runner's window bias) read by the sliding layers. The
        runner passes table_w = the block table (no separate window table)."""
        parts = []
        for i in idxs:
            static, tensors = self._layer_split(i)
            parts.append((static, tuple(tensors)))

        def f(h, positions, slot_mapping, table, bias, table_w, bias_w, *ts, state_slot=None, mixed=None):
            if mixed is not None:
                raise NotImplementedError("mixed batches")
            o = 0
            for static, names in parts:
                view = _LayerView(static, dict(zip(names, ts[o : o + len(names)])))
                o += len(names)
                h = self._layer(view, h, positions, slot_mapping, table, bias, state_slot, bias_w)
            return h

        return f


# -- loading ---------------------------------------------------------------------------------------------------------


def _experts(ck, name: str, es: slice, quant: str | None) -> torch.Tensor:
    """Experts es of `name` as fp32 [El, out, in]: MXFP4 decoded exactly ([E, out, in / 2] codes, `name`_scale
    [E, out, in / 32] e8m0), or bf16 stored [E, in, out] (Ergo-bf16) transposed."""
    if quant == "mxfp4":
        from .dsv41_mxfp4 import dequant_mxfp4

        return dequant_mxfp4(ck.get(name, es), ck.get(name + "_scale", es), name=name)
    return ck.get(name, es).float().transpose(1, 2)


# e4m3's smallest normal magnitude: below it the grid is 2^-9 steps (subnormals), the only place an MXFP4 value
# (two significant bits) can fail to land exactly after a power-of-two rescale.
E4M3_MIN_NORMAL = 2.0**-6


def refit_rows(w: torch.Tensor, fp8_max: float, name: str = "") -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """MXFP4 values w fp32 [N, K] as e4m3 with one power-of-two scale per row (the smallest that keeps the row's largest
    |value| <= fp8_max): (values, scale [N, 1], values not exact, the largest error over its row's largest |value|).

    Every MXFP4 value (two significant bits) is exact in e4m3's normal range. A row whose 32-blocks span more than 13
    binades has values in e4m3's subnormal range that fall between its 2^-9 steps (released Ergo has such rows in some
    experts, e.g. layer 5's and 62's down_proj); they round to the nearest step, an error of at most 2^-10 x scale, and
    the row's largest value is above fp8_max / 2 x scale, so at most 2^-10 / 120 ~ 8e-6 of it (bf16 itself rounds at
    2^-9 relative). An inexact value in the normal range means the data is not MXFP4: refused."""
    amax = w.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(amax > 0, amax, torch.full_like(amax, 2.0**-100))  # an all-zero row: any scale will do
    scale = torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))
    x = w / scale
    q = x.to(torch.float8_e4m3fn)
    bad = q.float() != x
    n_bad = int(bad.sum())
    if n_bad and bool((bad & (x.abs() >= E4M3_MIN_NORMAL)).any()):
        raise ValueError(f"{name}: inexact in e4m3's normal range: not MXFP4 values")
    rel = float(((q.float() - x).abs() * scale / amax).max()) if n_bad else 0.0
    return q, scale, n_bad, rel


def _put_experts(param, scale, w: torch.Tensor, fp8_max: float, name: str, stats: dict) -> None:
    """Experts fp32 [El, out, in] into the layer: FP8 with one power-of-two scale per row (refit_rows), or the
    parameter's dtype. stats gathers the refit's rounded values and its worst relative error."""
    if scale is None:
        param.data.copy_(w.to(param.dtype))
        return
    for e in range(w.shape[0]):
        q, s, n_bad, rel = refit_rows(w[e], fp8_max, name=f"{name}[{e}]")
        param.data[e].copy_(q)
        scale.data[e].copy_(s)
        stats["values"] = stats.get("values", 0) + q.numel()
        stats["rounded"] = stats.get("rounded", 0) + n_bad
        stats["max_rel"] = max(stats.get("max_rel", 0.0), rel)


def _load_layer(model: ErgoForCausalLM, layer: ErgoLayer, ck, i: int, fp8_max: float) -> None:
    """Fill layer i from the checkpoint's own names (layers.{i}.attention.wqkv.weight, ...feed_forward.up_proj, ...),
    which transformers renames at load (conversion_mapping.py "ergo")."""
    cfg = model.cfg
    r, n, dt = model.tp_rank, model.tp_size, model.dtype
    pre = f"layers.{i}."

    def f32(name: str) -> torch.Tensor:
        return ck.get(pre + name).float()

    layer.in_norm.data.copy_(f32("attention_norm.weight"))
    layer.post_attn_norm.data.copy_(f32("post_attention_norm.weight"))
    layer.pre_ffn_norm.data.copy_(f32("ffn_norm.weight"))
    layer.post_ffn_norm.data.copy_(f32("post_ffn_norm.weight"))
    for gb, gr, name in ((layer.attn_gate_b, layer.attn_gate_r, "post_attention_residual.scale"),
                         (layer.ffn_gate_b, layer.ffn_gate_r, "post_ffn_residual.scale")):
        b, res = residual_gates(f32(name))
        gb.data.copy_(b)
        gr.data.copy_(res)
    layer.q_norm.data.copy_(f32("attention.q_norm.weight"))
    layer.k_norm.data.copy_(f32("attention.k_norm.weight"))
    sp, d = layer.spec, layer.spec.head_dim
    nq, nkv_all = sp.num_heads * d, sp.num_kv_heads * d
    off = kv_head_offset(sp.num_kv_heads, n, r) * d
    kv = layer.nkv * d
    a = pre + "attention."
    layer.wqkv.data.copy_(torch.cat([
        ck.get(a + "wqkv.weight", slice(r * layer.nh * d, (r + 1) * layer.nh * d)),
        ck.get(a + "wqkv.weight", slice(nq + off, nq + off + kv)),
        ck.get(a + "wqkv.weight", slice(nq + nkv_all + off, nq + nkv_all + off + kv)),
    ]).to(dt))  # fmt: skip
    layer.wo.data.copy_(ck.get(a + "wo.weight", None, slice(r * layer.nh * d, (r + 1) * layer.nh * d)).to(dt))
    f = pre + "feed_forward."
    if not layer.moe:
        im = part(cfg.intermediate_size, r, n)
        layer.up.data.copy_(ck.get(f + "up.weight", im).to(dt))
        layer.down.data.copy_(ck.get(f + "down.weight", None, im).to(dt))
        return
    layer.router.data.copy_(ck.get(f + "gate_kernel").T.to(dt))  # stored [H, E]
    layer.router_bias.data.copy_(ck.get(f + "router_bias").float())
    El = layer.ep_ids.shape[0]
    es = slice(r * El, (r + 1) * El)
    layer.ep_ids.data.copy_(torch.arange(es.start, es.stop, dtype=torch.int64))
    q = cfg.expert_quant  # type: ignore[attr-defined]
    st = model.refit_stats
    _put_experts(layer.w_up, layer.w_up_scale, _experts(ck, f + "up_proj", es, q), fp8_max, f"{f}up_proj", st)
    _put_experts(layer.w_down, layer.w_down_scale, _experts(ck, f + "down_proj", es, q), fp8_max, f"{f}down_proj", st)
    layer.expert_norm.data.copy_(ck.get(f + "expert_output_norm.scale", es).float())
    isl = part(cfg.shared_intermediate_size, r, n)  # type: ignore[attr-defined]
    layer.shared_up.data.copy_(ck.get(f + "shared_up_proj", None, isl).T.to(dt))  # stored [H in, Is out]
    layer.shared_down.data.copy_(ck.get(f + "shared_down_proj", isl).T.to(dt))  # stored [Is in, H out]
    layer.shared_norm.data.copy_(ck.get(f + "shared_expert_output_norm.scale").float())


def load_model(path: str, cfg: ErgoConfig, dtype: torch.dtype, device: torch.device, max_positions: int, *,
               tp_rank: int = 0, tp_size: int = 1, tp_group=None, keep_fp8: bool = False, fp8_max: float = 240.0,
               vocab_parallel: bool = False, moe_kernel: str = "xla", attn_tp: int | None = None, attn_group=None,
               mtp: bool = False) -> ErgoForCausalLM:
    """Build ErgoForCausalLM on the meta device and fill it from the checkpoint at `path` module by module
    (models/loader.py load_model's scheme and keyword arguments). Top-level names: tok_embeddings.weight (fp32),
    norm.weight (fp32), output.weight."""
    from . import loader as L

    with torch.device("meta"):
        model = ErgoForCausalLM(cfg, dtype, max_positions, tp_rank, tp_size, tp_group, keep_fp8=keep_fp8,
                                vocab_parallel=vocab_parallel, moe_kernel=moe_kernel, attn_tp=attn_tp,
                                attn_group=attn_group, mtp=mtp)
    ck = L._Checkpoint(path)

    def put_vocab(param, name):
        """This rank's vocabulary rows; rows past the vocabulary (the last shard's padding) are zero."""
        start, rows, V = model.vocab_start, model.vocab_rows, cfg.vocab_size
        stop = min(start + rows, V)
        param.data.zero_()
        param.data[: stop - start].copy_(ck.get(name, slice(start, stop)).to(param.dtype))

    model.refit_stats = {}  # the experts' FP8 refit: values, rounded values, worst relative error (refit_rows)
    done = L._materialize(model, device)
    put_vocab(model.embed, "tok_embeddings.weight")
    model.norm.data.copy_(ck.get("norm.weight").float())
    assert model.lm_head is not None
    put_vocab(model.lm_head, "output.weight")
    done()
    for i, layer in enumerate(model.layers):
        layer_done = L._materialize(layer, device)
        try:
            _load_layer(model, layer, ck, i, fp8_max)  # type: ignore[arg-type]
        except KeyError as e:
            raise KeyError(f"layer {i}: checkpoint is missing {e}") from None
        layer_done()
    model.register_buffer("vocab_start_t", torch.tensor(model.vocab_start, dtype=torch.int64).to(device),
                          persistent=False)
    model.rank_buffers(device)
    stray = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device != device]
    if stray:
        raise RuntimeError(f"{len(stray)} tensors not on {device} after loading, e.g. {stray[:3]}")
    st = model.refit_stats
    if st.get("rounded") and tp_rank == 0:
        import logging

        logging.getLogger(__name__).info(
            "rank 0's experts as FP8: %d of %d values rounded in e4m3's subnormal range (worst error %.2e of its row's "
            "largest value)", st["rounded"], st["values"], st["max_rel"])
    return model.eval()


# The reasoning and tool-call delimiters (serve/parsers.py ERGO_*). They are special tokens in the release's
# tokenizer.json, which a skip_special_tokens decode drops; marked non-special, the server's decode keeps them for the
# parsers, as GLM's added tags are kept.
PARSED_TAGS = ("<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>")
# ErgoTokenizer's defaults (transformers 5.25.1 tokenization_ergo.py), for a checkpoint without tokenizer_config.json
# (the MXFP4 repo has none)
TOKENIZER_DEFAULTS = {"bos_token": "<bos>", "eos_token": "<ctrl100>", "unk_token": "<unk>", "pad_token": "<pad>"}


def load_tokenizer(path: str):
    """The release's tokenizer without transformers' ErgoTokenizer class (5.25 and later): tokenizer.json as a fast
    tokenizer (a byte-fallback BPE with its own normalizer and decoder, no post-processor: no BOS is added), the special
    tokens of tokenizer_config.json or ErgoTokenizer's defaults, the chat template from chat_template.jinja, and
    PARSED_TAGS non-special. Encoding is unchanged: added tokens are matched whole whether special or not."""
    import json
    import os

    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    with open(os.path.join(path, "tokenizer.json"), encoding="utf-8") as f:
        spec = json.load(f)
    for t in spec.get("added_tokens") or ():
        if t.get("content") in PARSED_TAGS:
            t["special"] = False
    tc: dict = {}
    if os.path.exists(os.path.join(path, "tokenizer_config.json")):
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            tc = json.load(f)
    kw = {k: tc.get(k, v) for k, v in TOKENIZER_DEFAULTS.items()}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)),
                                  clean_up_tokenization_spaces=False, model_max_length=tc.get("model_max_length", 1 << 20),
                                  **kw)
    tmpl = os.path.join(path, "chat_template.jinja")
    if os.path.exists(tmpl):
        with open(tmpl, encoding="utf-8") as f:
            tok.chat_template = f.read()
    elif tc.get("chat_template"):
        tok.chat_template = tc["chat_template"]
    return tok


def rank_weight_bytes(cfg: ErgoConfig, tp: int, dtype: torch.dtype = torch.bfloat16, keep_fp8: bool = True) -> int:
    """Bytes of one rank's weights at tensor / expert parallelism tp, from the config alone (the HBM plan)."""
    H, d, V = cfg.hidden_size, cfg.head_dim, cfg.vocab_size
    b = torch.finfo(dtype).bits // 8
    nh, nkv = cfg.num_heads // tp, kv_heads_per_rank(cfg.num_kv_heads, tp)
    per_layer = ((nh + 2 * nkv) * d * H + H * nh * d) * b + (8 * H + 2 * d) * 4
    total = cfg.num_layers * per_layer + (-(-V // tp)) * H * (4 + b) + H * 4
    El = cfg.num_experts // tp
    Im, Is = cfg.moe_intermediate_size, cfg.shared_intermediate_size // tp
    eb = 1 if (keep_fp8 and cfg.expert_quant) else b
    moe = El * 2 * Im * H * eb + (El * (Im + H) * 4 if eb == 1 else 0) + El * H * 4 + 2 * Is * H * b
    moe += cfg.num_experts * H * b + cfg.num_experts * 4 + H * 4 + El * 8
    dense = 2 * (cfg.intermediate_size // tp) * H * b
    total += len(cfg.moe_layers) * moe + (cfg.num_layers - len(cfg.moe_layers)) * dense
    return int(total)
