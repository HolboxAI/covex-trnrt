"""GLM-5.3 (`glm_moe_dsa`, GlmMoeDsaForCausalLM): the text model, experimental.

78 layers over one residual stream (no hyper-connections), each a pre-norm block: multi-head latent attention with
RoPE and a DSA lightning indexer (models/mla_rope.py), then an MLP. The first 3 layers (mlp_layer_types) have a dense
SwiGLU MLP of intermediate_size 12288; the others a mixture of 256 routed experts (sigmoid scores plus a selection
bias, top 8, routed_scaling_factor 2.5, normalised top-k weights) of moe_intermediate_size 2048 and one shared expert.
IndexShare: layers whose indexer_types entry is "shared" reuse the token selection of the nearest earlier "full"
layer. The checkpoint's weights are FP8 e4m3 with 128 x 128 block scales (weight_scale_inv). The multi-token
prediction layer (model.layers.78, num_nextn_predict_layers) is parsed but not built: the model refuses mtp=True.

Numerics follow transformers v5.17.0 src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py and its
configuration_glm_moe_dsa.py; the checkpoint is zai-org/GLM-5.3 at revision ba32f8c19c8738e2c57c71798c601d477a7bf844
(the GLM-5.3 License; config.json: https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json).

Parallelism (models/plain.py): attention heads split over the tp ranks, every expert's and the dense MLP's
intermediate dimension split over the ranks, one all-reduce after the attention output and one after the MLP (routed
and shared experts summed first). The MoE here is the torch expert path: the experts a call routes to are looped over
on the host, so it is a CPU path.

Expert parallelism (opt-in, TRNRT_GLM_MOE_EP=1, off by default and then nothing below changes): each rank holds
E / tp WHOLE routed experts, FP8 with their 128 x 128 block scales, instead of 1 / tp of every expert, and computes
only the (token, expert) pairs routed to its own experts through kernels/moe_ep.py (route_ep: the emulation of its
arithmetic on the CPU, the NKI kernel on a NeuronCore); the router stays replicated, the block's all-reduce adds the
ranks' shares, and the shared expert stays tensor-parallel. It needs the FP8 weights kept (keep_fp8) and shapes
moe_ep.supports() takes (moe_intermediate_size a multiple of 128, hidden_size of 512, 128-blocks), and it refuses
anything else at build time. The path has never run on a device: tools/check_moe_ep.py compares the kernel with its
emulation on a NeuronCore, and until that passes the CPU tests (tests/test_glm_moe_dsa_ep.py) are all the evidence
there is. The emulation rounds to bf16 where the kernel does, so its logits differ from the tensor-parallel layout's
by bf16 rounding, not exactly.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import mla_rope, plain
from .config import AttnSpec, ModelConfig
from .mla_rope import IndexerSpec, RopeMLASpec
from .plain import part
from .quant import FP8, fit_e4m3_max, quantize_fp8_rows

ARCHITECTURES = ("GlmMoeDsaForCausalLM",)

# Expert-parallel MoE layout (module docstring). Read when a model is built: a layer keeps its own `ep` flag, so the
# graphs of a built model do not depend on this value afterwards.
MOE_EP = os.environ.get("TRNRT_GLM_MOE_EP") == "1"


@dataclass(frozen=True)
class GlmMoeDsaConfig(ModelConfig):
    """ModelConfig plus what only this family has. Each layer's MLA and indexer shape is in its `attn_layers` spec
    (AttnSpec.mla, a mla_rope.RopeMLASpec); the cache of every layer is one latent "head", so the generic
    kv_bytes_per_token (K width + V width per layer) is right as it is."""

    indexer_types: tuple[str, ...] = ()  # per layer: "full" runs its own indexer, "shared" reuses the previous full one
    mtp_index_share: bool = False  # index_share_for_mtp_iteration (parsed; the MTP layer is not built)

    def truncated(self, n: int) -> "GlmMoeDsaConfig":
        return dataclasses.replace(
            super().truncated(n), indexer_types=self.indexer_types[:n]
        )


# What transformers' GlmMoeDsaConfig (configuration_glm_moe_dsa.py, v5.17.0) takes for a key the config.json omits (an
# explicit null takes it too); tests/test_glm_moe_dsa_config.py compares each with the class.
HF_DEFAULTS = dict(routed_scaling_factor=2.5, n_routed_experts=256, num_experts_per_tok=8, moe_intermediate_size=2048,
                   n_shared_experts=1)


def _get(c: dict, key: str):
    if key == "n_routed_experts":  # the aliases GlmMoeDsaConfig takes (attribute_map, and __post_init__'s num_experts)
        for alias in ("num_local_experts", "num_experts"):
            if c.get(alias) is not None:
                return c[alias]
    return HF_DEFAULTS[key] if c.get(key) is None else c[key]


def indexer_types(c: dict, n: int) -> list[str]:
    """Each layer's indexer type, by GlmMoeDsaConfig.__post_init__'s rule: the explicit indexer_types, else
    index_topk_pattern ("F" / "S" characters or a list), else "full" every index_topk_freq layers from
    index_skip_topk_offset on."""
    if c.get("indexer_types"):
        return list(c["indexer_types"])
    pattern = c.get("index_topk_pattern")
    if pattern is not None:
        return [{"F": "full", "S": "shared"}[x] for x in pattern] if isinstance(pattern, str) else list(pattern)
    freq, offset = max(c.get("index_topk_freq", 1), 1), c.get("index_skip_topk_offset", 2)
    return ["full" if (max(i - offset + 1, 0) % freq) == 0 else "shared" for i in range(n)]


def config_from_hf(cls, c: dict, eos_ids: tuple[int, ...] = ()) -> GlmMoeDsaConfig:
    """The ModelConfig of a GlmMoeDsaForCausalLM config.json already read (keys of GlmMoeDsaConfig)."""
    n = c["num_hidden_layers"]
    if c.get("hidden_act", "silu") != "silu":
        raise NotImplementedError(f"hidden_act {c.get('hidden_act')!r}")
    if c.get("attention_bias", False):
        raise NotImplementedError("attention_bias")
    if c.get("q_lora_rank") is None:
        raise NotImplementedError("glm_moe_dsa without q_lora_rank")
    if c.get("scoring_func", "sigmoid") != "sigmoid" or c.get("topk_method", "noaux_tc") != "noaux_tc":
        raise NotImplementedError("only sigmoid / noaux_tc routing (GlmMoeDsaTopkRouter)")
    if not c.get("indexer_rope_interleave", True):
        raise NotImplementedError("indexer_rope_interleave=false (the indexer applies interleaved RoPE)")
    # transformers (modeling_rope_utils.convert_rope_params_to_dict): a non-empty legacy rope_scaling replaces
    # rope_parameters; the top-level rope_theta only fills a missing theta, and 10000 a missing one after that.
    name = "rope_scaling" if c.get("rope_scaling") else "rope_parameters"
    rp = dict(c.get(name) or {})
    rp.setdefault("rope_theta", c.get("rope_theta", 10000.0))
    kind = rp.get("rope_type", rp.get("type", "default"))
    if kind != "default":
        raise NotImplementedError(f"rope scaling {kind!r} in {name} (default RoPE only)")
    types = indexer_types(c, n)
    if len(types) != n or any(t not in ("full", "shared") for t in types):
        raise ValueError(f"indexer_types must name each of the {n} layers 'full' or 'shared', got {types}")
    if types[0] != "full":
        raise ValueError("the first layer must run its own indexer (indexer_types[0] == 'full')")
    heads = c["num_attention_heads"]
    dn, dr, dv, r = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    di = c.get("index_head_dim", 128)
    if di < dr:
        raise ValueError("index_head_dim must cover the rope dims")
    theta = float(rp["rope_theta"])
    scale = (dn + dr) ** -0.5
    specs = []
    for i in range(n):
        d = IndexerSpec(c.get("index_n_heads", 32), di, c.get("index_topk", 2048), types[i] == "full")
        m = RopeMLASpec(c["q_lora_rank"], r, dn, dr, dv, scale, d)
        kw, vw = mla_rope.cache_widths(m)
        specs.append(AttnSpec(heads, 1, kw, vw, dr, theta, scale, mla=m))
    experts = _get(c, "n_routed_experts")
    mlp = c.get("mlp_layer_types")
    if mlp is None:
        dense = min(c.get("first_k_dense_replace", 3), n)
        mlp = ["dense"] * dense + ["sparse"] * (n - dense)
    k = int(c.get("num_nextn_predict_layers") or 0)
    mtp = dict(mtp_layers=k, mtp_prefix=f"model.layers.{n}", mtp_moe=bool(experts)) if k else {}
    e = c.get("eos_token_id")
    eos = eos_ids or ((e,) if isinstance(e, int) else tuple(e or ()))
    return GlmMoeDsaConfig(
        architecture=c["architectures"][0], vocab_size=c["vocab_size"], hidden_size=c["hidden_size"],
        intermediate_size=c["intermediate_size"], num_layers=n, num_heads=heads, num_kv_heads=1, head_dim=r,
        rms_norm_eps=c.get("rms_norm_eps", 1e-5), rope_theta=theta,
        max_position_embeddings=c.get("max_position_embeddings", 202752),
        tie_word_embeddings=bool(c.get("tie_word_embeddings", False)), eos_token_ids=tuple(eos),
        num_experts=experts, num_experts_per_tok=_get(c, "num_experts_per_tok"),
        moe_intermediate_size=_get(c, "moe_intermediate_size"), norm_topk_prob=c.get("norm_topk_prob", True),
        moe_layers=tuple(i for i in range(n) if experts and mlp[i] == "sparse"), attn_layers=tuple(specs),
        router_scoring="sigmoid", router_bias=bool(experts),
        routed_scaling_factor=float(_get(c, "routed_scaling_factor")),
        n_shared_experts=_get(c, "n_shared_experts") if experts else 0, n_group=c.get("n_group") or 1,
        topk_group=c.get("topk_group") or 1, indexer_types=tuple(types),
        mtp_index_share=bool(c.get("index_share_for_mtp_iteration", False)), **mtp, **cls._quant(c),
    )


class GlmLayer(nn.Module):
    """One decoder layer as a flat module (models/plain.py): the attention weights of mla_rope.py, the norms and the
    MLP (dense, or the routed experts plus the shared expert), all as its own parameters."""

    def __init__(self, cfg: GlmMoeDsaConfig, i: int, dtype: torch.dtype, tp: int, keep_fp8: bool):
        super().__init__()
        spec = cfg.attn_layers[i]
        self.spec, self.moe = spec, i in cfg.moe_layers
        d = spec.mla.indexer
        self.shared = not d.full  # attends with an earlier layer's selection
        # a full layer writes its selection to the scratch when a shared layer follows it
        self.publish = d.full and i + 1 < cfg.num_layers and not cfg.attn_layers[i + 1].mla.indexer.full
        H = cfg.hidden_size
        self.ep = self.moe and MOE_EP  # whole experts per rank (module docstring)
        sliced = cfg.moe_intermediate_size * (cfg.n_shared_experts if self.ep else 1)  # what tp splits in a MoE layer
        if spec.num_heads % tp or cfg.intermediate_size % tp or (self.moe and sliced % tp):
            raise ValueError(f"tp={tp} does not divide the heads, the dense intermediate size and the experts' "
                             "intermediate size")

        def p(*shape, dtype=dtype):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        def lin(name: str, n: int, k: int, module: str, experts: int | None = None):
            """A weight [(experts,) n, k]: FP8 with fp32 block scales [(experts,) n, ceil(k / bk)] when the model
            keeps the checkpoint's FP8 and the module is quantized, else the model dtype."""
            lead = () if experts is None else (experts,)
            bk = cfg.quant_expert_block if experts is not None else cfg.quant_block
            if keep_fp8 and cfg.is_quantized(module, experts is not None):
                setattr(self, name, nn.Parameter(torch.empty(*lead, n, k, dtype=FP8), requires_grad=False))
                setattr(self, name + "_scale", p(*lead, n, -(-k // bk), dtype=torch.float32))
            else:
                setattr(self, name, p(*lead, n, k))
                setattr(self, name + "_scale", None)

        if self.ep:
            _check_ep(cfg, tp, keep_fp8)
        self.in_norm, self.post_norm = p(H), p(H)
        mla_rope.init_layer(self, cfg, spec, i, spec.num_heads // tp, p, lin)
        m = f"model.layers.{i}.mlp."
        if self.moe:
            E, I = cfg.num_experts, cfg.moe_intermediate_size // tp
            self.router = p(E, H)
            self.router_bias = p(E, dtype=torch.float32)
            if self.ep:
                # moe_ep.pack's layout of this rank's El whole experts (M = I / 128 chunks, CT = H / 128 tiles) with
                # one scale per 128 x 128 tile, and the map from an expert to its index among this rank's
                El, M, CT = E // tp, cfg.moe_intermediate_size // 128, H // 128
                u8, f32 = torch.uint8, torch.float32
                self.ep_gu = p(El, 128, M, 2, CT, 128, dtype=u8)
                self.ep_dn = p(El, 128, M, H, dtype=u8)
                self.ep_dsg, self.ep_dsd = p(El, 2, M, 128, CT, dtype=f32), p(El, 128, CT, M, dtype=f32)
                self.ep_tsg, self.ep_tsd = p(El, M, 2, CT, dtype=f32), p(El, M, CT, dtype=f32)
                self.ep_lmap = p(1, E + 1, dtype=torch.int32)
            else:
                lin("w_gu", 2 * I, H, m + "experts.gate_proj", experts=E)
                lin("w_down", H, I, m + "experts.down_proj", experts=E)
            Is = cfg.moe_intermediate_size * cfg.n_shared_experts // tp
            lin("shared_gu", 2 * Is, H, m + "shared_experts.gate_proj")
            lin("shared_down", H, Is, m + "shared_experts.down_proj")
        else:
            lin("gate_up", 2 * (cfg.intermediate_size // tp), H, m + "gate_proj")
            lin("down", H, cfg.intermediate_size // tp, m + "down_proj")

    def kv_shape(self):
        k, v = mla_rope.cache_widths(self.spec.mla)
        return (1, k), (1, v)


def _check_ep(cfg: GlmMoeDsaConfig, tp: int, keep_fp8: bool) -> None:
    """Refuse an expert-parallel build the kernel cannot run, saying why."""
    from ..kernels import moe_ep

    E, I, H = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
    why = None
    if not keep_fp8:
        why = "it needs the checkpoint's FP8 weights kept on the device (keep_fp8)"
    elif cfg.quant_expert_block != 128:
        why = f"it needs a checkpoint with 128 x 128 FP8 block scales (this one has {cfg.quant_expert_block})"
    elif E % tp:
        why = f"tp={tp} does not divide the {E} routed experts"
    else:
        fp8, f32, El = FP8, torch.float32, E // tp
        def empty(*shape, dtype):
            return torch.empty(*shape, dtype=dtype, device="meta")

        if not moe_ep.supports(empty(El, 2 * I, H, dtype=fp8), empty(El, 2 * I, H // 128, dtype=f32),
                               empty(El, I, H, dtype=fp8), empty(El, I // 128, H, dtype=f32), True):
            why = (f"moe_intermediate_size {I} and hidden_size {H} are not shapes the kernel takes "
                   "(a multiple of 128 and of 512, and at most 32 or a multiple of 32 intermediate chunks)")
    if why:
        raise ValueError(f"TRNRT_GLM_MOE_EP (expert-parallel experts) is not available here: {why}")


def route(cfg: GlmMoeDsaConfig, layer, x: torch.Tensor):
    """The routed experts of x [T, H]: (top-k expert ids [T, k], their fp32 weights [T, k]). Sigmoid scores; the
    experts are chosen on score + e_score_correction_bias (within the best topk_group of n_group groups, ranked by
    the sum of a group's two best choice scores) and weighted by the uncorrected score, normalised over the k chosen
    and scaled by routed_scaling_factor (GlmMoeDsaTopkRouter.forward)."""
    scores = F.linear(x.float(), layer.router.float()).sigmoid()
    choice = scores + layer.router_bias
    E, G = cfg.num_experts, cfg.n_group
    group_scores = choice.view(-1, G, E // G).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=cfg.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
    keep = group_mask.unsqueeze(-1).expand(-1, G, E // G).reshape(-1, E).bool()
    ids = torch.topk(choice.masked_fill(~keep, float("-inf")), k=cfg.num_experts_per_tok, dim=-1, sorted=False)[1]
    w = scores.gather(1, ids)
    if cfg.norm_topk_prob:
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return ids, w * cfg.routed_scaling_factor


class GlmMoeDsaForCausalLM(plain.PlainDecoder):
    """GlmMoeDsaForCausalLM on the single-stream decoder base (models/plain.py)."""

    def build_layer(self, i: int) -> nn.Module:
        return GlmLayer(self.cfg, i, self.dtype, self.tp_size, self.keep_fp8)

    def bind_scratch(self, max_rows: int, max_keys: int | None) -> None:
        """IndexShare's selection scratch [max_rows, index_topk] int32, shared by the layers that write or read it."""
        users = [layer for layer in self.layers if layer.publish or layer.shared]
        if not users:
            return
        top = users[0].spec.mla.indexer.topk
        scratch = torch.zeros(max(max_rows, 1), top, dtype=torch.int32, device=users[0].k_cache.device)
        for layer in users:
            layer.dsa_topk = scratch

    def _w(self, layer, name: str) -> torch.Tensor:
        return dequant_blocks(getattr(layer, name), getattr(layer, name + "_scale", None), self.dtype,
                              self.cfg.quant_block or 128)

    def mixer(self, layer, x, positions, slot_mapping, table, bias, state_slot):
        return self._all_reduce(mla_rope.attention(self, layer, x, positions, slot_mapping, table, bias))

    def mlp(self, layer, x):
        if not layer.moe:
            return self._all_reduce(self._swiglu(x, self._w(layer, "gate_up"), self._w(layer, "down")))
        cfg = self.cfg
        ids, w = route(cfg, layer, x)
        if layer.ep:
            from ..kernels import moe_ep

            blob = {"gu": layer.ep_gu, "dn": layer.ep_dn, "dsg": layer.ep_dsg, "dsd": layer.ep_dsd,
                    "tsg": layer.ep_tsg, "tsd": layer.ep_tsd}
            routed = moe_ep.route_ep(x, w, ids, blob, layer.ep_lmap, act=0)  # this rank's experts' pairs only
            shared = self._swiglu(x, self._w(layer, "shared_gu"), self._w(layer, "shared_down"))
            return self._all_reduce(routed + shared)
        out = torch.zeros_like(x)
        # Each expert some token routes to runs on the tokens that chose it, over this rank's slice of its
        # intermediate dimension; the loop is over experts, so the shapes depend on the routing (a CPU path).
        hit = torch.unique(ids).tolist()
        pos_onehot = F.one_hot(ids, cfg.num_experts)  # [T, k, E]
        for e in hit:
            tok, slot = torch.where(pos_onehot[:, :, e].bool())
            bk = cfg.quant_expert_block or 128
            y = self._swiglu(x[tok], dequant_blocks(layer.w_gu[e], _row(layer.w_gu_scale, e), self.dtype, bk),
                             dequant_blocks(layer.w_down[e], _row(layer.w_down_scale, e), self.dtype, bk))
            out.index_add_(0, tok, (y * w[tok, slot, None]).to(out.dtype))
        out = out + self._swiglu(x, self._w(layer, "shared_gu"), self._w(layer, "shared_down"))
        return self._all_reduce(out)

    @staticmethod
    def _swiglu(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        g, u = F.linear(x, gate_up).chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, down)


def _row(t: torch.Tensor | None, e: int) -> torch.Tensor | None:
    return None if t is None else t[e]


def dequant_blocks(w: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype, bk: int) -> torch.Tensor:
    """w [..., N, K] (FP8, or already `dtype` when scale is None) times its fp32 block scales [..., N, ceil(K / bk)],
    each scale covering bk consecutive input columns (the last block may be partial; a shard narrower than a block
    keeps the one scale of its block). quant.dequant infers the block width from the number of scale columns, which is
    only right when the columns divide into whole blocks."""
    if scale is None:
        return w
    s = scale.repeat_interleave(bk, dim=-1)[..., : w.shape[-1]]
    return (w.to(torch.float32) * s).to(dtype)


# -- loading ---------------------------------------------------------------------------------


def concat_parts(parts: list[tuple[torch.Tensor, torch.Tensor | None]], bk: int):
    """Row-concatenate (w, scale) pieces of one fused weight (loader._concat's contract, with the block width given).
    Pieces that disagree on being quantized are all dequantized, so the result is consistent either way."""
    ws, ss = [p[0] for p in parts], [p[1] for p in parts]
    if all(x is not None for x in ss):
        return torch.cat(ws), torch.cat(ss)
    if all(x is None for x in ss):
        return torch.cat(ws), None
    return torch.cat([dequant_blocks(w, s, torch.float32, bk) if s is not None else w.float() for w, s in parts]), None


def assign(param, scale_param, w: torch.Tensor, s: torch.Tensor | None, dtype: torch.dtype, bk: int,
           fp8_max: float) -> None:
    """Store checkpoint data (w, s: fp32 scales [N, ceil(K / bk)] or None) into a model weight: FP8 plus scales when
    the model keeps the weight quantized (the checkpoint's FP8 is e4m3fn, max 448, brought within the device's
    fp8_max by quant.fit_e4m3_max; a weight the checkpoint leaves unquantized is quantized here), else dequantized to
    the model dtype (loader._assign's contract, with the block width given instead of inferred, which differs when K is
    not a whole number of blocks)."""
    if scale_param is None:
        param.data.copy_(dequant_blocks(w, s, torch.float32, bk).to(dtype) if s is not None else w.to(dtype))
        return
    if s is None:
        w, s = quantize_fp8_rows(w.float(), bk)
    K = w.shape[-1]
    pad = s.shape[-1] * bk - K  # whole blocks for fit_e4m3_max; zeros change nothing
    w = torch.nn.functional.pad(w.float(), (0, pad)).to(FP8) if pad else w.to(FP8)
    w, s = fit_e4m3_max(w, s, fp8_max)
    param.data.copy_(w[..., :K])
    scale_param.data.copy_(s)


def _load_experts(layer, ck, pre: str, cfg: GlmMoeDsaConfig, rank: int, tp: int, dtype, put) -> None:
    """The routed experts' slice of this rank. The hub checkpoint names each expert (mlp.experts.{e}.gate_proj.weight
    ...); transformers 5 saves them fused as 3-D tensors (mlp.experts.gate_up_proj [E, 2I, H], gate rows first, and
    mlp.experts.down_proj [E, H, I]). Both are accepted."""
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    sl = part(I, rank, tp)
    bk = cfg.quant_expert_block
    layer.router.data.copy_(ck.get(pre + "mlp.gate.weight").to(dtype))
    layer.router_bias.data.copy_(ck.get(pre + "mlp.gate.e_score_correction_bias").float())
    m = pre + "mlp.experts."
    if m + "gate_up_proj" in ck:
        gu, down = ck.get(m + "gate_up_proj"), ck.get(m + "down_proj")
        sgu = ck.get(m + "gate_up_proj_scale_inv").float() if m + "gate_up_proj_scale_inv" in ck else None
        sdn = ck.get(m + "down_proj_scale_inv").float() if m + "down_proj_scale_inv" in ck else None
        # Each fused tensor on its own: FP8 with its *_scale_inv, or not quantized at all (one may be either)
        for name, t, sc in ((m + "gate_up_proj", gu, sgu), (m + "down_proj", down, sdn)):
            if (sc is None) != (t.dtype != FP8):
                raise KeyError(f"{name}: an FP8 weight needs its _scale_inv tensor, and only an FP8 weight has one")
        for e in range(E):
            g, u, gs, us, d, ds = gu[e][sl], gu[e][I:][sl], None, None, down[e][:, sl], None
            if sgu is not None:
                rows = _fused_row_scales(sgu[e], I, bk or 128)  # [2 I, H / bk]: gate rows, then up rows
                gs, us = rows[sl], rows[I:][sl]
            if sdn is not None:
                d, ds = _shard_cols(down[e], sdn[e].repeat_interleave(bk or 128, dim=0)[: down.shape[1]], sl, bk or 128)
            put(_Slot(layer.w_gu, e), _slot(layer.w_gu_scale, e), *concat_parts([(g, gs), (u, us)], bk or 128))
            put(_Slot(layer.w_down, e), _slot(layer.w_down_scale, e), d, ds)
        return
    for e in range(E):
        g, gs = ck.linear(f"{m}{e}.gate_proj", sl, block=bk)
        u, us = ck.linear(f"{m}{e}.up_proj", sl, block=bk)
        d, ds = ck.linear(f"{m}{e}.down_proj", cols=sl, block=bk)
        put(_Slot(layer.w_gu, e), _slot(layer.w_gu_scale, e), *concat_parts([(g, gs), (u, us)], bk or 128))
        put(_Slot(layer.w_down, e), _slot(layer.w_down_scale, e), d, ds)


def _fused_row_scales(s: torch.Tensor, I: int, bk: int) -> torch.Tensor:
    """Per-row scales [2 I, K / bk] of one expert's fused gate_up weight from its block rows s [sf_out, K / bk]
    (transformers' gate_up_proj_scale_inv: ceil(2 I / bk) block rows over the 2 I rows, but at least 2, one per half,
    when 2 I fits in one block)."""
    if s.shape[0] == -(-2 * I // bk):
        return s.repeat_interleave(bk, dim=0)[: 2 * I]
    if s.shape[0] == 2:
        return torch.cat([s[:1].expand(I, -1), s[1:].expand(I, -1)])
    raise ValueError(f"gate_up_proj_scale_inv has {s.shape[0]} block rows for 2 x {I} rows in blocks of {bk}")


def _shard_cols(w: torch.Tensor, s: torch.Tensor, cols: slice, bk: int):
    """Columns `cols` of w [N, K] with its per-row scales s [N, ceil(K / bk)] (loader._Checkpoint.linear's cut): the
    scale columns of the blocks the cut covers, the one scale of a block it lies in, or, across block edges, the
    dequantized values and no scale."""
    if cols.start % bk == 0 and (cols.stop % bk == 0 or cols.stop == w.shape[1]):
        return w[:, cols], s[:, cols.start // bk : -(-cols.stop // bk)]
    if cols.start // bk == (cols.stop - 1) // bk:
        b = cols.start // bk
        return w[:, cols], s[:, b : b + 1]
    return (w.float() * s.repeat_interleave(bk, dim=1)[:, : w.shape[1]])[:, cols], None


def _load_experts_ep(layer, ck, pre: str, cfg: GlmMoeDsaConfig, rank: int, tp: int, dtype, fp8_max: float) -> None:
    """This rank's whole experts (moe_ep.rank_experts) in the kernel's layout. Each expert's FP8 weights and block
    scales are read whole, fitted to the device's e4m3 range per 128-row group so that the scales stay constant over
    every 128 x 128 tile, and down_proj is stored input dimension first, as moe_ep.pack takes them."""
    from ..kernels import moe_ep

    E = cfg.num_experts
    layer.router.data.copy_(ck.get(pre + "mlp.gate.weight").to(dtype))
    layer.router_bias.data.copy_(ck.get(pre + "mlp.gate.e_score_correction_bias").float())
    m = pre + "mlp.experts."
    gu, gus, dn, dns = [], [], [], []
    for e in moe_ep.rank_experts(E, tp, rank):
        parts = [ck.linear(f"{m}{e}.{n}_proj", block=128) for n in ("gate", "up", "down")]
        if any(s is None for _, s in parts):
            raise ValueError(f"{m}{e}: expert-parallel experts need the FP8 checkpoint (weight_scale_inv) of every "
                             "expert, in the per-expert tensor names")
        (g, gs), (u, us), (d, ds) = parts
        w, s = fit_e4m3_max(torch.cat([g, u]), torch.cat([gs, us]), fp8_max, row_group=128)
        gu.append(w), gus.append(s)
        d, ds = fit_e4m3_max(d, ds, fp8_max, row_group=128)  # [H, I] with scales [H, I / 128], then input dim first
        dn.append(d.t().contiguous()), dns.append(ds.t().contiguous())
    try:
        blob = moe_ep.pack(torch.stack(gu), torch.stack(gus), torch.stack(dn), torch.stack(dns), tiles=True)
    except ValueError as err:
        raise ValueError(f"{m}: the experts' FP8 scales are not constant over 128 x 128 tiles: {err}") from None
    for name, t in (("gu", "ep_gu"), ("dn", "ep_dn"), ("dsg", "ep_dsg"), ("dsd", "ep_dsd"), ("tsg", "ep_tsg"),
                    ("tsd", "ep_tsd")):
        getattr(layer, t).data.copy_(blob[name])
    layer.ep_lmap.data.copy_(moe_ep.rank_map(E, tp, rank))


class _Slot:
    """Expert e's slice of a stacked [E, ...] parameter, assignable like a parameter."""

    def __init__(self, param, e: int):
        self.data = param.data[e]


def _slot(param, e: int):
    return None if param is None else _Slot(param, e)


def load_layer(model, layer, ck, i: int, pre: str, fp8_max: float = 240.0) -> None:
    """Fill layer i from the checkpoint names under pre (plain.load's callback)."""
    cfg, dtype, r, n = model.cfg, model.dtype, model.tp_rank, model.tp_size
    blk = cfg.quant_block

    def assign_(param, scale_param, w, s):
        assign(param, scale_param, w, s, dtype, cfg.quant_block or 128, fp8_max)

    def put(param, name):
        param.data.copy_(ck.get(name).float().to(dtype))

    put(layer.in_norm, pre + "input_layernorm.weight")
    put(layer.post_norm, pre + "post_attention_layernorm.weight")
    mla_rope.load_layer(layer, ck, pre, cfg, r, dtype, assign_, lambda parts: concat_parts(parts, blk or 128), put)
    if layer.moe:
        if layer.ep:
            _load_experts_ep(layer, ck, pre, cfg, r, n, dtype, fp8_max)
        else:
            ebk = cfg.quant_expert_block or 128
            _load_experts(layer, ck, pre, cfg, r, n, dtype,
                          lambda p_, s_, w_, sc_: assign(p_, s_, w_, sc_, dtype, ebk, fp8_max))
        sh = part(cfg.moe_intermediate_size * cfg.n_shared_experts, r, n)
        base = pre + "mlp.shared_experts."
        assign_(layer.shared_gu, layer.shared_gu_scale,
               *concat_parts([ck.linear(base + "gate_proj", sh, block=blk),
                              ck.linear(base + "up_proj", sh, block=blk)], blk or 128))
        assign_(layer.shared_down, layer.shared_down_scale, *ck.linear(base + "down_proj", cols=sh, block=blk))
    else:
        im = part(cfg.intermediate_size, r, n)
        assign_(layer.gate_up, layer.gate_up_scale,
               *concat_parts([ck.linear(pre + "mlp.gate_proj", im, block=blk),
                              ck.linear(pre + "mlp.up_proj", im, block=blk)], blk or 128))
        assign_(layer.down, layer.down_scale, *ck.linear(pre + "mlp.down_proj", cols=im, block=blk))


def load_model(path, cfg, dtype, device, max_positions, fp8_max: float = 240.0, **kw):
    """models/loader.py load_model's contract: build on the meta device, fill module by module from the checkpoint."""
    return plain.load(GlmMoeDsaForCausalLM, path, cfg, dtype, device, max_positions,
                      lambda model, layer, ck, i, pre: load_layer(model, layer, ck, i, pre, fp8_max),
                      fp8_max=fp8_max, **kw)
