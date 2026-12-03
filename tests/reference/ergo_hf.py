# Copyright 2026 Amazon and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The Ergo reference for the tests: Hugging Face transformers 5.25.1's Ergo model, transcribed to plain torch.

Source: src/transformers/models/ergo/modeling_ergo.py (ErgoRMSNorm, ErgoRotaryEmbedding, rotate_half,
apply_rotary_pos_emb, eager_attention_forward, ErgoAttention, ErgoMLP, ErgoSharedExpert, ErgoExpertNorm,
ErgoExpertProjections, ErgoExperts, ErgoLinearWithFP32Output, ErgoTopkRouter, ErgoMoE, ErgoResidualGate,
ErgoDecoderLayer, ErgoModel, ErgoForCausalLM), configuration_ergo.py (the layer types) and conversion_mapping.py's
"ergo" entry (the checkpoint's names and layouts). The repository's tests run transformers 5.17.0, which has no Ergo, so
the arithmetic is carried here: the same operations in the same order and dtypes, over a state dict instead of modules,
for one sequence without a cache (eager attention, the experts' loop). tests/test_ergo_model.py checks this transcription
against transformers' own ErgoForCausalLM wherever transformers has it.
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F

# conversion_mapping.py "ergo": (pattern, replacement) renames in order, then the three transposed weights.
RENAMES = [
    (r"^tok_embeddings\.", "model.embed_tokens."),
    (r"^norm\.", "model.norm."),
    (r"^output\.", "lm_head."),
    (r"^layers\.", "model.layers."),
    (r"\.attention_norm\.", ".input_layernorm."),
    (r"\.post_attention_norm\.", ".post_attention_layernorm."),
    (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
    (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
    (r"\.post_attention_residual\.scale", ".attention_residual_gate.weight"),
    (r"\.post_ffn_residual\.scale", ".feedforward_residual_gate.weight"),
    (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
    (r"\.attention\.wo\.", ".self_attn.o_proj."),
    (r"\.attention\.q_norm\.", ".self_attn.q_norm."),
    (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
    (r"\.feed_forward\.up\.", ".mlp.up_proj."),
    (r"\.feed_forward\.down\.", ".mlp.down_proj."),
    (r"\.feed_forward\.router_bias", ".mlp.gate.e_score_correction_bias"),
    (r"\.feed_forward\.up_proj", ".mlp.experts.up_proj"),
    (r"\.feed_forward\.down_proj", ".mlp.experts.down_proj"),
    (r"\.feed_forward\.expert_output_norm\.scale", ".mlp.experts.post_expert_norm.weight"),
    (r"\.feed_forward\.shared_expert_output_norm\.scale", ".mlp.shared_experts.norm.weight"),
]
TRANSPOSED = [
    (r"feed_forward\.gate_kernel", "mlp.gate.linear.weight"),
    (r"feed_forward\.shared_up_proj", "mlp.shared_experts.up_proj.weight"),
    (r"feed_forward\.shared_down_proj", "mlp.shared_experts.down_proj.weight"),
]


def convert(ckpt: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A checkpoint in Ergo's released names and layouts (bf16-style experts [E, in, out]) as ErgoForCausalLM's
    state dict."""
    out = {}
    for name, t in ckpt.items():
        hit = next(((pat, new) for pat, new in TRANSPOSED if re.search(pat, name)), None)
        if hit is not None:
            out["model." + re.sub(hit[0], hit[1], name)] = t.transpose(0, 1)
            continue
        renamed = name
        for pat, new in RENAMES:
            renamed = re.sub(pat, new, renamed)
        out[renamed] = t
    return out


def layer_types(c: dict) -> list[str]:
    every = c.get("global_attention_every_n_layers", 4)
    return ["sliding_attention" if (i + 1) % every else "full_attention" for i in range(c["num_hidden_layers"])]


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """ErgoRMSNorm.forward."""
    return F.rms_norm(x.float(), w.shape, w.float(), eps).to(x.dtype)


def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def rotary(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """ErgoRotaryEmbedding.forward (default rope): float32 inverse frequencies, float64 angles."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
    freqs = positions[..., None].double() * inv_freq.to(dtype=torch.double)
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary_pos_emb(q, k, cos, sin):
    dtype = q.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return ((q * cos) + (rotate_half(q) * sin)).to(dtype), ((k * cos) + (rotate_half(k) * sin)).to(dtype)


def relu2(x):
    return torch.square(F.relu(x))


def linear_fp32_out(x: torch.Tensor, weight: torch.Tensor, cast_input: bool) -> torch.Tensor:
    """ErgoLinearWithFP32Output.forward off CUDA."""
    if cast_input:
        x = x.to(weight.dtype)
    weight = weight.to(x.dtype)
    return F.linear(x.float(), weight.float())


def forward_logits(sd: dict[str, torch.Tensor], c: dict, ids: list[int], dtype: torch.dtype = torch.float32):
    """fp32 logits [T, V] of one sequence. sd: convert()'s state dict; the modules _keep_in_fp32_modules_strict names
    stay fp32 and the rest is cast to `dtype` (from_pretrained's split)."""
    H, nh, nkv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    d = H // nh
    eps = c["rms_norm_eps"]
    window = c.get("sliding_window", c.get("local_attention_window", 512))
    E, k = c["num_experts"], c["num_experts_per_tok"]
    theta = c.get("rope_theta", 1_000_000.0)
    types = layer_types(c)

    def w(name, fp32=False):
        t = sd[name]
        return t.float() if fp32 else t.to(dtype)

    T = len(ids)
    pos = torch.arange(T)
    h = w("model.embed_tokens.weight", True)[torch.tensor(ids)]  # [T, H] fp32
    causal = pos[None, :] <= pos[:, None]
    masks = {"full_attention": causal, "sliding_attention": causal & (pos[None, :] > pos[:, None] - window)}
    cos, sin = rotary(pos, d, theta, h.dtype)
    for i, kind in enumerate(types):
        p = f"model.layers.{i}."
        bd = dtype  # branch_dtype: the o_proj weight's
        res = h
        x = rms_norm(h, w(p + "input_layernorm.weight", True), eps).to(bd)
        qkv = F.linear(x, w(p + "self_attn.qkv_proj.weight")).view(T, -1, d)
        q, kk, v = qkv.split((nh, nkv, nkv), dim=-2)
        q = rms_norm(q, w(p + "self_attn.q_norm.weight", True), eps).transpose(0, 1)
        kk = rms_norm(kk, w(p + "self_attn.k_norm.weight", True), eps).transpose(0, 1)
        v = v.transpose(0, 1)
        if kind == "sliding_attention":
            q, kk = apply_rotary_pos_emb(q.unsqueeze(0), kk.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0))
            q, kk = q[0], kk[0]
        kk = kk.repeat_interleave(nh // nkv, dim=0)
        v = v.repeat_interleave(nh // nkv, dim=0)
        s = torch.matmul(q, kk.transpose(1, 2)) * d**-0.5
        s = s.masked_fill(~masks[kind], torch.finfo(s.dtype).min)
        a = torch.matmul(torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype), v).transpose(0, 1).reshape(T, -1)
        a = F.linear(a, w(p + "self_attn.o_proj.weight"))
        a = rms_norm(a.float(), w(p + "post_attention_layernorm.weight", True), eps)
        h = _gate(a, res, w(p + "attention_residual_gate.weight", True))
        res = h
        x = rms_norm(h, w(p + "pre_feedforward_layernorm.weight", True), eps).to(bd)
        if p + "mlp.up_proj.weight" in sd:  # ErgoMLP
            y = F.linear(relu2(F.linear(x, w(p + "mlp.up_proj.weight"))), w(p + "mlp.down_proj.weight"))
        else:
            y = _moe(sd, p, x, w, E, k, c, eps)
        y = rms_norm(y.float(), w(p + "post_feedforward_layernorm.weight", True), eps)
        h = _gate(y, res, w(p + "feedforward_residual_gate.weight", True))
    h = rms_norm(h, w("model.norm.weight", True), eps)
    return linear_fp32_out(h, w("lm_head.weight"), cast_input=True)


def _gate(branch, residual, weight):
    """ErgoResidualGate.forward."""
    weight = weight.float()
    branch_gate = weight.sigmoid()
    residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(weight))
    return branch_gate * branch + residual_gate * residual


def _moe(sd, p, x, w, E, k, c, eps):
    """ErgoMoE.forward: ErgoTopkRouter, ErgoExperts (one row per route, the experts' loop), ErgoSharedExpert."""
    gate_w = sd[p + "mlp.gate.linear.weight"].float()  # kept fp32 (strict), rounded to the input dtype in forward
    logits = linear_fp32_out(x, gate_w, cast_input=False)
    scores = logits.sigmoid()
    idx = (scores + w(p + "mlp.gate.e_score_correction_bias", True)).topk(k, sorted=False).indices
    tw = scores.gather(1, idx)
    tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * c.get("moe_routed_scaling_factor", 8**0.5)
    tw = tw.to(x.dtype).float()
    up, down = w(p + "mlp.experts.up_proj"), w(p + "mlp.experts.down_proj")  # [E, H, I], [E, I, H]
    rows = x.repeat_interleave(k, dim=0)
    flat = idx.reshape(-1)
    out = torch.zeros_like(rows)
    for e in flat.unique():
        m = flat == e
        out[m] = relu2(rows[m] @ up[e]) @ down[e]
    nw = w(p + "mlp.experts.post_expert_norm.weight", True)
    normed = (F.rms_norm(out.float(), (out.shape[-1],), eps=eps) * nw[flat.clamp_max(E - 1)]).to(out.dtype)
    routed = (normed.view(x.shape[0], k, -1) * tw.unsqueeze(-1)).sum(1).to(x.dtype)
    sh = F.linear(
        relu2(F.linear(x, w(p + "mlp.shared_experts.up_proj.weight"))), w(p + "mlp.shared_experts.down_proj.weight")
    )
    return routed + rms_norm(sh, w(p + "mlp.shared_experts.norm.weight", True), eps)
