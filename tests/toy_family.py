"""A toy model family for the engine tests: every layer attends over its KV cache (grouped-query softmax attention, no
positional encoding) and has a SwiGLU MLP, so the model has no recurrent state at all. Built on models/plain.py's
PlainDecoder, with a plain-torch full-sequence forward (`reference_logits`) to check it against.

`register(monkeypatch)` makes the family dispatch (models/families.py) serve its architecture name from this module."""

from __future__ import annotations

import dataclasses
import json
import os

import torch
import torch.nn.functional as F
from torch import nn

from trnrt.models import plain
from trnrt.models.config import AttnSpec, ModelConfig

ARCH = "ToyKvForCausalLM"


def register(monkeypatch) -> None:
    import sys

    from trnrt.models import families

    real = families.module
    mod = sys.modules[__name__]
    monkeypatch.setattr(families, "module", lambda arch: mod if arch == ARCH else real(arch))


def config(vocab=96, hidden=32, inter=64, layers=3, heads=4, kv_heads=2, head_dim=8) -> dict:
    return {
        "architectures": [ARCH],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "eos_token_id": vocab - 1,
    }


def config_from_hf(cls, c: dict, eos_ids: tuple[int, ...] = ()) -> ModelConfig:
    spec = AttnSpec(
        num_heads=c["num_attention_heads"],
        num_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        v_head_dim=c["head_dim"],
        rope_dim=0,
        rope_theta=0.0,
    )
    eos = eos_ids or (c["eos_token_id"],)
    return cls(
        architecture=ARCH,
        vocab_size=c["vocab_size"],
        hidden_size=c["hidden_size"],
        intermediate_size=c["intermediate_size"],
        num_layers=c["num_hidden_layers"],
        num_heads=c["num_attention_heads"],
        num_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        rms_norm_eps=c["rms_norm_eps"],
        rope_theta=0.0,
        max_position_embeddings=c["max_position_embeddings"],
        tie_word_embeddings=c["tie_word_embeddings"],
        eos_token_ids=tuple(eos),
        attn_layers=(spec,) * c["num_hidden_layers"],
    )


class ToyLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, dtype, tp: int):
        super().__init__()
        sp = cfg.attn_layers[0]
        self.spec, self.moe = sp, False
        H, d = cfg.hidden_size, sp.head_dim
        if sp.num_heads % tp or sp.num_kv_heads % tp or cfg.intermediate_size % tp:
            raise ValueError(f"the toy family splits its heads and MLP over tp ranks: tp={tp} does not divide them")
        self.nh, self.nkv, self.hd = sp.num_heads // tp, sp.num_kv_heads // tp, d

        def p(*shape):
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        self.in_norm, self.post_norm = p(H), p(H)
        self.wq, self.wk, self.wv = p(self.nh * d, H), p(self.nkv * d, H), p(self.nkv * d, H)
        self.wo = p(H, self.nh * d)
        inter = cfg.intermediate_size // tp
        self.gate_up, self.down = p(2 * inter, H), p(H, inter)

    def kv_shape(self):
        return (self.nkv, self.hd), (self.nkv, self.hd)


class ToyKvForCausalLM(plain.PlainDecoder):
    def build_layer(self, i: int) -> nn.Module:
        return ToyLayer(self.cfg, self.dtype, self.tp_size)

    def mixer(self, layer, x, positions, slot_mapping, table, bias, state_slot):
        T, d = x.shape[0], layer.hd
        q = F.linear(x, layer.wq).view(T, layer.nh, d)
        k = F.linear(x, layer.wk).view(T, layer.nkv, d)
        v = F.linear(x, layer.wv).view(T, layer.nkv, d)
        self._store(layer.k_cache, slot_mapping, k)
        self._store(layer.v_cache, slot_mapping, v)
        K, V = self._load(layer.k_cache, table), self._load(layer.v_cache, table)  # [(B,) L, nkv, d]
        rep = layer.nh // layer.nkv
        if table.dim() == 1:  # one sequence's chunk: bias [1, 1, C, L]
            Kh = K.repeat_interleave(rep, dim=1).permute(1, 2, 0)  # [nh, d, L]
            s = torch.einsum("thd,hdl->htl", q.float(), Kh.float()) * d**-0.5 + bias[0]
            o = torch.einsum("htl,lhd->thd", s.softmax(-1), V.repeat_interleave(rep, dim=1).float())
        else:  # B sequences x 1 token: bias [B, 1, 1, L]
            Kh = K.repeat_interleave(rep, dim=2)  # [B, L, nh, d]
            s = torch.einsum("bhd,blhd->bhl", q.float(), Kh.float()) * d**-0.5 + bias[:, 0]
            o = torch.einsum("bhl,blhd->bhd", s.softmax(-1), V.repeat_interleave(rep, dim=2).float())
        return self._all_reduce(F.linear(o.to(x.dtype).reshape(T, -1), layer.wo))

    def mlp(self, layer, x):
        gu = F.linear(x, layer.gate_up)
        g, u = gu.chunk(2, dim=-1)
        return self._all_reduce(F.linear(F.silu(g) * u, layer.down))


def _load_layer(model, layer, ck, i, pre):
    r, n = model.tp_rank, model.tp_size
    dt = model.dtype
    d, cfg = layer.hd, model.cfg
    layer.in_norm.data.copy_(ck.get(pre + "input_layernorm.weight").to(dt))
    layer.post_norm.data.copy_(ck.get(pre + "post_attention_layernorm.weight").to(dt))
    a = pre + "self_attn."
    layer.wq.data.copy_(ck.get(a + "q_proj.weight", plain.part(cfg.num_heads * d, r, n)).to(dt))
    kvr = plain.part(cfg.num_kv_heads * d, r, n)  # tp <= the KV heads
    layer.wk.data.copy_(ck.get(a + "k_proj.weight", kvr).to(dt))
    layer.wv.data.copy_(ck.get(a + "v_proj.weight", kvr).to(dt))
    layer.wo.data.copy_(ck.get(a + "o_proj.weight", None, plain.part(cfg.num_heads * d, r, n)).to(dt))
    im = plain.part(cfg.intermediate_size, r, n)
    m = pre + "mlp."
    layer.gate_up.data.copy_(torch.cat([ck.get(m + "gate_proj.weight", im), ck.get(m + "up_proj.weight", im)]).to(dt))
    layer.down.data.copy_(ck.get(m + "down_proj.weight", None, im).to(dt))


def load_model(path, cfg, dtype, device, max_positions, **kw):
    return plain.load(ToyKvForCausalLM, path, cfg, dtype, device, max_positions, _load_layer, **kw)


def save(path: str, seed: int = 0, **cfg_kw) -> dict[str, torch.Tensor]:
    """A random toy checkpoint (config.json + model.safetensors) at path; returns its tensors."""
    from safetensors.torch import save_file

    c = config(**cfg_kw)
    g = torch.Generator().manual_seed(seed)
    H, inter, V, d = c["hidden_size"], c["intermediate_size"], c["vocab_size"], c["head_dim"]
    nh, nkv = c["num_attention_heads"], c["num_key_value_heads"]

    def rnd(*shape, scale=0.3):
        return (scale * torch.randn(*shape, generator=g)).contiguous()

    w = {
        "model.embed_tokens.weight": rnd(V, H, scale=1.0),
        "model.norm.weight": 1 + rnd(H, scale=0.1),
        "lm_head.weight": rnd(V, H),
    }
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        w |= {
            p + "input_layernorm.weight": 1 + rnd(H, scale=0.1),
            p + "post_attention_layernorm.weight": 1 + rnd(H, scale=0.1),
            p + "self_attn.q_proj.weight": rnd(nh * d, H),
            p + "self_attn.k_proj.weight": rnd(nkv * d, H),
            p + "self_attn.v_proj.weight": rnd(nkv * d, H),
            p + "self_attn.o_proj.weight": rnd(H, nh * d),
            p + "mlp.gate_proj.weight": rnd(inter, H),
            p + "mlp.up_proj.weight": rnd(inter, H),
            p + "mlp.down_proj.weight": rnd(H, inter),
        }
    os.makedirs(path, exist_ok=True)
    save_file(w, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(c, f)
    return w


def reference_logits(w: dict[str, torch.Tensor], c: dict, ids: list[int]) -> torch.Tensor:
    """fp32 logits [T, V] of a whole sequence: the same model in plain torch, causal over the full sequence."""
    eps, d = c["rms_norm_eps"], c["head_dim"]
    nh, nkv = c["num_attention_heads"], c["num_key_value_heads"]

    def norm(x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

    x = w["model.embed_tokens.weight"][torch.tensor(ids)]
    T = x.shape[0]
    mask = torch.full((T, T), float("-inf")).triu(1)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = norm(x, w[p + "input_layernorm.weight"])
        q = (h @ w[p + "self_attn.q_proj.weight"].T).view(T, nh, d).transpose(0, 1)
        k = (h @ w[p + "self_attn.k_proj.weight"].T).view(T, nkv, d).transpose(0, 1).repeat_interleave(nh // nkv, 0)
        v = (h @ w[p + "self_attn.v_proj.weight"].T).view(T, nkv, d).transpose(0, 1).repeat_interleave(nh // nkv, 0)
        o = ((q @ k.transpose(1, 2)) * d**-0.5 + mask).softmax(-1) @ v
        x = x + o.transpose(0, 1).reshape(T, nh * d) @ w[p + "self_attn.o_proj.weight"].T
        h = norm(x, w[p + "post_attention_layernorm.weight"])
        x = (
            x
            + (F.silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T))
            @ w[p + "mlp.down_proj.weight"].T
        )
    return norm(x, w["model.norm.weight"]) @ w["lm_head.weight"].T


def replace_arch(cfg: ModelConfig, arch: str) -> ModelConfig:
    return dataclasses.replace(cfg, architecture=arch)
