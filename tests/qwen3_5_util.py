"""Shared builders of the Qwen3.5 family tests: tiny random transformers 5.17.0 `qwen3_5` models with weights that
exercise every path (slow and fast decays, zero-centred norms away from zero), their checkpoints, and a layer-level
driver over the paged caches. Reference code is transformers' own modules, never ours."""

from __future__ import annotations

import torch

from trnrt.models.config import ModelConfig
from trnrt.models.loader import load_model

ROPE = {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25}

# The tiny whole-model shape: dims, heads, tp and tolerance are stated by each test that uses it.
TINY = {
    "vocab_size": 128, "hidden_size": 64, "intermediate_size": 96, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 32, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 16, "linear_value_head_dim": 24, "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False, "eos_token_id": 1, "rope_parameters": ROPE,
}  # fmt: skip
TINY_LAYERS = ["linear_attention", "full_attention", "linear_attention", "linear_attention", "full_attention"]


def text_config(layer_types=None, **over):
    from transformers import Qwen3_5TextConfig

    kw = {**TINY, **over}
    types = layer_types or TINY_LAYERS
    cfg = Qwen3_5TextConfig(num_hidden_layers=len(types), layer_types=list(types), **kw)
    cfg._attn_implementation = "eager"
    return cfg


def randomize(module: torch.nn.Module, seed: int = 0) -> None:
    """Weights that make the recurrence and the norms matter: small projections, zero-centred norm weights away from
    zero, some heads that remember for many tokens (small decay) and others that forget within a few."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(-4.0, 1.0, generator=g))
            elif name.endswith("dt_bias"):
                p.copy_(torch.randn(p.shape, generator=g))
            elif name.endswith("linear_attn.norm.weight"):  # the gated norm is not zero-centred
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("norm.weight"):  # zero-centred RMSNorms
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.08)


def hf_causal_lm(seed=0, **over):
    from transformers import Qwen3_5ForCausalLM

    m = Qwen3_5ForCausalLM(text_config(**over)).eval()
    randomize(m, seed)
    return m


def ours(path: str, dtype=torch.float32, tp_rank=0, tp_size=1):
    """The model trnrt builds for the checkpoint directory `path`, through the real dispatch."""
    cfg = ModelConfig.from_pretrained(path)
    return load_model(path, cfg, dtype, torch.device("cpu"), 4096, tp_rank=tp_rank, tp_size=tp_size)


class DictCheckpoint:
    """The part of models/loader.py _Checkpoint the layer loaders use, over a dict of tensors."""

    def __init__(self, tensors: dict):
        self.t = tensors

    def __contains__(self, name):
        return name in self.t

    def get(self, name, rows=None, cols=None):
        w = self.t[name]
        if rows is not None:
            w = w[rows]
        if cols is not None:
            w = w[:, cols]
        return w


# -- one layer at a time -------------------------------------------------------------------------------------------


def one_layer_model(hf_cfg, tp=1, rank=0):
    """A trnrt Qwen35ForCausalLM of ONE layer (hf_cfg.layer_types has one entry), its weights still uninitialised, for
    layer-level tests that call the mixer directly. Returns (model, layer)."""
    from trnrt.models.qwen3_5 import Qwen35ForCausalLM, config_from_hf

    cfg = config_from_hf(ModelConfig, {"architectures": ["Qwen3_5ForCausalLM"], **hf_cfg.to_dict()}, ())
    model = Qwen35ForCausalLM(cfg, torch.float32, 4096, tp_rank=rank, tp_size=tp)
    return model, model.layers[0]


def load_mixer(model, layer, hf_module, rank=0, tp=1):
    """Fill the trnrt layer's mixer from a transformers Qwen3_5GatedDeltaNet or Qwen3_5Attention module."""
    from trnrt.models import gdn, gqa
    from trnrt.models.config import LinearSpec

    if isinstance(layer.spec, LinearSpec):
        ck = DictCheckpoint({"model.layers.0.linear_attn." + k: v for k, v in hf_module.state_dict().items()})
        gdn.load_mixer(layer, layer.spec, ck, "model.layers.0.", rank, tp)
    else:
        ck = DictCheckpoint({"model.layers.0.self_attn." + k: v for k, v in hf_module.state_dict().items()})
        gqa.load_mixer(layer, layer.spec, ck, "model.layers.0.", rank, tp)


class LayerDriver:
    """Drive one layer's mixer over the paged caches and state rows the way the runner does (tests/family_harness.py's
    pools and page layout), returning the mixer's output before its all-reduce. Padded rows hold garbage, not zeros."""

    def __init__(self, model, layer, **kw):
        from tests.family_harness import Harness

        self.h, self.model, self.layer = Harness(model, **kw), model, layer
        self.garbage = torch.Generator().manual_seed(99)

    def chunk(self, x, start, seq=0, row=None, bucket=None, ckpt=None):
        """Rows start .. start + len(x) of sequence `seq` as one chunk padded to `bucket`: [n, H]."""
        h, n = self.h, x.shape[0]
        C = bucket or n
        xs = torch.randn(C, x.shape[1], generator=self.garbage) * 5
        xs[:n] = x
        pos = torch.zeros(C, dtype=torch.int64)
        pos[:n] = torch.arange(start, start + n)
        table = torch.tensor(h.pages(seq)[: -(-(start + n) // h.ps)])
        slot = torch.arange(C, dtype=torch.int64) % max(h.ps - 1, 1) + 1  # padding: the null page
        slot[:n] = h._slots(seq, pos[:n])
        state = None
        if h.has_state:
            r = 1 + seq if row is None else row
            state = torch.tensor([r, 0, C]) if ckpt is None else torch.tensor([r, ckpt[1], ckpt[0]])
        j = torch.arange(table.shape[0] * h.ps).unsqueeze(0)
        bias, table = self.model._attn_inputs(j <= pos.unsqueeze(1), table, (1, 1, C))[None]
        return self._mix(xs, pos, slot, table, bias, state)[:n]

    def step(self, x, positions, seqs, rows=None):
        """One token for each of B sequences at the given positions: [B, H]."""
        h, B = self.h, x.shape[0]
        pos = torch.tensor(positions)
        P = max(-(-(p + 1) // h.ps) for p in positions)
        table = torch.zeros(B, P, dtype=torch.int64)
        for b, s in enumerate(seqs):
            pg = h.pages(s)[:P]
            table[b, : len(pg)] = torch.tensor(pg)
        slot = torch.stack([h._slots(s, pos[b : b + 1])[0] for b, s in enumerate(seqs)])
        state = torch.tensor([1 + s for s in seqs] if rows is None else rows) if h.has_state else None
        j = torch.arange(P * h.ps).unsqueeze(0)
        bias, table = self.model._attn_inputs(j < (pos + 1).unsqueeze(1), table, (B, 1, 1))[None]
        return self._mix(x, pos, slot, table, bias, state)

    def _mix(self, x, pos, slot, table, bias, state):
        from trnrt.models import gdn, gqa
        from trnrt.models.config import LinearSpec

        if isinstance(self.layer.spec, LinearSpec):
            return gdn.mix(self.model, self.layer, x, pos, slot, state)
        return gqa.attend(self.model, self.layer, x, pos, slot, table, bias)
