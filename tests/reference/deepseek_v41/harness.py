"""Run DeepSeek's released DeepSeek-V4.1-Flash model code (model.py, engram.py, vendored here unmodified) on a CPU.

`load()` imports the two vendored files with the names they expect (`kernel`, `engram`, `image_processor`, `vision`)
bound for the duration of the import: `kernel` is kernel_cpu.py (pure torch), the vision pair are the stubs of shims.py.
`build()` constructs the model at a SMALL configuration with seeded random weights, in fp32, and `logits()` runs it and
returns the logits of every position (the released forward returns only the last one unless asked).

SMALL reaches every kind of layer of the released model: a window-only layer, compressors of ratio 2 and ratio 1 that
own their keys, readers of both ratios, an indexer that reads another layer's keys and a second-level (candidate-block)
selection. The window (16) and the selection widths are small enough that a 32-token prompt exercises ring wrap-around
and live top-k selection. `ENGRAM` adds two n-gram tables with a synthetic token map; see `ENGRAM_TOKEN_MAP`.

One defect of the released code is corrected at run time, on the instance, with model.py untouched (`pin_index_keys`):
a layer that compresses its own keys publishes them to the layers after it by assigning `shared_attn.index_k`, but only
in the steps where its compressor closes a group. In a decode step that leaves a group open, its indexer therefore
scores against the keys of whichever layer last published, the ratio-1 layer at the end of the stack in the released
config, and picks different entries than the same position computed by prefill would. The decoder follows the prefill
semantics, so the reference is pinned to publish before each use; tests/test_deepseek_v41_reference.py shows the
released behaviour and that the pin removes it.

The quantisation of DeepSeek's cached activations is simulated by kernel_cpu unless `exact=True` (the default), which
switches it off: this repository's decoder keeps its caches in the working precision, so the numerics tests compare it
with the reference's exact mode. sympy (a dependency of torch) is imported by the vendored engram.py.
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
from functools import cache
from pathlib import Path

import torch

from . import kernel_cpu, shims

HERE = Path(__file__).parent
MODULE_NAME = "deepseek_v41_reference_model"

# The reference's ModelArgs at a small size. Keys are its field names.
SMALL = {
    "max_batch_size": 2,
    "max_seq_len": 64,
    "dtype": "bf16",  # only picks the storage dtype of the freshly built Linears; build() then makes everything fp32
    "expert_dtype": None,
    "vocab_size": 512,
    "dim": 64,
    "moe_inter_dim": 64,  # whole blocks of 32 per rank at tp 2
    "n_layers": 6,
    "n_mtp_layers": 0,
    "n_heads": 4,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "n_activated_experts": 2,
    "score_func": "sqrtsoftplus",
    "gate_temp": 1.0,
    "norm_topk_prob": True,
    "route_scale": 1.5,
    "swiglu_limit": 4.0,
    "q_lora_rank": 32,
    "head_dim": 64,
    "rope_head_dim": 32,
    "norm_eps": 1e-20,
    "o_groups": 2,
    "o_lora_rank": 32,  # likewise for the output projection's input
    "window_size": 16,
    # layer kinds: 0 window only; 1 owns ratio-2 keys and an indexer; 2 reads them; 3 owns ratio-1 keys and an
    # indexer and is the candidate source; 4 reads them; 5 has its own indexer over layer 3's keys (second level)
    "compress_ratios": (0, 2, 2, 1, 1, 1),
    "kv_source_layers": (1, 3),
    "index_source_layers": (1, 3, 5),
    "compress_rope_theta": 40000.0,
    "original_seq_len": 32,
    "rope_theta": 10000.0,
    "rope_factor": 4,
    "beta_fast": 32,
    "beta_slow": 1,
    # 16 heads: with few heads a query's score for an entry is often exactly 0 (every head's relu is 0), and which of
    # several exactly tied entries a top-k keeps is not defined (the two implementations pick differently)
    "index_n_heads": 16,
    "index_head_dim": 32,
    "index_topk": 8,
    "candidate_source_layer": 3,
    "candidate_topk_blocks": 3,
    "candidate_block_size": 4,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
}

# Two Engram layers with small tables; layer 1 is a keys-owning layer and layer 4 a reader. The released tokenizer is not
# available offline, so the compressed-token map is synthetic: token t maps to t % 300, which collapses ids the way a
# normalising tokenizer collapses spellings (tokens 0 and 300 hash alike) without any tokenizer.
ENGRAM_COMPRESSED_VOCAB = 300
ENGRAM_TOKEN_MAP = [t % ENGRAM_COMPRESSED_VOCAB for t in range(SMALL["vocab_size"])]
ENGRAM = {
    "engram_layer_ids": (1, 4),
    "engram_num_embeddings": (400, 600),
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 50,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": ENGRAM_COMPRESSED_VOCAB,
}


@cache
def load() -> types.SimpleNamespace:
    """The vendored `model` and `engram` modules (as `.model`, `.engram`) and kernel_cpu (`.kernel`)."""
    names = {
        "kernel": kernel_cpu,
        "image_processor": shims.image_processor_stub(),
        "vision": shims.vision_stub(),
    }
    saved = {n: sys.modules.get(n) for n in (*names, "engram")}
    sys.modules.update(names)
    try:
        engram = _import("engram", "engram.py")
        model = _import(MODULE_NAME, "model.py")
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod
    return types.SimpleNamespace(model=model, engram=engram, kernel=kernel_cpu)


def _import(name: str, filename: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def args(**overrides):
    """The reference's ModelArgs: SMALL, then overrides (`engram=True` adds ENGRAM)."""
    engram = overrides.pop("engram", False)
    return load().model.ModelArgs(**{**SMALL, **(ENGRAM if engram else {}), **overrides})


def build(seed: int = 0, exact: bool = True, pin_index_keys: bool = True, **overrides):
    """-> (the reference Transformer in eval mode, its ModelArgs). fp32, weights drawn from `seed`.

    exact: simulate nothing of DeepSeek's activation quantisation (see kernel_cpu); `logits` applies it for the duration
    of each call, so building a model changes no global state. pin_index_keys: see the module docstring."""
    ref = load()
    a = args(**overrides)
    with _synthetic_token_map() if a.engram_layer_ids else contextlib.nullcontext():
        model = ref.model.Transformer(a)
    model.harness_exact = exact
    _to_fp32(model)
    randomize(model, seed)
    if pin_index_keys:
        _pin_index_keys(model)
    return model.eval(), a


def _pin_index_keys(model: torch.nn.Module) -> None:
    """Each indexer that owns its keys publishes them (`shared_attn.index_k`) before it runs, in every step."""
    shared = load().model.shared_attn
    for layer in model.layers:
        ix = layer.attn.indexer
        if ix is not None and ix.owns_k:

            def forward(*args, _ix=ix, _forward=ix.forward, **kwargs):
                shared.index_k = _ix.k_cache
                return _forward(*args, **kwargs)

            ix.forward = forward


@contextlib.contextmanager
def _synthetic_token_map():
    """The reference builds its compressed-token map from a tokenizer; give it ENGRAM_TOKEN_MAP instead."""
    engram = load().engram
    real = engram.build_compressed_token_map
    engram.build_compressed_token_map = lambda tokenizer: (ENGRAM_TOKEN_MAP, ENGRAM_COMPRESSED_VOCAB)
    try:
        yield
    finally:
        engram.build_compressed_token_map = real


def _to_fp32(model: torch.nn.Module) -> None:
    """bf16 parameters and buffers to fp32; the fp8 / e8m0 Engram tables stay as they are. A table lookup is bf16 in the
    released code (exactly: an e4m3 value times a power of two fits bf16) and feeds `wkv`, which is fp32 here: the lookup
    is widened, which is exact, on the instance (model.py itself is untouched)."""
    for mod in model.modules():
        for n, p in list(mod._parameters.items()):
            if p is not None and p.dtype == torch.bfloat16:
                mod._parameters[n] = torch.nn.Parameter(p.data.float(), requires_grad=False)
        for n, b in list(mod._buffers.items()):
            if b is not None and b.dtype == torch.bfloat16:
                mod._buffers[n] = b.float()
    for layer in model.layers:
        if layer.engram is not None:
            embed = layer.engram.embed
            embed.forward = lambda indices, f=embed.forward: f(indices).float()


def randomize(model: torch.nn.Module, seed: int) -> None:
    """Fill every parameter from a seeded generator, with magnitudes that keep activations O(1) through the stack and
    every branch (router, sink, gates, hyper-connection mixes, Engram) visibly in the logits."""
    ref = load()
    g = torch.Generator().manual_seed(seed)
    modules = dict(model.named_modules())

    def normal(shape, std):
        return torch.randn(shape, generator=g) * std

    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            owner, _, leaf = name.rpartition(".")
            mod = modules.get(owner)
            # Engram table and quantised weight values: magnitudes 0.25 .. 4, never the NaN code; their scales:
            # 2^-5 .. 2^-1, one per 32 values (per 32 x 32 block for fp8 weights)
            if p.dtype == torch.float8_e4m3fn:
                sign = torch.randint(0, 2, p.shape, generator=g, dtype=torch.uint8)
                exp = torch.randint(5, 10, p.shape, generator=g, dtype=torch.uint8)
                man = torch.randint(0, 8, p.shape, generator=g, dtype=torch.uint8)
                p.data.copy_((sign << 7 | exp << 3 | man).view(torch.float8_e4m3fn))
            elif p.dtype == torch.float4_e2m1fn_x2:  # two random E2M1 codes per byte
                p.data.copy_(torch.randint(0, 256, p.shape, generator=g, dtype=torch.uint8).view(p.dtype))
            elif p.dtype == torch.float8_e8m0fnu:
                p.data.copy_(torch.randint(122, 127, p.shape, generator=g, dtype=torch.uint8).view(p.dtype))
            elif isinstance(mod, ref.model.RMSNorm) or leaf in ("q_weight", "k_weight"):
                p.copy_(1 + normal(p.shape, 0.1))
            elif leaf in ("hc_attn_fn", "hc_ffn_fn"):
                p.copy_(normal(p.shape, 0.03))
            elif leaf in ("hc_attn_base", "hc_ffn_base"):
                p.copy_(normal(p.shape, 0.5))
            elif leaf in ("hc_attn_scale", "hc_ffn_scale"):
                p.copy_(0.5 + normal(p.shape, 0.2))
            elif leaf == "attn_sink":
                p.copy_(normal(p.shape, 0.5))
            elif leaf == "bias":  # the router's selection bias
                p.copy_(normal(p.shape, 0.2))
            elif name == "embed.weight":
                p.copy_(normal(p.shape, 1.0))
            elif name == "head.weight":
                p.copy_(normal(p.shape, 0.4))
            elif p.dim() == 2:  # projections: unit gain, so activations keep their scale
                p.copy_(normal(p.shape, p.shape[1] ** -0.5))
            else:
                raise AssertionError(f"no initialisation for {name} {tuple(p.shape)} {p.dtype}")


def logits(model, ids: torch.Tensor, start_pos: int = 0, full: bool = True) -> torch.Tensor:
    """fp32 logits of the chunk `ids` [n, T] at `start_pos`: [n, T, vocab] for every position (`full`), else [n, vocab]
    of the last. The released forward returns the last position only; asking for all of them changes no computation."""
    head = model.head
    forward = head.forward
    head.forward = lambda x, full_logits=full: forward(x, full_logits=full_logits)
    try:
        with torch.no_grad(), kernel_cpu.activation_quant(not model.harness_exact):
            return model(ids, start_pos)[1].float().clone()
    finally:
        head.forward = forward
