"""A tiny DeepSeek-V4.1-Flash checkpoint in the RELEASED format, and the vendored reference built from the same values.

`make(dir)` draws random weights for the harness's SMALL model with Engram (tests/reference/deepseek_v41/harness.py: dim
64, 6 layers, every layer kind), writes them as the release stores them (tests/dsv41_synth.py's names, dtypes and shapes:
FP8 e4m3 weights with power-of-two e8m0 scales over 32 x 32 blocks, MXFP4 routed experts, bf16 and fp32 tensors, the
Engram tables as raw fp8 / e8m0, the vision, aligner and draft-head tensors the reader drops), a config.json in the
release's spelling and a tokenizer whose compressed-token map is the harness's (token t and token t + 300 share an id),
and returns the reference state dict: every stored tensor dequantized by the straightforward formulas below, which are
not the reader's code. The reference model, loaded with that state dict, and the engine's model, loaded from the files,
then hold the same values, so a disagreement is one of computation.

The weights are the harness's random ones QUANTIZED (FP8 scales are the smallest power of two that fits a block in e4m3's
range, MXFP4 values the nearest e2m1 under a per-32 power of two), so magnitudes are those of a model that runs, and the
dequantized weights differ from the originals by the quantization error, which the reference then also sees.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import torch
from safetensors.torch import save_file

from tests import dsv41_synth as S
from tests.reference.deepseek_v41 import harness, kernel_cpu
from trnrt.models import deepseek_v41 as D

FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


# ------------------------------------------------------------------------------ quantize and dequantize
def quantize_fp8(w: torch.Tensor):
    """[N, K] -> (float8_e4m3fn [N, K], float8_e8m0fnu scales [N / 32, K / 32]): per 32 x 32 block, the smallest power of
    two scale that keeps the block inside e4m3's +-448."""
    n, k = w.shape
    blocks = w.float().view(n // 32, 32, k // 32, 32)
    scale = kernel_cpu._round_scale(blocks.abs().amax((1, 3)).clamp_min(1e-12), 1 / 448)  # [N/32, K/32] fp32
    q = (blocks / scale[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(n, k), scale.to(torch.float8_e8m0fnu)


def dequant_fp8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.float() * s.float().repeat_interleave(32, 0).repeat_interleave(32, 1)


def quantize_fp4(w: torch.Tensor):
    """[N, K] -> (int8 [N, K / 2] two e2m1 codes per byte, low nibble first; e8m0 scales [N, K / 32])."""
    packed, scale = kernel_cpu.fp4_act_quant(w.float().contiguous(), 32, False, torch.float8_e8m0fnu)
    return packed.view(torch.int8), scale


def dequant_fp4(packed: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    b = packed.view(torch.uint8)
    vals = torch.stack([FP4_TABLE[(b & 15).long()], FP4_TABLE[(b >> 4).long()]], -1).flatten(-2)
    return vals * s.float().repeat_interleave(32, 1)


# --------------------------------------------------------------------------------------------- the config
def hf_config(args, quant: bool = True) -> dict:
    """A config.json of the release's spelling for the reference's ModelArgs `args` (the parser's key map, inverted; the
    keys themselves are checked against the released config in tests/test_deepseek_v41.py)."""
    text = {}
    for hf_key, ref_key in D._HF_TO_REF.items():
        v = getattr(args, ref_key)
        text[hf_key] = list(v) if isinstance(v, tuple) else v
    text["rope_scaling"] = {
        "rope_type": "yarn",
        "factor": args.rope_factor,
        "original_max_position_embeddings": args.original_seq_len,
        "beta_fast": args.beta_fast,
        "beta_slow": args.beta_slow,
    }
    text.update(
        hidden_act="silu",
        topk_method="noaux_tc",
        num_key_value_heads=1,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    cfg = {"architectures": ["DeepseekV41ForCausalLM"], "eos_token_id": 1, "text_config": text}
    if quant:
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
    return cfg


def synth_config(args) -> dict:
    """`predict`'s input (the reference spelling, lists for the layer ids) for the reference's ModelArgs."""
    names = [
        "vocab_size", "dim", "n_layers", "n_heads", "head_dim", "q_lora_rank", "o_groups", "o_lora_rank",
        "n_routed_experts", "moe_inter_dim", "n_shared_experts", "compress_ratios", "kv_source_layers",
        "index_source_layers", "index_n_heads", "index_head_dim", "hc_mult", "engram_layer_ids",
        "engram_num_embeddings", "engram_head_dim", "engram_n_heads", "engram_max_ngram_size",
    ]  # fmt: skip
    return {n: (list(getattr(args, n)) if isinstance(getattr(args, n), tuple) else getattr(args, n)) for n in names}


def write_tokenizer(path: pathlib.Path, vocab: int, compressed: int) -> None:
    """A word-level tokenizer of `vocab` tokens in which token t >= `compressed` normalises to the same text as token
    t - compressed ("W5" lowercases to "w5"), so the compressed-token map is t % compressed, as the harness's."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    words = {(f"w{t}" if t < compressed else f"W{t - compressed}"): t for t in range(vocab)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(words, unk_token="w0")), unk_token="w0")
    tok.save_pretrained(str(path))


# ----------------------------------------------------------------------------------------------- the files
def make(path, seed: int = 0, n_files: int = 3, **overrides):
    """Write the checkpoint into `path` (a directory). -> (reference state dict dequantized, ModelArgs)."""
    path = pathlib.Path(path)
    ref, args = harness.build(seed, engram=True, **overrides)
    sd = ref.state_dict()
    c = synth_config(args)
    g = torch.Generator().manual_seed(seed + 100)
    tensors: dict[str, torch.Tensor] = {}
    deq: dict[str, torch.Tensor] = {}
    for name, (dt, shape) in sorted({**S.predict(c), **S.EXTRA}.items()):
        # what the reader drops: vision, draft head, image-span bias
        if name in S.EXTRA or (name not in sd and dt == "F32"):
            tensors[name] = S._value(name, dt, shape, g)
        elif dt == "F8_E8M0" and ".engram.embed." not in name:
            continue  # a block scale, written with its weight
        elif dt == "F8_E4M3" and ".engram.embed." not in name:
            q, s = quantize_fp8(sd[name])
            tensors[name], tensors[name[:-7] + ".scale"] = q, s
            deq[name] = dequant_fp8(q, s)
        elif dt == "I8":
            q, s = quantize_fp4(sd[name])
            tensors[name], tensors[name[:-7] + ".scale"] = q, s
            deq[name] = dequant_fp4(q, s)
        elif ".engram.embed." in name:  # the tables stay as stored: raw e4m3 values and e8m0 scales
            tensors[name] = deq[name] = sd[name]
        elif dt == "BF16":
            tensors[name] = sd[name].bfloat16()
            deq[name] = tensors[name].float()
        else:  # F32
            tensors[name] = deq[name] = sd[name].float()
    missing = sorted(set(sd) - set(deq))
    assert not missing, missing
    names = sorted(tensors)
    weight_map = {}
    for k in range(n_files):
        fname = f"model-{k + 1:05d}-of-{n_files:05d}.safetensors"
        part = names[k::n_files]
        save_file({n: tensors[n].contiguous() for n in part}, str(path / fname))
        weight_map.update(dict.fromkeys(part, fname))
    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (path / "config.json").write_text(json.dumps(hf_config(args)))
    write_tokenizer(path, args.vocab_size, args.engram_compressed_vocab_size)
    return {k: deq[k] for k in sd}, args


def reference(state: dict, args=None, seed: int = 0, **overrides):
    """A vendored-reference model (exact mode, fp32) holding `state`, of the configuration `args` (the ModelArgs `make`
    returned; the harness's SMALL with Engram when None) with `overrides` applied on top."""
    config = {} if args is None else dataclasses.asdict(args)
    ref, _ = harness.build(seed, engram=True, **{**config, **overrides})
    ref.load_state_dict(state, strict=True)
    return ref


def greedy(ref, prompt: list[int], n: int) -> list[int]:
    """n greedy tokens after `prompt`: the reference's prefill, then its decode step by step."""
    if n <= 0:
        return []
    ids = torch.tensor([prompt])
    out = [int(harness.logits(ref, ids)[0, -1].argmax())]
    for t in range(len(prompt), len(prompt) + n - 1):
        out.append(int(harness.logits(ref, torch.tensor([[out[-1]]]), t)[0, -1].argmax()))
    return out


# ------------------------------------------------------------------------------- the released numerics
def quantized_names(qref_sd: dict) -> set[str]:
    """The `.weight` names a reference built with fp8 / fp4 storage holds quantized (the Engram tables always are, and
    are not quantized here: they are drawn as raw bytes)."""
    return {
        k
        for k, t in qref_sd.items()
        if k.endswith(".weight")
        and ".engram.embed." not in k
        and t.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2)
    }


def released_reference(state: dict, args=None, seed: int = 0, **overrides):
    """The vendored reference with the RELEASED numerics (its quantized linears and cached roundings on) holding
    `state`, a full state dict of the quantized form: fp8 / fp4 weights with their `.scale` tensors, as the files hold
    them. Weights not in the reference (vision, draft head, image bias) are ignored."""
    config = {} if args is None else dataclasses.asdict(args)
    kw = {**config, **overrides, "dtype": "fp8", "expert_dtype": "fp4"}
    ref, _ = harness.build(seed, exact=False, engram=True, **kw)
    own = ref.state_dict()
    ref.load_state_dict({k: v for k, v in state.items() if k in own}, strict=True)
    return ref


def released_pair(seed: int = 0, **overrides):
    """(released reference, dequantized state dict for the decoder, ModelArgs): random weights quantized as the release
    stores them (FP8 32 x 32 blocks, MXFP4 experts), the reference holding the quantized tensors and the decoder the
    values they stand for."""
    base, args = harness.build(seed, engram=True, **overrides)
    sd = base.state_dict()
    qref, _ = harness.build(seed, exact=False, engram=True, dtype="fp8", expert_dtype="fp4", **overrides)
    raw, deq = {}, {}
    for name, t in qref.state_dict().items():
        if name.endswith(".scale") and name[:-6] + ".weight" in qref.state_dict() and ".engram.embed." not in name:
            continue
        if name in quantized_names(qref.state_dict()):
            fp4 = t.dtype == torch.float4_e2m1fn_x2
            q, s = quantize_fp4(sd[name]) if fp4 else quantize_fp8(sd[name])
            raw[name], raw[name[:-7] + ".scale"] = (q.view(torch.float4_e2m1fn_x2) if fp4 else q), s
            deq[name] = dequant_fp4(q, s) if fp4 else dequant_fp8(q, s)
        else:
            raw[name] = sd.get(name, t)
            deq[name] = (
                sd[name].float() if sd[name].is_floating_point() and sd[name].dtype != torch.float8_e4m3fn else sd[name]
            )
    return released_reference(raw, args), deq, args


def raw_state(path) -> dict:
    """Every tensor of the checkpoint files in `path`, as stored (FP8 / MXFP4 weights with their scales; the MXFP4 bytes
    viewed as float4_e2m1fn_x2): the state dict of the released-numerics reference. `wo_a` alone is dequantized (to the
    exact values, which bf16 holds): the reference keeps that projection in bf16, as DeepSeek's converter does."""
    from safetensors.torch import load_file

    out = {}
    for f in sorted(pathlib.Path(path).glob("*.safetensors")):
        for name, t in load_file(str(f)).items():
            out[name] = t.view(torch.float4_e2m1fn_x2) if t.dtype == torch.int8 else t
    for name in [n for n in out if n.endswith(".attn.wo_a.weight") and out[n].dtype == torch.float8_e4m3fn]:
        out[name] = dequant_fp8(out[name], out.pop(name[:-7] + ".scale"))
    return out
