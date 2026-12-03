"""Shared pieces of the DeepSeek-V4.1-Flash checkpoint tests: a synthetic checkpoint in the released naming, and
DeepSeek's own converter as the independent reference.

`predict` derives every (name, dtype, shape) of a V4.1 checkpoint from a config in DeepSeek's reference spelling. Its
output for the released config is compared with every header of the release in tests/test_dsv41_ckpt.py, so the
small synthetic checkpoints below have exactly the structure of the real one: ratio-0, ratio-2 and ratio-1 layers, an
index-only layer, an Engram layer that is also a compressor layer (as the released layer 14 is), 64 heads in 8 o_groups.

The values are seeded and hostile to a reader that skips a step: FP8 block scales are random powers of two that are
never 1.0, so an undequantized FP8 value can never equal its dequantized value; MXFP4 scales span a band of exponents
per 32 values.

The reference is `tests/fixtures/deepseek_v41/convert.py.txt`: DeepSeek's `inference/convert.py` at the pinned release
revision, unmodified (MIT, THIRD_PARTY_NOTICES.md). Run at model-parallel 1 it dequantizes `wo_a` (its own 32 x 32 block
code, which `ref1` also feeds every other FP8 weight to, renamed `*.wo_a`) and casts the MXFP4 experts to its own e4m3
layout with 32 x 32 e8m0 scales; at model-parallel 8 it cuts the vocabulary, the attention heads, the o_groups and the
Engram rows its own way.
"""

from __future__ import annotations

import dataclasses
import importlib.machinery
import importlib.util
import json
import pathlib

import torch
from safetensors.torch import load_file, save_file

from trnrt.models import dsv41_ckpt as C

HERE = pathlib.Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures" / "deepseek_v41"
CONVERT = FIXTURES / "convert.py.txt"
FP8 = torch.float8_e4m3fn

SMALL = {
    "vocab_size": 256,
    "dim": 128,
    "n_layers": 5,
    "n_heads": 64,
    "head_dim": 32,
    "q_lora_rank": 64,
    "o_groups": 8,
    "o_lora_rank": 32,
    "n_routed_experts": 64,
    "moe_inter_dim": 192,
    "n_shared_experts": 1,
    "compress_ratios": [0, 0, 2, 1, 1],
    "kv_source_layers": [2, 3],
    "index_source_layers": [2, 3, 4],
    "index_n_heads": 8,
    "index_head_dim": 32,
    "hc_mult": 4,
    "engram_layer_ids": [1, 2],
    "engram_num_embeddings": [1000, 1003],
    "engram_head_dim": 64,
    "engram_n_heads": 2,
    "engram_max_ngram_size": 3,
}
LAYOUTS = {  # name -> (tp, dp_attention, attn_tp)
    "tp64 dp8": (64, 8, None),  # 8 heads per rank = one whole o_group
    "tp64 attn64": (64, 1, None),  # one head per rank: g0 = rank // 8, head_in_group = rank % 8
    "tp64 dp4": (64, 4, None),  # attention TP 16: half an o_group per rank
    "tp4": (4, 1, None),  # two whole o_groups per rank
    "tp8 attn-tp2": (8, 1, 2),
}

# the released config's keys (under text_config) -> the reference spelling `predict` takes
_REF_KEYS = {
    "q_lora_rank": "q_lora_rank",
    "index_n_heads": "index_n_heads",
    "index_head_dim": "index_head_dim",
    "hc_mult": "hc_mult",
    "engram_max_ngram_size": "engram_max_ngram_size",
    "engram_n_heads": "engram_n_heads",
}


def release_args(config: dict) -> dict:
    """`predict`'s arguments for the released config.json (as loaded from the fixture)."""
    geom = C.V41Geometry.from_hf(config)
    out = {f.name: getattr(geom, f.name) for f in dataclasses.fields(geom)}
    out = {k: (list(v) if isinstance(v, tuple) else v) for k, v in out.items()}
    out.update({v: config["text_config"][k] for k, v in _REF_KEYS.items()})
    return out


def predict(c: dict) -> dict[str, tuple[str, list[int]]]:
    """Every text tensor of a DeepSeek-V4.1 checkpoint for config `c` (reference spelling), as the release's index names
    it, with its stored dtype and shape; plus the image-span routing bias the release carries per layer."""
    out: dict[str, tuple[str, list[int]]] = {}
    D, H, Dh, Q, G, Rk = c["dim"], c["n_heads"], c["head_dim"], c["q_lora_rank"], c["o_groups"], c["o_lora_rank"]
    E, inter, hc = c["n_routed_experts"], c["moe_inter_dim"], c["hc_mult"]

    def fp8(name, n, k):
        out[name + ".weight"] = ("F8_E4M3", [n, k])
        out[name + ".scale"] = ("F8_E8M0", [-(-n // 32), -(-k // 32)])

    out["embed.weight"] = ("BF16", [c["vocab_size"], D])
    out["head.weight"] = ("BF16", [c["vocab_size"], D])
    out["norm.weight"] = ("BF16", [D])
    for i in range(c["n_layers"]):
        p = f"layers.{i}."
        out[p + "attn_norm.weight"] = out[p + "ffn_norm.weight"] = ("BF16", [D])
        for s in ("attn", "ffn"):
            out[f"{p}hc_{s}_fn"] = ("F32", [(2 + hc) * hc, hc * D])
            out[f"{p}hc_{s}_base"] = ("F32", [(2 + hc) * hc])
            out[f"{p}hc_{s}_scale"] = ("F32", [3])
        out[p + "attn.attn_sink"] = ("F32", [H])
        out[p + "attn.q_norm.weight"] = ("BF16", [Q])
        out[p + "attn.kv_norm.weight"] = ("BF16", [Dh])
        fp8(p + "attn.wq_a", Q, D)
        fp8(p + "attn.wq_b", H * Dh, Q)
        fp8(p + "attn.wkv", Dh, D)
        fp8(p + "attn.wo_a", G * Rk, H * Dh // G)
        fp8(p + "attn.wo_b", D, G * Rk)
        if i in c["kv_source_layers"]:
            out[p + "attn.compressor.norm.weight"] = ("BF16", [Dh])
            out[p + "attn.compressor.wkv.weight"] = ("BF16", [Dh, D])
            if c["compress_ratios"][i] > 1:
                out[p + "attn.compressor.wgate.weight"] = ("BF16", [Dh, D])
        if i in c["index_source_layers"]:
            fp8(p + "attn.indexer.wq_b", c["index_n_heads"] * c["index_head_dim"], Q)
            out[p + "attn.indexer.weights_proj.weight"] = ("BF16", [c["index_n_heads"], D])
            if i in c["kv_source_layers"]:
                out[p + "attn.indexer.wk.weight"] = ("BF16", [c["index_head_dim"], Dh])
                out[p + "attn.indexer.k_norm.weight"] = ("BF16", [c["index_head_dim"]])
        if i in c["engram_layer_ids"]:
            rows = c["engram_num_embeddings"][c["engram_layer_ids"].index(i)]
            ehd = c["engram_head_dim"]
            out[p + "engram.embed.weight"] = ("F8_E4M3", [rows, ehd])
            out[p + "engram.embed.scale"] = ("F8_E8M0", [rows, ehd // 32])
            out[p + "engram.q_weight"] = out[p + "engram.k_weight"] = ("BF16", [hc, D])
            fp8(p + "engram.wkv", D * (hc + 1), (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"] * ehd)
        out[p + "ffn.gate.weight"] = ("BF16", [E, D])
        out[p + "ffn.gate.bias"] = out[p + "ffn.gate.bias_vl"] = ("F32", [E])
        fp8(p + "ffn.shared_experts.w1", inter, D)
        fp8(p + "ffn.shared_experts.w3", inter, D)
        fp8(p + "ffn.shared_experts.w2", D, inter)
        for e in range(E):
            for w, (r, k) in (("w1", (inter, D)), ("w3", (inter, D)), ("w2", (D, inter))):
                out[f"{p}ffn.experts.{e}.{w}.weight"] = ("I8", [r, k // 2])
                out[f"{p}ffn.experts.{e}.{w}.scale"] = ("F8_E8M0", [r, k // 32])
    return out


# what the release carries beyond `predict`, all dropped by the reader: a few of each kind
EXTRA = {
    "vision.blocks.0.attn.wqkv.weight": ("BF16", [96, 32]),
    "aligner.w1.weight": ("BF16", [32, 32]),
    "image_start": ("BF16", [128]),
    "mtp.0.attn.wq_a.weight": ("F8_E4M3", [64, 128]),
    "mtp.0.attn.wq_a.scale": ("F8_E8M0", [2, 4]),
    "mtp.0.ffn.gate.bias_vl": ("F32", [8]),
}
_FP8_EXPS = [b for b in range(120, 135) if b != 127]  # FP8 weight block scales: never 1.0


def _value(name: str, dtype: str, shape: list[int], g: torch.Generator) -> torch.Tensor:
    def bytes_(lo, hi, choices=None):
        if choices is not None:
            idx = torch.randint(0, len(choices), shape, generator=g)
            return torch.tensor(choices, dtype=torch.uint8)[idx]
        return torch.randint(lo, hi, shape, generator=g, dtype=torch.int32).to(torch.uint8)

    if dtype == "F8_E8M0":
        if ".ffn.experts." in name or ".engram.embed." in name:
            return bytes_(117, 128).view(torch.float8_e8m0fnu)  # 2^-10 .. 2^0
        return bytes_(0, 0, _FP8_EXPS).view(torch.float8_e8m0fnu)
    if dtype == "F8_E4M3":  # finite, mostly nonzero, past 240 too
        return (torch.randn(shape, generator=g) * 64).clamp(-448, 448).to(FP8)
    if dtype == "I8":
        return bytes_(0, 256).view(torch.int8)
    if dtype == "BF16":
        return (torch.randn(shape, generator=g) * 0.05).bfloat16()
    return torch.randn(shape, generator=g)


def hf_config(c: dict) -> dict:
    """The released config.json's shape (top level, text_config, DeepSeek's quantization_config) at `c`'s sizes."""
    text = {
        "vocab_size": c["vocab_size"],
        "hidden_size": c["dim"],
        "num_hidden_layers": c["n_layers"],
        "num_attention_heads": c["n_heads"],
        "head_dim": c["head_dim"],
        "o_groups": c["o_groups"],
        "o_lora_rank": c["o_lora_rank"],
        "n_routed_experts": c["n_routed_experts"],
        "moe_intermediate_size": c["moe_inter_dim"],
        "n_shared_experts": c["n_shared_experts"],
        "compress_ratios": c["compress_ratios"],
        "kv_source_layer_ids": c["kv_source_layers"],
        "index_source_layer_ids": c["index_source_layers"],
        "engram_layer_ids": c["engram_layer_ids"],
        "engram_num_embeddings": c["engram_num_embeddings"],
        "engram_head_dim": c["engram_head_dim"],
    }
    quant = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "quantization_config": quant,
        "text_config": text,
    }


def write_checkpoint(d: pathlib.Path, tensors: dict[str, torch.Tensor], c: dict, n_files: int = 3) -> None:
    names = sorted(tensors)
    weight_map = {}
    for k in range(n_files):
        fname = f"model-{k + 1:05d}-of-{n_files:05d}.safetensors"
        part = names[k::n_files]
        save_file({n: tensors[n].contiguous() for n in part}, str(d / fname))
        weight_map.update(dict.fromkeys(part, fname))
    (d / C.INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (d / "config.json").write_text(json.dumps(hf_config(c)))


def make_checkpoint(d: pathlib.Path, seed: int = 0, c: dict | None = None) -> dict[str, torch.Tensor]:
    c = c or SMALL
    g = torch.Generator().manual_seed(seed)
    tensors = {n: _value(n, dt, s, g) for n, (dt, s) in sorted({**predict(c), **EXTRA}.items())}
    write_checkpoint(d, tensors, c)
    return tensors


# ------------------------------------------------------------------------------ DeepSeek's convert.py
def convert_module():
    loader = importlib.machinery.SourceFileLoader("_dsv41_ref_convert", str(CONVERT))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def run_convert(src: pathlib.Path, dst: pathlib.Path, mp: int) -> list[dict]:
    threads = torch.get_num_threads()  # convert.main sets 8; the suite's guard wants it back
    try:
        convert_module().main(str(src), str(dst), mp, "fp8")
    finally:
        torch.set_num_threads(threads)
    return [load_file(str(dst / f"model{i}-mp{mp}.safetensors")) for i in range(mp)]


def alias(name: str) -> str:
    return "alias." + name.removesuffix(".weight").replace(".", "_") + ".wo_a.weight"


def block_dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """FP8 [N, K] times e8m0 [ceil(N/32), ceil(K/32)] -> fp32, through torch's own e8m0 conversion. Pinned to
    convert.py's dequantization by test_fp8_dequant_equals_convert."""
    n, k = w.shape
    return w.float() * s.float().repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)[:, :k]


def ref_full(ref1: dict, name: str) -> torch.Tensor:
    """The reference's fp32 value of an FP8 or MXFP4 weight, from convert.py's output."""
    if name.endswith("wo_a.weight"):
        return ref1[name].float()
    if ".ffn.experts." in name:  # convert.py's e4m3 with 32 x 32 e8m0 blocks
        return block_dequant(ref1[name], ref1[name.removesuffix("weight") + "scale"])
    return ref1[alias(name)].float()
