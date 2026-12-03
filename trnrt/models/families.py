"""Model families besides GLM-5.3-Flash: the architecture names each one serves, the module that implements it, and
the chat formats its output takes.

GLM-5.3-Flash is not listed here. Its config parser and loader stay where they were (models/glm5_next.py, the
DecoderForCausalLM table in models/loader.py), and both dispatch tables try it first, so its ModelConfig and its
classes are what they were before any other family existed, and its path imports no module of another family (its
graphs and cache keys are expected unchanged; tools/graph_equiv.py is what proves that). This module imports nothing: a
family's module is imported by `module()` only when a config.json names one of its architectures, never at package
import, because the order modules are first imported in can change the spelling of traced graphs and with it every
compile cache key (trnrt/compile/capture.py).

A family module provides:
- `config_from_hf(cls, c, eos_ids)`: the ModelConfig (or a subclass of it carrying the family's own fields) of a
  config.json already read;
- `load_model(path, cfg, dtype, device, max_positions, **kw)`: the model, with models/loader.py load_model's
  keyword arguments.

The chat formats name serve/parsers.py's reasoning and tool-call parsers.

Support level: every family here is experimental. Its numerics match an upstream reference on CPU, on reduced
random configurations; none has run on Trainium2 in this repository (README, "Models").
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class Family:
    module: str  # trnrt.models.<module>
    reasoning_parser: str  # serve/parsers.py reasoning format
    tool_call_parser: str  # serve/parsers.py tool-call format
    served_model_name: str  # the default --served-model-name


QWEN3_5 = Family("qwen3_5", "qwen3", "qwen3_coder", "qwen")
GLM_MOE_DSA = Family("glm_moe_dsa", "glm45", "glm47", "glm")
DEEPSEEK_V41 = Family("deepseek_v41", "deepseek_v41", "deepseek_v41", "deepseek")
ERGO = Family("ergo", "ergo", "ergo", "ergo")

# architectures[0] of a config.json -> its family. Qwen3.8-27B's released checkpoint declares the composite
# Qwen3_5ForConditionalGeneration (its text model under text_config, its weights under model.language_model.); a
# text-only save declares Qwen3_5ForCausalLM. Both run the same text decoder.
FAMILIES: dict[str, Family] = {
    "Qwen3_5ForConditionalGeneration": QWEN3_5,
    "Qwen3_5ForCausalLM": QWEN3_5,
    "GlmMoeDsaForCausalLM": GLM_MOE_DSA,
    "DeepseekV41ForCausalLM": DEEPSEEK_V41,
    "ErgoForCausalLM": ERGO,
}


def family(arch: str | None) -> Family | None:
    return FAMILIES.get(arch) if arch is not None else None


def module(arch: str | None) -> ModuleType | None:
    """The family module of an architecture name, imported on first use; None when no family serves it."""
    f = family(arch)
    return importlib.import_module(f".{f.module}", __package__) if f is not None else None
