"""The family dispatch (trnrt/models/families.py): GLM-5.3-Flash's config parse, classes and import graph are what they
were before other families existed, an unknown architecture is still refused by name, and a family module is imported
only when a config.json names it."""

import json
import os
import subprocess
import sys

import pytest

from trnrt.models import families, glm5_next
from trnrt.models.config import ModelConfig

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
FLASH = os.path.join(FIXTURES, "GLM-5.3-Flash-config.json")


def _flash() -> dict:
    with open(FLASH) as f:
        return json.load(f)


def test_flash_config_is_the_glm5_next_parse():
    """Field for field the same ModelConfig as glm5_next.config_from_hf, the parse before the dispatch existed."""
    c = _flash()
    got = ModelConfig.from_config_dict(c, (1, 2))
    want = glm5_next.config_from_hf(ModelConfig, c, (1, 2))
    assert type(got) is ModelConfig
    assert got == want
    assert got.architecture in glm5_next.ARCHITECTURES


def test_unknown_architecture_is_refused_by_name():
    c = dict(_flash(), architectures=["NoSuchModelForCausalLM"])
    with pytest.raises(NotImplementedError, match="NoSuchModelForCausalLM is not supported"):
        ModelConfig.from_config_dict(c)
    with pytest.raises(NotImplementedError, match="is not supported"):
        ModelConfig.from_config_dict({})


def test_loader_refuses_an_unknown_architecture():
    import dataclasses

    import torch

    from trnrt.models.loader import load_model

    cfg = dataclasses.replace(ModelConfig.from_config_dict(_flash()), architecture="NoSuchModelForCausalLM")
    with pytest.raises(NotImplementedError, match="NoSuchModelForCausalLM is not supported"):
        load_model("/nonexistent", cfg, torch.float32, torch.device("cpu"), 64)


def test_families_name_modules_that_exist():
    import importlib.util

    for arch, fam in families.FAMILIES.items():
        assert arch not in glm5_next.ARCHITECTURES, arch
        assert importlib.util.find_spec(f"trnrt.models.{fam.module}") is not None, fam.module


def _modules_after(code: str) -> set[str]:
    out = subprocess.run(
        [sys.executable, "-c", code + "\nimport sys, json\nprint(json.dumps(sorted(sys.modules)))"],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(json.loads(out.stdout.strip().splitlines()[-1]))


def test_flash_path_imports_no_family_module():
    """Importing the package and parsing Flash's config.json (and importing its loader and decoder) loads neither the
    registry nor any family module: Flash's import order, which can change traced spellings, is unchanged."""
    mods = _modules_after(
        "import trnrt, trnrt.models, trnrt.models.loader, trnrt.models.decoder\n"
        "from trnrt.models.config import ModelConfig\n"
        f"import json; ModelConfig.from_config_dict(json.load(open({FLASH!r})))\n"
    )
    new = {f"trnrt.models.{f.module}" for f in families.FAMILIES.values()} | {
        "trnrt.models.families",
        "trnrt.models.plain",
    }
    assert not (mods & new), sorted(mods & new)
