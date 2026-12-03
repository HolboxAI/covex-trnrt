"""The two modules that DeepSeek's model.py imports for its vision tower, as stubs.

The text path never touches them: model.py builds the vision tower only when `vision_n_layers` is positive, and reads
only the four image-span token types otherwise. The stubs keep the vendored file unmodified: harness.load installs them
under the names model.py imports, for the duration of the import.
"""

from __future__ import annotations

import types


def image_processor_stub() -> types.ModuleType:
    """`image_processor` with the span token types model.py names (the released module also needs PIL)."""
    mod = types.ModuleType("image_processor")
    mod.TEXT = -1
    mod.IMAGE_START, mod.IMAGE, mod.IMAGE_NEW_LINE, mod.IMAGE_END = range(4)
    return mod


class _NoVision:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("the vision tower is not part of the text reference")


def vision_stub() -> types.ModuleType:
    """`vision` with the two classes model.py imports, which refuse to be built."""
    mod = types.ModuleType("vision")
    mod.ViT = mod.Aligner = _NoVision
    return mod
