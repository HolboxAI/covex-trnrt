"""Amazon Ergo's tokenizer without transformers' ErgoTokenizer (models/ergo.py load_tokenizer), and the release's chat
template (tests/fixtures/Ergo-chat_template.jinja, byte-identical, SHA-256 pinned) rendered by transformers 5.17.0.

The tokenizer here is a small stand-in built like the release's tokenizer.json: a byte-fallback BPE with the release's
normalizer (spaces to U+2581) and decoder, and its control tokens as special added tokens (`<pad>` 0, `<eos>` 1, `<bos>`
2, `<unk>` 3, `<ctrl0>` to `<ctrl4>` 7 to 11, `<ctrl100>` 248). On the released tokenizer.json, load_tokenizer was checked
against transformers 5.25.1's ErgoTokenizer: the same rendered text and the same ids for a multi-turn tool-calling
conversation (also through its sanitize_control_tokens path)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
TEMPLATE = FIX / "Ergo-chat_template.jinja"
TEMPLATE_SHA256 = "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a"
CONTROL = {0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "<unk>", 7: "<ctrl0>", 8: "<ctrl1>", 9: "<ctrl2>", 10: "<ctrl3>",
           11: "<ctrl4>", 248: "<ctrl100>"}  # fmt: skip


def _tokenizer_json(path: Path) -> None:
    """A byte-fallback BPE over the 256 byte tokens and a few words, the control tokens special, as the release's."""
    from tokenizers import AddedToken, Tokenizer, decoders, normalizers
    from tokenizers.models import BPE

    vocab = {CONTROL.get(i, f"<filler{i}>"): i for i in range(300)}  # the control ids as released
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = 300 + b
    for w in ("▁", "a", "e", "i", "o", "t", "h", "r", "s", "n", "l", "▁the", "is"):
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    tok.add_special_tokens([AddedToken(t, normalized=False, special=True) for t in CONTROL.values()])
    tok.save(str(path / "tokenizer.json"))


@pytest.fixture
def ckpt(tmp_path):
    _tokenizer_json(tmp_path)
    (tmp_path / "chat_template.jinja").write_bytes(TEMPLATE.read_bytes())
    return tmp_path


def test_the_template_fixture_is_the_released_one():
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() == TEMPLATE_SHA256


def test_the_reasoning_and_call_tags_survive_the_servers_decode(ckpt):
    """skip_special_tokens (the server's default) keeps <ctrl1> to <ctrl4> for the parsers and drops the rest."""
    from trnrt.models.ergo import load_tokenizer

    tok = load_tokenizer(str(ckpt))
    assert (tok.eos_token, tok.eos_token_id, tok.bos_token_id, tok.pad_token_id) == ("<ctrl100>", 248, 2, 0)
    ids = [8, *tok("is the", add_special_tokens=False)["input_ids"], 9, 10, *tok("{}", add_special_tokens=False)[
        "input_ids"], 11, 248]  # fmt: skip
    assert tok.decode(ids, skip_special_tokens=True) == "<ctrl1>is the<ctrl2><ctrl3>{}<ctrl4>"
    assert tok.decode(ids, skip_special_tokens=False).endswith("<ctrl4><ctrl100>")
    assert tok("<ctrl1>", add_special_tokens=False)["input_ids"] == [8]  # still one token when encoded
    assert tok("x", add_special_tokens=True)["input_ids"][0] != 2  # no BOS added: the release has no post-processor


def test_the_template_renders_a_tool_calling_conversation(ckpt):
    """The release's template under this repository's transformers: the default system prompt, the tool definitions at
    the end of the first system turn, the assistant's reasoning, content and call, the tool result after it, and the
    generation prompt opening the reasoning block (closed at once with enable_thinking false)."""
    from trnrt.models.ergo import load_tokenizer

    tok = load_tokenizer(str(ckpt))
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    msgs = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "reasoning_content": "Need it.",
            "content": "Checking.",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]
    text = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    assert text.startswith("System<ctrl0>You are Ergo, a model built by Amazon.")
    assert '"name":"get_weather"' in text and "```<ctrl100>\nUser<ctrl0>weather?<ctrl100>" in text
    assert (
        '\nAssistant<ctrl0><ctrl1>Need it.<ctrl2>Checking.<ctrl3>{"name":"get_weather","arguments":{}}<ctrl4><ctrl100>'
        in text
    )
    assert text.endswith("\nCodeExecutor<ctrl0>sunny<ctrl100>\nAssistant<ctrl0><ctrl1>")
    off = tok.apply_chat_template(msgs[:1], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    assert off.endswith("\nAssistant<ctrl0><ctrl1><ctrl2>")


def test_the_engine_takes_the_familys_tokenizer(ckpt):
    """LLMEngine builds its tokenizer through the family's load_tokenizer (AutoTokenizer cannot build this one here)."""
    import torch

    from tests import ergo_util as U
    from tests.test_engine_kv_only import _engine

    c = U.config()
    U.save(str(ckpt), c, U.checkpoint(c, seed=4))
    eng = _engine(str(ckpt))
    assert eng.tokenizer is not None and eng.tokenizer.eos_token_id == 248
    assert eng.tokenizer.decode([8, 9], skip_special_tokens=True) == "<ctrl1><ctrl2>"
    with open(ckpt / "generation_config.json") as f:
        assert tuple(json.load(f)["eos_token_id"]) == eng.mcfg.eos_token_ids
    assert eng.model.dtype == torch.float32
