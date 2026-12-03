"""Qwen3.8-27B's own chat template, rendered and parsed back (trnrt/serve/parsers.py: `qwen3` reasoning, `qwen3_coder`
tool calls).

tests/fixtures/Qwen3.8-27B-chat_template.jinja is chat_template.jinja of Qwen/Qwen3.8-27B at revision
1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, byte for byte, Apache-2.0 (tests/fixtures/LICENSE-Qwen3.8-27B). It has no final
newline, and the SHA-256 pinned here covers it, so the whitespace hooks leave it alone. The template writes tool calls as
XML, `<tool_call>\\n<function=N>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>` (strings raw, other
values tojson), the layout `qwen3_coder` reads.

An assistant turn in the history is the form the model was trained to produce. Its output is that turn after the
generation prompt: `<think>\\n` with thinking on, `<think>\\n\\n</think>\\n\\n` with enable_thinking=False. Each test
renders a turn with transformers' own template renderer (render_jinja_template, which apply_chat_template calls, so no
tokenizer is read), cuts the model's part, parses it, and requires the original reasoning, content and calls back. The
negative controls require a mangled turn, or the wrong parser, NOT to give them back, so the round trip can tell a
working parser from a broken one. The reasoning efforts the template accepts are pinned too (api.reasoning_effort_error
refuses the rest before the template raises)."""

import hashlib
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from tests.parser_util import args, check_streaming, names
from trnrt.serve.api import QWEN_REASONING_EFFORTS, reasoning_effort_error
from trnrt.serve.parsers import parse_full

TEMPLATE_FILE = Path(__file__).parent / "fixtures" / "Qwen3.8-27B-chat_template.jinja"
TEMPLATE = TEMPLATE_FILE.read_bytes().decode("utf-8")
TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
TAGS = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "opts": {"type": "object"}},
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "run", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
    },
]
# Two calls: an int and an object value, a multi-line value that also ends in a newline, and angle brackets in a value.
CALLS = [
    ("get_weather", {"city": "Paris", "days": 3, "opts": {"unit": "c", "hours": [9, 18]}}),
    ("run", {"cmd": "echo '<b>hi</b>' > out.html\nprintf 'a\\nb'\n"}),
]
USER = {"role": "user", "content": "Weather in Paris, then write the page."}
KW = {"reasoning": "qwen3", "tool_parser": "qwen3_coder", "tools": True, "tool_defs": TOOLS}


def _assistant(reasoning: str, content: str) -> dict:
    # the server hands the template arguments as objects (parsers.template_messages)
    return {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": content,
        "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in CALLS],
    }


def _render(messages: list, **kw) -> str:
    return render_jinja_template(conversations=[messages], tools=TOOLS, chat_template=TEMPLATE, **kw)[0][0]


def _model_output(assistant: dict, enable_thinking: bool = True) -> tuple[str, str]:
    """(the model's output for this assistant turn, the generation prompt it follows)."""
    extra = {} if enable_thinking else {"enable_thinking": False}
    prompt = _render([USER], add_generation_prompt=True, **extra)
    full = _render([USER, assistant], **extra)  # the same kwargs: thinking on also adds a system line
    assert full.startswith(prompt), "the history's assistant turn begins with the generation prompt"
    return full[len(prompt) : full.rindex("<|im_end|>")], prompt


def _thinking_open(prompt: str) -> bool:
    """api.chat_prompt's rule: the prompt's decoded tail, rstripped, ends with the reasoning start tag."""
    return prompt.rstrip().endswith("<think>")


def _calls(msg: dict) -> list:
    return list(zip(names(msg), args(msg), strict=True))


def test_template_is_the_released_one():
    assert hashlib.sha256(TEMPLATE_FILE.read_bytes()).hexdigest() == TEMPLATE_SHA256


def test_generation_prompt_opens_reasoning_only_with_thinking_on():
    assert _thinking_open(_render([USER], add_generation_prompt=True))
    off = _render([USER], add_generation_prompt=True, enable_thinking=False)
    assert off.endswith("<think>\n\n</think>\n\n") and not _thinking_open(off)


def test_round_trip_thinking_on():
    text, prompt = _model_output(_assistant("I need two tools.\nFirst the weather.", "Checking both."))
    m = check_streaming(text, forbidden=TAGS, thinking_open=_thinking_open(prompt), **KW)
    assert m["reasoning_content"] == "I need two tools.\nFirst the weather."
    assert m["content"] == "Checking both."
    assert _calls(m) == CALLS
    assert len({c["id"] for c in m["tool_calls"]}) == 2


def test_round_trip_thinking_off():
    text, prompt = _model_output(_assistant("", "Checking both."), enable_thinking=False)
    m = check_streaming(text, forbidden=TAGS, thinking_open=_thinking_open(prompt), **KW)
    assert not m.get("reasoning_content")
    assert m["content"] == "Checking both."
    assert _calls(m) == CALLS


def test_round_trip_calls_without_content():
    """No content: the template writes `<tool_call>` straight after `</think>\\n\\n`."""
    text, prompt = _model_output(_assistant("Two tools.", ""))
    m = check_streaming(text, forbidden=TAGS, thinking_open=_thinking_open(prompt), **KW)
    assert m["reasoning_content"] == "Two tools." and not (m["content"] or "").strip()
    assert _calls(m) == CALLS


def _differs(text: str, **kw) -> bool:
    m = parse_full(text, **kw)
    return _calls(m) != CALLS


def test_control_the_default_glm_parser_does_not_recover_the_calls():
    """GLM's tool format is not Qwen's: serving this template with it loses the calls."""
    text, prompt = _model_output(_assistant("Two tools.", "Checking both."))
    assert _differs(text, tools=True, tool_defs=TOOLS, thinking_open=_thinking_open(prompt), reasoning="qwen3")


@pytest.mark.parametrize(
    ("old", "new"), [("</parameter>", "</param>"), ("<function=get_weather>", "<function get_weather>")]
)
def test_control_mangled_turn_does_not_round_trip(old, new):
    text, prompt = _model_output(_assistant("Two tools.", "Checking both."))
    assert old in text
    assert _differs(text.replace(old, new), thinking_open=_thinking_open(prompt), **KW)


@pytest.mark.parametrize("effort", QWEN_REASONING_EFFORTS)
def test_the_efforts_the_server_accepts_render(effort):
    assert reasoning_effort_error("qwen3", effort) is None
    assert _render([USER], add_generation_prompt=True, reasoning_effort=effort).endswith("<think>\n")


@pytest.mark.parametrize("effort", ["high", "max", "minimal", "XHIGH", 3, True, None])
def test_an_effort_the_template_would_raise_on_is_refused_first(effort):
    from jinja2.exceptions import TemplateError

    assert reasoning_effort_error("qwen3", effort) is not None
    with pytest.raises(TemplateError):
        _render([USER], add_generation_prompt=True, reasoning_effort=effort)
