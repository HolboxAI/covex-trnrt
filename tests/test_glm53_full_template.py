"""GLM-5.3's own chat template (the full model), rendered and parsed back by the default GLM parsers.

tests/fixtures/GLM-5.3-chat_template.jinja is chat_template.jinja of zai-org/GLM-5.3 at revision
ba32f8c19c8738e2c57c71798c601d477a7bf844, byte for byte (licence: tests/fixtures/LICENSE-GLM-5.3). GLM-5.3-Flash's
template (tests/test_glm53_template.py) differs from it: Flash's also writes image, video and audio parts, and the two
trim item text differently. The tool-call layout and the reasoning tags are the same, so the same `glm45` reasoning and
`glm47` tool parsers serve both models; this test is the evidence for the full model.

The template is rendered with transformers' own renderer (render_jinja_template, which apply_chat_template calls), so no
tokenizer is read. Tool-call arguments go in as dicts, as the server hands them over (parsers.template_messages). The
model's part of an assistant turn is cut from the rendered history, and parsed back to the reasoning, text and calls it
was rendered from, whole and in every chunking."""

import hashlib
import json
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from tests.parser_util import check_streaming
from trnrt.serve.api import reasoning_effort_error
from trnrt.serve.parsers import parse_full, serving_names, template_messages

TEMPLATE_FILE = Path(__file__).parent / "fixtures" / "GLM-5.3-chat_template.jinja"
TEMPLATE = TEMPLATE_FILE.read_text(encoding="utf-8")
TEMPLATE_SHA256 = "0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24"
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "env": {"type": "object"}},
                "required": ["command"],
            },
        },
    },
]
KW = {"tools": True, "tool_defs": TOOLS}
CALLS = [
    ("read", {"filePath": "src/app.py", "offset": 1, "limit": 40}),
    ("bash", {"command": "ls -la src\necho '<done>'", "env": {"LC_ALL": "C"}}),
]
USER = {"role": "user", "content": "Fix it."}


def _render(messages: list, **kw) -> str:
    out = render_jinja_template(conversations=[template_messages(messages)], tools=TOOLS, chat_template=TEMPLATE, **kw)
    return out[0][0]


def _assistant(reasoning: str, content: str) -> dict:
    return {
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(CALLS)
        ],
    }


def _model_output(assistant: dict) -> str:
    """What the model writes after the generation prompt `<|assistant|><think>` for this turn."""
    text = _render([USER, assistant])
    turn = text[text.rindex("<|assistant|>") + len("<|assistant|>") :]
    assert turn.startswith("<think>")
    return turn[len("<think>") :].rstrip("\n")


def _calls(msg: dict) -> list:
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg.get("tool_calls") or []]


def test_the_template_is_the_released_one_and_differs_from_flashs():
    assert hashlib.sha256(TEMPLATE_FILE.read_bytes()).hexdigest() == TEMPLATE_SHA256
    flash = (Path(__file__).parent / "fixtures" / "GLM-5.3-Flash-chat_template.jinja").read_text(encoding="utf-8")
    assert flash != TEMPLATE and "emit_image" in flash and "emit_image" not in TEMPLATE


def test_the_generation_prompt_opens_reasoning_in_the_prompt():
    prompt = _render([USER], add_generation_prompt=True)
    assert prompt.endswith("<|assistant|><think>")
    assert "Reasoning Effort: Max" in prompt


@pytest.mark.parametrize(("effort", "line"), [("low", "Low"), ("high", "High"), ("max", "Max"), ("medium", "Max")])
def test_reasoning_effort_is_low_high_or_max(effort, line):
    """Low and High are rendered as such and any other value as Max: api.reasoning_effort_error refuses the others."""
    assert f"Reasoning Effort: {line}" in _render([USER], add_generation_prompt=True, reasoning_effort=effort)
    assert (reasoning_effort_error("glm45", effort) is None) == (effort != "medium")


def test_the_templates_own_assistant_turn_parses_back():
    out = _model_output(_assistant("The test fails on add.", "Reading the file first."))
    msg = parse_full(out, thinking_open=True, **KW)
    assert msg["reasoning_content"] == "The test fails on add." and msg["content"] == "Reading the file first."
    assert _calls(msg) == CALLS
    streamed = check_streaming(out, forbidden=TAGS, thinking_open=True, **KW)  # every chunking: the full parse's
    assert _calls(streamed) == CALLS


def test_the_calls_are_written_in_the_layout_the_parser_reads():
    out = _model_output(_assistant("r", "t"))
    assert out.count("<tool_call>read<arg_key>filePath</arg_key><arg_value>src/app.py</arg_value>") == 1
    assert '<arg_key>env</arg_key><arg_value>{"LC_ALL": "C"}</arg_value></tool_call>' in out


def test_the_full_model_is_served_by_the_glm_parsers():
    assert serving_names("GlmMoeDsaForCausalLM") == ("glm45", "glm47", "glm")
    assert serving_names("GlmMoeDsaForCausalLM") == serving_names(None)
