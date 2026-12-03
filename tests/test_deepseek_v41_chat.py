"""DeepSeek-V4.1-Flash's own chat template, rendered without a tokenizer and checked against DeepSeek's encoder.

Sources, all MIT, DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027:
- tests/fixtures/DeepSeek-V4.1-Flash-chat_template.jinja, chat_template.jinja, byte for byte (licence: tests/fixtures/
  LICENSE-DeepSeek-V4.1-Flash);
- tests/reference/deepseek_v41_encoding.py, encoding/encoding.py, unmodified: the prompt format's reference
  implementation, which the template says it is ported from;
- tests/fixtures/deepseek_v41_encoding/, the encoder's own golden vectors (test_input_N.json, test_output_N.txt).

The template is rendered with transformers' own renderer (render_jinja_template, what apply_chat_template calls), so no
tokenizer is read. A chat request arrives as the OpenAI API carries it, tool-call arguments as JSON strings; the server
hands the template dicts instead (parsers.template_messages), which is what these tests do.

- The prompt: the template reproduces every golden of encoding.py.
- Where the two could part: a tool-result continuation of a request that declares no tools. At this revision they agree
  (both write the current turn's reasoning away); with tools declared both keep every turn's reasoning. Pinned both
  ways, so a released change to either file shows here.
- The round trip, which prefix caching rests on: the turn the model writes (encoding.py's rendering of it), parsed by
  the server's parsers, then sent back with the tool results and the next turn, renders to a prompt that begins with the
  previous prompt plus what the model wrote, in thinking and chat mode, parsed whole and streamed. A parser that trims
  the reasoning or the answer breaks it (pinned)."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from tests.parser_util import chunkings, collect, stream
from tests.reference import deepseek_v41_encoding as E
from trnrt.serve import parsers
from trnrt.serve.parsers import parse_full, template_messages

HERE = Path(__file__).parent
TEMPLATE_FILE = HERE / "fixtures" / "DeepSeek-V4.1-Flash-chat_template.jinja"
TEMPLATE = TEMPLATE_FILE.read_text(encoding="utf-8")
GOLDENS = HERE / "fixtures" / "deepseek_v41_encoding"
TEMPLATE_SHA256 = "d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3"
ENCODER_SHA256 = "502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1"
KW = {"reasoning": "deepseek_v41", "tool_parser": "deepseek_v41"}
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
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "env": {"type": "object"},
                    "dry": {"type": "boolean"},
                    "paths": {"type": "array"},
                },
                "required": ["command"],
            },
        },
    },
]
SYSTEM = {"role": "system", "content": "You are a coding assistant."}


def render(messages: list, **kw) -> str:
    """The template's prompt for OpenAI-style messages, as apply_chat_template(tokenize=False,
    add_generation_prompt=True) renders them (tool-call arguments as dicts, as the server hands them over)."""
    kw.setdefault("add_generation_prompt", True)
    return render_jinja_template(
        conversations=[template_messages(copy.deepcopy(messages))], chat_template=TEMPLATE, **kw
    )[0][0]


def test_the_fixtures_are_the_released_files():
    assert hashlib.sha256(TEMPLATE_FILE.read_bytes()).hexdigest() == TEMPLATE_SHA256
    assert hashlib.sha256((HERE / "reference" / "deepseek_v41_encoding.py").read_bytes()).hexdigest() == ENCODER_SHA256


@pytest.mark.parametrize("case_id", [1, 2, 3, 4, 5])
def test_the_template_renders_the_encoders_golden(case_id):
    case = E.load_cases(str(GOLDENS / f"test_input_{case_id}.json"))[0]
    want = (GOLDENS / f"test_output_{case_id}.txt").read_text(encoding="utf-8")
    assert E.encode_case(case, thinking_mode="chat")[0] == want, "the encoder reproduces its own golden"
    kw = {"thinking_mode": case.get("thinking_mode") or "chat"}
    if case.get("reasoning_effort") is not None:
        kw["reasoning_effort"] = case["reasoning_effort"]
    assert render(case["messages"], **kw) == want


def test_raw_string_arguments_do_not_render_the_encoders_calls():
    """The positive control for template_messages: case 1's history with its arguments left as the OpenAI string
    writes one parameter named `arguments`, not the encoder's parameters."""
    case = E.load_cases(str(GOLDENS / "test_input_1.json"))[0]
    raw = render_jinja_template(
        conversations=[case["messages"]], chat_template=TEMPLATE, add_generation_prompt=True, thinking_mode="thinking"
    )[0][0]
    assert 'parameter name="arguments" string="true">{' in raw
    assert raw != (GOLDENS / "test_output_1.txt").read_text(encoding="utf-8")


def _call(name: str, args: dict) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def test_a_tool_result_continuation_drops_the_current_turns_reasoning_unless_tools_are_declared():
    history = [
        SYSTEM,
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {
            "role": "assistant",
            "reasoning_content": "r2",
            "tool_calls": [dict(_call("read", {"filePath": "a"}), id="c1")],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "value"},
    ]
    ref = E.encode_messages(copy.deepcopy(history), thinking_mode="thinking")
    got = render(history, thinking_mode="thinking")
    assert "r1" not in ref and "r2" not in ref and ref == got, "no tools declared: both drop the reasoning"
    with_tools = copy.deepcopy(history)
    with_tools[0]["tools"] = TOOLS
    ref = E.encode_messages(copy.deepcopy(with_tools), thinking_mode="thinking")
    got = render(history, thinking_mode="thinking", tools=TOOLS)
    assert "<think>r1</think>" in ref and "<think>r2</think>" in ref and ref == got, (
        "tools declared: both keep every turn's reasoning"
    )


def _call_args(*calls: tuple[str, dict]) -> list:
    return [_call(n, a) for n, a in calls]


CALLS = [
    ("read", {"filePath": "tests/test_app.py", "limit": 40}),
    (
        "bash",
        {
            "command": "pytest -q tests/test_app.py -k \"add or sub\"\necho '状態: done'",
            "timeout": 120,
            "env": {"CI": "1"},
            "dry": False,
            "paths": ["a b", "c"],
        },
    ),
]
# The model's turns: reasoning and answers with the leading and trailing newlines a trimming parser would lose
TURNS = [
    {
        "role": "assistant",
        "reasoning_content": "\nThe user wants the failure. Read the test, then run it.\n",
        "content": "Reading the test and running it.",
        "tool_calls": _call_args(*CALLS),
    },
    {"role": "assistant", "reasoning_content": "add subtracts.", "content": "\n\n`add` returns `a - b`.\n"},
]


def _oracle(history: list, mode: str) -> str:
    """encoding.py's prompt for an OpenAI-style history, the request's tools on its system message."""
    msgs = copy.deepcopy(history)
    msgs[0] = dict(msgs[0], tools=TOOLS)
    return E.encode_messages(msgs, thinking_mode=mode)


def _generated(history: list, turn: dict, mode: str) -> str:
    """What the model writes for `turn` after the generation prompt, by the encoder: its rendering of the history with
    the turn, past its rendering of the history alone, less the end-of-sentence token the decode drops."""
    before, after = _oracle(history, mode), _oracle([*history, turn], mode)
    assert after.startswith(before) and after.endswith(E.eos_token)
    return after[len(before) : -len(E.eos_token)]


def _served(text: str, thinking_open: bool, how: str) -> dict:
    """The assistant message a client holds after the server's answer to `text`: parsed whole, or streamed in chunks
    and the deltas concatenated, as a streaming client does."""
    kw = {"tools": True, "thinking_open": thinking_open, "tool_defs": TOOLS, **KW}
    if how == "full":
        return {k: v for k, v in parse_full(text, **kw).items() if v is not None}
    sp = parsers.StreamParser(**kw)
    deltas = []
    for i in range(0, len(text), 5):
        deltas += sp.push(text[i : i + 5], final=False)
    deltas += sp.push("", final=True)
    reasoning, content, calls = collect(deltas)
    msg = {"role": "assistant", "content": content}
    if sp.reasoning_opened:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls
        ]
    return msg


def _round_trip(mode: str, how: str, parse_reasoning: str = "deepseek_v41"):
    """Two turns of an agent session: a turn with two calls, their results (sent back in reverse order), a final
    answer, then the user's next message. Returns per turn (prompt, what the model wrote, the next prompt)."""
    history = [SYSTEM, {"role": "user", "content": "Why does tests/test_app.py fail?"}]
    out = []
    for turn in TURNS:
        prompt = render(history, thinking_mode=mode, tools=TOOLS)
        assert prompt == _oracle(history, mode), "the template's prompt is the encoder's"
        written = _generated(history, turn, mode)
        msg = _served(written, mode == "thinking", how)
        if mode == "thinking":
            assert msg["reasoning_content"] == turn["reasoning_content"]
        else:
            assert "reasoning_content" not in msg
        assert msg["content"] == turn["content"]
        got = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg.get("tool_calls", [])]
        assert got == [
            (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in turn.get("tool_calls", [])
        ]
        follow = (
            [
                {"role": "tool", "tool_call_id": c["id"], "content": f"output of {c['function']['name']}"}
                for c in reversed(msg["tool_calls"])
            ]
            if "tool_calls" in msg
            else [{"role": "user", "content": "Fix it."}]
        )
        history = [*history, msg, *follow]
        out.append((prompt, written, render(history, thinking_mode=mode, tools=TOOLS)))
    return out


@pytest.mark.parametrize("how", ["full", "stream"])
@pytest.mark.parametrize("mode", ["thinking", "chat"])
def test_a_tool_call_round_trip_keeps_the_prefix(mode, how):
    for prompt, written, nxt in _round_trip(mode, how):
        assert nxt.startswith(prompt + written + E.eos_token), "the next prompt starts with this prompt and its output"
        assert len(nxt) > len(prompt + written)


def test_trimming_the_reasoning_loses_the_prefix(monkeypatch):
    """What `verbatim` is for: the usual parse (newlines stripped around the reasoning and dropped after the end tag)
    gives back a turn that renders differently from what the model wrote, so a prefix cache misses from there."""
    monkeypatch.setitem(parsers.REASONING_PARSERS, "deepseek_v41", parsers.ReasoningFormat("<think>", "</think>"))
    history = [SYSTEM, {"role": "user", "content": "Why does tests/test_app.py fail?"}]
    prompt = render(history, thinking_mode="thinking", tools=TOOLS)
    written = _generated(history, TURNS[0], "thinking")
    msg = _served(written, True, "full")
    follow = [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in msg["tool_calls"]]
    nxt = render([*history, msg, *follow], thinking_mode="thinking", tools=TOOLS)
    assert not nxt.startswith(prompt + written + E.eos_token)


def test_the_blank_line_before_the_calls_is_never_streamed_as_content():
    written = _generated([SYSTEM, {"role": "user", "content": "go"}], TURNS[0], "chat")
    text = written
    for cuts in chunkings(text, n_random=5):
        _, content, calls = collect(stream(text, cuts, tools=True, tool_defs=TOOLS, **KW))
        assert content == TURNS[0]["content"] and len(calls) == 2, cuts
