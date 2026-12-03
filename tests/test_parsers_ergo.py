"""Amazon Ergo's reasoning (`ergo`: `<ctrl1>` ... `<ctrl2>`) and tool-call (`ergo`: one JSON call per `<ctrl3>` ...
`<ctrl4>` block) formats in serve/parsers.py, on the text the server's detokenizer gives (models/ergo.py load_tokenizer
keeps the four tags in it). The texts are what the release's chat template writes for an assistant turn (tests/fixtures/
Ergo-chat_template.jinja): reasoning, content and calls kept as written. Streaming in pieces of every size must give the
whole-text parse."""

from __future__ import annotations

import json

import pytest

from trnrt.serve.parsers import StreamParser, parse_full

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
        },
    },
    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}},
]
ERGO = {"reasoning": "ergo", "tool_parser": "ergo"}
CALL = '<ctrl3>{"name":"get_weather","arguments":{"city":"Paris","days":3}}<ctrl4>'


def _full(text: str, tools: bool = True, thinking_open: bool = True, **kw) -> dict:
    return parse_full(text, tools, thinking_open, TOOLS if tools else None, **ERGO, **kw)


def _stream(text: str, step: int, tools: bool = True, thinking_open: bool = True) -> dict:
    """The stream's deltas for `text` pushed `step` characters at a time, folded into a message."""
    p = StreamParser(tools, thinking_open, TOOLS if tools else None, **ERGO)
    deltas = []
    for i in range(0, len(text), step):
        deltas += p.push(text[i : i + step], final=False)
    deltas += p.push("", final=True)
    calls: dict[int, dict] = {}
    for d in deltas:
        for c in d.get("tool_calls", ()):
            if "id" in c:
                calls[c["index"]] = {"name": c["function"]["name"], "arguments": ""}
            calls[c["index"]]["arguments"] += c["function"]["arguments"]
    return {
        "reasoning_content": "".join(d.get("reasoning_content", "") for d in deltas),
        "content": "".join(d.get("content", "") for d in deltas),
        "calls": [calls[i] for i in sorted(calls)],
    }


def test_reasoning_content_and_a_call():
    msg = _full("Need the weather.<ctrl2>Let me check." + CALL)
    assert msg["reasoning_content"] == "Need the weather."
    assert msg["content"] == "Let me check."
    (call,) = msg["tool_calls"]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris", "days": 3}


def test_reasoning_and_content_are_kept_as_written():
    """The release's response template does not strip either (content_args strip false)."""
    msg = _full("\nThink.\n<ctrl2>\n\nAnswer.\n", tools=False)
    assert msg["reasoning_content"] == "\nThink.\n" and msg["content"] == "\n\nAnswer.\n"


def test_several_calls_in_order():
    text = "Two lookups.<ctrl2>" + CALL + '<ctrl3>{"name": "get_time", "arguments": {}}<ctrl4>'
    msg = _full(text)
    assert [c["function"]["name"] for c in msg["tool_calls"]] == ["get_weather", "get_time"]
    assert json.loads(msg["tool_calls"][1]["function"]["arguments"]) == {}
    assert msg["content"] is None
    assert len(_full(text, parallel_tool_calls=False)["tool_calls"]) == 1


def test_thinking_off_starts_in_the_answer():
    """enable_thinking false: the template closes the block in the prompt, so the output is the answer."""
    msg = _full("Paris is sunny.", tools=False, thinking_open=False)
    assert "reasoning_content" not in msg and msg["content"] == "Paris is sunny."


def test_a_call_ends_reasoning_without_its_end_tag():
    msg = _full("Just call it." + CALL)
    assert msg["reasoning_content"] == "Just call it." and msg["tool_calls"][0]["function"]["name"] == "get_weather"


def test_arguments_written_as_a_json_string_are_unwrapped():
    msg = _full('<ctrl2><ctrl3>{"name":"get_weather","arguments":"{\\"city\\": \\"Rome\\"}"}<ctrl4>')
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"city": "Rome"}


def test_a_block_without_a_name_is_content():
    msg = _full("<ctrl2>See <ctrl3>not a call<ctrl4> here.")
    assert "tool_calls" not in msg and msg["content"] == "See <ctrl3>not a call<ctrl4> here."


def test_a_call_cut_off_by_the_token_limit_keeps_its_partial_arguments():
    msg = _full('<ctrl2><ctrl3>{"name":"get_weather","arguments":{"city":"Par')
    (call,) = msg["tool_calls"]
    assert call["function"]["name"] == "get_weather" and call["function"]["arguments"] == '{"city":"Par'


def test_without_tools_a_block_is_content():
    msg = _full("Hm.<ctrl2>" + CALL, tools=False)
    assert "tool_calls" not in msg and msg["content"] == CALL


@pytest.mark.parametrize("step", [1, 2, 3, 7, 1000])
def test_streaming_matches_the_whole_text_parse(step):
    text = "Need the weather.<ctrl2>Let me check." + CALL + '<ctrl3>{"name":"get_time","arguments":{}}<ctrl4>'
    full = _full(text)
    got = _stream(text, step)
    assert got["reasoning_content"] == full["reasoning_content"]
    assert got["content"] == full["content"]
    assert [(c["name"], json.loads(c["arguments"])) for c in got["calls"]] == [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in full["tool_calls"]
    ]
