"""DeepSeek-V4.1's output format (trnrt/serve/parsers.py): `deepseek_v41` reasoning and the DSML tool-call format.

The reference is DeepSeek's released encoding.py (tests/reference/deepseek_v41_encoding.py, deepseek-ai/DeepSeek-V4.1-Flash
at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027, MIT, kept unmodified): its parse_message_from_completion_text reads
a completion into reasoning, answer and calls, and the parser here must give the same, whole and streamed at every chunk
boundary. Reasoning and answer are kept exactly as written (DeepSeek's template writes them back unchanged), so these
checks compare strings exactly, not stripped. Pure text: no model, no tokenizer."""

# ruff: noqa: RUF001, RUF002  DeepSeek-V4.1's tags use the fullwidth vertical line (U+FF5C)

import json

import pytest

from tests.parser_util import args, chunkings, collect, names, stream
from tests.reference import deepseek_v41_encoding as E
from trnrt.serve.parsers import StreamParser, parse_full

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}, "offset": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "env": {"type": "object"},
                },
            },
        },
    },
]
KW = {"reasoning": "deepseek_v41", "tool_parser": "deepseek_v41", "tools": True, "tool_defs": TOOLS}
CALLS_OPEN, CALLS_CLOSE = "<｜DSML｜ calls>", "</｜DSML｜ calls>"


def invoke(name: str, params: list[tuple[str, str, str]]) -> str:
    """One call as the template and encoding.py write it."""
    body = "".join(
        f'<｜DSML｜ parameter name="{k}" string="{flag}">{v}</｜DSML｜ parameter>\n' for k, flag, v in params
    )
    return f'<｜DSML｜ invoke name="{name}">\n{body}</｜DSML｜ invoke>\n'


def block(*invokes: str) -> str:
    return f"\n\n{CALLS_OPEN}\n{''.join(invokes)}{CALLS_CLOSE}"


TWO = block(
    invoke("read", [("filePath", "true", "a.py"), ("offset", "false", "5")]),
    invoke("bash", [("command", "true", "echo '<b>' && ls\n"), ("env", "false", '{"CI": "1"}')]),
)
ANSWER = "Checking the file.\n\nSecond paragraph."
THINKING = ("\nThe user wants the file.\n", ANSWER + TWO)  # (reasoning, text after </think>)


def reference(text: str, mode: str) -> dict:
    return E.parse_message_from_completion_text(text + E.eos_token, thinking_mode=mode)


def ref_calls(msg: dict) -> list:
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]]


def mine(msg: dict) -> list:
    return list(zip(names(msg), args(msg)))


@pytest.mark.parametrize("mode", ["thinking", "chat"])
def test_a_completion_parses_as_the_reference_does(mode):
    text = f"{THINKING[0]}</think>{THINKING[1]}" if mode == "thinking" else THINKING[1]
    ref = reference(text, mode)
    msg = parse_full(text, thinking_open=mode == "thinking", **KW)
    assert msg["content"] == ref["content"]
    assert msg.get("reasoning_content", "") == ref["reasoning_content"]
    assert mine(msg) == ref_calls(ref)
    assert ref["content"] == ANSWER and len(ref["tool_calls"]) == 2


@pytest.mark.parametrize("mode", ["thinking", "chat"])
def test_streaming_at_every_chunking_is_the_full_parse(mode):
    text = f"{THINKING[0]}</think>{THINKING[1]}" if mode == "thinking" else THINKING[1]
    kw = dict(KW, thinking_open=mode == "thinking")
    full = parse_full(text, **kw)
    for cuts in chunkings(text, n_random=30):
        reasoning, content, calls = collect(stream(text, cuts, **kw))
        assert reasoning == full.get("reasoning_content", ""), cuts
        assert content == full["content"], cuts
        assert [(c["name"], c["arguments"]) for c in calls] == [
            (c["function"]["name"], c["function"]["arguments"]) for c in full["tool_calls"]
        ], cuts
        for tag in ("<｜DSML｜", "</think>", "<think>"):
            assert tag not in reasoning and tag not in content, (cuts, tag)


def test_reasoning_and_answer_keep_their_newlines():
    text = "\n\nreasoning with edges\n</think>\n\nanswer\n"
    msg = parse_full(text, thinking_open=True, **KW)
    assert msg["reasoning_content"] == "\n\nreasoning with edges\n" and msg["content"] == "\n\nanswer\n"
    # a block that is not a call keeps the text as it was written too
    _, content, _ = collect(stream(text, [3, 9, 30], thinking_open=True, **KW))
    assert content == "\n\nanswer\n"


def test_the_blank_line_before_the_calls_is_never_content():
    out = "Checking." + block(invoke("read", [("filePath", "true", "a.py"), ("offset", "false", "5")]))
    ref = reference(out, "chat")
    for cuts in chunkings(out, n_random=10):
        reasoning, content, calls = collect(stream(out, cuts, **KW))
        assert content == "Checking." == ref["content"] and not reasoning, cuts
        assert [(c["name"], json.loads(c["arguments"])) for c in calls] == ref_calls(ref), cuts


def test_calls_without_an_answer_leave_no_content():
    out = block(invoke("read", [("filePath", "true", "a.py")]))
    msg = parse_full(out, **KW)
    assert msg["content"] is None and mine(msg) == [("read", {"filePath": "a.py"})]
    assert reference(out, "chat")["content"] == ""


def test_the_string_flag_types_a_value_not_the_schema():
    out = block(
        invoke(
            "read",
            [
                ("filePath", "false", "123"),  # JSON, though the schema says string
                ("offset", "true", "7"),  # a string, though the schema says integer
            ],
        )
    )
    ref = reference(out, "chat")
    assert mine(parse_full(out, **KW)) == ref_calls(ref) == [("read", {"filePath": 123, "offset": "7"})]


def test_a_json_value_that_does_not_parse_stays_a_string():
    out = block(invoke("bash", [("command", "false", "not json")]))
    assert mine(parse_full(out, **KW)) == [("bash", {"command": "not json"})]


def test_values_are_never_trimmed():
    out = block(invoke("bash", [("command", "true", "\n  indented\n\n")]))
    assert (
        mine(parse_full(out, **KW)) == ref_calls(reference(out, "chat")) == [("bash", {"command": "\n  indented\n\n"})]
    )


def test_parallel_calls_have_stable_indices_and_ids():
    out = "Two.\n" + TWO
    msg = parse_full(out, **KW)
    assert len({c["id"] for c in msg["tool_calls"]}) == 2 and all(
        c["id"].startswith("call_") for c in msg["tool_calls"]
    )
    _, _, calls = collect(stream(out, range(1, len(out)), **KW))
    assert [c["name"] for c in calls] == ["read", "bash"]


def test_parallel_tool_calls_false_keeps_the_first():
    msg = parse_full(TWO, parallel_tool_calls=False, **KW)
    assert names(msg) == ["read"]


def test_a_string_value_streams_before_its_tag_closes_and_a_json_value_waits():
    head = f'\n\n{CALLS_OPEN}\n<｜DSML｜ invoke name="bash">\n<｜DSML｜ parameter name="command" string="true">ls -'
    p = StreamParser(**KW)
    sent = "".join(c["function"]["arguments"] for d in p.push(head, False) for c in d.get("tool_calls", []))
    assert sent == '{"command": "ls -'
    sent += "".join(
        c["function"]["arguments"]
        for d in p.push(
            '</｜DSML｜ parameter>\n<｜DSML｜ parameter name="timeout" string="false">3',
            False,
        )
        for c in d.get("tool_calls", [])
    )
    assert sent == '{"command": "ls -", "timeout": '  # 3 may still become 30
    end = "0</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" + CALLS_CLOSE
    sent += "".join(c["function"]["arguments"] for d in p.push(end, True) for c in d.get("tool_calls", []))
    assert json.loads(sent) == {"command": "ls -", "timeout": 30}


def test_a_call_cut_off_by_the_token_limit_keeps_its_partial_value():
    out = f'Go.\n\n{CALLS_OPEN}\n<｜DSML｜ invoke name="bash">\n<｜DSML｜ parameter name="command" string="true">ls -l'
    msg = parse_full(out, **KW)
    assert mine(msg) == [("bash", {"command": "ls -l"})] and msg["content"] == "Go."
    reasoning, content, calls = collect(stream(out, range(1, len(out)), **KW))
    assert (reasoning, content) == ("", "Go.")
    assert [(c["name"], c["arguments"]) for c in calls] == [
        (c["function"]["name"], c["function"]["arguments"]) for c in msg["tool_calls"]
    ]


def test_a_blank_line_not_followed_by_calls_is_content():
    msg = parse_full("Line one.\n\nLine two.\n\n", **KW)
    assert msg["content"] == "Line one.\n\nLine two.\n\n" and "tool_calls" not in msg
    # streamed at every boundary, the held-back blank line is released once it is known not to lead a block
    for cuts in chunkings("Line one.\n\nLine two.\n\n", n_random=10):
        _, content, _ = collect(stream("Line one.\n\nLine two.\n\n", cuts, **KW))
        assert content == "Line one.\n\nLine two.\n\n", cuts


def test_without_tools_the_block_is_content():
    out = "Go." + block(invoke("read", [("filePath", "true", "a.py")]))
    msg = parse_full(out, reasoning="deepseek_v41", tool_parser="deepseek_v41", tools=False)
    assert "tool_calls" not in msg and msg["content"] == out


def test_v4_tags_are_not_v41_calls():
    """V4 wrote `<｜DSML｜tool_calls>` with no space after `｜DSML｜`; the reference parser rejects it, and here it stays
    text."""
    v4 = ("Go." + block(invoke("read", [("filePath", "true", "a.py")]))).replace("｜DSML｜ ", "｜DSML｜")
    v4 = v4.replace("｜DSML｜calls", "｜DSML｜tool_calls")
    msg = parse_full(v4, **KW)
    assert "tool_calls" not in msg and "<｜DSML｜tool_calls>" in msg["content"]
    with pytest.raises(AssertionError):  # the reference refuses it too
        reference(v4, "chat")


def test_thinking_that_runs_into_the_calls_is_reasoning_to_the_end():
    """DeepSeek's template always closes reasoning with `</think>`; a DSML block inside it is reasoning text."""
    out = "plan " + block(invoke("read", [("filePath", "true", "a.py")]))
    msg = parse_full(out, thinking_open=True, **KW)
    assert msg["reasoning_content"] == out and "tool_calls" not in msg


def test_a_block_with_no_call_comes_back_verbatim_with_its_blank_line():
    """A calls block holding no valid invoke is content, returned exactly as written: the blank line that leads it is
    cut only when the block turns out to hold a call."""
    out = f"Here.\n\n{CALLS_OPEN}\nnot an invoke\n{CALLS_CLOSE}"
    assert parse_full(out, **KW)["content"] == out
    for cuts in chunkings(out):
        _, content, calls = collect(stream(out, cuts, **KW))
        assert content == out and calls == []


def test_whitespace_before_a_call_block_streams_as_the_whole_parse_keeps_it():
    """DeepSeek's content is verbatim: a space before the blank line that leads a calls block is content whether it
    arrives in the same chunk as the block or in an earlier one."""
    out = "A " + block(invoke("read", [("filePath", "true", "x")]))
    whole = parse_full(out, **KW)["content"]
    assert whole == "A "
    for cuts in chunkings(out):
        _, content, _ = collect(stream(out, cuts, **KW))
        assert content == whole, cuts


@pytest.mark.parametrize("pre", ["  ", "\n", "A "])
def test_blank_content_before_a_call_is_kept_as_the_reference_keeps_it(pre):
    """Whitespace-only content before a calls block is content in DeepSeek's encoding.py, whole and streamed."""
    out = pre + block(invoke("read", [("filePath", "true", "x")]))
    want = E.parse_message_from_completion_text(out, "chat")["content"]
    assert parse_full(out, **KW)["content"] == want == pre
    for cuts in chunkings(out):
        assert collect(stream(out, cuts, **KW))[1] == want
