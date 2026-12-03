"""The Qwen3.5 family's output format (trnrt/serve/parsers.py): `qwen3` reasoning and `qwen3_coder` XML calls,
`<think>R</think>C<tool_call><function=N><parameter=K>V</parameter></function></tool_call>`, strings raw and other values
as JSON (the layout of the Qwen3.8-27B chat template, which tests/test_parsers_qwen38.py renders and parses back).
Streaming at every chunk boundary must give the full parse's result. Pure text: no model, no tokenizer."""

import json

import pytest

from tests.parser_util import args, check_streaming, collect, names, stream
from trnrt.serve.parsers import StreamParser, parse_full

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
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "opts": {"type": "object"},
                    "hours": {"type": "array", "items": {"type": "integer"}},
                    "lat": {"type": "number"},
                    "note": {"type": ["string", "null"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "run", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
    },
]
KW = {"reasoning": "qwen3", "tool_parser": "qwen3_coder", "tools": True, "tool_defs": TOOLS}

COMPACT = (
    "<think>The user wants the weather in Paris.</think>Let me check."
    "<tool_call><function=get_weather><parameter=city>Paris</parameter><parameter=days>3</parameter>"
    '<parameter=opts>{"unit": "c"}</parameter></function></tool_call>'
)


def test_compact_layout_with_reasoning():
    m = check_streaming(COMPACT, forbidden=TAGS, **KW)
    assert m["reasoning_content"] == "The user wants the weather in Paris."
    assert m["content"] == "Let me check."
    assert names(m) == ["get_weather"]
    # schema types applied, separators as json.dumps
    assert m["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris", "days": 3, "opts": {"unit": "c"}}'
    assert m["tool_calls"][0]["id"].startswith("call_")


def test_thinking_open_in_the_prompt():
    out = "Two steps.</think>\n\nAnswer.<tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>"
    m = check_streaming(out, forbidden=TAGS, thinking_open=True, **KW)
    assert m["reasoning_content"] == "Two steps." and m["content"] == "Answer." and args(m) == [{"cmd": "ls"}]


def test_thinking_off_the_prompt_closed_the_block():
    m = check_streaming("Paris is sunny.", forbidden=TAGS, **KW)
    assert "reasoning_content" not in m and m["content"] == "Paris is sunny."
    out = "Checking.<tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>"
    m = check_streaming(out, forbidden=TAGS, **KW)
    assert "reasoning_content" not in m and m["content"] == "Checking." and args(m) == [{"cmd": "ls"}]


def test_newline_layout_of_the_chat_template():
    out = (
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n"
        "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    m = check_streaming(out, forbidden=TAGS, **KW)
    assert args(m) == [{"city": "New York", "days": 2}] and m["content"] is None


def test_one_wrapping_newline_is_trimmed_and_the_rest_kept():
    out = "<tool_call><function=run><parameter=cmd>\n\nline 1\n  line 2\n\n</parameter></function></tool_call>"
    m = check_streaming(out, forbidden=TAGS, **KW)
    assert args(m) == [{"cmd": "\nline 1\n  line 2\n"}]


def test_values_with_angle_brackets():
    out = "<tool_call><function=run><parameter=cmd>if a<b and c>d: echo '<x>'</parameter></function></tool_call>"
    m = check_streaming(out, forbidden=("<tool_call>", "</tool_call>"), **KW)
    assert args(m) == [{"cmd": "if a<b and c>d: echo '<x>'"}]


def test_schema_types():
    out = (
        "<tool_call><function=get_weather><parameter=city>42</parameter><parameter=days>7</parameter>"
        "<parameter=metric>true</parameter><parameter=hours>[1, 2]</parameter><parameter=lat>48.85</parameter>"
        "<parameter=note>null</parameter><parameter=extra>5</parameter></function></tool_call>"
    )
    m = check_streaming(out, forbidden=TAGS, **KW)
    # city is a string by its schema; an undeclared key stays a string
    assert args(m) == [
        {"city": "42", "days": 7, "metric": True, "hours": [1, 2], "lat": 48.85, "note": None, "extra": "5"}
    ]


def test_a_value_that_does_not_fit_its_type_stays_a_string():
    out = "<tool_call><function=get_weather><parameter=days>three</parameter></function></tool_call>"
    assert args(parse_full(out, **KW)) == [{"days": "three"}]


def test_without_tool_definitions_values_stay_strings():
    out = "<tool_call><function=get_weather><parameter=days>3</parameter></function></tool_call>"
    m = check_streaming(out, forbidden=TAGS, reasoning="qwen3", tool_parser="qwen3_coder", tools=True)
    assert args(m) == [{"days": "3"}]


def test_parallel_calls_have_stable_indices_and_ids():
    out = (
        "Two cities.<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>"
        "<tool_call><function=get_weather><parameter=city>Rome</parameter></function></tool_call>"
    )
    m = check_streaming(out, forbidden=TAGS, **KW)
    assert args(m) == [{"city": "Paris"}, {"city": "Rome"}] and m["content"] == "Two cities."
    assert len({c["id"] for c in m["tool_calls"]}) == 2
    _, _, calls = collect(stream(out, range(1, len(out)), **KW))
    assert [c["arguments"] for c in calls] == ['{"city": "Paris"}', '{"city": "Rome"}']


def test_two_functions_in_one_block():
    out = (
        "<tool_call><function=run><parameter=cmd>pwd</parameter></function>"
        "<function=run><parameter=cmd>ls</parameter></function></tool_call>"
    )
    m = check_streaming(out, forbidden=TAGS, **KW)
    assert args(m) == [{"cmd": "pwd"}, {"cmd": "ls"}]


def test_parallel_tool_calls_false_keeps_the_first():
    out = (
        "<tool_call><function=run><parameter=cmd>pwd</parameter></function></tool_call>"
        "<tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>"
    )
    m = check_streaming(out, forbidden=TAGS, parallel_tool_calls=False, **KW)
    assert args(m) == [{"cmd": "pwd"}]


def test_arguments_stream_one_character_at_a_time():
    """The name is announced before the arguments finish, and a long string value streams in pieces rather than at
    `</tool_call>`."""
    value = "echo " + "x" * 40
    out = f"<tool_call><function=run><parameter=cmd>{value}</parameter></function></tool_call>"
    p = StreamParser(**KW)
    pieces = []
    for i, ch in enumerate(out):
        for d in p.push(ch, final=i == len(out) - 1):
            pieces += d.get("tool_calls", [])
    assert pieces[0]["function"]["name"] == "run"
    assert len(pieces) > 20
    assert "".join(c["function"]["arguments"] for c in pieces) == json.dumps({"cmd": value})


def test_a_non_string_value_waits_for_its_close():
    """3 may still become 30, so an integer value is sent only once `</parameter>` arrives."""
    p = StreamParser(**KW)
    first = p.push("<tool_call><function=get_weather><parameter=days>3", False)
    sent = "".join(c["function"]["arguments"] for d in first for c in d.get("tool_calls", []))
    assert sent == '{"days": '
    rest = p.push("0</parameter></function></tool_call>", True)
    sent += "".join(c["function"]["arguments"] for d in rest for c in d.get("tool_calls", []))
    assert json.loads(sent) == {"days": 30}


def test_a_block_without_a_function_is_returned_as_content():
    out = 'Sure.<tool_call>{"name": "run", "arguments": {"cmd": "ls"}}</tool_call>'
    m = check_streaming(out, **KW)
    assert "tool_calls" not in m and m["content"] == out


def test_a_call_cut_off_by_the_token_limit_keeps_its_partial_argument():
    m = check_streaming("<tool_call><function=get_weather><parameter=city>Par", forbidden=TAGS, **KW)
    assert args(m) == [{"city": "Par"}]


def test_a_tool_call_inside_reasoning_ends_it():
    out = "<think>I should call it<tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>"
    m = check_streaming(out, forbidden=TAGS, **KW)
    assert m["reasoning_content"] == "I should call it" and args(m) == [{"cmd": "ls"}]


def test_a_tool_block_without_tools_is_content():
    out = "Sure.<tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>"
    m = check_streaming(out, reasoning="qwen3", tool_parser="qwen3_coder", tools=False)
    assert "tool_calls" not in m and m["content"] == out


def test_a_second_start_tag_in_the_answer_is_text_for_qwen3_but_a_block_for_glm():
    out = "<think>a</think>b<think>c"
    qwen = parse_full(out, reasoning="qwen3", tool_parser="qwen3_coder")
    assert qwen["reasoning_content"] == "a" and qwen["content"] == "b<think>c"
    glm = parse_full(out)
    assert glm["reasoning_content"] == "ac" and glm["content"] == "b"


def test_a_duplicate_end_tag_is_dropped():
    m = check_streaming("<think>r</think>Answer.</think> Done.", forbidden=TAGS, **KW)
    assert m["content"] == "Answer. Done."


def test_the_glm_layout_is_not_read_by_the_qwen_parser_and_the_reverse():
    glm = "<tool_call>run<arg_key>cmd</arg_key><arg_value>ls</arg_value></tool_call>"
    assert "tool_calls" not in parse_full(glm, **KW) and parse_full(glm, **KW)["content"] == glm
    xml = "<tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>"
    glm_read = parse_full(xml, tools=True, tool_defs=TOOLS)  # a name the request did not offer is no call
    assert "tool_calls" not in glm_read and glm_read["content"] == xml


def test_an_unknown_parser_name_is_refused_with_the_known_ones():
    with pytest.raises(ValueError, match="qwen3_coder"):
        StreamParser(tools=True, tool_parser="qwen3_coders")
    with pytest.raises(ValueError, match="deepseek_v41"):
        StreamParser(reasoning="nope")
