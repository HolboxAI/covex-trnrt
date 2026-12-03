"""Reasoning and tool-call parsing for chat completions: GLM (the default), Qwen3.5-family and DeepSeek-V4.1 output.

Every format writes its reasoning as `<think> ... </think>` ahead of the answer. With thinking on, the chat template
opens `<think>` in the PROMPT, so the output starts inside the reasoning block (`thinking_open`); with thinking off it
closes the block in the prompt, and the output starts with the answer. Reasoning formats (REASONING_PARSERS) differ in
what else ends or reopens the block and in whether the text is kept verbatim. Tool-call formats (TOOL_PARSERS):
- `glm47` / `glm45` (the default): `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>`
  with no newlines between the tags (the GLM-4.7 / GLM-5 layout);
- `qwen3_coder`: `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`, the layout of
  the Qwen3.5 family's chat template;
- `deepseek_v41`: DeepSeek-V4.1's DSML block, `<｜DSML｜ calls>` around `<｜DSML｜ invoke name="NAME">` calls with
  `<｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>` arguments;
- `ergo`: Amazon Ergo's `<ctrl3>{"name": NAME, "arguments": {...}}<ctrl4>`, one JSON call per block (its reasoning is
  `<ctrl1> ... <ctrl2>`, the `ergo` reasoning format).

The streaming parser is one state machine over the detokenized text. It holds back any suffix that could still become a
tag, so a tag is never streamed as content or reasoning. A tool call is announced (index, id, name) once its name is
complete, and its arguments then stream as JSON deltas that only ever extend what was sent. The non-streaming parse
runs the same machine over the whole text, so both paths return the same calls.

Portions adapted from vLLM v0.30.0 (commit ced6857afa0ea7b2e3f0846a62e1394e90f15607: vllm/parser/glm47_moe.py,
vllm/parser/qwen3.py, vllm/parser/engine/parser_engine.py, vllm/tool_parsers/utils.py),
Copyright contributors to the vLLM project, Apache License 2.0; see THIRD_PARTY_NOTICES.md. The DSML format follows
DeepSeek's released encoding/encoding.py (parse_message_from_completion_text, parse_tool_calls) of
deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027 (MIT), read, not copied.
Details, each with its reason:
- Whether the output starts inside a reasoning block is read from the rendered prompt, not from an `enable_thinking`
  default. The two agree whenever the model follows its chat template, and this way a request that turns thinking off
  through chat_template_kwargs needs no special case.
- A tool block that yields no call (no function name, or for GLM a name the request did not offer) is returned
  verbatim as content instead of being dropped, so the client sees what the model wrote.
- A call cut off by max_tokens keeps its partial last argument in both paths.
- DeepSeek-V4.1's reasoning and answer are kept exactly as written (ReasoningFormat.verbatim): its template writes both
  back unchanged, so a client's next turn renders the very tokens the model generated.
"""

# DeepSeek-V4.1's tags use the fullwidth vertical line (U+FF5C), as its tokenizer does
# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass, field

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"

# GLM-4.7 and GLM-5 write `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value></tool_call>`
# (https://huggingface.co/zai-org/GLM-4.7/blob/602d01efcdd332c5238ca4bcede555defbe83eb7/chat_template.jinja,
# https://huggingface.co/zai-org/GLM-5/blob/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/chat_template.jinja). GLM-4.5 and
# GLM-4.6 put a newline after the name and after each pair
# (https://huggingface.co/zai-org/GLM-4.5/blob/cbb2c7cfb52fa128a9660cb1a7a78e017899e115/chat_template.jinja), which the
# parser accepts too. Strings are written raw, other values with `tojson`. `<think>`, `<tool_call>` and
# the four arg tags are added tokens with special=false (tokenizer_config.json), so the server's skip_special_tokens
# decode keeps them (tests/test_glm53_chat.py checks this on GLM-5.3-Flash's tokenizer).
ARG_KEY_OPEN, ARG_KEY_CLOSE = "<arg_key>", "</arg_key>"
ARG_VALUE_OPEN, ARG_VALUE_CLOSE = "<arg_value>", "</arg_value>"
_ARG_RE = re.compile(r"<arg_key>(?P<key>.*?)</arg_key>\s*<arg_value>(?P<value>.*?)</arg_value>", re.DOTALL)
_PARTIAL_ARG_RE = re.compile(r"<arg_key>(?P<key>.*?)</arg_key>\s*<arg_value>(?P<value>.*)$", re.DOTALL)

# Qwen3.5-family XML calls: `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`. The
# Qwen3.8-27B template writes a newline after each tag
# (https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/chat_template.jinja), other
# templates of this layout none; strings are written raw and other values as JSON. Tag spellings and the value patterns
# follow vLLM's vllm/parser/qwen3.py. `<think>` and `<tool_call>` are added tokens with special=false, so the
# server's skip_special_tokens decode keeps them.
FUNC_OPEN, FUNC_CLOSE = "<function=", "</function>"
PARAM_OPEN, PARAM_CLOSE = "<parameter=", "</parameter>"
_PARAM_RE = re.compile(r"<\s*parameter\s*=\s*([^>]*)>(.*?)(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))", re.DOTALL)
_PARTIAL_PARAM_RE = re.compile(r"<\s*parameter\s*=\s*([^>]+)>(.*)$", re.DOTALL)

# DeepSeek-V4.1 ends an answer with `\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter
# name="KEY" string="true">VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>`: VALUE is raw text when
# string="true" and JSON otherwise. Reference: encoding/encoding.py (parse_message_from_completion_text,
# parse_tool_calls) of deepseek-ai/DeepSeek-V4.1-Flash at revision 2cba9e42aa026125f3ed06c6d98c1db82f7ca027 (MIT,
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/2cba9e42aa026125f3ed06c6d98c1db82f7ca027/encoding/encoding.py),
# which the repository's chat_template.jinja reproduces. V4.1 puts a space after `｜DSML｜` in every tag, which V4's
# `<｜DSML｜tool_calls>` does not. `｜DSML｜`, `<think>` and `</think>` are added tokens with special=false, so the
# server's skip_special_tokens decode keeps them.
DSML = "｜DSML｜"
DSML_CALLS_OPEN, DSML_CALLS_CLOSE = f"<{DSML} calls>", f"</{DSML} calls>"
DSML_INVOKE_OPEN, DSML_INVOKE_CLOSE = f"<{DSML} invoke", f"</{DSML} invoke>"
DSML_PARAM_OPEN, DSML_PARAM_CLOSE = f"<{DSML} parameter", f"</{DSML} parameter>"
_DSML_NAME_RE = re.compile(r'\s*name="(.*?)">', re.DOTALL)
_DSML_PARAM_RE = re.compile(r' name="(.*?)" string="(true|false)">', re.DOTALL)

# Amazon Ergo writes every assistant turn as `<ctrl1>REASONING<ctrl2>CONTENT`, then any number of calls
# `<ctrl3>{"name":NAME,"arguments":ARGS}<ctrl4>` (the name first, ARGS a JSON object), then `<ctrl100>`, its EOS: the
# release's chat_template.jinja and the response_template of its tokenizer_config.json
# (https://huggingface.co/Amazon-FMR/Ergo-bf16/blob/main/tokenizer_config.json, revision
# 746d7568105afa62f08e88f7632cef007897e1be), which keeps reasoning and content unstripped. The tags are special tokens in
# its tokenizer.json; trnrt/models/ergo.py load_tokenizer marks <ctrl1> to <ctrl4> non-special, so the server's
# skip_special_tokens decode keeps them, as GLM's added tags are kept.
ERGO_THINK_OPEN, ERGO_THINK_CLOSE = "<ctrl1>", "<ctrl2>"
ERGO_CALL_OPEN, ERGO_CALL_CLOSE = "<ctrl3>", "<ctrl4>"
_ERGO_NAME_RE = re.compile(r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")', re.DOTALL)
_ERGO_ARGS_RE = re.compile(r'\s*,\s*"arguments"\s*:\s*', re.DOTALL)

# Every tag that can appear inside a tool block, held back when the text so far ends with part of one.
_BLOCK_TAGS = (TOOL_CLOSE, ARG_KEY_OPEN, ARG_KEY_CLOSE, ARG_VALUE_OPEN, ARG_VALUE_CLOSE)


# ---------------------------------------------------------------------------------------
# Argument typing
# ---------------------------------------------------------------------------------------

# Schema type names and the type each is read as
_TYPE_ALIASES = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "int": "integer",
    "int32": "integer",
    "int64": "integer",
    "uint": "integer",
    "uint32": "integer",
    "uint64": "integer",
    "long": "integer",
    "short": "integer",
    "unsigned": "integer",
    "float": "number",
    "float32": "number",
    "float64": "number",
    "double": "number",
    "bool": "boolean",
    "dict": "object",
    "arr": "array",
    "list": "array",
    "sequence": "array",
}


def _schema_types(schema) -> set[str]:
    """utils.py extract_types_from_schema: `type` (string or list), types implied by `enum`,
    and anyOf / oneOf / allOf, recursively; {"string"} when nothing is declared."""
    if not isinstance(schema, dict):
        return {"string"}
    types: set[str] = set()
    t = schema.get("type")
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        types.update(x for x in t if isinstance(x, str))
    enum = schema.get("enum")
    for v in enum if isinstance(enum, list) else ():
        types.add(
            "null"
            if v is None
            else "boolean"
            if isinstance(v, bool)
            else "integer"
            if isinstance(v, int)
            else "number"
            if isinstance(v, float)
            else "array"
            if isinstance(v, list)
            else "object"
            if isinstance(v, dict)
            else "string"
        )
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(key), list):
            for choice in schema[key]:
                types |= _schema_types(choice)
    return types or {"string"}


def _finite(obj) -> bool:
    try:
        json.dumps(obj, allow_nan=False)
        return True
    except (ValueError, TypeError):
        return False


def _coerce(value: str, types: set[str]):
    """utils.py coerce_to_schema_type: the first type in null > integer > number > boolean >
    object > array > string order that the raw value converts to; else JSON, else the string."""
    norm = {_TYPE_ALIASES.get(t.strip().lower(), t.strip().lower()) for t in types}
    for t in ("null", "integer", "number", "boolean", "object", "array", "string"):
        if t not in norm:
            continue
        if t == "null":
            if value.lower() == "null":
                return None
        elif t == "string":
            return value
        elif t == "integer":
            try:
                return int(value)
            except ValueError:
                pass
        elif t == "number":
            try:
                f = float(value)
            except ValueError:
                continue
            if math.isfinite(f):
                return f if f != int(f) else int(f)
        elif t == "boolean":
            low = value.lower().strip()
            if low in ("true", "1"):
                return True
            if low in ("false", "0"):
                return False
        else:
            try:
                parsed = json.loads(value)
            except ValueError:
                continue
            if _finite(parsed):
                return parsed
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    return parsed if _finite(parsed) else value


def _pair_json(key: str, raw: str, props: dict) -> str:
    """One completed `key: value` of the arguments JSON, the value typed by the tool's schema (only declared keys are
    retyped, the rest stay strings, as _args_json does)."""
    schema = props.get(key)
    value = _coerce(raw, _schema_types(schema)) if isinstance(schema, dict) else raw
    return json.dumps(key, ensure_ascii=False) + ": " + json.dumps(value, ensure_ascii=False)


def _args_json(items: list[tuple[str, str, bool]], complete: bool, props: dict) -> str:
    """The arguments JSON of a call from its (key, raw value, closed) items, values typed by the tool's schema
    (only declared keys are retyped, the rest stay strings). While the call is open this is
    the prefix that cannot change: closed values are final; the value still being written
    streams only when it will stay a string, otherwise its key waits with it; the closing brace waits for the call to
    end. Same separators as json.dumps, so the complete text is json.dumps of the arguments. A repeated key is written
    again rather than overwritten, so the stream stays a prefix of the final text (a JSON reader keeps the last one)."""
    parts = []
    for k, v, closed in items:
        key = json.dumps(k, ensure_ascii=False) + ": "
        schema = props.get(k)
        if closed or complete:
            parts.append(_pair_json(k, v, props))
            continue
        if not isinstance(schema, dict) or _schema_types(schema) == {"string"}:
            parts.append(key + json.dumps(v, ensure_ascii=False)[:-1])
        else:
            parts.append(key)
        return "{" + ", ".join(parts)
    if complete:
        return "{" + ", ".join(parts) + "}"
    return "{" + ", ".join(parts) if parts else ""


def _esc(s: str) -> str:
    """A string as it appears between the quotes of a JSON string: json.dumps escaping is per character, so the
    escaped form of appended raw text is the concatenation of its escaped pieces."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


# ---------------------------------------------------------------------------------------
# The GLM tool block
# ---------------------------------------------------------------------------------------


def _arguments(args: str, complete: bool, props: dict) -> str:
    """The call's arguments JSON so far (_args_json) from its `<arg_key>` / `<arg_value>` pairs."""
    items = [(m.group("key").strip(), m.group("value"), True) for m in _ARG_RE.finditer(args)]
    m = _PARTIAL_ARG_RE.search(_ARG_RE.sub("", args))
    if m and m.group("key").strip():
        items.append((m.group("key").strip(), m.group("value"), False))
    return _args_json(items, complete, props)


# ---------------------------------------------------------------------------------------
# Reasoning and tool-call formats
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReasoningFormat:
    start: str
    end: str
    # A tool-call opener that ends reasoning without the end tag.
    tool_start: str | None = None
    # A start tag in the answer opens another reasoning block.
    reopen: bool = False
    # Reasoning and answer exactly as written: no newline dropped after the end tag, none stripped from either.
    verbatim: bool = False


_GLM_REASONING = ReasoningFormat(THINK_OPEN, THINK_CLOSE, tool_start=TOOL_OPEN, reopen=True)
REASONING_PARSERS: dict[str, ReasoningFormat] = {
    # GLM-4.5 to GLM-5.3: the default
    "glm45": _GLM_REASONING,
    "glm47": _GLM_REASONING,
    # Qwen3.5 family: a start tag in the answer is text
    "qwen3": ReasoningFormat(THINK_OPEN, THINK_CLOSE, tool_start=TOOL_OPEN),
    # DeepSeek-V4.1: the template opens the block in the prompt in thinking mode (`<｜Assistant｜><think>`) and closes
    # it in chat mode; reasoning ends only at `</think>` (encoding.py parse_message_from_completion_text)
    "deepseek_v41": ReasoningFormat(THINK_OPEN, THINK_CLOSE, verbatim=True),
    # Amazon Ergo: the template opens the block in the prompt (`Assistant<ctrl0><ctrl1>`, closed at once with
    # enable_thinking false); reasoning and answer are written back unstripped, so both are kept as written
    "ergo": ReasoningFormat(ERGO_THINK_OPEN, ERGO_THINK_CLOSE, tool_start=ERGO_CALL_OPEN, verbatim=True),
}


@dataclass
class _View:
    """One call found in a tool block so far."""

    name: str | None  # None while the name is still being written; "" when there is none
    args: str = ""  # raw argument text
    closed: bool = False  # the call's own end was seen


class _ToolFormat:
    opener: str
    closer: str
    tags: tuple[str, ...]  # every tag that can appear in a block, held back when split
    strip_content: bool = True  # content is stripped when calls were made
    # What the model writes before the opener as part of the block, not of the answer (DeepSeek-V4.1's blank line):
    # cut from the content ahead of the opener, and held back while it could still precede one
    lead: str = ""

    def scan(self, body: str, done: bool) -> list[_View]:
        raise NotImplementedError

    def arguments(self, view: _View, complete: bool, props: dict) -> str:
        raise NotImplementedError


class _GlmFormat(_ToolFormat):
    """GLM's `<arg_key>` / `<arg_value>` pairs. StreamParser reads them with its own incremental scan (_block), not
    scan() and arguments(); this class carries the tags the state machine needs."""

    opener, closer, tags = TOOL_OPEN, TOOL_CLOSE, _BLOCK_TAGS


class _XmlFormat(_ToolFormat):
    """`<function=NAME>` calls with `<parameter=KEY>VALUE</parameter>` arguments inside a `<tool_call>` block (vLLM
    qwen3.py). Each value loses one wrapping newline at each end, the layout of templates that put a newline after
    every tag (qwen3.py `_trim_wrapping_newlines`); values are typed by the tool's schema."""

    opener, closer = TOOL_OPEN, TOOL_CLOSE
    tags = (TOOL_CLOSE, FUNC_OPEN, FUNC_CLOSE, PARAM_OPEN, PARAM_CLOSE)

    def scan(self, body, done):
        views, pos = [], 0
        while (i := body.find(FUNC_OPEN, pos)) >= 0:
            j = body.find(">", i)
            if j < 0:
                views.append(_View(None if not done else ""))
                break
            name = body[i + len(FUNC_OPEN) : j].strip()
            k = body.find(FUNC_CLOSE, j)
            if k < 0:
                views.append(_View(name, body[j + 1 :], False))
                break
            views.append(_View(name, body[j + 1 : k], True))
            pos = k + len(FUNC_CLOSE)
        return views

    @staticmethod
    def _trim(value: str) -> str:
        return value.removeprefix("\n").removesuffix("\n")

    def arguments(self, view, complete, props):
        items = [(m.group(1).strip(), self._trim(m.group(2)), True) for m in _PARAM_RE.finditer(view.args)]
        m = _PARTIAL_PARAM_RE.search(_PARAM_RE.sub("", view.args))
        if m and m.group(1).strip():
            items.append((m.group(1).strip(), self._trim(m.group(2)), False))
        return _args_json(items, complete, props)


class _DsmlFormat(_ToolFormat):
    """DeepSeek-V4.1's DSML calls (see DSML above). Each `string` flag types its value, as in the reference parser
    (decode_dsml_to_arguments), not the tool's schema: "true" is the raw text, "false" JSON (kept as a string when it
    does not parse). So the arguments a client sends back render to the parameters the model wrote, flag and text, and
    the values are never trimmed. The content keeps its whitespace, less the blank line that leads the block."""

    opener, closer, lead = DSML_CALLS_OPEN, DSML_CALLS_CLOSE, "\n\n"
    tags = (DSML_CALLS_CLOSE, DSML_INVOKE_OPEN, DSML_INVOKE_CLOSE, DSML_PARAM_OPEN, DSML_PARAM_CLOSE)
    strip_content = False

    def scan(self, body, done):
        views, pos = [], 0
        while (i := body.find(DSML_INVOKE_OPEN, pos)) >= 0:
            m = _DSML_NAME_RE.match(body, i + len(DSML_INVOKE_OPEN))
            if m is None:
                views.append(_View(None if not done else ""))
                break
            k = body.find(DSML_INVOKE_CLOSE, m.end())
            if k < 0:
                views.append(_View(m.group(1), body[m.end() :], False))
                break
            views.append(_View(m.group(1), body[m.end() : k], True))
            pos = k + len(DSML_INVOKE_CLOSE)
        return views

    @staticmethod
    def _value(text: str, raw: bool) -> str:
        if not raw:
            try:
                value = json.loads(text)
            except ValueError:
                value = text
            if _finite(value):
                return json.dumps(value, ensure_ascii=False)
        return json.dumps(text, ensure_ascii=False)

    def arguments(self, view, complete, props):  # noqa: ARG002  the flags type the values, not the schema
        """As _args_json: closed values are final, an open string value streams, an open JSON value waits with its
        key shown, the closing brace waits for the call to end."""
        parts, pos, s = [], 0, view.args
        while (i := s.find(DSML_PARAM_OPEN, pos)) >= 0:
            m = _DSML_PARAM_RE.match(s, i + len(DSML_PARAM_OPEN))
            if m is None:
                break  # the header is still being written
            key, raw = json.dumps(m.group(1), ensure_ascii=False) + ": ", m.group(2) == "true"
            k = s.find(DSML_PARAM_CLOSE, m.end())
            if k >= 0 or complete:  # closed, or cut off by the end of the output (its partial value kept)
                parts.append(key + self._value(s[m.end() : k if k >= 0 else len(s)], raw))
                pos = k + len(DSML_PARAM_CLOSE) if k >= 0 else len(s)
                continue
            parts.append(key + (json.dumps(s[m.end() :], ensure_ascii=False)[:-1] if raw else ""))
            return "{" + ", ".join(parts)
        if complete:
            return "{" + ", ".join(parts) + "}"
        return "{" + ", ".join(parts) if parts else ""


class _ErgoFormat(_ToolFormat):
    """Amazon Ergo's calls (see ERGO_CALL_OPEN above): each block is one JSON object. The call is announced once its
    name, the object's first member, is a complete JSON string; its arguments are sent whole when the block ends, as
    json.dumps of the parsed object, so nothing streamed is ever retracted. A block whose arguments do not parse (the
    output cut off inside it) gives their raw text after `"arguments":`; a block without a name is returned as content.
    The content keeps its whitespace, as the release's response template does."""

    opener, closer, tags = ERGO_CALL_OPEN, ERGO_CALL_CLOSE, (ERGO_CALL_CLOSE,)
    strip_content = False

    def scan(self, body, done):
        m = _ERGO_NAME_RE.match(body)
        if m is None:
            return [_View(None if not done else "")]
        try:
            name = json.loads(m.group(1))
        except ValueError:
            name = ""
        return [_View(name if isinstance(name, str) else "", body[m.end() :], done)]

    def arguments(self, view, complete, props):  # noqa: ARG002  the model writes JSON-typed arguments
        if not complete:
            return ""
        m = _ERGO_ARGS_RE.match(view.args)
        if m is None:
            return "{}"
        raw = view.args[m.end() :]
        try:
            value, _ = json.JSONDecoder().raw_decode(raw)
        except ValueError:
            return raw.rstrip().removesuffix("}").rstrip()
        if isinstance(value, str):  # arguments written as a JSON string holding the object
            try:
                value = json.loads(value)
            except ValueError:
                return json.dumps(value, ensure_ascii=False)
        return json.dumps(value, ensure_ascii=False) if _finite(value) else raw


_GLM, _XML, _DSML, _ERGO = _GlmFormat(), _XmlFormat(), _DsmlFormat(), _ErgoFormat()
TOOL_PARSERS: dict[str, _ToolFormat] = {
    "glm45": _GLM,
    "glm47": _GLM,
    "qwen3_coder": _XML,
    "deepseek_v41": _DSML,
    "ergo": _ERGO,
}
DEFAULT_REASONING_PARSER, DEFAULT_TOOL_PARSER = "glm45", "glm47"


def serving_names(architecture: str | None) -> tuple[str, str, str]:
    """(reasoning parser, tool-call parser, default --served-model-name) for a model of this architecture: those of its
    family (models/families.py), GLM-5.3-Flash's when no family serves it. Imports no model code."""
    from ..models import families

    fam = families.family(architecture)
    if fam is None:
        return DEFAULT_REASONING_PARSER, DEFAULT_TOOL_PARSER, "glm"
    return fam.reasoning_parser, fam.tool_call_parser, fam.served_model_name


def _format(table: dict, name: str, what: str):
    try:
        return table[name]
    except KeyError:
        raise ValueError(f"unknown {what} parser {name!r}; have {', '.join(sorted(table))}") from None


# ---------------------------------------------------------------------------------------
# Request-level rules
# ---------------------------------------------------------------------------------------


def template_messages(messages: list, developer_to_system: bool = False) -> list:
    """The request's messages as the chat template takes them: an assistant turn's tool_calls arguments as an object (a
    dict), not the JSON string the OpenAI API carries. GLM's templates write a call key by key from
    `tc.arguments.items()`, and an agent replays its earlier calls, string arguments and all, on every turn. None or
    "" is {}; a dict is kept; a string is parsed, and one that is not JSON, or is JSON but not an object, becomes {} so that one malformed call in
    the history does not fail every later turn; an empty tool_calls list is dropped; an entry that is not a function
    call is refused (ValueError). A malformed string is not refused, since an agent session cannot recover from an error on
    its own history. New dicts; the request's are left as they were.

    developer_to_system: role "developer" (the OpenAI API's successor to "system" for instructions) becomes "system",
    for a chat template that has no branch for it. GLM-5.3-Flash's renders only user / assistant / tool / system, so a
    developer turn would vanish from the prompt while the request is still answered 200, and an agent harness that
    probes the role would then trust it. api.chat_prompt sets it when the template never tests for "developer"."""
    out = []
    for msg in messages:
        m = msg
        if developer_to_system and isinstance(m, dict) and m.get("role") == "developer":
            m = dict(m, role="system")
        if not (isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list)):
            out.append(m)
            continue
        m = dict(m)
        if not m["tool_calls"]:
            del m["tool_calls"]
            out.append(m)
            continue
        calls = []
        for tc in m["tool_calls"]:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(tc, dict) or tc.get("type", "function") != "function" or not isinstance(fn, dict):
                raise ValueError("assistant tool_calls entries must be objects of type 'function' with a function")
            a = fn.get("arguments")
            if isinstance(a, dict):
                parsed = a
            elif not a:
                parsed = {}
            else:
                try:
                    parsed = json.loads(a) if isinstance(a, str) else a
                except ValueError:
                    parsed = None
                if not isinstance(parsed, dict):
                    parsed = {}
            calls.append(dict(tc, function=dict(fn, arguments=parsed)))
        m["tool_calls"] = calls
        out.append(m)
    return out


def tool_choice_error(tool_choice) -> str | None:
    """None for the tool_choice values this server honours, "none" and "auto" (or absent), else why not. "required" and
    a named function need guided decoding, which no served graph runs: accepting them would
    answer 200 with whatever the model chose, so they are refused."""
    if tool_choice is None or tool_choice in ("none", "auto"):
        return None
    if tool_choice == "required" or isinstance(tool_choice, dict):
        return (
            '`tool_choice` "required" and named tools are not supported: they need guided decoding, which this '
            'server does not run. Send "auto" or "none".'
        )
    return f'Invalid value for `tool_choice`: {tool_choice}! Only "none" and "auto" are supported.'


def tools_error(tools) -> str | None:
    """None when `tools` is the OpenAI tools array this server can render, else why not. Both the chat template and
    the parser index into each entry's `function`, so a malformed entry either raises inside apply_chat_template (a
    500: _template_ids catches only jinja2.TemplateError) or renders a different prompt without a word; invariant 7
    refuses it here instead. Absent and null are no tools, and an empty array is allowed, as OpenAI's schema does; an
    entry's `type` defaults to "function"."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        return "`tools` must be an array of function definitions"
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            return f"`tools[{i}]` must be an object"
        if tool.get("type", "function") != "function":
            return f'`tools[{i}].type` must be "function"'
        fn = tool.get("function")
        if not isinstance(fn, dict):
            return f"`tools[{i}].function` must be an object"
        name = fn.get("name")
        # up to 128: the Messages API's limit (its tools come through here too), above OpenAI's 64
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
            return f"`tools[{i}].function.name` must be 1-128 characters from [A-Za-z0-9_-]"
        params = fn.get("parameters")
        if params is not None:
            if not isinstance(params, dict):
                return f"`tools[{i}].function.parameters` must be an object"
            if not isinstance(params.get("properties", {}), dict):
                return f"`tools[{i}].function.parameters.properties` must be an object"
        if fn.get("description") is not None and not isinstance(fn["description"], str):
            return f"`tools[{i}].function.description` must be a string"
        strict = fn.get("strict")
        if strict is not None and not isinstance(strict, bool):
            return f"`tools[{i}].function.strict` must be true or false"
        if strict is True:
            return (
                f"`tools[{i}].function.strict` is not supported: this server does not run the constrained decoding "
                "it asks for. Send false or omit it."
            )
    return None


def chat_finish_reason(finish: str | None, called: bool) -> str | None:
    """The finish reason: "tool_calls" once a call was parsed, but only when the model stopped by itself.
    A request cut off by its token limit stays "length" even when it holds a call: that call may be truncated (the
    parser closes its partial last argument), and an agent must not run it as complete. (A named tool_choice is
    refused: tool_choice_error.)"""
    if finish == "stop" and called:
        return "tool_calls"
    return finish


# ---------------------------------------------------------------------------------------
# The state machine
# ---------------------------------------------------------------------------------------


def _find(text: str, tags) -> tuple[int, str | None]:
    """The earliest tag in text (the longest one on a tie)."""
    best = -1
    found: str | None = None
    for tag in tags:
        i = text.find(tag)
        if i >= 0 and (best < 0 or i < best or (i == best and len(tag) > len(found or ""))):
            best, found = i, tag
    return best, found


def _safe_len(text: str, tags, final: bool) -> int:
    """How much of text can be emitted without risking a split tag."""
    if final:
        return len(text)
    hold = 0
    for tag in tags:
        for k in range(min(len(tag) - 1, len(text)), hold, -1):
            if tag.startswith(text[-k:]):
                hold = k
                break
    return len(text) - hold


class _ArgState:
    """The incremental argument scan and render of one tool block.

    push() hands _block a longer body every time and never a different one (the block's text only grows), so the scan
    keeps cursors into the `<arg_key>` / `<arg_value>` pairs it has read and the render keeps the JSON it has sent.
    The shipped whole-text parse stays the definition of the result: a layout the cursor scan does not recognise sets
    `broken`, and from then on every delta is the whole-text render minus what was sent. The deltas must stay
    byte-identical to the shipped parser's at every push, because the client already holds the earlier ones and they
    can only extend.

    Why: the shipped _block re-ran _ARG_RE.finditer, _ARG_RE.sub and json.dumps over the whole argument text on every
    push, so a call whose value grows (a write_file content) cost O(n^2) over the stream."""

    __slots__ = (
        "base",  # render of the closed pairs: _args_json's text when no pair is open
        "base_join",  # `base` plus the separator before another pair: "{" when there are none
        "base_n",  # len(items) when `base` was rendered
        "broken",  # the layout is not sequential: render with _arguments over the whole text
        "close_from",  # where the next search for </arg_value> resumes
        "esc_from",  # raw characters of the open value already escaped
        "items",  # completed (key, raw value, closed) pairs, as _arguments reads them
        "name",  # the call's name, None while it may still be being written
        "off",  # index of the first <arg_key>, -1 until the body holds one
        "off_from",  # where the next search for it resumes
        "opener_from",  # where the next search for a later <arg_key> resumes
        "pair_at",  # (base_n, value start) of the open pair that `prefix` renders
        "partial",  # (key, value start) of the open tail pair, None when there is none
        "prefix",  # render of the open pair up to its opening quote
        "scan",  # where the next pair scan resumes
        "sent_len",  # its total length
        "sent_parts",  # argument text already returned, in pieces
    )

    def __init__(self) -> None:
        self.off = -1
        self.off_from = 0
        self.name: str | None = None
        self.items: list[tuple[str, str, bool]] = []
        self.scan = 0
        self.close_from = 0
        self.opener_from = 0
        self.partial: tuple[str, int] | None = None
        self.broken = False
        self.base = ""
        self.base_join = "{"
        self.base_n = 0
        self.pair_at: tuple[int, int] | None = None
        self.prefix = ""
        self.esc_from = -1
        self.sent_parts: list[str] = []
        self.sent_len = 0


@dataclass
class _CallSlot:
    """A call of a tool block of a format other than GLM's (_ToolFormat.scan)."""

    index: int | None = None  # set once the call is announced
    skip: bool = False  # the call has no name
    muted: bool = False  # parallel_tool_calls=False: calls after the first are dropped
    id: str = ""
    name: str = ""
    sent: str = ""  # arguments streamed so far


@dataclass
class _Slot:
    """The call of the GLM tool block being parsed."""

    index: int | None = None  # set once the call is announced
    skip: bool = False  # the block yields no call (no name, or a name the request did not offer)
    muted: bool = False  # parallel_tool_calls=False: calls after the first are dropped
    id: str = ""
    name: str = ""
    args_state: _ArgState = field(default_factory=_ArgState)  # the incremental parse of its arguments


class StreamParser:
    """Feed detokenized text with push(); returns OpenAI chat `delta` dicts to emit.

    tools: parse tool calls (the request sent tools and tool_choice is not "none"); without it a tool block is
    content. thinking_open: the prompt ended inside a reasoning block. tool_defs: the request's OpenAI `tools`, used to
    type arguments by their schema and (GLM) to refuse names the request did not offer (None: any name).
    reasoning, tool_parser: names in REASONING_PARSERS and TOOL_PARSERS, GLM's by default."""

    def __init__(
        self,
        tools: bool = False,
        thinking_open: bool = False,
        tool_defs: list | None = None,
        parallel_tool_calls: bool = True,
        reasoning: str = DEFAULT_REASONING_PARSER,
        tool_parser: str = DEFAULT_TOOL_PARSER,
    ):
        self.rfmt: ReasoningFormat = _format(REASONING_PARSERS, reasoning, "reasoning")
        self.tfmt: _ToolFormat = _format(TOOL_PARSERS, tool_parser, "tool-call")
        self.tools = bool(tools)
        self.tool_defs = tool_defs
        self.parallel = parallel_tool_calls
        self.saw_tool = False
        self.reasoning_opened = False
        self._buf = ""
        self._state = "start"
        self._closed = False  # a reasoning block ended, so a further end tag is a duplicate
        self._skip_nl = False  # drop the newlines that follow the end tag
        self._slot = _Slot()
        self._slots: list[_CallSlot] = []  # the calls of the open tool block, of a format other than GLM's
        self._lead_cut = ""  # the blank line cut before the open tool block, given back if the block holds no call
        self._close_from = 0  # where the open tool block's search for its end tag resumes
        self._calls = 0
        # tags that end reasoning without its end tag
        self._ends = (self.rfmt.tool_start,) if self.rfmt.tool_start else ()
        if self.tools and self.rfmt.tool_start and self.tfmt.opener != self.rfmt.tool_start:
            self._ends += (self.tfmt.opener,)
        if thinking_open:
            self._enter_think()

    def _enter_think(self):
        self._state = "think"
        self.reasoning_opened = True

    def push(self, delta: str, final: bool) -> list[dict]:
        self._buf += delta
        out: list[dict] = []
        while True:
            st, r, f = self._state, self.rfmt, self.tfmt
            if st == "start":
                s = self._buf.lstrip()
                if s.startswith(r.start):
                    self._buf = s[len(r.start) :]
                    self._enter_think()
                    continue
                if not final and r.start.startswith(s):
                    return _coalesce(out)  # might still become the start tag
                self._state = "content"
                continue
            if st == "think":
                think_tags = (r.end, r.start, *self._ends)
                i, tag = _find(self._buf, think_tags)
                if tag is None:
                    n = _safe_len(self._buf, think_tags, final)
                    if n:
                        out.append({"reasoning_content": self._buf[:n]})
                        self._buf = self._buf[n:]
                    return _coalesce(out)
                if i:
                    out.append({"reasoning_content": self._buf[:i]})
                if tag == r.start:  # a repeated start tag is absorbed
                    self._buf = self._buf[i + len(tag) :]
                    continue
                self._closed = True
                self._state = "content"
                if tag == r.end:
                    self._buf = self._buf[i + len(tag) :]
                    self._skip_nl = not r.verbatim
                else:  # the tool opener stays for the content state
                    self._buf = self._buf[i:]
                continue
            if st == "content":
                if self._skip_nl:
                    self._buf = self._buf.lstrip("\n")
                    if not self._buf and not final:
                        return _coalesce(out)
                    self._skip_nl = False
                tags = []
                if r.reopen:
                    tags.append(r.start)  # a later start tag opens another reasoning block
                if self.tools:
                    tags.append(f.opener)
                if self._closed:
                    tags.append(r.end)  # a duplicate end tag is dropped
                i, tag = _find(self._buf, tags)
                if tag is None:
                    held = [*tags, f.lead + f.opener] if self.tools and f.lead else tags
                    n = _safe_len(self._buf, held, final)
                    if n:
                        out.append({"content": self._buf[:n]})
                        self._buf = self._buf[n:]
                    return _coalesce(out)
                before, self._buf = self._buf[:i], self._buf[i + len(tag) :]
                if self.tools and tag == f.opener:
                    self._lead_cut = ""
                    if f.lead and before.endswith(f.lead):
                        before, self._lead_cut = before[: -len(f.lead)], f.lead
                    if before.strip() or (before and not f.strip_content):  # a verbatim format keeps even whitespace
                        out.append({"content": before})
                    self._state, self._slot, self._slots = "block", _Slot(), []
                    continue
                if before:
                    out.append({"content": before})
                if tag == r.start:
                    self._enter_think()
                continue
            # otherwise the state is "block"
            j = self._buf.find(f.closer, self._close_from)
            if j < 0:
                self._close_from = max(0, len(self._buf) - (len(f.closer) - 1))
            if j >= 0 or final:
                self._close_from = 0
                body = self._buf[:j] if j >= 0 else self._buf
                self._buf = self._buf[j + len(f.closer) :] if j >= 0 else ""
                out += self._block(body, True, f.closer if j >= 0 else "")
                self._state = "content"
                if not self._buf:
                    return _coalesce(out)
                continue
            out += self._block(self._buf[: _safe_len(self._buf, f.tags, False)], False, "")
            return _coalesce(out)

    def _props(self, name: str) -> dict:
        for t in self.tool_defs or ():
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name") == name:
                params = fn.get("parameters")
                return (params.get("properties") or {}) if isinstance(params, dict) else {}
        return {}

    def _offered(self, name: str) -> bool:
        """A name the request did not offer is no call."""
        if self.tool_defs is None:
            return True
        return any(isinstance(t, dict) and (t.get("function") or {}).get("name") == name for t in self.tool_defs)

    def _arg_name_and_off(self, body: str, done: bool, st: _ArgState) -> tuple[str | None, int]:
        """A tool block's (function name, argument text offset) from an appended body (both the inline layout and
        GLM-4.5's newline one are read). The name ends at the first `<arg_key>`, newline or the end
        of the block: None while it may still be being written, "" when there is none. Both searches are resumed."""
        if st.off < 0:
            i = body.find(ARG_KEY_OPEN, max(0, st.off_from))
            if i >= 0:
                st.off = i
            else:
                st.off_from = max(0, len(body) - (len(ARG_KEY_OPEN) - 1))
        if st.off >= 0:
            if st.name is None:
                st.name = body[: st.off].lstrip().split("\n", 1)[0].strip()
        elif st.name is None:
            head = body.lstrip()
            if done or "\n" in head:
                st.name = head.split("\n", 1)[0].strip()
        return st.name, st.off

    @staticmethod
    def _arg_later_opener(body: str, k: int, st: _ArgState) -> bool:
        """Whether another <arg_key> follows the one at k, so the pair at k is malformed and the shipped whole-text
        parse must decide what it means. A non-sequential layout is the only reason to give up the cursor scan."""
        start = max(k + len(ARG_KEY_OPEN), st.opener_from)
        if body.find(ARG_KEY_OPEN, start) >= 0:
            return True
        st.opener_from = max(start, len(body) - (len(ARG_KEY_OPEN) - 1))
        return False

    def _arg_scan(self, body: str, off: int, st: _ArgState) -> None:
        """Advance over the completed pairs in body[off:] and its open tail pair, as _ARG_RE reads them."""
        if st.broken:
            return
        pos = max(st.scan, off)
        while True:
            k = pos
            while k < len(body) and body[k].isspace():
                k += 1
            if not body.startswith(ARG_KEY_OPEN, k):
                if ARG_KEY_OPEN.startswith(body[k:]):  # nothing yet, or an opener still being written
                    st.scan, st.partial = k, None
                else:  # other text between pairs: _ARG_RE.sub splices around it, so the whole-text parse decides
                    st.broken = True
                return
            ke = body.find(ARG_KEY_CLOSE, k + len(ARG_KEY_OPEN))
            if ke < 0:
                if self._arg_later_opener(body, k, st):
                    st.broken = True
                else:
                    st.scan, st.partial = k, None  # the key may still be being written
                return
            v = ke + len(ARG_KEY_CLOSE)
            while v < len(body) and body[v].isspace():
                v += 1
            if not body.startswith(ARG_VALUE_OPEN, v):
                tail = body[v:]
                if len(tail) < len(ARG_VALUE_OPEN) and ARG_VALUE_OPEN.startswith(tail):
                    if self._arg_later_opener(body, k, st):  # a value opener split by a push: wait
                        st.broken = True
                    else:
                        st.scan, st.partial = k, None
                else:
                    st.broken = True
                return
            vs = v + len(ARG_VALUE_OPEN)
            ve = body.find(ARG_VALUE_CLOSE, max(vs, st.close_from))
            if ve < 0:
                if self._arg_later_opener(body, k, st):
                    st.broken = True
                    return
                key = body[k + len(ARG_KEY_OPEN) : ke].strip()
                st.partial = (key, vs) if key else None
                st.scan, st.close_from = k, max(vs, len(body) - (len(ARG_VALUE_CLOSE) - 1))
                return
            st.items.append((body[k + len(ARG_KEY_OPEN) : ke].strip(), body[vs:ve], True))
            pos = ve + len(ARG_VALUE_CLOSE)
            st.scan, st.close_from, st.opener_from, st.partial = pos, pos, pos, None

    @staticmethod
    def _arg_closed_parts(props: dict, st: _ArgState) -> None:
        """Render the closed pairs once each into base / base_join, the text an open pair is appended to."""
        if st.base_n == len(st.items):
            return
        parts = [_pair_json(k, v, props) for k, v, _closed in st.items[st.base_n :]]
        if st.base_n:
            st.base += ", " + ", ".join(parts)
            st.base_join += ", ".join(parts) + ", "
        else:
            st.base = "{" + ", ".join(parts)
            st.base_join = "{" + ", ".join(parts) + ", "
        st.base_n = len(st.items)

    def _arg_text(self, body: str, off: int, st: _ArgState, complete: bool, props: dict) -> str:
        """The argument-text delta to emit now, after _arg_scan has read body.

        With the call complete, or a body that is not the sequential layout, _arguments over the whole text is the
        result (as shipped) and the delta is its part not sent yet. Otherwise the closed pairs are rendered once each
        and the open string value is escaped as it arrives, so a push costs its own text, not all of it so far (the first
        push of a new pair also compares the text already sent)."""
        if st.broken or complete:
            text = _arguments(body[off:] if off >= 0 else "", complete, props)
            sent = "".join(st.sent_parts)
            diff = text[len(sent) :] if text.startswith(sent) else ""
            if diff:
                st.sent_parts.append(diff)
                st.sent_len += len(diff)
            return diff

        self._arg_closed_parts(props, st)
        if st.partial is None:
            diff = st.base[st.sent_len :] if len(st.base) >= st.sent_len else ""
            if diff:
                st.sent_parts.append(diff)
                st.sent_len += len(diff)
            return diff

        key, vs = st.partial
        if st.pair_at != (st.base_n, vs):
            # A new open pair: its prefix is rendered once, not on every push of a value that keeps growing
            st.pair_at, st.esc_from = (st.base_n, vs), -1
            st.prefix = st.base_join + json.dumps(key, ensure_ascii=False) + ": "
        prefix = st.prefix
        schema = props.get(key)
        string_kind = not isinstance(schema, dict) or _schema_types(schema) == {"string"}
        if not string_kind:
            # A non-string value is only known once its closing tag arrives; the key streams alone.
            if st.sent_len < len(prefix):
                diff = prefix[st.sent_len :]
                st.sent_parts.append(diff)
                st.sent_len = len(prefix)
                return diff
            return ""

        value_len = len(body) - vs
        if st.esc_from < 0:
            # The pair's first push: what the previous one emitted is complete, and this value is escaped from its start.
            e = _esc(body[vs : vs + value_len])
            st.esc_from = value_len
            full = prefix + '"' + e
            sent = "".join(st.sent_parts)
            diff = full[len(sent) :] if full.startswith(sent) else ""
            if diff:
                st.sent_parts.append(diff)
                st.sent_len += len(diff)
            return diff
        if value_len < st.esc_from:
            return ""  # a body never shrinks between pushes; defensive, and nothing already sent can be retracted
        e = _esc(body[vs + st.esc_from : vs + value_len])
        if e:
            st.sent_parts.append(e)
            st.sent_len += len(e)
        st.esc_from = value_len
        return e

    def _block(self, body: str, done: bool, closer: str) -> list[dict]:
        """The deltas of the current tool block so far: GLM's incremental scan, or _calls_block for the other formats.
        body: its text after the opener; done: the block ended (closer: its end tag, or "" when the output ended
        inside it)."""
        return self._glm_block(body, done, closer) if self.tfmt is _GLM else self._calls_block(body, done, closer)

    def _calls_block(self, body: str, done: bool, closer: str) -> list[dict]:
        """_block for a format that scan()s the whole body on every push: the calls it finds so far, each announced once
        its name is complete, its arguments streamed as the part of their JSON not sent yet (never a retraction)."""
        f = self.tfmt
        out: list[dict] = []
        for k, view in enumerate(f.scan(body, done)):
            if k == len(self._slots):
                self._slots.append(_CallSlot())
            slot = self._slots[k]
            if slot.skip:
                continue
            announce = slot.index is None
            if announce:
                if view.name is None:
                    break  # the name is still being written
                if not view.name:
                    slot.skip = True
                    continue
                slot.index, self._calls = self._calls, self._calls + 1
                slot.id, slot.name = "call_" + uuid.uuid4().hex[:24], view.name
                slot.muted = not self.parallel and slot.index > 0
            args = f.arguments(view, view.closed or done, self._props(slot.name))
            diff = ""
            if args.startswith(slot.sent):  # never retract what was streamed
                diff, slot.sent = args[len(slot.sent) :], args
            if slot.muted or not (announce or diff):
                continue
            call: dict[str, object] = {"index": slot.index, "function": {"arguments": diff}}
            if announce:
                call = {
                    "index": slot.index,
                    "id": slot.id,
                    "type": "function",
                    "function": {"name": slot.name, "arguments": diff},
                }
            out.append({"tool_calls": [call]})
            self.saw_tool = True
        if done:
            if not any(s.index is not None for s in self._slots):  # returned verbatim, its leading blank line too
                out.append({"content": self._lead_cut + f.opener + body + closer})
            self._slots, self._lead_cut = [], ""
        return out

    def _glm_block(self, body: str, done: bool, closer: str) -> list[dict]:
        """_block for GLM's tool block. body: its text after `<tool_call>`; done: the block ended
        (closer: its `</tool_call>`, or "" when the output ended inside it).

        body only grows between the pushes of one block, so the name, the pair scan and the rendered JSON resume
        where the previous call stopped (_ArgState); the result is the shipped whole-text one at every push."""
        slot = self._slot
        st = slot.args_state
        out: list[dict] = []
        name, off = self._arg_name_and_off(body, done, st)
        announce = False
        if not slot.skip and slot.index is None and name is not None:
            if name and self._offered(name):
                slot.index, self._calls = self._calls, self._calls + 1
                slot.id, slot.name = "call_" + uuid.uuid4().hex[:24], name
                slot.muted = not self.parallel and slot.index > 0
                announce = True
            else:
                slot.skip = True
        if slot.index is not None:
            if off >= 0 and not done:  # done renders with _arguments over the whole text, so a scan would duplicate it
                self._arg_scan(body, off, st)
            diff = self._arg_text(body, off, st, done, self._props(slot.name))
            if not slot.muted and (announce or diff):
                call: dict[str, object] = {"index": slot.index, "function": {"arguments": diff}}
                if announce:
                    call = {
                        "index": slot.index,
                        "id": slot.id,
                        "type": "function",
                        "function": {"name": slot.name, "arguments": diff},
                    }
                out.append({"tool_calls": [call]})
                self.saw_tool = True
        if done:
            if slot.index is None:
                out.append({"content": TOOL_OPEN + body + closer})
            self._slot = _Slot()
        return out


def _coalesce(deltas: list[dict]) -> list[dict]:
    """Merge neighbouring deltas of one kind; argument pieces of one call become one."""
    out: list[dict] = []
    for d in deltas:
        (key,) = d
        if out and key in out[-1] and len(out[-1]) == 1:
            if key != "tool_calls":
                out[-1][key] += d[key]
                continue
            calls = out[-1]["tool_calls"]
            for c in d["tool_calls"]:
                if calls and calls[-1]["index"] == c["index"] and "id" not in c:
                    calls[-1]["function"]["arguments"] += c["function"]["arguments"]
                else:
                    calls.append(c)
            continue
        out.append(d)
    return out


def parse_full(
    text: str,
    tools: bool = False,
    thinking_open: bool = False,
    tool_defs: list | None = None,
    parallel_tool_calls: bool = True,
    reasoning: str = DEFAULT_REASONING_PARSER,
    tool_parser: str = DEFAULT_TOOL_PARSER,
) -> dict:
    """Non-streaming: split a whole completion into content, reasoning_content, tool_calls."""
    p = StreamParser(tools, thinking_open, tool_defs, parallel_tool_calls, reasoning, tool_parser)
    deltas = p.push(text, final=True)
    verbatim = p.rfmt.verbatim
    msg: dict = {"role": "assistant", "content": None}
    if p.reasoning_opened:
        thought = "".join(d.get("reasoning_content", "") for d in deltas)
        msg["reasoning_content"] = thought if verbatim else thought.strip("\n")
    content = "".join(d.get("content", "") for d in deltas)
    by_index: dict[int, dict] = {}
    for d in deltas:
        for c in d.get("tool_calls", ()):
            if "id" in c:
                by_index[c["index"]] = {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": ""},
                }
            by_index[c["index"]]["function"]["arguments"] += c["function"]["arguments"]
    calls = [by_index[i] for i in sorted(by_index)]
    if calls:
        # content is stripped when calls were made; a format that keeps it verbatim keeps even blank content, as
        # DeepSeek's encoding.py does, and as the stream sends it
        content = content.strip() if p.tfmt.strip_content else content
    elif "reasoning_content" in msg and not verbatim:
        content = content.strip("\n")
    msg["content"] = content or None
    if calls:
        msg["tool_calls"] = calls
    return msg
