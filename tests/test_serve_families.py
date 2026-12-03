"""The server picks the reasoning parser, the tool-call parser, the reasoning efforts and the default model name of the
family it serves (trnrt/models/families.py): Qwen3.5 family (Qwen3.8-27B), GLM-5.3 and DeepSeek-V4.1-Flash, with
GLM-5.3-Flash's behaviour (no family) as it was.

The server runs over tests/test_serve_api.py's stand-in engine, whose `mcfg.architecture` names the family, with the
model's own chat template (tests/fixtures) and a tokenizer given the template's role and think tags as added tokens.
The scripted output is the model's text in its own format, split into added tokens, so the whole path runs: template,
the prompt's `<think>` probe, generation, detokenizer, parser. Pure CPU; no model and no network."""

# ruff: noqa: RUF001  DeepSeek-V4.1's tags use the fullwidth vertical line (U+FF5C)

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from tests.test_serve_api import PLAIN, ScriptedEngine
from trnrt.serve.parsers import serving_names

FIX = Path(__file__).parent / "fixtures"
QWEN, GLM, DEEPSEEK = "Qwen3_5ForConditionalGeneration", "GlmMoeDsaForCausalLM", "DeepseekV41ForCausalLM"
ERGO = "ErgoForCausalLM"
TEMPLATES = {
    None: "GLM-5.3-Flash-chat_template.jinja",
    QWEN: "Qwen3.8-27B-chat_template.jinja",
    GLM: "GLM-5.3-chat_template.jinja",
    DEEPSEEK: "DeepSeek-V4.1-Flash-chat_template.jinja",
    ERGO: "Ergo-chat_template.jinja",
}
# the template's own tags, which the stand-in tokenizer must keep whole
ROLE_TAGS = {
    None: ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"],
    QWEN: ["<|im_start|>", "<|im_end|>"],
    GLM: ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"],
    DEEPSEEK: ["<｜begin▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"],
    # Ergo's turn tags and its reasoning and call tags (kept by the decode, as models/ergo.py load_tokenizer marks them)
    ERGO: ["<ctrl0>", "<ctrl100>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"],
}
THINK = ["<think>", "</think>"]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
        },
    }
]
# the model's text for a thinking turn that ends in a call, as each family's template writes it, in pieces
TURNS = {
    QWEN: [
        "Need the weather.",
        "</think>",
        "\n\nLet me check.",
        "\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ],
    GLM: [
        "Need the weather.",
        "</think>",
        "Let me check.",
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
        "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
    ],
    DEEPSEEK: [
        "Need the weather.",
        "</think>",
        "Let me check.",
        '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n',
        '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n',
        '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>',
    ],
    ERGO: [
        "Need the weather.",
        "<ctrl2>",
        "Let me check.",
        "<ctrl3>",
        '{"name":"get_weather",',
        '"arguments":{"city":"Paris","days":3}}',
        "<ctrl4>",
    ],
}
CONTENT = {QWEN: "Let me check.", GLM: "Let me check.", DEEPSEEK: "Let me check.", ERGO: "Let me check."}


def _engine(arch: str | None, pieces: list[str] | None = None, tags: list[str] | None = None) -> ScriptedEngine:
    from tokenizers import AddedToken

    eng = ScriptedEngine(PLAIN)
    tok = eng.tokenizer
    words = [*THINK, *ROLE_TAGS.get(arch, []), *(tags or []), *(pieces or [])]
    tok.add_tokens([AddedToken(t, normalized=False) for t in words])
    if arch in TEMPLATES:
        tok.chat_template = (FIX / TEMPLATES[arch]).read_text(encoding="utf-8")
    eng.script = [tok.convert_tokens_to_ids(p) for p in pieces or []] or PLAIN
    eng.mcfg.vocab_size = len(tok)
    eng.mcfg.architecture = arch
    eng.cfg.max_model_len = 2048  # the templates' tool prompts are long
    return eng


@pytest.fixture
def serve():
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    started = []

    def start(arch, pieces=None, tags=None, name="m"):
        eng = _engine(arch, pieces, tags)
        client = TestClient(api.build_app(eng, name))
        client.__enter__()
        started.append((client, eng))
        return client, eng

    yield start
    for client, eng in started:
        client.__exit__(None, None, None)
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()


def _chat(client, **extra):
    body = {"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "max_tokens": 60, **extra}
    return client.post("/v1/chat/completions", json=body)


@pytest.mark.parametrize(
    ("arch", "names"),
    [
        (None, ("glm45", "glm47", "glm")),  # GLM-5.3-Flash: no family
        ("SomeOtherForCausalLM", ("glm45", "glm47", "glm")),
        (GLM, ("glm45", "glm47", "glm")),
        (QWEN, ("qwen3", "qwen3_coder", "qwen")),
        ("Qwen3_5ForCausalLM", ("qwen3", "qwen3_coder", "qwen")),
        (DEEPSEEK, ("deepseek_v41", "deepseek_v41", "deepseek")),
        (ERGO, ("ergo", "ergo", "ergo")),
    ],
)
def test_the_family_names_its_parsers_and_default_served_name(arch, names):
    assert serving_names(arch) == names


def test_importing_the_serve_layer_loads_no_family_module():
    import subprocess
    import sys

    code = (
        "import sys, trnrt.serve.api, trnrt.serve.native, trnrt.serve.parsers;"
        "bad = [m for m in sys.modules if m.startswith('trnrt.models.') and m.rsplit('.', 1)[-1] in "
        "('qwen3_5', 'glm_moe_dsa', 'deepseek_v41', 'ergo')];"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True, cwd=Path(__file__).parent.parent)


@pytest.mark.parametrize(
    ("arch", "reasoning", "tools"),
    [
        (None, "glm45", "glm47"),
        (GLM, "glm45", "glm47"),
        (QWEN, "qwen3", "qwen3_coder"),
        (DEEPSEEK, "deepseek_v41", "deepseek_v41"),
        (ERGO, "ergo", "ergo"),
    ],
)
def test_model_info_reports_the_familys_parsers(serve, arch, reasoning, tools):
    client, _ = serve(arch)
    for path in ("/model_info", "/get_model_info"):
        info = client.get(path).json()
        assert (info["reasoning_parser"], info["tool_call_parser"]) == (reasoning, tools)


@pytest.mark.parametrize("arch", [QWEN, GLM, DEEPSEEK, ERGO])
def test_a_thinking_turn_with_a_call_is_parsed_by_the_familys_parsers(serve, arch):
    client, _ = serve(arch, TURNS[arch])
    msg = _chat(client).json()["choices"][0]["message"]
    assert msg["reasoning_content"] == "Need the weather."
    assert msg["content"] == CONTENT[arch]
    (call,) = msg["tool_calls"]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris", "days": 3}
    assert _chat(client).json()["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("arch", [QWEN, GLM, DEEPSEEK, ERGO])
def test_a_streamed_turn_matches_the_full_parse(serve, arch):
    client, _ = serve(arch, TURNS[arch])
    full = _chat(client).json()["choices"][0]["message"]
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "max_tokens": 60, "stream": True},
    ) as r:
        events = [json.loads(ln[6:]) for ln in r.iter_lines() if ln.startswith("data: ") and ln != "data: [DONE]"]
    deltas = [c["delta"] for e in events for c in e["choices"]]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == full["reasoning_content"]
    assert "".join(d.get("content", "") for d in deltas).strip() == full["content"]
    args = "".join(c["function"]["arguments"] for d in deltas for c in d.get("tool_calls", []))
    assert json.loads(args) == json.loads(full["tool_calls"][0]["function"]["arguments"])


def test_qwen_with_thinking_off_starts_in_the_answer(serve):
    pieces = [
        "Paris is ",
        "sunny.",
        "\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ]
    client, eng = serve(QWEN, pieces)
    msg = _chat(client, chat_template_kwargs={"enable_thinking": False}).json()["choices"][0]["message"]
    assert "reasoning_content" not in msg and msg["content"] == "Paris is sunny."
    assert msg["tool_calls"][0]["function"]["name"] == "get_weather"
    prompt = eng.tokenizer.decode(eng.added[-1].prompt_ids)
    assert prompt.endswith("<think></think>"), prompt


def test_ergo_opens_its_reasoning_block_in_the_prompt_and_closes_it_with_thinking_off(serve):
    """Ergo's template ends the prompt with `Assistant<ctrl0><ctrl1>` (the output starts inside the reasoning block), or
    with `<ctrl2>` after it when enable_thinking is false (the output is the answer). It reads no reasoning_effort: one is
    refused with a 400 that says so."""
    client, eng = serve(ERGO, TURNS[ERGO])
    assert _chat(client).json()["choices"][0]["message"]["reasoning_content"] == "Need the weather."
    assert eng.tokenizer.decode(eng.added[-1].prompt_ids).endswith(
        "<ctrl0><ctrl1>"
    )  # (the stand-in has no "Assistant")
    client, eng = serve(ERGO, ["Paris is ", "sunny."])
    msg = _chat(client, chat_template_kwargs={"enable_thinking": False}).json()["choices"][0]["message"]
    assert "reasoning_content" not in msg and msg["content"] == "Paris is sunny."
    assert eng.tokenizer.decode(eng.added[-1].prompt_ids).endswith("<ctrl1><ctrl2>")
    r = _chat(client, reasoning_effort="low")
    assert r.status_code == 400 and "does not use reasoning_effort" in r.json()["detail"]


def test_deepseek_chat_mode_starts_in_the_answer(serve):
    pieces = ["Paris is sunny.\n\n"]
    client, eng = serve(DEEPSEEK, pieces)
    msg = _chat(client, chat_template_kwargs={"thinking_mode": "chat"}).json()["choices"][0]["message"]
    assert "reasoning_content" not in msg and msg["content"] == "Paris is sunny.\n\n"  # kept as written
    assert eng.tokenizer.decode(eng.added[-1].prompt_ids).endswith("<｜Assistant｜></think>")
    # enable_thinking belongs in chat_template_kwargs: at the top level it is an unknown field, refused by name
    r = client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "enable_thinking": False}
    )
    assert r.status_code == 400 and "enable_thinking" in r.json()["detail"]


@pytest.mark.parametrize(
    ("arch", "accepted", "refused"),
    [
        (None, ["low", "high", "max"], ["medium", "xhigh", 50]),
        (GLM, ["low", "high", "max"], ["medium", "xhigh", 50]),
        (QWEN, ["xhigh", "medium", "low"], ["high", "max", 50, True]),
        (DEEPSEEK, ["low", "medium", "high", "max", 1, 50, 100], [0, 101, True, "xhigh", "minimal", 2.5]),
    ],
)
def test_reasoning_effort_is_checked_against_the_familys_template(serve, arch, accepted, refused):
    client, _ = serve(arch, TURNS.get(arch))
    for effort in accepted:
        assert _chat(client, reasoning_effort=effort).status_code == 200, effort
    for effort in refused:
        r = _chat(client, reasoning_effort=effort)
        assert r.status_code == 400 and "reasoning_effort must be" in r.json()["detail"], (effort, r.text)
    for effort in accepted[:1]:  # through chat_template_kwargs too
        assert _chat(client, chat_template_kwargs={"reasoning_effort": effort}).status_code == 200


def test_the_effort_reaches_each_familys_template(serve):
    for arch, effort, shown in (
        (QWEN, "low", "Reasoning effort is set to low"),
        (DEEPSEEK, 62, "Reasoning Effort: 62"),
        (DEEPSEEK, "max", "Reasoning Effort: 100"),
        (GLM, "low", "Reasoning Effort: Low"),
    ):
        client, eng = serve(arch, TURNS[arch], tags=[shown])  # the line, whole, so the prompt shows it
        assert _chat(client, reasoning_effort=effort).status_code == 200
        assert shown in eng.tokenizer.decode(eng.added[-1].prompt_ids), (arch, effort)


def test_tokenize_and_count_tokens_use_the_familys_template(serve):
    client, _ = serve(DEEPSEEK, TURNS[DEEPSEEK])
    r = client.post("/tokenize", json={"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "max"})
    assert r.status_code == 200, r.text
    bad = client.post("/tokenize", json={"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "xhigh"})
    assert bad.status_code == 400


# --- the default --served-model-name -------------------------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch):
    """`python -m trnrt engine` with the engine and the server faked: what name build_app is given."""
    import os

    import trnrt.__main__ as main
    import trnrt.engine.engine as engine_mod
    import trnrt.serve.api as api

    seen: dict = {}

    class FakeEngine:
        arch: str | None = None

        def __init__(self, cfg, scheduling=None):
            self.mcfg = type("M", (), {"architecture": type(self).arch})()

        def warmup(self):
            return {"seconds": 0.0, "graphs": 0}

    monkeypatch.setenv("TRNRT_DMA_HW", os.environ.get("TRNRT_DMA_HW", "0"))  # as tests/test_serve_cli.py binds it
    monkeypatch.setenv("NEURON_LIBTORCH_CACHE_ROOT", "/data/cache")
    monkeypatch.setattr(engine_mod, "LLMEngine", FakeEngine)
    monkeypatch.setattr(api, "serve", lambda *a, **k: None)
    monkeypatch.setattr(api, "build_app", lambda eng, model, **kw: seen.update(name=model))
    seen["run"] = lambda arch, *extra: (
        setattr(FakeEngine, "arch", arch),
        main.cmd_engine(["--model", "m", "--device", "cpu", "--tp", "1", *extra]),
    )[1]
    return seen


@pytest.mark.parametrize(
    ("arch", "extra", "name"),
    [
        (None, [], "glm"),
        (GLM, [], "glm"),
        (QWEN, [], "qwen"),
        (DEEPSEEK, [], "deepseek"),
        (ERGO, [], "ergo"),
        (QWEN, ["--served-model-name", "mine"], "mine"),
        (None, ["--served-model-name", "mine"], "mine"),
        (
            None,
            ["--served-model-name", ""],
            "",
        ),  # an explicit empty name is kept, as before the default followed families
    ],
)
def test_the_served_model_name_defaults_to_the_familys(cli, arch, extra, name):
    assert cli["run"](arch, *extra) == 0
    assert cli["name"] == name
