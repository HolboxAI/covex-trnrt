"""tools/ergo_chat.py, the Amazon Ergo example, run end to end on the CPU so it keeps working: a reduced MXFP4 Ergo
checkpoint (tests/ergo_util.py's TINY, its vocabulary widened to the stand-in tokenizer's) with the stand-in tokenizer of
tests/test_ergo_tokenizer.py and the release's chat template; two requests decoded together through the real engine,
dispatch and loader, the output split by the `ergo` parsers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from tests import ergo_util as U
from tests.test_ergo_tokenizer import TEMPLATE, _tokenizer_json

TOOL = Path(__file__).parents[1] / "tools" / "ergo_chat.py"


def _tool():
    spec = importlib.util.spec_from_file_location("ergo_chat", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_example_answers_requests_decoded_together(tmp_path, capsys):
    c = U.config(vocab_size=576)  # the stand-in tokenizer's ids reach 568
    path = Path(U.save(str(tmp_path / "ergo"), c, U.checkpoint(c, seed=5), quant="mxfp4"))
    _tokenizer_json(path)
    (path / "chat_template.jinja").write_bytes(TEMPLATE.read_bytes())
    out = tmp_path / "out.json"
    args = ["is the", "--model", str(path), "--users", "2", "--max-new", "4", "--max-len", "4096", "--page-size", "16"]
    args += ["--kv-gb", "0.01", "--tp", "1", "--device", "cpu", "--dtype", "float32", "--json", str(out)]

    rows = _tool().main(args)

    assert len(rows) == 2
    assert rows[0] == rows[1]  # the same prompt, greedy, decoded side by side
    assert rows[0]["prompt_tokens"] > 0 and 0 < rows[0]["output_tokens"] <= 4
    assert "2 requests" in capsys.readouterr().out
    assert len(json.loads(out.read_text())["rows"]) == 2
