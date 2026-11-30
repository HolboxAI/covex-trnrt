"""Unit tests for the COVEX AgentX Pareto PR gate and curve result loader."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gate = _load_tool("check_agentx_gate")
plotter = _load_tool("plot_agentx_curve")


def _valid_payload(
    *, tok_usd_c24: float = 9.20, p90_c24: float = 13.0, duration_s: float = 3600.0, gsm8k: float = 0.9742
) -> dict:
    return {
        "label": "COVEX test",
        "commit": "0b018e4cd0651199f145ffb341e5e2640f46ba2d",
        "pricing": "aws_capacity_block_2.235",
        "al_mode": "real",
        "accuracy": {"gsm8k_em": gsm8k, "problems": 1319, "needle_pass": True},
        "points": [
            {
                "concurrency": 24,
                "p90_tok_s": p90_c24,
                "m_tok_per_dollar": tok_usd_c24,
                "duration_s": duration_s,
                "valid_submission": True,
                "cache_hit_pct": 94.8,
            }
        ],
    }


def test_gate_passes_valid_win_and_formats_report(tmp_path: Path) -> None:
    ok, errors, rows = gate.evaluate_result_payload(_valid_payload(tok_usd_c24=9.20, p90_c24=13.0))
    assert ok is True and errors == []
    assert len(rows) == 1 and rows[0]["delta_tok_usd_pct"] == pytest.approx((9.20 - 8.13) / 8.13 * 100.0)

    res_json = tmp_path / "2026-11-30-win.json"
    res_png = tmp_path / "2026-11-30-win.png"
    comment_md = tmp_path / "comment.md"
    res_json.write_text(json.dumps(_valid_payload()), encoding="utf-8")
    res_png.write_bytes(b"png")
    rc = gate.main(["--results", str(res_json), "--comment-out", str(comment_md)])
    assert rc == 0
    body = comment_md.read_text(encoding="utf-8")
    assert "PASSED" in body and "<!-- covex-agentx-gate -->" in body


def test_gate_rejects_below_baseline_short_run_and_low_gsm8k() -> None:
    # Flat result (+0.5% over c24 8.13M baseline, below the +3.0% win bar).
    ok_flat, err_flat, _ = gate.evaluate_result_payload(_valid_payload(tok_usd_c24=8.17, p90_c24=11.5))
    assert ok_flat is False and any("does not beat baseline" in e for e in err_flat)

    # Regression on c24 tokens per dollar beyond the 2% tolerance.
    ok_reg, err_reg, _ = gate.evaluate_result_payload(_valid_payload(tok_usd_c24=7.50, p90_c24=11.5))
    assert ok_reg is False and any("regressed" in e for e in err_reg)

    # Short smoke run below the 3500s canonical duration requirement.
    ok_short, err_short, _ = gate.evaluate_result_payload(_valid_payload(duration_s=300.0))
    assert ok_short is False and any("duration_s" in e for e in err_short)

    # Accuracy below the 97.0% 5-shot strict GSM8K bar.
    ok_acc, err_acc, _ = gate.evaluate_result_payload(_valid_payload(gsm8k=0.955))
    assert ok_acc is False and any("GSM8K" in e for e in err_acc)


def test_gate_exempts_no_perf_change_unless_traced_without_evidence(tmp_path: Path) -> None:
    comment_md = tmp_path / "c.md"
    assert gate.main(["--labels", "docs,no-perf-change", "--comment-out", str(comment_md)]) == 0
    assert "Exempt" in comment_md.read_text(encoding="utf-8")
    assert gate.changed_traced_files(["README.md", "trnrt/kernels/moe_ep_fp8.py"]) == ["trnrt/kernels/moe_ep_fp8.py"]


def test_plotter_loads_suite_and_record_jsons(tmp_path: Path) -> None:
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps(_valid_payload(tok_usd_c24=10.5, p90_c24=16.0)), encoding="utf-8")
    rec = tmp_path / "rec.json"
    rec.write_text(
        json.dumps(
            {
                "concurrency": 16,
                "score": {
                    "p90_interactivity_tok_s_per_user": 22.4,
                    "total_tokens_per_usd_millions": {"aws_capacity_block": 9.8},
                },
            }
        ),
        encoding="utf-8",
    )
    pts = plotter.load_measured_points([suite, rec])
    assert pts == [(22.4, 9.8, "c16"), (16.0, 10.5, "c24")]
