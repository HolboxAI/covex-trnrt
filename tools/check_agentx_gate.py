"""Validate PR AgentX Pareto results against the RunAnywhere TrnRT baseline and render PR summary markdown."""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Baseline (P90 tok/s/user, M tok/$) from docs/RESULTS.md:258-263 (25 Nov 2026 source run, $2.235/chip-hr).
BASELINE_TRNRT: dict[int, tuple[float, float]] = {
    1: (66.3, 2.08),
    4: (51.3, 3.60),
    8: (27.6, 5.43),
    16: (14.2, 6.21),
    24: (11.5, 8.13),
    32: (10.7, 8.01),
}
BASELINE_H200: dict[int, tuple[float, float]] = {
    1: (272.0, 1.20),
    4: (235.0, 1.90),
    8: (168.0, 3.34),
    12: (138.0, 4.12),
    16: (87.8, 5.69),
    24: (78.7, 9.38),
    32: (50.1, 9.87),
}

MIN_DURATION_S = 3500.0
MIN_GSM8K_EM = 0.970
MIN_PROBLEMS = 1319
WIN_TOK_USD_PCT = 3.0
WIN_P90_PCT = 5.0
MAX_REGRESS_TOK_USD_PCT = -2.0
MAX_REGRESS_P90_PCT = -5.0
COMMENT_MARKER = "<!-- covex-agentx-gate -->"


def traced_globs(root: Path = ROOT) -> list[str]:
    cfg = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    excludes = list(cfg["tool"]["ruff"]["format"]["exclude"])
    return [*excludes, "trnrt/__main__.py"]


def changed_traced_files(changed: list[str], root: Path = ROOT) -> list[str]:
    globs = traced_globs(root)
    return [f for f in changed if any(fnmatch.fnmatch(f, g) for g in globs)]


def evaluate_result_payload(
    payload: dict[str, object],
    *,
    baseline: dict[int, tuple[float, float]] | None = None,
) -> tuple[bool, list[str], list[dict[str, object]]]:
    """Validate one `benchmarks/results/<run>.json` payload against hard merge criteria."""
    ref = baseline if baseline is not None else BASELINE_TRNRT
    errors: list[str] = []

    pricing = payload.get("pricing")
    if pricing != "aws_capacity_block_2.235":
        errors.append(f"pricing must be 'aws_capacity_block_2.235' (got {pricing!r})")

    al_mode = payload.get("al_mode")
    if al_mode not in ("real", "synth_2.518506"):
        errors.append(f"al_mode must be 'real' or 'synth_2.518506' (got {al_mode!r})")

    acc = payload.get("accuracy")
    if not isinstance(acc, dict):
        errors.append("missing 'accuracy' object ({gsm8k_em, problems, needle_pass})")
    else:
        gsm8k = float(acc.get("gsm8k_em", 0.0))
        problems = int(acc.get("problems", 0))
        needle_ok = acc.get("needle_pass") is True
        if gsm8k < MIN_GSM8K_EM:
            errors.append(f"5-shot strict GSM8K {gsm8k:.4f} is below required {MIN_GSM8K_EM:.4f}")
        if problems < MIN_PROBLEMS:
            errors.append(f"GSM8K problem count {problems} is below full {MIN_PROBLEMS}")
        if not needle_ok:
            errors.append("accuracy.needle_pass must be true")

    raw_pts = payload.get("points")
    if not isinstance(raw_pts, list) or not raw_pts:
        errors.append("missing non-empty 'points' list")
        return False, errors, []

    rows: list[dict[str, object]] = []
    any_win = False
    seen_concs: set[int] = set()
    for entry in raw_pts:
        if not isinstance(entry, dict):
            errors.append(f"point entry is not an object: {entry!r}")
            continue
        c = int(entry.get("concurrency", 0))
        if c <= 0:
            errors.append(f"invalid concurrency in {entry!r}")
            continue
        if c in seen_concs:
            errors.append(f"duplicate concurrency c{c}")
            continue
        seen_concs.add(c)

        dur = float(entry.get("duration_s", 0.0))
        valid_sub = entry.get("valid_submission") is True
        p90 = float(entry.get("p90_tok_s", 0.0))
        tok_usd = float(entry.get("m_tok_per_dollar", 0.0))
        hit_pct = entry.get("cache_hit_pct")

        if dur < MIN_DURATION_S:
            errors.append(f"c{c}: duration_s={dur:.1f}s < {MIN_DURATION_S:.0f}s (canonical 1h run required)")
        if not valid_sub:
            errors.append(f"c{c}: valid_submission must be true")
        if p90 <= 0 or tok_usd <= 0:
            errors.append(f"c{c}: p90_tok_s and m_tok_per_dollar must be positive")
            continue

        base_pair = ref.get(c)
        d_p90: float | None = None
        d_tok: float | None = None
        if base_pair is not None:
            b_p90, b_tok = base_pair
            d_p90 = (p90 - b_p90) / b_p90 * 100.0
            d_tok = (tok_usd - b_tok) / b_tok * 100.0
            if d_tok < MAX_REGRESS_TOK_USD_PCT:
                errors.append(f"c{c}: M tok/$ regressed {d_tok:+.2f}% (limit {MAX_REGRESS_TOK_USD_PCT:+.1f}%)")
            if d_p90 < MAX_REGRESS_P90_PCT:
                errors.append(f"c{c}: P90 tok/s/user regressed {d_p90:+.2f}% (limit {MAX_REGRESS_P90_PCT:+.1f}%)")
            if d_tok >= WIN_TOK_USD_PCT or (d_p90 >= WIN_P90_PCT and d_tok >= 0.0):
                any_win = True

        rows.append(
            {
                "concurrency": c,
                "p90_tok_s": p90,
                "m_tok_per_dollar": tok_usd,
                "base_pair": base_pair,
                "h200_pair": BASELINE_H200.get(c),
                "delta_p90_pct": d_p90,
                "delta_tok_usd_pct": d_tok,
                "cache_hit_pct": float(hit_pct) if isinstance(hit_pct, int | float) else None,
            }
        )

    if not any_win:
        errors.append(
            f"curve does not beat baseline at any concurrency (need >= +{WIN_TOK_USD_PCT:.1f}% M tok/$ "
            f"or >= +{WIN_P90_PCT:.1f}% P90 tok/s/u at non-decreasing M tok/$)"
        )

    rows.sort(key=lambda r: int(str(r["concurrency"])))
    return len(errors) == 0, errors, rows


def format_markdown_report(
    *,
    passed: bool,
    errors: list[str],
    rows: list[dict[str, object]],
    result_rel: str,
    png_url: str | None,
    al_mode: str,
    gsm8k_em: float | None,
) -> str:
    status = "PASSED - Beats RunAnywhere Baseline" if passed else "REJECTED - Does Not Clear AgentX Pareto Gate"
    lines = [
        COMMENT_MARKER,
        f"### COVEX AgentX Pareto Gate: **{status}**",
        "",
        f"- Result file: `{result_rel}` (`al_mode={al_mode}`"
        + (f", 5-shot GSM8K `{gsm8k_em * 100:.2f}%`)" if gsm8k_em is not None else ")"),
    ]
    if png_url:
        lines.extend(["", f"![AgentX Pareto Curve]({png_url})"])
    if rows:
        lines.extend(
            [
                "",
                "| Users | Stock `main` (P90, M tok/$) | This PR (P90, M tok/$) | Delta M tok/$ | Delta P90 | H200 (P90, M tok/$) | Cache Hit |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for r in rows:
            c = r["concurrency"]
            bp = r["base_pair"]
            hp = r["h200_pair"]
            b_txt = f"{bp[0]:.1f}, {bp[1]:.2f}M" if isinstance(bp, tuple) else "-"
            h_txt = f"{hp[0]:.1f}, {hp[1]:.2f}M" if isinstance(hp, tuple) else "-"
            dt = f"{r['delta_tok_usd_pct']:+.2f}%" if isinstance(r["delta_tok_usd_pct"], float) else "-"
            dp = f"{r['delta_p90_pct']:+.2f}%" if isinstance(r["delta_p90_pct"], float) else "-"
            ch = f"{r['cache_hit_pct']:.1f}%" if isinstance(r["cache_hit_pct"], float) else "-"
            lines.append(
                f"| c{c} | {b_txt} | {r['p90_tok_s']:.1f}, {r['m_tok_per_dollar']:.2f}M | **{dt}** | {dp} | {h_txt} | {ch} |"
            )
    if errors:
        lines.extend(["", "**Gate failures:**"])
        lines.extend(f"- {e}" for e in errors)
    return "\n".join(lines) + "\n"


def _git_diff_files(base: str, head: str, root: Path) -> list[str]:
    out = subprocess.check_output(["git", "-C", str(root), "diff", "--name-only", f"{base}...{head}"], text=True)
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def _write_outputs(text: str, comment_out: Path | None, summary_path: str | None) -> None:
    if comment_out is not None:
        comment_out.parent.mkdir(parents=True, exist_ok=True)
        comment_out.write_text(text, encoding="utf-8")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--results", type=Path, default=None, help="Direct path to a result JSON (local check mode)")
    ap.add_argument("--base", default=None, help="Base commit SHA for PR diff mode")
    ap.add_argument("--head", default=None, help="Head commit SHA for PR diff mode")
    ap.add_argument("--labels", default="", help="Comma-separated PR labels")
    ap.add_argument("--head-ref", default="", help="PR head branch name")
    ap.add_argument("--pr-body", default="", help="PR description text")
    ap.add_argument("--repo", default="", help="GitHub owner/repo for raw PNG links")
    ap.add_argument("--plot-out", type=Path, default=None, help="Optional path to render overlay PNG")
    ap.add_argument("--comment-out", type=Path, default=None, help="Optional path to write PR comment markdown")
    ap.add_argument("--step-summary", default="", help="Optional GITHUB_STEP_SUMMARY file path")
    args = ap.parse_args(argv)

    label_set = {lbl.strip() for lbl in args.labels.split(",") if lbl.strip()}
    changed = _git_diff_files(args.base, args.head, ROOT) if (args.base and args.head) else []

    if "no-perf-change" in label_set or args.head_ref == "upstream-development":
        traced = changed_traced_files(changed, ROOT)
        if traced and "graph_equiv" not in args.pr_body:
            msg = (
                f"{COMMENT_MARKER}\n### COVEX AgentX Pareto Gate: **REJECTED**\n\n"
                "PR carries `no-perf-change` but modifies traced files without `graph_equiv.py` evidence in the PR body:\n"
                + "".join(f"- `{f}`\n" for f in traced)
            )
            _write_outputs(msg, args.comment_out, args.step_summary)
            print(msg, file=sys.stderr)
            return 1
        msg = f"{COMMENT_MARKER}\n### COVEX AgentX Pareto Gate: **Exempt (`no-perf-change`)**\n"
        _write_outputs(msg, args.comment_out, args.step_summary)
        print("Exempt (no-perf-change or upstream-development).")
        return 0

    if args.results is not None:
        json_paths = [args.results]
    else:
        rels = [f for f in changed if f.startswith("benchmarks/results/") and f.endswith(".json")]
        json_paths = [ROOT / f for f in rels if (ROOT / f).is_file()]

    if not json_paths:
        msg = (
            f"{COMMENT_MARKER}\n### COVEX AgentX Pareto Gate: **REJECTED - Missing Benchmark Results**\n\n"
            "Runtime PRs to `main` must commit `benchmarks/results/<YYYY-MM-DD>-<slug>.json` and `.png` proving a win "
            "over the RunAnywhere AgentX curve (or carry the `no-perf-change` label; see `CONTRIBUTING-COVEX.md`).\n"
        )
        _write_outputs(msg, args.comment_out, args.step_summary)
        print(msg, file=sys.stderr)
        return 1

    target = json_paths[-1]
    rel_json = str(target.resolve().relative_to(ROOT)) if target.resolve().is_relative_to(ROOT) else str(target)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{target}: expected a JSON object")

    passed, errors, rows = evaluate_result_payload(payload)
    companion_png = target.with_suffix(".png")
    png_url: str | None = None
    if not companion_png.is_file():
        errors.append(
            f"missing rendered plot `{companion_png.name}` - run "
            f"`python tools/plot_agentx_curve.py --results {rel_json} --out {rel_json.removesuffix('.json')}.png`"
        )
        passed = False
    elif args.repo and args.head and companion_png.resolve().is_relative_to(ROOT):
        rel_png = companion_png.resolve().relative_to(ROOT).as_posix()
        png_url = f"https://raw.githubusercontent.com/{args.repo}/{args.head}/{rel_png}"

    if args.plot_out is not None and rows:
        if str(ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools"))
        import plot_agentx_curve

        pts = [(float(str(r["p90_tok_s"])), float(str(r["m_tok_per_dollar"])), f"c{r['concurrency']}") for r in rows]
        plot_agentx_curve.render_agentx_plot(
            pts,
            label=str(payload.get("label", "COVEX PR (Trn2)")),
            out_path=args.plot_out,
        )

    acc_obj = payload.get("accuracy")
    gsm8k_val = float(acc_obj["gsm8k_em"]) if isinstance(acc_obj, dict) and "gsm8k_em" in acc_obj else None
    report = format_markdown_report(
        passed=passed,
        errors=errors,
        rows=rows,
        result_rel=rel_json,
        png_url=png_url,
        al_mode=str(payload.get("al_mode", "unknown")),
        gsm8k_em=gsm8k_val,
    )
    _write_outputs(report, args.comment_out, args.step_summary)
    print(report)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
