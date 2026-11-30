"""Plot InferenceX AgentX Pareto curves for GLM-5.3-Flash against RunAnywhere TrnRT, H200, and H100 baselines."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

# Published 25 Nov 2026 baselines from docs/RESULTS.md:258-263 (8 accelerators/engine, AWS Capacity Block list prices).
H200_AGENTX: tuple[tuple[float, float, str], ...] = (
    (272.0, 1.20, "c1"),
    (235.0, 1.90, "c4"),
    (168.0, 3.34, "c8"),
    (138.0, 4.12, "c12"),
    (87.8, 5.69, "c16"),
    (78.7, 9.38, "c24"),
    (50.1, 9.87, "c32"),
)
H100_AGENTX: tuple[tuple[float, float, str], ...] = (
    (243.0, 1.30, "c1"),
    (187.0, 1.92, "c4"),
    (123.0, 2.69, "c8"),
    (25.3, 1.60, "c16"),
    (18.3, 1.57, "c24"),
    (14.6, 1.62, "c32"),
)
TRNRT_AGENTX: tuple[tuple[float, float, str], ...] = (
    (66.3, 2.08, "c1"),
    (51.3, 3.60, "c4"),
    (27.6, 5.43, "c8"),
    (14.2, 6.21, "c16"),
    (11.5, 8.13, "c24"),
    (10.7, 8.01, "c32"),
)


def _extract_point(item: dict[str, object]) -> tuple[float, float, str]:
    c_raw = item.get("concurrency")
    if not isinstance(c_raw, int | float | str):
        raise ValueError(f"missing concurrency in {item!r}")
    c = int(c_raw)
    if "p90_tok_s" in item and "m_tok_per_dollar" in item:
        p90 = float(str(item["p90_tok_s"]))
        tok_usd = float(str(item["m_tok_per_dollar"]))
        return (p90, tok_usd, f"c{c}")
    score = item.get("score")
    if isinstance(score, dict):
        p90 = float(score["p90_interactivity_tok_s_per_user"])
        by_price = score.get("total_tokens_per_usd_millions", {})
        if not isinstance(by_price, dict) or "aws_capacity_block" not in by_price:
            raise ValueError(f"record score lacks aws_capacity_block tokens/$ in {item!r}")
        return (p90, float(by_price["aws_capacity_block"]), f"c{c}")
    raise ValueError(f"unsupported point payload: {item!r}")


def load_measured_points(paths: list[Path]) -> list[tuple[float, float, str]]:
    """Load `(p90_tok_s, m_tok_per_dollar, 'cN')` tuples from suite or `benchmarks/record.py` JSON files."""
    pts: list[tuple[float, float, str]] = []
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict) and isinstance(raw.get("points"), list):
            items = raw["points"]
        elif isinstance(raw, dict):
            items = [raw]
        else:
            raise ValueError(f"{path}: expected JSON object or list")
        pts.extend(_extract_point(item) for item in items if isinstance(item, dict))
    pts.sort(key=lambda t: t[0], reverse=True)
    return pts


def render_agentx_plot(
    covex_pts: list[tuple[float, float, str]],
    *,
    label: str,
    out_path: Path,
    also_copy: Path | None = None,
) -> Path:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    bg, panel, grid, text, muted = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": panel,
            "axes.edgecolor": grid,
            "axes.labelcolor": text,
            "text.color": text,
            "xtick.color": muted,
            "ytick.color": muted,
            "grid.color": grid,
            "grid.alpha": 0.45,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.suptitle(
        "InferenceX AgentX Pareto Curve - GLM-5.3-Flash (8 Accelerators, AWS Capacity Block $)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    def _draw(
        ax: Any,
        pts: list[tuple[float, float, str]] | tuple[tuple[float, float, str], ...],
        color: str,
        lbl: str,
        marker: str,
        lw: float = 2.2,
    ) -> None:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle="-", marker=marker, lw=lw, color=color, label=lbl)
        for x, y, tag in pts:
            ax.annotate(
                tag,
                (x, y),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8,
                color=color,
                fontweight="bold",
            )

    _draw(ax1, H200_AGENTX, "#58a6ff", "H200 (EAGLE k=5) [Measured]", "s")
    _draw(ax1, H100_AGENTX, "#a371f7", "H100 [Measured]", "^", lw=1.8)
    _draw(ax1, TRNRT_AGENTX, "#f85149", "RunAnywhere TrnRT [Baseline]", "o")
    if covex_pts:
        _draw(ax1, covex_pts, "#3fb950", label, "*", lw=2.5)
    ax1.set_title("Full Frontier (0-290 tok/s/user)")
    ax1.set_xlabel("P90 Interactivity (tok/s/user)  ->  RIGHT = FASTER")
    ax1.set_ylabel("Total Tokens per $ (Millions, Capacity Block)")
    ax1.set_xlim(0, 290)
    ax1.set_ylim(0, 16.5)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.3, facecolor=bg, edgecolor=grid)

    _draw(ax2, [p for p in H200_AGENTX if p[0] <= 105], "#58a6ff", "H200", "s")
    _draw(ax2, [p for p in H100_AGENTX if p[0] <= 105], "#a371f7", "H100", "^", lw=1.8)
    _draw(ax2, TRNRT_AGENTX, "#f85149", "RunAnywhere TrnRT [Baseline]", "o")
    if covex_pts:
        _draw(ax2, covex_pts, "#3fb950", label, "*", lw=2.5)
    ax2.set_title("Zoomed Trn2 vs. H200 Battleground (0-105 tok/s/user)")
    ax2.set_xlabel("P90 Interactivity (tok/s/user)  ->  RIGHT = FASTER")
    ax2.set_ylabel("Total Tokens per $ (Millions)")
    ax2.set_xlim(0, 105)
    ax2.set_ylim(0, 16.5)
    ax2.grid(True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.87, wspace=0.22)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    if also_copy is not None:
        also_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_path, also_copy)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--results", type=Path, nargs="+", default=None, help="Measured AgentX JSON file(s)")
    parser.add_argument("--baseline-only", action="store_true", help="Render only published baseline curves")
    parser.add_argument("--label", default="COVEX Measured (Trn2)", help="Legend label for measured COVEX curve")
    parser.add_argument("--out", type=Path, default=Path("reports/agentx_measured_curve.png"))
    parser.add_argument("--also-copy", dest="also_copy", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.results is not None:
        pts = load_measured_points(args.results)
    elif args.baseline_only:
        pts = []
    else:
        raise SystemExit("pass --results <json...> (or --baseline-only)")

    render_agentx_plot(pts, label=args.label, out_path=args.out, also_copy=args.also_copy)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
