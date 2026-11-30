#!/usr/bin/env python3
"""Plot SemiAnalysis AgentX Pareto curves with actual measured COVEX GLM-5.3-Flash results.

Reads published AgentX baselines (H200 EAGLE k=5, H100, RunAnywhere TrnRT v0.2.0 from docs/RESULTS.md:242-254)
and overlays actual measured runs from `--results` JSON (or `--demo` synthetic demo curve for local test).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

# Exact measured baselines from docs/RESULTS.md:242-254 (8 accelerators/engine, AWS Capacity Block basis).
H200_AGENTX = [(272, 1.20, "c1"), (235, 1.90, "c4"), (168, 3.34, "c8"), (138, 4.12, "c12"), (87.8, 5.69, "c16"), (78.7, 9.38, "c24"), (50.1, 9.87, "c32")]
H100_AGENTX = [(243, 1.30, "c1"), (187, 1.92, "c4"), (123, 2.69, "c8"), (25.3, 1.60, "c16"), (14.6, 1.62, "c32")]
TRNRT_AGENTX = [(62.2, 1.97, "c1"), (41.8, 3.33, "c4"), (25.8, 5.39, "c8"), (17.1, 5.50, "c12"), (14.2, 6.10, "c16"), (11.4, 8.10, "c24"), (10.7, 8.01, "c32")]


def load_measured_points(path: Path) -> list[tuple[float, float, str]]:
    """Parse list or dict of `{concurrency, p90_tok_s, m_tok_per_dollar}` points from `--results`."""
    raw = json.loads(path.read_text())
    items = raw if isinstance(raw, list) else raw.get("points", [raw])
    pts = []
    for item in items:
        c = item.get("concurrency", "?")
        x = float(item["p90_tok_s"])
        y = float(item["m_tok_per_dollar"])
        pts.append((x, y, f"c{c}"))
    pts.sort(key=lambda t: t[0], reverse=True)
    return pts


def render_agentx_plot(
    covex_pts: list[tuple[float, float, str]],
    *,
    label: str,
    out_path: Path,
    also_copy: Path | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, PANEL, GRID, TEXT, MUTED = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.alpha": 0.45,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.suptitle(
        "SemiAnalysis AgentX Pareto Curve — GLM-5.3-Flash (8 Accelerators, AWS Capacity Block $)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    def _draw(ax, pts, color, lbl, marker, ls="-", lw=2.2):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle=ls, marker=marker, lw=lw, color=color, label=lbl)
        for x, y, tag in pts:
            ax.annotate(tag, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8, color=color, fontweight="bold")

    _draw(ax1, H200_AGENTX, "#58a6ff", "H200 (EAGLE k=5) [Measured]", "s")
    _draw(ax1, H100_AGENTX, "#a371f7", "H100 [Measured]", "^", lw=1.8)
    _draw(ax1, TRNRT_AGENTX, "#f85149", "RunAnywhere TrnRT v0.2.0 [Measured]", "o")
    if covex_pts:
        _draw(ax1, covex_pts, "#3fb950", label, "*", lw=2.5)
    ax1.set_title("Full Frontier (0–290 tok/s/user)")
    ax1.set_xlabel("P90 Interactivity (tok/s/user)  →  RIGHT = FASTER")
    ax1.set_ylabel("Total Tokens per $ (Millions, Capacity Block)")
    ax1.set_xlim(0, 290)
    ax1.set_ylim(0, 16.5)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.3, facecolor=BG, edgecolor=GRID)

    _draw(ax2, [p for p in H200_AGENTX if p[0] <= 105], "#58a6ff", "H200", "s")
    _draw(ax2, [p for p in H100_AGENTX if p[0] <= 105], "#a371f7", "H100", "^", lw=1.8)
    _draw(ax2, TRNRT_AGENTX, "#f85149", "RunAnywhere TrnRT v0.2.0", "o")
    if covex_pts:
        _draw(ax2, covex_pts, "#3fb950", label, "*", lw=2.5)
    ax2.set_title("Zoomed Trn2 vs. H200 Battleground (0–105 tok/s/user)")
    ax2.set_xlabel("P90 Interactivity (tok/s/user)  →  RIGHT = FASTER")
    ax2.set_ylabel("Total Tokens per $ (Millions)")
    ax2.set_xlim(0, 105)
    ax2.set_ylim(0, 16.5)
    ax2.grid(True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.87, wspace=0.22)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    if also_copy is not None:
        also_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_path, also_copy)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--results", type=Path, default=None, help="JSON file of measured AgentX points")
    parser.add_argument("--label", default="COVEX Measured (Trn2)", help="Legend label for measured COVEX line")
    parser.add_argument("--out", type=Path, default=Path("reports/agentx_measured_curve.png"))
    parser.add_argument("--also-copy", dest="also_copy", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Render dry-run smoke test without --results")
    args = parser.parse_args()

    if args.results is not None:
        pts = load_measured_points(args.results)
        lbl = args.label
    elif args.demo:
        pts = [(62.2, 1.97, "c1"), (25.8, 5.39, "c8"), (14.2, 6.10, "c16"), (10.7, 8.01, "c32")]
        lbl = "DEMO ONLY (RunAnywhere echo)"
    else:
        raise SystemExit("pass --results <json> (or --demo for local smoke test)")

    render_agentx_plot(pts, label=lbl, out_path=args.out, also_copy=args.also_copy)
    print(f"WROTE {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
