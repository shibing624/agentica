"""Draw the head-to-head chart the README and the docs embed.

The numbers are read from the published runs' own ``summary.json`` rather than
typed in, because the chart and the tables beside it have drifted before: a
rerun updates the table and leaves the picture claiming last week's result.
Point ``--results`` at a different directory to plot other runs.

The chart is deliberately English-only, and the font is pinned to DejaVu Sans
(matplotlib ships it) so the same file comes out of a laptop and out of CI.

    python evaluation/code_benchmark/plot_pk.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AGENTICA = "#2563eb"
CLAUDE_CODE = "#d97706"
CODEX = "#94a3b8"
INK = "#0f172a"
MUTED = "#64748b"
RULE = "#e2e8f0"

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results"
DEFAULT_AGENTIF_SUMMARY = (
    HERE.parent / "agent_benchmark" / "results" / "ds-v4-flash-full104" / "summary_full104.json"
)
DEFAULT_OUT = HERE.parents[1] / "docs" / "assets" / "benchmark-agentica-vs-codex.png"

# Published coding / data-analysis runs. Keep in sync with docs/guides/benchmark.md.
SUITES = [
    (
        "Coding — Aider Polyglot, 34 tasks",
        "20260819-195326-polyglot",
        "20260817-215956-polyglot",
    ),
    (
        "Data analysis — InfiAgent-DABench, 257 tasks",
        "20260820-153724-dabench",
        "20260820-134628-dabench",
    ),
]

# JIT-Agent (arXiv:2608.25593) Table 3 published baselines on AgentIF-OneDay (104 tasks, DS-V4-Flash).
AGENTIF_BASELINES = {
    "Claude Code": {"score": 66.9, "cost_usd": 0.114, "tokens_k": 808.0},
    "OpenAI Codex": {"score": 58.5, "cost_usd": 0.123, "tokens_k": 870.0},
}


@dataclass(frozen=True)
class Metric:
    """One column: what to read, how to label it, and which way is better."""

    header: str
    field: str
    fmt: str  # "pct" | "secs" | "millions"


METRICS = [
    Metric("Accuracy · higher is better", "accuracy", "pct"),
    Metric("Wall-clock · lower is better", "sum_wall_clock_s", "secs"),
    Metric("Input tokens · lower is better", "sum_input_tokens", "millions"),
]

AGENTIF_METRICS = [
    ("Score · higher is better", "score", "score"),
    ("Cost / task · lower is better", "cost_usd", "usd"),
    ("Avg tokens / task · lower is better", "tokens_k", "k"),
]


def load(results: Path, run_id: str) -> dict:
    path = results / run_id / "summary.json"
    if not path.exists():
        raise SystemExit(f"missing {path} — pass --results if the runs live elsewhere")
    return json.loads(path.read_text())


def load_agentif(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path} — pass --agentif-summary if the run lives elsewhere")
    data = json.loads(path.read_text())
    rollout = data["rollout_metrics"]
    judge = data["judge_summary"]
    return {
        "score": float(judge["overall_score"]),
        "cost_usd": float(rollout["avg_cost_usd"]),
        "tokens_k": float(rollout["avg_total_tokens_k"]),
        "cache_hit_pct": float(rollout["cache_hit_rate"]) * 100.0,
        "n_tasks": int(rollout["count"]),
    }


def value(summary: dict, metric: Metric) -> float:
    """`accuracy` sits at the top level, the `sum_*` totals under `metrics`."""
    for scope in (summary.get("metrics", {}), summary):
        if metric.field in scope:
            return float(scope[metric.field])
    raise SystemExit(f"{metric.field} is in neither the summary nor its metrics block")


def label(v: float, fmt: str) -> str:
    if fmt == "pct":
        return f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"
    if fmt == "secs":
        return f"{v:,.0f} s"
    if fmt == "millions":
        return f"{v / 1e6:.2f}M"
    if fmt == "score":
        return f"{v:.1f}"
    if fmt == "usd":
        return f"${v:.3f}"
    if fmt == "k":
        return f"{v:,.0f}K"
    return f"{v:.2f}"


def _style_axis(ax) -> None:
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)


def draw(results: Path, agentif_summary: Path, out: Path) -> Path:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    code_rows = []
    for title, ours, theirs in SUITES:
        code_rows.append((title, load(results, ours), load(results, theirs)))

    agentif_ours = load_agentif(agentif_summary)

    fig = plt.figure(figsize=(12.4, 8.1), dpi=180)
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(
        3, 3,
        height_ratios=[1.0, 1.0, 1.45],
        left=0.135, right=0.975, top=0.815, bottom=0.135,
        hspace=0.78, wspace=0.34,
    )

    # Rows 0 & 1: Coding & Data analysis (Agentica vs OpenAI Codex)
    for r, (title, ours, theirs) in enumerate(code_rows):
        axes = []
        for c, metric in enumerate(METRICS):
            ax = fig.add_subplot(grid[r, c])
            axes.append(ax)
            vals = [value(ours, metric), value(theirs, metric)]
            ax.barh([1, 0], vals, height=0.60, color=[AGENTICA, CODEX], zorder=3)
            for y, v in zip((1, 0), vals):
                ax.text(
                    v + max(vals) * 0.035, y, label(v, metric.fmt),
                    va="center", ha="left", fontsize=10.5, color=INK, zorder=4,
                )
            ax.set_xlim(0, max(vals) * 1.32)
            ax.set_ylim(-0.55, 1.55)
            ax.set_yticks([1, 0])
            ax.set_yticklabels(["Agentica", "OpenAI Codex"] if c == 0 else ["", ""],
                               fontsize=10.5, color=INK)
            _style_axis(ax)

        top = max(ax.get_position().y1 for ax in axes)
        fig.text(0.018, top + 0.034, title, fontsize=12, fontweight="bold", color=INK)
        fig.add_artist(plt.Line2D(
            [0.018, 0.975], [top + 0.023, top + 0.023],
            color=RULE, linewidth=1, transform=fig.transFigure,
        ))

        if r == 0:
            for ax, metric in zip(axes, METRICS):
                box = ax.get_position()
                fig.text(
                    (box.x0 + box.x1) / 2, top + 0.072, metric.header,
                    fontsize=10.5, color=MUTED, ha="center",
                )

    # Row 2: Agent benchmark — AgentIF-OneDay (Agentica vs Claude Code vs OpenAI Codex)
    agent_axes = []
    entries = [
        ("Agentica", AGENTICA, agentif_ours),
        ("Claude Code", CLAUDE_CODE, AGENTIF_BASELINES["Claude Code"]),
        ("OpenAI Codex", CODEX, AGENTIF_BASELINES["OpenAI Codex"]),
    ]
    ys = [2, 1, 0]
    for c, (col_header, field, fmt) in enumerate(AGENTIF_METRICS):
        ax = fig.add_subplot(grid[2, c])
        agent_axes.append(ax)
        vals = [row[field] for _, _, row in entries]
        colors = [color for _, color, _ in entries]
        ax.barh(ys, vals, height=0.60, color=colors, zorder=3)
        for y, v in zip(ys, vals):
            ax.text(
                v + max(vals) * 0.035, y, label(v, fmt),
                va="center", ha="left", fontsize=10.5, color=INK, zorder=4,
            )
        ax.set_xlim(0, max(vals) * 1.32)
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([name for name, _, _ in entries] if c == 0 else ["", "", ""],
                           fontsize=10.5, color=INK)
        _style_axis(ax)

    top_agent = max(ax.get_position().y1 for ax in agent_axes)
    fig.text(
        0.018, top_agent + 0.060,
        f"Agent — AgentIF-OneDay, {agentif_ours['n_tasks']} tasks",
        fontsize=12, fontweight="bold", color=INK,
    )
    fig.add_artist(plt.Line2D(
        [0.018, 0.975], [top_agent + 0.049, top_agent + 0.049],
        color=RULE, linewidth=1, transform=fig.transFigure,
    ))
    for ax, (col_header, _, _) in zip(agent_axes, AGENTIF_METRICS):
        box = ax.get_position()
        fig.text(
            (box.x0 + box.x1) / 2, top_agent + 0.018, col_header,
            fontsize=10.5, color=MUTED, ha="center",
        )

    # Top header & 3-item legend
    fig.text(0.018, 0.952, "Agentica vs Claude Code & OpenAI Codex", fontsize=15,
             fontweight="bold", color=INK)
    fig.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=AGENTICA, label="Agentica"),
            plt.Rectangle((0, 0), 1, 1, color=CLAUDE_CODE, label="Claude Code"),
            plt.Rectangle((0, 0), 1, 1, color=CODEX, label="OpenAI Codex"),
        ],
        loc="upper right", bbox_to_anchor=(0.978, 0.985), frameon=False, ncol=3,
        fontsize=10.5, labelcolor=MUTED, handlelength=1.2, handleheight=1.1,
        columnspacing=1.4, handletextpad=0.55,
    )

    fig.text(
        0.018, 0.072,
        "Coding & Data analysis: deepseek-v4-flash-official (Responses API, reasoning=high) on full public suites "
        "(wall-clock and input tokens are suite sums).\n"
        f"Agent (AgentIF-OneDay, {agentif_ours['n_tasks']} tasks): deepseek-v4-flash (reasoning=high, "
        f"{agentif_ours['cache_hit_pct']:.1f}% cache hit, 0 crashes); Claude Code & Codex baselines from JIT-Agent (arXiv:2608.25593, Table 3).",
        fontsize=8.8, color=MUTED, va="top", linespacing=1.5,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--agentif-summary", type=Path, default=DEFAULT_AGENTIF_SUMMARY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    path = draw(args.results, args.agentif_summary, args.out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
