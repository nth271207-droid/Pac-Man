"""Generate PNG comparison charts and Markdown summary tables from benchmark CSVs."""

import csv
from collections import defaultdict
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
SEARCH_ORDER = ["BFS", "DFS", "UCS", "A*"]
AGENT_ORDER = ["Reflex", "Minimax", "Alpha-Beta", "Expectimax"]
AGENT_COLORS = {
    "Reflex": "#4e79a7",
    "Minimax": "#e15759",
    "Alpha-Beta": "#59a14f",
    "Expectimax": "#f28e2b",
}
SEARCH_COLORS = {
    "BFS": "#4e79a7",
    "DFS": "#e15759",
    "UCS": "#f28e2b",
    "A*": "#59a14f",
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _plot_search_comparison(search_rows: List[Dict[str, str]], out_path: Path) -> None:
    maps = list(dict.fromkeys(r["map"] for r in search_rows))
    lookup = {(r["map"], r["algorithm"]): r for r in search_rows}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    x_positions = list(range(len(maps)))
    width = 0.18

    for panel_idx, (metric_key, ylabel, title) in enumerate(
        [
            ("nodes_expanded", "Total Nodes Expanded", "Search: Nodes Expanded"),
            ("time_ms", "Execution Time (ms)", "Search: Total Decision Time (ms)"),
        ]
    ):
        ax = axes[panel_idx]
        for idx, algo in enumerate(SEARCH_ORDER):
            offsets = [x + (idx - 1.5) * width for x in x_positions]
            vals = [float(lookup[(m, algo)][metric_key]) for m in maps]
            bars = ax.bar(
                offsets, vals, width=width, label=algo, color=SEARCH_COLORS[algo]
            )
            for bar, v in zip(bars, vals):
                label = f"{int(v)}" if metric_key == "nodes_expanded" else f"{v:.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.02,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(maps, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Uninformed vs Informed Search Algorithms (BFS, DFS, UCS, A*)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _group_adversarial(
    adv_rows: List[Dict[str, str]],
) -> Dict[Tuple[str, str, str], Dict[str, float]]:
    buckets: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in adv_rows:
        buckets[(row["map"], row["ghost_type"], row["agent"])].append(row)

    stats: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for key, items in buckets.items():
        wins = [int(x["win"]) * 100.0 for x in items]
        scores = [float(x["score"]) for x in items]
        steps = [float(x["steps"]) for x in items]
        nodes = [float(x["avg_nodes_per_move"]) for x in items]
        times = [float(x["avg_time_ms"]) for x in items]
        stats[key] = {
            "n": float(len(items)),
            "win_rate": statistics.mean(wins),
            "score_mean": statistics.mean(scores),
            "score_std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
            "steps_mean": statistics.mean(steps),
            "nodes_mean": statistics.mean(nodes),
            "time_mean": statistics.mean(times),
        }
    return stats


def _plot_winrate(
    stats: Dict[Tuple[str, str, str], Dict[str, float]],
    maps: List[str],
    ghosts: List[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(ghosts), figsize=(13, 5), dpi=150, sharey=True)
    if len(ghosts) == 1:
        axes = [axes]

    x_positions = list(range(len(maps)))
    width = 0.19

    for ax, ghost in zip(axes, ghosts):
        for idx, agent in enumerate(AGENT_ORDER):
            offsets = [x + (idx - 1.5) * width for x in x_positions]
            vals = [stats[(m, ghost, agent)]["win_rate"] for m in maps]
            bars = ax.bar(
                offsets, vals, width=width, label=agent, color=AGENT_COLORS[agent]
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.5,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(maps, fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_title(f"vs {ghost}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Win Rate (%)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Adversarial Agents Win Rate (%) by Map and Ghost Type",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_scores(
    stats: Dict[Tuple[str, str, str], Dict[str, float]],
    maps: List[str],
    ghosts: List[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(ghosts), figsize=(13, 5), dpi=150, sharey=True)
    if len(ghosts) == 1:
        axes = [axes]

    x_positions = list(range(len(maps)))
    width = 0.19

    for ax, ghost in zip(axes, ghosts):
        for idx, agent in enumerate(AGENT_ORDER):
            offsets = [x + (idx - 1.5) * width for x in x_positions]
            means = [stats[(m, ghost, agent)]["score_mean"] for m in maps]
            stds = [stats[(m, ghost, agent)]["score_std"] for m in maps]
            bars = ax.bar(
                offsets,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=agent,
                color=AGENT_COLORS[agent],
                error_kw={"elinewidth": 1.0},
            )
            for bar, mean_v in zip(bars, means):
                y_pos = mean_v + (25 if mean_v >= 0 else -55)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos,
                    f"{mean_v:.0f}",
                    ha="center",
                    va="bottom" if mean_v >= 0 else "top",
                    fontsize=7,
                )
        ax.axhline(0, color="#444444", linewidth=0.8)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(maps, fontsize=9)
        ax.set_title(f"vs {ghost}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean Score (± Std Dev)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Adversarial Agents Average Score (± Std) by Map and Ghost Type",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pruning_comparison(
    stats: Dict[Tuple[str, str, str], Dict[str, float]],
    maps: List[str],
    ghosts: List[str],
    out_path: Path,
) -> None:
    configs: List[Tuple[str, str]] = [(m, g) for m in maps for g in ghosts]
    labels = [f"{m.replace('_', ' ')}\n({g.replace('Ghost', '')})" for m, g in configs]
    x_positions = list(range(len(configs)))
    width = 0.34

    mm_vals = [stats[(m, g, "Minimax")]["nodes_mean"] for m, g in configs]
    ab_vals = [stats[(m, g, "Alpha-Beta")]["nodes_mean"] for m, g in configs]

    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    bars_mm = ax.bar(
        [x - width / 2 for x in x_positions],
        mm_vals,
        width=width,
        label="Minimax",
        color=AGENT_COLORS["Minimax"],
    )
    bars_ab = ax.bar(
        [x + width / 2 for x in x_positions],
        ab_vals,
        width=width,
        label="Alpha-Beta",
        color=AGENT_COLORS["Alpha-Beta"],
    )

    for b_mm, v_mm, b_ab, v_ab in zip(bars_mm, mm_vals, bars_ab, ab_vals):
        ax.text(
            b_mm.get_x() + b_mm.get_width() / 2,
            v_mm + max(mm_vals) * 0.015,
            f"{v_mm:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        reduction = ((v_mm - v_ab) / v_mm * 100.0) if v_mm > 0 else 0.0
        ax.text(
            b_ab.get_x() + b_ab.get_width() / 2,
            v_ab + max(mm_vals) * 0.015,
            f"{v_ab:.1f}\n(-{reduction:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Avg Nodes Expanded per Move", fontsize=10)
    ax.set_title(
        "Minimax vs Alpha-Beta Pruning Efficiency (Avg Nodes / Move)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_summary_markdown(
    search_rows: List[Dict[str, str]],
    stats: Dict[Tuple[str, str, str], Dict[str, float]],
    maps: List[str],
    ghosts: List[str],
    out_path: Path,
) -> None:
    lines: List[str] = [
        "# Benchmark Summary Tables",
        "",
        "## 1. Search Algorithms (`BFS`, `DFS`, `UCS`, `A*`)",
        "",
        "| Map | Algorithm | Path Cost (Steps) | Nodes Expanded | Max Frontier | Time (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in search_rows:
        lines.append(
            f"| `{r['map']}` | {r['algorithm']} | {r['path_cost']} | "
            f"{r['nodes_expanded']} | {r['max_frontier']} | {float(r['time_ms']):.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Adversarial Agents (`Reflex`, `Minimax`, `Alpha-Beta`, `Expectimax`)",
            "",
            "> Note: Depth = 2 on 2-ghost maps (`03_medium_2ghosts`, `04_open_arena`); "
            "Depth = 1 on 4-ghost map (`05_classic_4ghosts`).",
            "",
            "| Map | Ghost Type | Agent | Seeds | Win Rate (%) | Score (Mean ± Std) | Avg Steps | Avg Nodes/Move | Avg Time (ms/move) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in maps:
        for g in ghosts:
            for a in AGENT_ORDER:
                s = stats[(m, g, a)]
                lines.append(
                    f"| `{m}` | {g} | {a} | {int(s['n'])} | "
                    f"{s['win_rate']:.1f}% | {s['score_mean']:.1f} ± {s['score_std']:.1f} | "
                    f"{s['steps_mean']:.1f} | {s['nodes_mean']:.1f} | {s['time_mean']:.3f} |"
                )

    lines.extend(
        [
            "",
            "## 3. Minimax vs Alpha-Beta Pruning Efficiency",
            "",
            "| Map | Ghost Type | Minimax Avg Nodes/Move | Alpha-Beta Avg Nodes/Move | Node Reduction (%) |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for m in maps:
        for g in ghosts:
            mm_n = stats[(m, g, "Minimax")]["nodes_mean"]
            ab_n = stats[(m, g, "Alpha-Beta")]["nodes_mean"]
            red = ((mm_n - ab_n) / mm_n * 100.0) if mm_n > 0 else 0.0
            lines.append(f"| `{m}` | {g} | {mm_n:.1f} | {ab_n:.1f} | {red:.1f}% |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    search_rows = _read_csv(RESULTS_DIR / "search_metrics.csv")
    adv_rows = _read_csv(RESULTS_DIR / "adversarial_metrics.csv")
    stats = _group_adversarial(adv_rows)

    maps = list(dict.fromkeys(r["map"] for r in adv_rows))
    ghosts = list(dict.fromkeys(r["ghost_type"] for r in adv_rows))

    _plot_search_comparison(search_rows, RESULTS_DIR / "01_search_comparison.png")
    _plot_winrate(stats, maps, ghosts, RESULTS_DIR / "02_adversarial_winrate.png")
    _plot_scores(stats, maps, ghosts, RESULTS_DIR / "03_adversarial_score.png")
    _plot_pruning_comparison(
        stats, maps, ghosts, RESULTS_DIR / "04_minimax_vs_alphabeta_pruning.png"
    )
    _write_summary_markdown(
        search_rows, stats, maps, ghosts, RESULTS_DIR / "summary_tables.md"
    )

    print("Generated 4 PNG charts and results/summary_tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
