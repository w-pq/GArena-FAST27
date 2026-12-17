"""Render the SIFT10M HNSW quality-sensitivity figure.

The values below are copied from sensitivity_quality.csv. Performance loss is
computed as 100 * (optimal_performance - selected_performance) /
optimal_performance for each parameter value.
"""

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from stable_pdf import save_pdf_if_size_changed


ROOT = Path(__file__).resolve().parents[3] / "AE/results/runs/sensitivity/fig15" / "sift10m"
PROJECT_FONT = Path(__file__).resolve().parents[3] / "skills" / "paper-figure-style" / "assets" / "fonts" / "GillSans-Regular.ttf"
INSTALLED_FONT = Path.home() / ".codex" / "skills" / "paper-figure-style" / "assets" / "fonts" / "GillSans-Regular.ttf"
FONT = PROJECT_FONT if PROJECT_FONT.exists() else INSTALLED_FONT

SUBSET_LABELS = ["1pct", "2pct", "5pct", "10pct", "20pct"]
SUBSET_SELECTED = [300405.920496, 309508.848456, 309508.848456, 309508.848456, 309508.848456]
SUBSET_OPTIMAL = [309508.848456] * 5
RETENTION_LABELS = ["0.25", "0.5", "0.75", "1"]
RETENTION_SELECTED = [309508.848456] * 4
RETENTION_OPTIMAL = [309508.848456] * 4
ALPHA_LABELS = ["0", "0.25", "0.5", "0.75", "1"]
ALPHA_SELECTED = [298730.806322, 309508.848456, 309508.848456, 309508.848456, 309508.848456]
ALPHA_OPTIMAL = [309508.848456] * 5


def setup_style() -> None:
    if not FONT.exists():
        raise FileNotFoundError("GillSans-Regular.ttf is required by paper-figure-style")
    fm.fontManager.addfont(str(FONT))
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Gill Sans"],
        "font.size": 9,
        "font.weight": "normal",
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def label_inside(axis: mpl.axes.Axes, text: str) -> None:
    axis.text(0.04, 0.96, text, transform=axis.transAxes, ha="left", va="top")


def loss(selected: list[float], optimal: list[float]) -> list[float]:
    return [100 * (best - value) / best for value, best in zip(selected, optimal)]


def main() -> int:
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.5), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.31, top=0.76, wspace=0.28)
    color = "#BC5D5A"
    panels = [
        (SUBSET_LABELS, loss(SUBSET_SELECTED, SUBSET_OPTIMAL), "Fraction", "(a) Fraction"),
        (RETENTION_LABELS, loss(RETENTION_SELECTED, RETENTION_OPTIMAL), "Ratio", "(b) Ratio"),
        (ALPHA_LABELS, loss(ALPHA_SELECTED, ALPHA_OPTIMAL), "Alpha", "(c) Alpha"),
    ]
    for axis, (labels, values, xlabel, title) in zip(axes, panels):
        positions = list(range(len(labels)))
        axis.plot(positions, values, "o-", color=color, markerfacecolor=color, linewidth=1.2, markersize=4)
        # Keep only three anchor ticks so five points remain readable at single-column width.
        tick_positions = [0, len(labels) // 2, len(labels) - 1]
        tick_labels = [labels[index] for index in tick_positions]
        axis.set_xticks(tick_positions, tick_labels)
        axis.set_xlabel(xlabel)
        # Leave headroom so the in-axis panel label never touches the highest point.
        axis.set_ylim(-0.15, 5.0)
        label_inside(axis, title)
    axes[0].set_ylabel("Performance loss (%)")

    save_pdf_if_size_changed(fig, ROOT / "sensitivity_quality.pdf", bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
