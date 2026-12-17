"""Render the SIFT10M HNSW sensitivity figure.

Top row: best achieved QPS for each search-configuration knob, copied from
sensitivity_quality.csv. Bottom row: search-width W sensitivity, copied from
sensitivity_runtime.csv. Runtime reduction is computed as
100 * (grid_search_time_s - tuning_time_s) / grid_search_time_s; the cache
footprint is 20000 candidate entries of 8 bytes per width unit.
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
RETENTION_LABELS = ["0.25", "0.5", "0.75", "1"]
RETENTION_SELECTED = [309508.848456] * 4
ALPHA_LABELS = ["0", "0.25", "0.5", "0.75", "1"]
ALPHA_SELECTED = [298730.806322, 309508.848456, 309508.848456, 309508.848456, 309508.848456]

W = [25, 50, 100, 200, 400]
TUNING_TIME_S = [528.9627357590944, 435.3193993540481, 440.1609886577353, 434.31977289170027, 427.6675782408565]
GRID_SEARCH_TIME_S = [1276.3768391194258] * 5
CACHE_ENTRIES = 20000
CACHE_ENTRY_BYTES = 8

QUALITY_COLOR = "#BC5D5A"
WIDTH_COLOR = "#64A5D3"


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


def anchor_ticks(axis: mpl.axes.Axes, labels: list[str]) -> None:
    # Keep only three anchor ticks so five points remain readable at single-column width.
    positions = [0, len(labels) // 2, len(labels) - 1]
    axis.set_xticks(positions, [labels[index] for index in positions])


def draw_line(axis: mpl.axes.Axes, values: list[float], color: str) -> None:
    axis.plot(range(len(values)), values, "o-", color=color, markerfacecolor=color, linewidth=1.2, markersize=4)


def main() -> int:
    setup_style()
    fig = plt.figure(figsize=(3.5, 3.0))
    top = fig.add_gridspec(1, 3, left=0.155, right=0.965, top=0.95, bottom=0.635, wspace=0.28)
    bottom = fig.add_gridspec(1, 2, left=0.155, right=0.965, top=0.50, bottom=0.135, wspace=0.46)

    quality_panels = [
        (SUBSET_LABELS, SUBSET_SELECTED, "Fraction", "(a) Fraction"),
        (RETENTION_LABELS, RETENTION_SELECTED, "Ratio", "(b) Ratio"),
        (ALPHA_LABELS, ALPHA_SELECTED, "Alpha", "(c) Alpha"),
    ]
    quality_axes = []
    for index, (labels, values, xlabel, title) in enumerate(quality_panels):
        axis = fig.add_subplot(top[0, index], sharey=quality_axes[0] if quality_axes else None)
        draw_line(axis, [value / 1e3 for value in values], QUALITY_COLOR)
        anchor_ticks(axis, labels)
        axis.set_xlabel(xlabel)
        # Leave headroom so the in-axis panel label never touches the highest point.
        axis.set_ylim(294, 318)
        if index:
            axis.tick_params(labelleft=False)
        label_inside(axis, title)
        quality_axes.append(axis)
    quality_axes[0].set_ylabel("Best QPS ($10^3$)")

    reduction = [100 * (grid - tuning) / grid for tuning, grid in zip(TUNING_TIME_S, GRID_SEARCH_TIME_S)]
    cache_mb = [CACHE_ENTRIES * CACHE_ENTRY_BYTES / 1024 / 1024 * width for width in W]
    width_labels = [str(width) for width in W]

    runtime_axis = fig.add_subplot(bottom[0, 0])
    draw_line(runtime_axis, reduction, WIDTH_COLOR)
    anchor_ticks(runtime_axis, width_labels)
    runtime_axis.set_ylim(50, 80)
    runtime_axis.set_ylabel("Tuning-time\nreduction (%)")
    label_inside(runtime_axis, "(d) Runtime")

    cache_axis = fig.add_subplot(bottom[0, 1])
    draw_line(cache_axis, cache_mb, WIDTH_COLOR)
    anchor_ticks(cache_axis, width_labels)
    cache_axis.set_ylim(0, 78)
    cache_axis.set_ylabel("Cache\nfootprint (MB)")
    label_inside(cache_axis, "(e) Cache")

    fig.text(0.56, 0.025, "Search width W", ha="center", va="bottom")
    save_pdf_if_size_changed(fig, ROOT / "sensitivity.pdf", bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
