#!/usr/bin/env python3
"""Render the SIFT10M HNSW sensitivity figure for three recall targets.

The constants below are copied from
AE/results/runs/sensitivity/fig15/sift10m-subset-prune-7t/sensitivity_quality_7t.csv.
QPS targets are normalized as selected / optimal, while the latency target is
normalized as optimal / selected because lower latency is better.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from stable_pdf import save_pdf_if_size_changed


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = (
    ROOT
    / "results"
    / "hnsw-sensitivity"
    / "sift10m-subset-prune-7t"
    / "sensitivity_quality_7t.pdf"
)
PROJECT_FONT = (
    ROOT
    / "skills"
    / "paper-figure-style"
    / "assets"
    / "fonts"
    / "GillSans-Regular.ttf"
)
INSTALLED_FONT = (
    Path.home()
    / ".codex"
    / "skills"
    / "paper-figure-style"
    / "assets"
    / "fonts"
    / "GillSans-Regular.ttf"
)
FONT = PROJECT_FONT if PROJECT_FONT.exists() else INSTALLED_FONT

PARAMETERS = [
    ("subset_fraction", ["1", "2", "5", "10", "20"], "Subset fraction (%)", "(a) Subset"),
    ("retention_ratio", ["25", "50", "75", "100"], "Retention ratio (%)", "(b) Retention"),
    ("alpha", ["0", "0.25", "0.5", "0.75", "1"], r"$\alpha$", "(c) Alpha"),
]

# label, maximize, optimal, subset-fraction values, retention values, alpha values
TARGETS = [
    (
        "Recall=0.85",
        True,
        355740.730464,
        [355740.730464, 355740.730464, 326673.794036, 355740.730464, 355740.730464],
        [322868.018528, 326673.794036, 355740.730464, 355740.730464],
        [355740.730464, 326673.794036, 326673.794036, 326673.794036, 326673.794036],
    ),
    (
        "Recall=0.9",
        True,
        309508.848456,
        [309508.848456, 309508.848456, 309508.848456, 309508.848456, 309508.848456],
        [296470.207916, 309508.848456, 309508.848456, 309508.848456],
        [309508.848456, 309508.848456, 309508.848456, 299650.661266, 299650.661266],
    ),
    (
        "Recall=0.95",
        True,
        316067.483316,
        [316067.483316, 292410.460189, 310832.558169, 316067.483316, 316067.483316],
        [310832.558169, 310832.558169, 316067.483316, 316067.483316],
        [316067.483316, 310832.558169, 310832.558169, 310832.558169, 310832.558169],
    ),
]

COLORS = ["#64A5D3", "#F1AD54", "#94A65D", "#BC5D5A"]
MARKERS = ["o", "^", "v", "s", "D", "P", "X"]


def setup_style() -> None:
    if not FONT.exists():
        raise FileNotFoundError("GillSans-Regular.ttf is required by paper-figure-style")
    fm.fontManager.addfont(str(FONT))
    family = fm.FontProperties(fname=str(FONT)).get_name()
    fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family],
            "font.size": 9,
            "font.weight": "normal",
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stixsans",
        }
    )


def relative_to_best(values: list[float], optimal: float, maximize: bool) -> list[float]:
    if maximize:
        return [100.0 * value / optimal for value in values]
    return [100.0 * optimal / value for value in values]


def main() -> int:
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.5), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.28, top=0.76, wspace=0.18)

    handles = []
    for panel_index, (axis, (_parameter, ticks, xlabel, tag)) in enumerate(
        zip(axes, PARAMETERS)
    ):
        for target_index, (label, maximize, optimal, *series) in enumerate(TARGETS):
            (line,) = axis.plot(
                range(len(ticks)),
                relative_to_best(series[panel_index], optimal, maximize),
                color=COLORS[target_index % len(COLORS)],
                marker=MARKERS[target_index],
                markerfacecolor=COLORS[target_index % len(COLORS)],
                markeredgecolor="white",
                markeredgewidth=0.35,
                linewidth=1.0,
                markersize=3.6,
                label=label,
                zorder=2 + target_index,
            )
            if panel_index == 0:
                handles.append(line)
        axis.set_xticks(range(len(ticks)), ticks)
        axis.set_xlabel(xlabel, labelpad=1)
        axis.set_ylim(87, 101)
        axis.set_yticks([90, 95, 100])
        axis.text(0.03, 0.95, tag, transform=axis.transAxes, ha="left", va="top")
        axis.tick_params(direction="out", length=2.5, width=0.8, pad=1.5)

    axes[0].set_ylabel("% of best", labelpad=1)
    for axis in axes[1:]:
        axis.tick_params(labelleft=False)

    fig.legend(
        handles=handles,
        labels=[target[0] for target in TARGETS],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.4,
        handletextpad=0.35,
        borderaxespad=0,
        labelspacing=0.15,
    )

    save_pdf_if_size_changed(fig, OUTPUT, bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
