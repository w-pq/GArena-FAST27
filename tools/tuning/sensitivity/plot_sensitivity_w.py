"""Render the SIFT10M HNSW W-sensitivity figure.

The values below are copied from sensitivity_runtime.csv and sensitivity_memory.csv.
Runtime reduction is computed as 100 * (grid_search_time_s - tuning_time_s) /
grid_search_time_s; tuning time is not otherwise altered.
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

W = [25, 50, 100, 200, 400]
TUNING_TIME_S = [528.9627357590944, 435.3193993540481, 440.1609886577353, 434.31977289170027, 427.6675782408565]
GRID_SEARCH_TIME_S = [1276.3768391194258] * 5
PEAK_MEMORY_GB = [14.603137977421284] * 5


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
    axis.text(0.03, 0.96, text, transform=axis.transAxes, ha="left", va="top")


def main() -> int:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.5), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.84, bottom=0.29, top=0.76, wspace=0.34)
    positions = list(range(len(W)))
    tick_positions = [0, 2, 4]
    tick_labels = [str(W[index]) for index in tick_positions]
    reduction = [100 * (grid - tuning) / grid for tuning, grid in zip(TUNING_TIME_S, GRID_SEARCH_TIME_S)]

    axes[0].bar(positions, reduction, color="#64A5D3", edgecolor="#315873", linewidth=0.4, hatch="///", width=0.68)
    axes[0].set_xticks(tick_positions, tick_labels)
    axes[0].set_ylim(0, 90)
    axes[0].set_ylabel("Tuning-time reduction (%)")
    label_inside(axes[0], "(a) Runtime")

    axes[1].plot(positions, PEAK_MEMORY_GB, "o-", color="#64A5D3", markerfacecolor="#64A5D3", linewidth=1.2, markersize=4)
    axes[1].set_xticks(tick_positions, tick_labels)
    axes[1].set_ylim(13.8, 15.4)
    axes[1].set_ylabel("Peak memory (GB)", rotation=270, labelpad=12)
    axes[1].yaxis.tick_right()
    axes[1].yaxis.set_label_position("right")
    label_inside(axes[1], "(b) Memory")

    fig.supxlabel("Search width W", y=0.04)
    save_pdf_if_size_changed(fig, ROOT / "sensitivity_w.pdf", bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
