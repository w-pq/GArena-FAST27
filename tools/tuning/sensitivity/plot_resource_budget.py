"""Render a SIFT10M HNSW resource-budget figure from its CSV data."""

import argparse
import csv
import math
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

DEFAULT_INPUT = ROOT / "resource_budget.csv"
DEFAULT_OUTPUT = ROOT / "resource_budget.pdf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_data(path: Path) -> tuple[list[int], list[float], list[float], list[float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_method = {
        method: {int(row["T"]): row for row in rows if row["method"] == method}
        for method in ("GArena", "No-reuse")
    }
    t_values = sorted(by_method["GArena"])
    if not t_values or sorted(by_method["No-reuse"]) != t_values:
        raise ValueError("CSV must contain matching GArena and No-reuse rows for each T")
    garena_memory_gb = [float(by_method["GArena"][t]["peak_rss_gb"]) for t in t_values]
    garena_time_min = [float(by_method["GArena"][t]["tuning_time_s"]) / 60 for t in t_values]
    no_reuse_time_min = [float(by_method["No-reuse"][t]["tuning_time_s"]) / 60 for t in t_values]
    return t_values, garena_memory_gb, garena_time_min, no_reuse_time_min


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
    args = parse_args()
    t_values, garena_memory_gb, garena_time_min, no_reuse_time_min = load_data(args.input)
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.5), sharex=True)
    fig.subplots_adjust(left=0.15, right=0.85, bottom=0.29, top=0.73, wspace=0.31)
    primary = "#64A5D3"
    baseline = "#F1AD54"

    axes[0].plot(t_values, garena_memory_gb, "o-", color=primary, markerfacecolor=primary, linewidth=1.2, markersize=4)
    axes[0].set_xscale("log")
    axes[0].set_xticks(t_values, [str(x) for x in t_values])
    axes[0].set_ylabel("Peak memory (GB)")
    axes[0].set_ylim(0, max(25, 5 * math.ceil(max(garena_memory_gb) / 5)))
    label_inside(axes[0], "(a) Memory")

    axes[1].plot(t_values, garena_time_min, "o-", color=primary, markerfacecolor=primary, linewidth=1.2, markersize=4, label="GArena")
    axes[1].plot(t_values, no_reuse_time_min, "s-", color=baseline, markerfacecolor=baseline, linewidth=1.2, markersize=3.8, label="No-reuse")
    axes[1].set_xscale("log")
    axes[1].set_xticks(t_values, [str(x) for x in t_values])
    axes[1].set_ylabel("Tuning time (min)", rotation=270, labelpad=12)
    axes[1].yaxis.tick_right()
    axes[1].yaxis.set_label_position("right")
    axes[1].set_ylim(0, 30)
    label_inside(axes[1], "(b) Tuning time")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=len(labels), frameon=False, borderaxespad=0)

    fig.supxlabel("Concurrent configurations T", y=0.04)
    save_pdf_if_size_changed(fig, args.output, bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
