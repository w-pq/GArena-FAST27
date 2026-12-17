#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import csv
import sys

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np

_EXPS_DIR = Path(__file__).resolve().parents[1]
if str(_EXPS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPS_DIR))
from stable_pdf import save_pdf_if_size_changed
from strict_gill_sans import enforce_gill_sans


OUT_DIR = Path(__file__).resolve().parent
OUTPUT = OUT_DIR / "tuning_time_by_recall_t.pdf"
PAPER_OUTPUT = OUT_DIR.parents[1] / "exp-figs" / "tuning_time_by_recall_t.pdf"

RECALLS = (0.85, 0.90, 0.95)
T_VALUES = (1, 2, 5, 10)
def load_collected_data(path: Path) -> dict:
    result = {"sift": {}, "deep": {}}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            dataset = row["dataset"].lower()
            family = "sift" if dataset.startswith("sift") else "deep"
            target = row["target"]
            try:
                recall = float(target.rsplit("_", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"invalid target in {path}: {target!r}") from exc
            if recall not in RECALLS:
                continue
            result[family].setdefault(recall, {})[int(row["T"])] = float(row["build_time_s"])
    for family in result:
        for recall in RECALLS:
            missing = set(T_VALUES) - set(result[family].get(recall, {}))
            if missing:
                raise ValueError(f"{path}: missing {family}/recall={recall}/T={sorted(missing)}")
    return result


DATA = load_collected_data(OUT_DIR / "build_time.csv")

COLORS = {
    1: "#BFD7E9",
    2: "#D9D9D9",
    5: "#FEE0B5",
    10: "#D5EECF",
}
T_LABELS = {1: "T=1", 2: "T=2", 5: "T=5", 10: "T=10"}

FONT_SIZE = 9
BOLD_SUBPLOT_TAG = True
PANEL_TAG_COLOR = "darkred"

PEAK = max(t for panel in DATA.values() for group in panel.values() for t in group.values())
Y_AXIS_MAX = max(1700, 100 * np.ceil(PEAK * 1.25 / 100))
Y_AXIS_TICKS = np.arange(500, Y_AXIS_MAX, 500)
BAR_WIDTH = 0.2
BAR_X_PAD_LEFT = 0.55
BAR_X_PAD_RIGHT = 0.75
FIG_HEIGHT_IN = 1.2


def format_y_value(value: float) -> str:
    k = value / 1000.0
    if k == 0:
        return "0"
    if abs(k - round(k)) < 1e-9:
        return f"{int(round(k))}k"
    return f"{k:.1f}k"


def subplot_tag_fontprop() -> FontProperties:
    return FontProperties(
        family="Gill Sans",
        weight="semibold" if BOLD_SUBPLOT_TAG else "normal",
        size=FONT_SIZE,
    )


def plot_panel(ax, panel_data: dict[float, dict[int, float]], tag: str, *, show_ylabel: bool) -> list:
    x = np.arange(len(RECALLS))
    handles = []

    for i, t in enumerate(T_VALUES):
        values = [panel_data[r][t] for r in RECALLS]
        offset = (i - len(T_VALUES) / 2 + 0.5) * BAR_WIDTH
        bars = ax.bar(
            x + offset,
            values,
            BAR_WIDTH,
            label=T_LABELS[t],
            color=COLORS[t],
            alpha=0.8,
            edgecolor="black",
            linewidth=0.5,
        )
        handles.append(bars)

    ax.set_xlabel("Recall", labelpad=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:.2f}" for r in RECALLS])
    ax.set_xlim(-BAR_X_PAD_LEFT, len(RECALLS) - 1 + BAR_X_PAD_RIGHT)
    ax.tick_params(axis="x", pad=1)
    ax.set_ylim(0, Y_AXIS_MAX)
    ax.set_yticks(Y_AXIS_TICKS)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: format_y_value(v)))
    if show_ylabel:
        ax.set_ylabel("Tuning time (s)", labelpad=1)
    else:
        ax.tick_params(axis="y", labelleft=False)
        ax.set_ylabel("")
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")
    ax.set_axisbelow(True)
    ax.text(
        0.02,
        0.98,
        tag,
        transform=ax.transAxes,
        fontproperties=subplot_tag_fontprop(),
        color=PANEL_TAG_COLOR,
        ha="left",
        va="top",
    )
    return handles


def main() -> int:
    enforce_gill_sans()
    mpl.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "font.weight": "normal",
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "axes.linewidth": 1.2,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(3.5, FIG_HEIGHT_IN), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.24, top=0.84, wspace=0.12)
    pos0 = axes[0].get_position()
    axes[0].set_position([pos0.x0 + 0.025, pos0.y0, pos0.width, pos0.height])

    handles = plot_panel(axes[0], DATA["sift"], "(a) SIFT-10M", show_ylabel=True)
    plot_panel(axes[1], DATA["deep"], "(b) DEEP-10M", show_ylabel=False)

    fig.legend(
        handles,
        [T_LABELS[t] for t in T_VALUES],
        loc="upper center",
        bbox_to_anchor=(0.55, 1.0),
        ncol=4,
        frameon=False,
        borderaxespad=0,
        columnspacing=0.7,
        handlelength=0.8,
        handletextpad=0.25,
    )
    save_pdf_if_size_changed(fig, OUTPUT, bbox_inches=None)
    save_pdf_if_size_changed(fig, PAPER_OUTPUT, bbox_inches=None)
    plt.close(fig)
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
