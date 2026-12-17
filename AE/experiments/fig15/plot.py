#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt


_EXPS_DIR = Path(__file__).resolve().parents[1]
if str(_EXPS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPS_DIR))
from stable_pdf import save_pdf_if_size_changed
from strict_gill_sans import enforce_gill_sans


OUT_DIR = Path(__file__).resolve().parent
QUALITY_INPUT = OUT_DIR / "sensitivity_quality.csv"
RUNTIME_INPUT = OUT_DIR / "sensitivity_runtime.csv"
DEEP_QUALITY_INPUT = OUT_DIR / "deep_sensitivity_quality.csv"
DEEP_RUNTIME_INPUT = OUT_DIR / "deep_sensitivity_runtime.csv"
OUTPUT = OUT_DIR / "sensitivity.pdf"
PAPER_OUTPUT = OUT_DIR.parents[1] / "exp-figs" / "sensitivity.pdf"

FIG_WIDTH_IN = 3.5
FIG_HEIGHT_IN = 1.8
FONT_SIZE = 9
AXES_LINEWIDTH = 1.2
PANEL_TAG_COLOR = "darkred"
SIFT_COLOR = "#64A5D3"
DEEP_COLOR = "#F1AD54"

CACHE_ENTRY_BYTES = 8
SIFT_CACHE_ENTRIES_PER_UNIT = 1483
DEEP_CACHE_ENTRIES_PER_UNIT = 1472

PRESCREENING_PANELS = [
    ("subset_fraction", "(a) Subset\nfraction", "Subset fraction (%)", ["1", "2", "5", "10", "20"], False),
    ("retention_ratio", "(b) Retention\nratio", "Retention ratio (%)", ["25", "50", "75", "100"], False),
    ("alpha", r"(c) $\alpha$", r"$\alpha$", ["0", "0.25", "0.5", "0.75", "1"], True),
]


def load_prescreening(path: Path) -> dict[str, list[float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    optimal_values = {float(row["optimal_performance"]) for row in rows}
    if len(optimal_values) != 1:
        raise ValueError(f"{path.name}: expected one shared optimal_performance")
    optimal_qps = optimal_values.pop()
    rel_best = {}
    for parameter, _tag, _xlabel, tick_labels, _math_tag in PRESCREENING_PANELS:
        parameter_rows = [row for row in rows if row["parameter"] == parameter]
        values = [float(row["selected_performance"]) for row in parameter_rows]
        if len(values) != len(tick_labels):
            raise ValueError(f"{path.name}: expected {len(tick_labels)} rows for {parameter}")
        rel_best[parameter] = [value / optimal_qps * 100.0 for value in values]
    return rel_best


def load_interval_cost(path: Path) -> tuple[list[int], list[float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["parameter"] == "W"]
    if not rows:
        raise ValueError(f"{path.name}: no rows for parameter W")
    rows.sort(key=lambda row: int(row["value"]))
    widths = [int(row["value"]) for row in rows]
    tuning_time_s = [float(row["tuning_time_s"]) for row in rows]
    if not all(math.isfinite(value) and value > 0 for value in tuning_time_s):
        raise ValueError(f"{path.name}: invalid tuning time")
    return widths, tuning_time_s


def cache_mb(widths: list[int], entries_per_unit: int) -> list[float]:
    return [
        entries_per_unit * CACHE_ENTRY_BYTES * width / 1024 / 1024 for width in widths
    ]


def setup_style() -> None:
    enforce_gill_sans()
    mpl.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "font.weight": "normal",
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "axes.linewidth": AXES_LINEWIDTH,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stixsans",
        }
    )


def add_panel_tag(
    axis: mpl.axes.Axes,
    tag: str,
    *,
    loc: str = "upper left",
    x: float | None = None,
    y: float | None = None,
    math: bool = False,
    size: float = FONT_SIZE,
) -> None:
    if loc == "lower right":
        x_pos, y_pos, ha, va = 0.96, 0.18, "right", "bottom"
    elif loc == "upper right":
        x_pos, y_pos, ha, va = 0.96, 0.925, "right", "top"
    else:
        x_pos, y_pos, ha, va = 0.03, 0.96, "left", "top"
    if x is not None:
        x_pos = x
    if y is not None:
        y_pos = y
    text_kwargs = {
        "transform": axis.transAxes,
        "ha": ha,
        "va": va,
        "color": PANEL_TAG_COLOR,
        "zorder": 10,
    }
    if math:
        axis.text(x_pos, y_pos, tag, fontsize=size, **text_kwargs)
    else:
        axis.text(
            x_pos,
            y_pos,
            tag,
            fontproperties=FontProperties(family="Gill Sans", weight="semibold", size=size),
            linespacing=0.95,
            **text_kwargs,
        )


def label_every_point(axis: mpl.axes.Axes, tick_labels: list[str]) -> None:
    axis.set_xticks(range(len(tick_labels)), tick_labels)


def draw_line(
    axis: mpl.axes.Axes,
    values: list[float],
    color: str,
    marker: str,
    label: str | None = None,
) -> None:
    axis.plot(
        range(len(values)),
        values,
        linestyle="-",
        marker=marker,
        color=color,
        markerfacecolor=color,
        linewidth=1.2,
        markersize=4,
        label=label,
    )


def main() -> int:
    sift_quality = load_prescreening(QUALITY_INPUT)
    widths, sift_tuning_time_s = load_interval_cost(RUNTIME_INPUT)
    deep_quality = load_prescreening(DEEP_QUALITY_INPUT)
    deep_widths, deep_tuning_time_s = load_interval_cost(DEEP_RUNTIME_INPUT)
    if deep_widths != widths:
        raise ValueError("SIFT and DEEP W values must match")
    if len(deep_tuning_time_s) != len(widths):
        raise ValueError("DEEP tuning-time values must match the W values")
    sift_cache_mb = cache_mb(widths, SIFT_CACHE_ENTRIES_PER_UNIT)
    deep_cache_mb = cache_mb(widths, DEEP_CACHE_ENTRIES_PER_UNIT)
    setup_style()

    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    top = fig.add_gridspec(
        1,
        3,
        left=0.155,
        right=0.995,
        top=0.84,
        bottom=0.61,
        wspace=0.24,
        width_ratios=[1.0, 0.98, 1.14],
    )
    bottom = fig.add_gridspec(1, 2, left=0.155, right=0.86, top=0.405, bottom=0.18, wspace=0.30)

    quality_axes: list[mpl.axes.Axes] = []
    for index, (parameter, tag, xlabel, tick_labels, math_tag) in enumerate(PRESCREENING_PANELS):
        axis = fig.add_subplot(top[0, index], sharey=quality_axes[0] if quality_axes else None)
        draw_line(
            axis,
            sift_quality[parameter],
            SIFT_COLOR,
            "o",
            "SIFT-10M" if index == 0 else None,
        )
        draw_line(
            axis,
            deep_quality[parameter],
            DEEP_COLOR,
            "^",
            "DEEP-10M" if index == 0 else None,
        )
        axis.axhline(100.0, color="0.45", linewidth=0.9, linestyle="--", zorder=1)
        label_every_point(axis, tick_labels)
        axis.set_xlabel(xlabel, labelpad=1)
        axis.set_ylim(88.0, 102.0)
        axis.set_yticks([90, 95, 100])
        if index:
            axis.tick_params(labelleft=False)
        add_panel_tag(
            axis,
            tag,
            loc="lower right",
            x=0.72 if index == 2 else None,
            y=0.025,
            math=math_tag,
            size=7.25 if index == 1 else FONT_SIZE,
        )
        quality_axes.append(axis)
    quality_axes[0].set_ylabel("Relative QPS (%)")
    quality_axes[0].yaxis.label.set_y(0.55)

    width_labels = [str(width) for width in widths]

    time_axis = fig.add_subplot(bottom[0, 0])
    draw_line(time_axis, sift_tuning_time_s, SIFT_COLOR, "o")
    draw_line(time_axis, deep_tuning_time_s, DEEP_COLOR, "^")
    label_every_point(time_axis, width_labels)
    time_axis.set_ylabel("Tuning time (s)")
    time_axis.yaxis.label.set_y(0.29)
    times = sift_tuning_time_s + deep_tuning_time_s
    low = 100 * math.floor(min(times) / 100)
    high = max(low + 200, 100 * math.ceil(max(times) / 100))
    span = high - low
    right_peak = max(sift_tuning_time_s[-2:] + deep_tuning_time_s[-2:])
    time_axis.set_yticks([low, (low + high) / 2, high])
    time_axis.set_ylim(low - 0.12 * span, max(high + 0.10 * span, right_peak + 0.6 * span))
    add_panel_tag(time_axis, "(d) W", loc="upper right")

    cache_axis = fig.add_subplot(bottom[0, 1])
    draw_line(cache_axis, sift_cache_mb, SIFT_COLOR, "o")
    draw_line(cache_axis, deep_cache_mb, DEEP_COLOR, "^")
    label_every_point(cache_axis, width_labels)
    cache_axis.set_ylabel("Cache (MB)", rotation=270, labelpad=12)
    cache_axis.yaxis.label.set_y(0.29)
    cache_axis.yaxis.tick_right()
    cache_axis.yaxis.set_label_position("right")
    cache_axis.set_ylim(0, 5)
    cache_axis.set_yticks([0, 2, 4])
    add_panel_tag(cache_axis, "(e) W", y=0.88)

    for axis in [*quality_axes, time_axis, cache_axis]:
        axis.tick_params(direction="out", length=2.5, width=0.8)
        axis.tick_params(axis="x", pad=2)

    handles, labels = quality_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5075, 0.005, "Interval size W", ha="center", va="bottom")

    save_pdf_if_size_changed(fig, OUTPUT, bbox_inches=None)
    save_pdf_if_size_changed(fig, PAPER_OUTPUT, bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
