#!/usr/bin/env python3
"""Render the DEEP-10M HNSW hyperparameter-sensitivity figure.

Layout matches GArena-paper/exps/eval_08_hyperparameter_sensitivity/plot.py.
Quality values come from sensitivity_quality.csv; interval cost comes from
sensitivity_runtime.csv. Cache is W * 20000 * 8 bytes.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from stable_pdf import save_pdf_if_size_changed


ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "AE/results/runs/sensitivity/fig15/deep10m"
QUALITY_INPUT = OUT_DIR / "sensitivity_quality.csv"
RUNTIME_INPUT = OUT_DIR / "sensitivity_runtime.csv"
OUTPUT = OUT_DIR / "sensitivity.pdf"
PROJECT_FONT = (
    ROOT / "skills" / "paper-figure-style" / "assets" / "fonts" / "GillSans-Regular.ttf"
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
SEMIBOLD_PROJECT = PROJECT_FONT.with_name("GillSans-SemiBold.ttf")
SEMIBOLD_INSTALLED = INSTALLED_FONT.with_name("GillSans-SemiBold.ttf")
FONT = PROJECT_FONT if PROJECT_FONT.exists() else INSTALLED_FONT
SEMIBOLD = SEMIBOLD_PROJECT if SEMIBOLD_PROJECT.exists() else SEMIBOLD_INSTALLED

FIG_WIDTH_IN = 3.5
FIG_HEIGHT_IN = 1.6
FONT_SIZE = 9
AXES_LINEWIDTH = 1.2
PANEL_TAG_COLOR = "darkred"
QUALITY_COLOR = "#4A90B8"
COST_COLOR = QUALITY_COLOR
CACHE_ENTRIES_PER_UNIT = 20000
CACHE_ENTRY_BYTES = 8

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
        if parameter == "retention_ratio":
            parameter_rows.sort(key=lambda row: float(row["value"]))
        elif parameter == "subset_fraction":
            parameter_rows.sort(key=lambda row: float(str(row["value"]).replace("pct", "")))
        else:
            parameter_rows.sort(key=lambda row: float(row["value"]))
        values = [float(row["selected_performance"]) for row in parameter_rows]
        if len(values) != len(tick_labels):
            raise ValueError(f"{path.name}: expected {len(tick_labels)} rows for {parameter}")
        rel_best[parameter] = [value / optimal_qps * 100.0 for value in values]
    return rel_best


def load_interval_cost(path: Path) -> tuple[list[int], list[float], list[float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["parameter"] == "W"]
    if not rows:
        raise ValueError(f"{path.name}: no rows for parameter W")
    rows.sort(key=lambda row: int(row["value"]))
    widths = [int(row["value"]) for row in rows]
    tuning_time_s = [float(row["tuning_time_s"]) for row in rows]
    cache_mb = [
        width * CACHE_ENTRIES_PER_UNIT * CACHE_ENTRY_BYTES / 1024 / 1024 for width in widths
    ]
    return widths, tuning_time_s, cache_mb


def setup_style() -> FontProperties:
    if not FONT.exists():
        raise FileNotFoundError("GillSans-Regular.ttf is required by paper-figure-style")
    fm.fontManager.addfont(str(FONT))
    family = fm.FontProperties(fname=str(FONT)).get_name()
    semibold_props = FontProperties(family=family, weight="normal", size=FONT_SIZE)
    if SEMIBOLD.exists():
        fm.fontManager.addfont(str(SEMIBOLD))
        semibold_family = fm.FontProperties(fname=str(SEMIBOLD)).get_name()
        semibold_props = FontProperties(
            family=semibold_family, weight="semibold", size=FONT_SIZE
        )
    fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family],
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
    return semibold_props


def add_panel_tag(
    axis: mpl.axes.Axes,
    tag: str,
    semibold: FontProperties,
    *,
    loc: str = "upper left",
    x: float | None = None,
    y: float | None = None,
    math: bool = False,
) -> None:
    if loc == "lower right":
        x_pos, y_pos, ha, va = 0.96, 0.18, "right", "bottom"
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
        axis.text(x_pos, y_pos, tag, fontsize=FONT_SIZE, **text_kwargs)
    else:
        axis.text(
            x_pos,
            y_pos,
            tag,
            fontproperties=semibold,
            linespacing=0.95,
            **text_kwargs,
        )


def draw_line(axis: mpl.axes.Axes, values: list[float], color: str) -> None:
    axis.plot(
        range(len(values)),
        values,
        "o-",
        color=color,
        markerfacecolor=color,
        linewidth=1.2,
        markersize=4,
    )


def _quality_ylim(values: list[float]) -> tuple[float, float]:
    low = min(values)
    if low >= 95.5:
        return 95.5, 101.0
    floor = max(80.0, (low // 2) * 2 - 2.0)
    return floor, 101.0


def main() -> int:
    rel_best = load_prescreening(QUALITY_INPUT)
    widths, tuning_time_s, cache_mb = load_interval_cost(RUNTIME_INPUT)
    semibold = setup_style()

    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    top = fig.add_gridspec(
        1,
        3,
        left=0.155,
        right=0.995,
        top=0.98,
        bottom=0.685,
        wspace=0.24,
        width_ratios=[1.0, 0.98, 1.14],
    )
    bottom = fig.add_gridspec(1, 2, left=0.155, right=0.86, top=0.445, bottom=0.20, wspace=0.30)

    quality_axes: list[mpl.axes.Axes] = []
    all_quality = [value for series in rel_best.values() for value in series]
    y_min, y_max = _quality_ylim(all_quality)
    for index, (parameter, tag, xlabel, tick_labels, math_tag) in enumerate(PRESCREENING_PANELS):
        axis = fig.add_subplot(top[0, index], sharey=quality_axes[0] if quality_axes else None)
        draw_line(axis, rel_best[parameter], QUALITY_COLOR)
        axis.axhline(100.0, color="0.45", linewidth=0.9, linestyle="--", zorder=1)
        axis.set_xticks(range(len(tick_labels)), tick_labels)
        axis.set_xlabel(xlabel, labelpad=1)
        axis.set_ylim(y_min, y_max)
        if y_min >= 95.5:
            axis.set_yticks([96, 98, 100])
        if index:
            axis.tick_params(labelleft=False)
        add_panel_tag(axis, tag, semibold, loc="lower right", math=math_tag)
        quality_axes.append(axis)
    quality_axes[0].set_ylabel("% of best")

    width_labels = [str(width) for width in widths]
    time_axis = fig.add_subplot(bottom[0, 0])
    draw_line(time_axis, tuning_time_s, COST_COLOR)
    time_axis.set_xticks(range(len(width_labels)), width_labels)
    time_axis.set_ylabel("Tuning time (s)")
    time_low = min(tuning_time_s)
    time_high = max(tuning_time_s)
    pad = max(20.0, 0.12 * (time_high - time_low or time_high))
    time_axis.set_ylim(max(0.0, time_low - pad), time_high + pad)
    add_panel_tag(time_axis, "(d) W–Time", semibold, x=0.10, y=0.88)

    cache_axis = fig.add_subplot(bottom[0, 1])
    draw_line(cache_axis, cache_mb, COST_COLOR)
    cache_axis.set_xticks(range(len(width_labels)), width_labels)
    cache_axis.set_ylabel("Cache (MB)", rotation=270, labelpad=12)
    cache_axis.yaxis.tick_right()
    cache_axis.yaxis.set_label_position("right")
    cache_axis.set_ylim(0, 80)
    cache_axis.set_yticks([0, 40, 80])
    add_panel_tag(cache_axis, "(e) W–Cache", semibold, y=0.88)

    for axis in [*quality_axes, time_axis, cache_axis]:
        axis.tick_params(direction="out", length=2.5, width=0.8)
        axis.tick_params(axis="x", pad=2)

    fig.text(0.5075, 0.01, "Interval size W", ha="center", va="bottom")
    save_pdf_if_size_changed(fig, OUTPUT, bbox_inches=None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
