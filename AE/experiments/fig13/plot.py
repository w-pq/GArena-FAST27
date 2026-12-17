#!/usr/bin/env python3
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path

_EXPS_DIR = Path(__file__).resolve().parents[1]
if str(_EXPS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPS_DIR))
from stable_pdf import save_pdf_if_size_changed
from strict_gill_sans import enforce_gill_sans

FONT_SIZE_DEFAULT_TEXT = 9
FONT_SIZE_AXES_LABEL = 9
FONT_SIZE_AXES_TITLE = 9
FONT_SIZE_FIGURE_TITLE = 9
FONT_SIZE_XTICK = 9
FONT_SIZE_YTICK = 9
FONT_SIZE_LEGEND = 9
FONT_SIZE_BAR_DELTA_LABEL = 9
FONT_SIZE_SUBPLOT_TAG = 9

BOLD_AXES_LABEL = False
BOLD_AXES_TITLE = False
BOLD_BAR_DELTA_LABEL = True
BOLD_SUBPLOT_TAG = True
BOLD_LEGEND = False
BOLD_STRATEGY_TICK_LABEL = False

BAR_EDGE_LINEWIDTH = 0.5
BAR_WIDTH_IN = 0.10
XLIM_TWO_CAT = (-0.45, 1.45)
LEGEND_HANDLELENGTH = 1
LEGEND_HANDLETEXTPAD = 0.5
LEGEND_B_HANDLELENGTH = 0.45
LEGEND_B_HANDLETEXTPAD = 0.25
LEGEND_B_COLUMNSPACING = 0.28
LEGEND_B_LABELSPACING = 0.18
SUBPLOTS_LEFT = 0.14
SUBPLOTS_RIGHT = 0.86
SUBPLOTS_BOTTOM = 0.20
SUBPLOTS_TOP = 0.80
GAP_AB = 0.012
GAP_BC = 0.058
SUBPLOT_A_SHIFT = -0.01
Y_LABELPAD = 3
Y_LABELPAD_RIGHT = 11
TIME_TICKS = [200, 400]
Y_HIT_MAX = 130

def fontweight_from_bool(is_bold: bool) -> str:
    return 'semibold' if is_bold else 'normal'

def _subplot_tag_fontprop():
    from matplotlib.font_manager import FontProperties
    return FontProperties(
        family='Gill Sans',
        weight='semibold' if BOLD_SUBPLOT_TAG else 'normal',
        size=FONT_SIZE_SUBPLOT_TAG,
    )

enforce_gill_sans()
matplotlib.rcParams['font.size'] = FONT_SIZE_DEFAULT_TEXT
matplotlib.rcParams['axes.linewidth'] = 1.2
matplotlib.rcParams['axes.labelsize'] = FONT_SIZE_AXES_LABEL
matplotlib.rcParams['axes.labelweight'] = fontweight_from_bool(BOLD_AXES_LABEL)
matplotlib.rcParams['axes.titlesize'] = FONT_SIZE_AXES_TITLE
matplotlib.rcParams['axes.titleweight'] = fontweight_from_bool(BOLD_AXES_TITLE)
matplotlib.rcParams['xtick.labelsize'] = FONT_SIZE_XTICK
matplotlib.rcParams['ytick.labelsize'] = FONT_SIZE_YTICK
matplotlib.rcParams['legend.fontsize'] = FONT_SIZE_LEGEND
matplotlib.rcParams['figure.titlesize'] = FONT_SIZE_FIGURE_TITLE
matplotlib.rcParams['axes.unicode_minus'] = False

script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = script_dir

_csv_path = os.path.join(script_dir, 'contention_free.csv')
_csv_df = pd.read_csv(_csv_path)

STRATEGIES = ['With R/W locks', 'Contention-free']
STRATEGY_SHORT = {
    'With R/W locks': 'R/W',
    'Contention-free': 'C-free',
}
DATASET_SHORT = {
    'SIFT-10M': 'SIFT',
    'DEEP-10M': 'DEEP',
}

TUNING_TIME = {}
for _, row in _csv_df.iterrows():
    ds = row['dataset']
    st = row['strategy']
    if ds not in TUNING_TIME:
        TUNING_TIME[ds] = {}
    TUNING_TIME[ds][st] = row['tuning_time']

BREAKDOWN_DATA = {}
HIT_RATIO = {}
for _, row in _csv_df[_csv_df['dataset'] == 'SIFT-10M'].iterrows():
    st = row['strategy']
    BREAKDOWN_DATA[st] = {
        'total': row['tuning_time'],
        'parts': {
            'Distance Calculation': row['distance_calculation'],
            'Read Cache': row['read_cache'],
            'Write Cache': row['write_cache'],
            'Other': row['other'],
        }
    }
    HIT_RATIO[st] = row['hit_ratio']

SIFT_ONLY = set(TUNING_TIME) == {"SIFT-10M"}

Y_TIME_MAX = max(TIME_TICKS[-1], 100 * int(np.ceil(_csv_df["tuning_time"].max() * 1.55 / 100)))

COLOR_SHARED_RW = '#BFD7E9'
COLOR_ZERO_CONTENTION = '#FEE0B5'
STRATEGY_COLORS = {
    'With R/W locks': COLOR_SHARED_RW,
    'Contention-free': COLOR_ZERO_CONTENTION,
}

BREAKDOWN_COLORS = {
    'Distance Calculation': '#BFD7E9',
    'Read Cache': '#FDC2BB',
    'Write Cache': '#E4D5E9',
    'Other': '#FFFED5',
}

def format_y_value(value):
    if value == 0:
        return '0'
    elif abs(value) >= 1000:
        k_value = round(value / 1000)
        return f'{k_value}k'
    else:
        return f'{int(round(value))}'


def _add_subplot_tag(ax, tag):
    ax.text(
        0.03, 0.97, tag,
        transform=ax.transAxes,
        fontproperties=_subplot_tag_fontprop(),
        color='darkred',
        verticalalignment='top',
        horizontalalignment='left',
    )


def _bar_width_data(ax, xlim):
    x0, x1 = xlim
    ax_w_in = ax.get_position().width * ax.figure.get_figwidth()
    return BAR_WIDTH_IN / ax_w_in * (x1 - x0)


def plot_tuning_time_subplot(ax):
    datasets = list(TUNING_TIME.keys())
    x = np.arange(len(datasets), dtype=float)
    xlim = XLIM_TWO_CAT
    bar_width = _bar_width_data(ax, xlim)
    offset = bar_width * 0.58

    shared_vals = [TUNING_TIME[d]['With R/W locks'] for d in datasets]
    cf_vals = [TUNING_TIME[d]['Contention-free'] for d in datasets]

    ax.bar(x - offset, shared_vals, bar_width,
           color=COLOR_SHARED_RW,
           edgecolor='black', linewidth=BAR_EDGE_LINEWIDTH)
    ax.bar(x + offset, cf_vals, bar_width,
           color=COLOR_ZERO_CONTENTION,
           edgecolor='black', linewidth=BAR_EDGE_LINEWIDTH)

    for i, (sv, cv) in enumerate(zip(shared_vals, cf_vals)):
        pct = round((cv / sv - 1) * 100)
        label = f"{pct:+d}%".replace("-", "−") if pct else "0%"
        ax.text(x[i], max(sv, cv) + 4,
                label, ha='center', va='bottom',
                fontsize=FONT_SIZE_BAR_DELTA_LABEL,
                fontweight=fontweight_from_bool(BOLD_BAR_DELTA_LABEL),
                color='darkred')
    ax.set_xlim(*xlim)

    ax.set_ylabel('Tuning time (s)', fontsize=FONT_SIZE_AXES_LABEL,
                  fontweight=fontweight_from_bool(BOLD_AXES_LABEL),
                  labelpad=Y_LABELPAD)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_SHORT[d] for d in datasets], fontsize=FONT_SIZE_XTICK)
    ax.tick_params(axis='y', labelsize=FONT_SIZE_YTICK, pad=1)
    ax.set_ylim(0, Y_TIME_MAX)
    ax.set_yticks(TIME_TICKS)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: format_y_value(v)))
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    _add_subplot_tag(ax, '(a)')


def plot_breakdown_subplot(ax):
    strategies = STRATEGIES
    part_names = ['Distance Calculation', 'Read Cache', 'Write Cache', 'Other']
    legend_labels = ['Dist', 'Read', 'Write', 'Other']

    x = np.array([0.0, 1.0])
    xlim = XLIM_TWO_CAT
    width = _bar_width_data(ax, xlim)

    bottoms = np.zeros(len(strategies))
    for i, part_name in enumerate(part_names):
        values = [BREAKDOWN_DATA[s]['parts'][part_name] for s in strategies]
        ax.bar(x, values, width,
               bottom=bottoms,
               label=legend_labels[i],
               color=BREAKDOWN_COLORS[part_name],
               alpha=0.8, edgecolor='black', linewidth=BAR_EDGE_LINEWIDTH)
        bottoms += values

    ax.set_xlabel('')
    ax.set_xticks(x)
    ax.set_xticklabels(
        [STRATEGY_SHORT[s] for s in strategies],
        fontweight=fontweight_from_bool(BOLD_STRATEGY_TICK_LABEL),
    )
    ax.set_xlim(*xlim)

    ax.set_ylim(bottom=0, top=Y_TIME_MAX)
    ax.set_yticks(np.linspace(0, Y_TIME_MAX, 5))
    ax.set_yticklabels([])
    ax.tick_params(axis='y', which='both')

    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)

    ax.legend(
        loc='upper right',
        bbox_to_anchor=(1.00, 0.98),
        borderaxespad=0.16,
        frameon=False,
        fontsize=7.3,
        handlelength=LEGEND_B_HANDLELENGTH,
        handletextpad=LEGEND_B_HANDLETEXTPAD,
        handleheight=0.7,
        labelspacing=0.09 if SIFT_ONLY else LEGEND_B_LABELSPACING,
        ncol=2,
        columnspacing=LEGEND_B_COLUMNSPACING,
        borderpad=0.15,
    )
    _add_subplot_tag(ax, '(b)')


def plot_hit_ratio_subplot(ax):
    strategies = STRATEGIES
    vals = [HIT_RATIO[s] for s in strategies]
    colors = [STRATEGY_COLORS[s] for s in strategies]
    x = np.arange(len(strategies), dtype=float)
    xlim = XLIM_TWO_CAT
    bar_width = _bar_width_data(ax, xlim)

    ax.bar(x, vals, bar_width,
           color=colors, edgecolor='black', linewidth=BAR_EDGE_LINEWIDTH)
    ax.set_xlim(*xlim)

    for i, val in enumerate(vals):
        ax.text(x[i], val + 2.0, f'{val:.0f}%',
                ha='center', va='bottom',
                fontsize=FONT_SIZE_BAR_DELTA_LABEL,
                fontweight=fontweight_from_bool(BOLD_BAR_DELTA_LABEL),
                color='darkred')

    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.set_ylabel(
        'Hit ratio (%)',
        fontsize=FONT_SIZE_AXES_LABEL,
        fontweight=fontweight_from_bool(BOLD_AXES_LABEL),
        rotation=270,
        labelpad=Y_LABELPAD_RIGHT,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([STRATEGY_SHORT[s] for s in strategies],
                       fontsize=8.3 if SIFT_ONLY else FONT_SIZE_XTICK)
    ax.tick_params(axis='y', labelsize=FONT_SIZE_YTICK, pad=1)
    ax.set_ylim(0, Y_HIT_MAX)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{int(v)}'))
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    _add_subplot_tag(ax, '(c)')


def main():
    fig_width = 3.5
    fig_height = 1.2

    fig = plt.figure(figsize=(fig_width, fig_height))
    axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]

    width_ratios = [1.15, 1.30, 0.85]
    avail = SUBPLOTS_RIGHT - SUBPLOTS_LEFT - GAP_AB - GAP_BC
    widths = [avail * r / sum(width_ratios) for r in width_ratios]
    xs = [
        SUBPLOTS_LEFT + SUBPLOT_A_SHIFT,
        SUBPLOTS_LEFT + widths[0] + GAP_AB,
        SUBPLOTS_LEFT + widths[0] + GAP_AB + widths[1] + GAP_BC,
    ]
    height = SUBPLOTS_TOP - SUBPLOTS_BOTTOM
    for ax, x0, w in zip(axes, xs, widths):
        ax.set_position([x0, SUBPLOTS_BOTTOM, w, height])

    plot_tuning_time_subplot(axes[0])
    plot_breakdown_subplot(axes[1])
    plot_hit_ratio_subplot(axes[2])

    strategy_handles = [
        Patch(facecolor=COLOR_SHARED_RW, edgecolor='black',
              linewidth=BAR_EDGE_LINEWIDTH, label='With R/W locks'),
        Patch(facecolor=COLOR_ZERO_CONTENTION, edgecolor='black',
              linewidth=BAR_EDGE_LINEWIDTH, label='Contention-free'),
    ]
    fig.legend(
        handles=strategy_handles,
        loc='upper center',
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=FONT_SIZE_LEGEND,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
        columnspacing=0.8,
    )

    fig.align_xlabels(axes)

    out_path = os.path.join(output_dir, 'contention_free.pdf')
    replaced = save_pdf_if_size_changed(plt, out_path, dpi=300)
    print(f"Saved: {out_path}" if replaced else f"Same size, keep: {out_path}")
    plt.close()


if __name__ == '__main__':
    main()
