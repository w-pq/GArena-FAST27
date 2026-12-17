#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch
import numpy as np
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
FONT_SIZE_A_POINT_LABEL = 8
FONT_SIZE_A_AXES_LABEL = 9
FONT_SIZE_B_LEFT_YLABEL = 9
FONT_SIZE_B_LEFT_YTICK = 9
FONT_SIZE_SUBPLOT_TAG = 9

BOLD_AXES_LABEL = False
BOLD_AXES_TITLE = False
BOLD_GLOBAL_XLABEL = False
BOLD_XTICK = False
BOLD_YTICK = False
BOLD_BAR_DELTA_LABEL = True
BOLD_A_POINT_LABEL = True
BOLD_SUBPLOT_TAG = True
BOLD_LEGEND = False

SUBPLOT_MARGIN_LEFT = 0.18
SUBPLOT_MARGIN_RIGHT = 0.82
SUBPLOT_MARGIN_TOP = 0.98
SUBPLOT_MARGIN_BOTTOM_A = 0.28
SUBPLOT_MARGIN_BOTTOM_B = 0.28
SUBPLOT_AB_GAP = 0.15
SUBPLOT_AB_WIDTH_RATIO = (1.2, 1)
BAR_WIDTH = 0.2
BAR_EDGE_LINEWIDTH = 0.2
BAR_GROUP_GAP = 1.0
LINE_WIDTH = 1
A_MARKER_SIZE = 3
A_SUBPLOT_Y_TOP_MULTIPLIER = 10000
A_SUBPLOT_Y_BOTTOM_MULTIPLIER = 2
A_SUBPLOT_X_MARGIN = 0.3
A_SUBPLOT_XTICK_PAD = 2
A_SUBPLOT_YLABEL_PAD = 5
A_SUBPLOT_YTICK_PAD = 1
FONT_SIZE_A_YTICK = 9
A_SUBPLOT_SHOW_POINT_LABELS = False
A_SUBPLOT_SHOW_ARROW_PERCENT = True
A_SUBPLOT_ARROW_LENGTH_RATIO = 0.99999
FONT_SIZE_A_ARROW_LABEL = 9
BOLD_A_ARROW_LABEL = True
A_SUBPLOT_ARROW_Y_OFFSET = 0.01
A_SUBPLOT_ARROW_TEXT_X_OFFSET = 0.2
A_SUBPLOT_ARROW_TEXT_Y_OFFSET = 0.002
A_SUBPLOT_ARROW_LABEL_STYLE = 'reduce'
LEGEND_LOC = 'upper right'
LEGEND_BBOX_ANCHOR_A = (0.9, 1.0)
LEGEND_BBOX_ANCHOR_B = (0.9, 1)
LEGEND_LABELSPACING = 0.3
FONT_SIZE_LEGEND_B = 9
LEGEND_LABELSPACING_B = 0.2
LEGEND_B_HANDLELENGTH = 1
LEGEND_B_HANDLETEXTPAD = 0.5
LEGEND_ZORDER = 999
B_SUBPLOT_LEFT_YMAX = 1300
B_SUBPLOT_RIGHT_YMAX = 2.5*1e11
B_SUBPLOT_LEFT_YLABEL_PAD = 0
B_SUBPLOT_LEFT_TICK_PAD = 0
B_SUBPLOT_RIGHT_YLABEL_PAD = 12
B_SUBPLOT_RIGHT_TICK_PAD = 0
FONT_SIZE_B_RIGHT_YLABEL = 9
FONT_SIZE_B_RIGHT_YTICK = 9
B_SUBPLOT_XTICK_PAD = 10


def fontweight_from_bool(is_bold: bool) -> str:
    return 'semibold' if is_bold else 'normal'


def _subplot_tag_fontprop():
    from matplotlib.font_manager import FontProperties
    return FontProperties(
        family='Gill Sans',
        weight='semibold' if BOLD_SUBPLOT_TAG else 'normal',
        size=FONT_SIZE_SUBPLOT_TAG,
    )

def apply_tick_label_weight(ax):
    for lb in ax.get_xticklabels():
        lb.set_fontweight(fontweight_from_bool(BOLD_XTICK))
    for lb in ax.get_yticklabels():
        lb.set_fontweight(fontweight_from_bool(BOLD_YTICK))

LEGEND_PROP = {'size': FONT_SIZE_LEGEND, 'weight': fontweight_from_bool(BOLD_LEGEND)}
LEGEND_PROP_B = {'size': FONT_SIZE_LEGEND_B, 'weight': fontweight_from_bool(BOLD_LEGEND)}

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
data_dir = script_dir
output_dir = script_dir

BUILD_TIME_FILE = os.path.join(data_dir, 'build-time.csv')
DIST_NUM_FILE = os.path.join(data_dir, 'dist_num.csv')

DIMENSIONS = [128, 256, 384, 512]

GRID_SEARCH_COLOR = '#BFD7E9'
DIST_CACHE_COLOR = '#FEE0B5'
GRID_SEARCH_LINE_COLOR = '#4A90B8'
DIST_CACHE_LINE_COLOR = '#D4953A'

def format_y_value(value):
    if value == 0:
        return '0'
    elif abs(value) >= 1000:
        k_value = round(value / 1000)
        return f'{k_value}k'
    else:
        return f'{int(round(value))}'

def format_large_value(value):
    if value == 0:
        return '0'
    elif abs(value) >= 1e9:
        b_value = round(value / 1e9)
        return f'{b_value}B'
    elif abs(value) >= 1e6:
        m_value = round(value / 1e6)
        return f'{m_value}M'
    elif abs(value) >= 1000:
        k_value = round(value / 1000)
        return f'{k_value}k'
    else:
        return f'{int(round(value))}'

def plot_memory_formula_subplot(ax):
    n_values = [10**4, 10**6, 10**8, 10**10]
    W = 100

    naive_space_bytes = []
    interval_space_bytes = []
    for n in n_values:
        logn = np.log2(n)
        naive_dist_count = n * logn * 100.0
        naive_space_b = naive_dist_count * 8.0
        naive_space_bytes.append(naive_space_b)

        interval_dist_count = W * logn * 100.0
        interval_space_b = interval_dist_count * 8.0
        interval_space_bytes.append(interval_space_b)

    x = np.arange(len(n_values))

    ax.plot(x, naive_space_bytes, marker='o', color=GRID_SEARCH_LINE_COLOR, label='Naive', linewidth=LINE_WIDTH, markersize=A_MARKER_SIZE)
    ax.plot(x, interval_space_bytes, marker='s', color=DIST_CACHE_LINE_COLOR, label='Interval', linewidth=LINE_WIDTH, markersize=A_MARKER_SIZE)

    def human_bytes(num):
        num = float(num)
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if abs(num) < 1024.0 or unit == 'TB':
                if unit == 'B':
                    return f'{num:.0f}{unit}'
                return f'{num:.1f}{unit}'
            num /= 1024.0

    if A_SUBPLOT_SHOW_POINT_LABELS:
        for i, (nb, ib) in enumerate(zip(naive_space_bytes, interval_space_bytes)):
            ax.text(x[i], nb * 1.2, human_bytes(nb), ha='center', va='bottom', fontsize=FONT_SIZE_A_POINT_LABEL, fontweight=fontweight_from_bool(BOLD_A_POINT_LABEL), color=GRID_SEARCH_LINE_COLOR)
            ax.text(x[i], ib * 1.2, human_bytes(ib), ha='center', va='bottom', fontsize=FONT_SIZE_A_POINT_LABEL, fontweight=fontweight_from_bool(BOLD_A_POINT_LABEL), color=DIST_CACHE_LINE_COLOR)

    if A_SUBPLOT_SHOW_ARROW_PERCENT:
        i_last = len(n_values) - 1
        nb_last = naive_space_bytes[i_last]
        ib_last = interval_space_bytes[i_last]
        if nb_last > 0:
            pct = (nb_last - ib_last) / nb_last * 100
            pct_str = '>99%' if pct >= 99 else f'−{pct:.0f}%'
            style = A_SUBPLOT_ARROW_LABEL_STYLE
            if style == 'plain':
                label = pct_str
            elif style == 'minus':
                label = '−>99%' if pct >= 99 else pct_str
            elif style == 'arrow_space':
                label = rf'$\downarrow$ {pct_str}'
            elif style == 'arrow_end':
                label = rf'{pct_str}$\downarrow$'
            elif style == 'save':
                label = f'Save {pct_str}'
            elif style == 'reduce':
                label = f'reduce {pct_str}'
            elif style == 'chinese':
                label = f'Reduction {pct_str}'
            else:
                label = pct_str
            x_arrow = x[i_last]
            x_text = x_arrow - A_SUBPLOT_ARROW_TEXT_X_OFFSET
            arrow_end_y = nb_last - (nb_last - ib_last) * A_SUBPLOT_ARROW_LENGTH_RATIO
            y_start = nb_last * A_SUBPLOT_ARROW_Y_OFFSET
            y_end = arrow_end_y * A_SUBPLOT_ARROW_Y_OFFSET
            ax.annotate(
                '',
                xy=(x_arrow, y_end),
                xytext=(x_arrow, y_start),
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2),
            )
            y_text = y_start * A_SUBPLOT_ARROW_TEXT_Y_OFFSET
            ax.text(
                x_text, y_text, label,
                ha='right', va='top',
                fontsize=FONT_SIZE_A_ARROW_LABEL,
                fontweight=fontweight_from_bool(BOLD_A_ARROW_LABEL),
                color='darkred',
            )

    ax.set_xticks(x)
    ax.set_xticklabels([r'$10^{4}$', r'$10^{6}$', r'$10^{8}$', r'$10^{10}$'])
    ax.tick_params(axis='x', pad=A_SUBPLOT_XTICK_PAD)
    ax.set_xlim(left=x[0] - A_SUBPLOT_X_MARGIN, right=x[-1] + A_SUBPLOT_X_MARGIN)
    ax.set_ylabel('Distance storage', fontsize=FONT_SIZE_A_AXES_LABEL, fontweight=fontweight_from_bool(BOLD_AXES_LABEL), labelpad=A_SUBPLOT_YLABEL_PAD)
    ax.set_xlabel('Dataset size', fontsize=FONT_SIZE_A_AXES_LABEL, fontweight=fontweight_from_bool(BOLD_AXES_LABEL), labelpad=0)
    ax.set_yscale('log')
    y_ticks = [1024**2, 1024**3, 1024**4, 1024**5]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(['1MB', '1GB', '1TB', '1PB'])
    ax.tick_params(axis='y', pad=A_SUBPLOT_YTICK_PAD, labelsize=FONT_SIZE_A_YTICK)
    ax.set_ylim(bottom=1024**2 / A_SUBPLOT_Y_BOTTOM_MULTIPLIER, top=1024**5 * A_SUBPLOT_Y_TOP_MULTIPLIER)
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    leg = ax.legend(loc=LEGEND_LOC, bbox_to_anchor=LEGEND_BBOX_ANCHOR_A, frameon=False, prop=LEGEND_PROP, labelspacing=LEGEND_LABELSPACING)
    leg.set_zorder(LEGEND_ZORDER)
    apply_tick_label_weight(ax)
    ax.text(
        0.02,
        0.98,
        '(a)',
        transform=ax.transAxes,
        fontproperties=_subplot_tag_fontprop(),
        color='darkred',
        verticalalignment='top',
        horizontalalignment='left',
    )

def plot_hitrate_subplot(ax):
    cache_modes_path = Path(script_dir) / "cache-modes.csv"
    cache_modes = pd.read_csv(cache_modes_path).set_index("method")
    for method in ("global_cache", "queue"):
        if method not in cache_modes.index:
            raise ValueError(f"{cache_modes_path}: missing method {method}")
    HIT_RATIO_NAIVE = float(cache_modes.loc["global_cache", "cache_hit_ratio"])
    HIT_RATIO_INTERVAL = float(cache_modes.loc["queue", "cache_hit_ratio"])
    BUILD_TIME_NAIVE = float(cache_modes.loc["global_cache", "build_s"])
    BUILD_TIME_INTERVAL = float(cache_modes.loc["queue", "build_s"])

    labels = ['Naive', 'Interval']
    hit_values = [HIT_RATIO_NAIVE * 100, HIT_RATIO_INTERVAL * 100]
    colors = [GRID_SEARCH_COLOR, DIST_CACHE_COLOR]
    x = np.arange(len(labels))
    bar_width = 0.45

    bars = ax.bar(x, hit_values, bar_width, color=colors, edgecolor='black', linewidth=BAR_EDGE_LINEWIDTH)

    for i, (bar, val) in enumerate(zip(bars, hit_values)):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.8,
                f'{round(val)}%', ha='center', va='bottom',
                fontsize=FONT_SIZE_BAR_DELTA_LABEL,
                fontweight=fontweight_from_bool(BOLD_BAR_DELTA_LABEL))

    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.set_ylabel('Cache hit ratio (%)', fontsize=FONT_SIZE_B_LEFT_YLABEL,
                  rotation=-90, labelpad=B_SUBPLOT_RIGHT_YLABEL_PAD, y=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE_XTICK)
    ax.tick_params(axis='x', pad=A_SUBPLOT_XTICK_PAD)
    ax.set_xlabel('Cache strategy', fontsize=FONT_SIZE_A_AXES_LABEL, fontweight=fontweight_from_bool(BOLD_AXES_LABEL), labelpad=0)
    ax.tick_params(axis='y', pad=1, labelsize=FONT_SIZE_B_LEFT_YTICK)
    ax.set_ylim(0, 115)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    apply_tick_label_weight(ax)

    ax.text(
        0.02,
        0.98,
        '(b)',
        transform=ax.transAxes,
        fontproperties=_subplot_tag_fontprop(),
        color='darkred',
        verticalalignment='top',
        horizontalalignment='left',
    )
    return HIT_RATIO_NAIVE, HIT_RATIO_INTERVAL, BUILD_TIME_NAIVE, BUILD_TIME_INTERVAL

def main():

    fig_width = 3.5
    fig_height = 1.2

    from matplotlib import gridspec
    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=list(SUBPLOT_AB_WIDTH_RATIO), wspace=SUBPLOT_AB_GAP)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]

    plt.subplots_adjust(left=SUBPLOT_MARGIN_LEFT, right=SUBPLOT_MARGIN_RIGHT, top=SUBPLOT_MARGIN_TOP, bottom=min(SUBPLOT_MARGIN_BOTTOM_A, SUBPLOT_MARGIN_BOTTOM_B))
    for ax, bottom_val in zip(axes, [SUBPLOT_MARGIN_BOTTOM_A, SUBPLOT_MARGIN_BOTTOM_B]):
        pos = ax.get_position()
        ax.set_position([pos.x0, bottom_val, pos.width, SUBPLOT_MARGIN_TOP - bottom_val])

    plot_memory_formula_subplot(axes[0])

    hit_summary = plot_hitrate_subplot(axes[1])
    
    fig.align_xlabels(axes)

    output_path = os.path.join(output_dir, 'tech1_comparison.pdf')
    replaced = save_pdf_if_size_changed(plt, output_path, dpi=300)
    print(f"Figure saved to: {output_path}" if replaced else f"Same size, keep: {output_path}")

    print("\nHit Ratio Summary (SIFT-10M):")
    hit_naive, hit_interval, time_naive, time_interval = hit_summary
    print(f"  Naive cache:    {hit_naive * 100:.1f}%  (build time: {time_naive:.1f}s)")
    print(f"  Interval cache: {hit_interval * 100:.1f}%  (build time: {time_interval:.1f}s)")

if __name__ == '__main__':
    main()
