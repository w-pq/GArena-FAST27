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
FONT_SIZE_SUBPLOT_TAG = 9

BOLD_AXES_LABEL = False
BOLD_AXES_TITLE = False
BOLD_STRATEGY_TICK_LABEL = False
BOLD_BAR_DELTA_LABEL = True
BOLD_SUBPLOT_TAG = True
BOLD_LEGEND = False

Y_LABELPAD = 6
SUBPLOT_A_SHIFT = 0.05
SUBPLOT_B_SHIFT = 0.03

LEGEND_X_OFFSET_A = 0.0
LEGEND_Y_OFFSET_A = 0.03
LEGEND_X_OFFSET_B = 0.0
LEGEND_Y_OFFSET_B = 0.03
LEGEND_HANDLELENGTH = 0.8
LEGEND_HANDLETEXTPAD = 0.3
LEGEND_NCOL_A = 2
LEGEND_NCOL_B = 3
LEGEND_COLUMNSPACING = 0.6

SUBPLOTS_BOTTOM = 0.24
X_LABELPAD = 1
X_TICK_PAD = 0

SUBPLOTS_TOP = 0.80

Y_AXIS_MAX = 16000

BAR_DELTA_Y_BASE = 3300
BAR_DELTA_Y_STEP = 3600
BAR_X_PAD_LEFT = 0.55
BAR_X_PAD_RIGHT = 0.75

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
data_dir = script_dir
output_dir = script_dir

total_times_file = os.path.join(data_dir, 'total_build_times.csv')
breakdown_data_file = os.path.join(data_dir, 'breakdown_data.csv')

STRATEGY_COLORS = {
    'Grid Search': '#BFD7E9',
    'Grid Search + Pruning': '#D9D9D9',
    'Grid Search + Cache': '#FEE0B5',
    'Grid Search + Cache + Pruning': '#D5EECF',
}

STRATEGY_ORDER = [
    'Grid Search',
    'Grid Search + Pruning',
    'Grid Search + Cache',
    'Grid Search + Cache + Pruning',
]
STRATEGY_SHORT_LABELS = ['Grid', '+P', '+C', '+C+P']

RECALL_THRESHOLDS = [0.85, 0.9, 0.95]

BREAKDOWN_COLORS = {
    'Distance Calculation': '#BFD7E9',
    'Write Distance Cache': '#E4D5E9',
    'Read Distance Cache': '#FDC2BB',
    'Pre-screening': '#95A75D',
    'Other': '#FFFED5',
}

def format_y_value(value):
    if abs(value) >= 1000:
        return f'{value / 1000:g}k'
    return f'{int(round(value))}'

def load_total_build_times():
    if not os.path.exists(total_times_file):
        print(f"Missing file: {total_times_file}")
        print("Generate the plotting data with the corresponding AE script first.")
        sys.exit(1)

    df = pd.read_csv(total_times_file)

    results = {}
    for _, row in df.iterrows():
        recall = row['recall_threshold']
        results[recall] = {
            'Grid Search': row['gridsearch_time'],
            'Grid Search + Pruning': row['grid_pruning_time'],
            'Grid Search + Cache': row['cache_time'],
            'Grid Search + Cache + Pruning': row['cache_pruning_time'],
        }

    return results

def load_breakdown_data():
    if not os.path.exists(breakdown_data_file):
        print(f"Missing file: {breakdown_data_file}")
        print("Generate the plotting data with the corresponding AE script first.")
        sys.exit(1)

    df = pd.read_csv(breakdown_data_file)

    breakdown_results = {}
    strategy_map = {
        'gridsearch': 'Grid Search',
        'grid_pruning': 'Grid Search + Pruning',
        'cache': 'Grid Search + Cache',
        'cache_pruning': 'Grid Search + Cache + Pruning',
    }

    for _, row in df.iterrows():
        strategy = strategy_map[row['strategy']]
        breakdown_results[strategy] = {
            'total': row['total_time'],
            'parts': {
                'Distance Calculation': row['distance_calculation'],
                'Write Distance Cache': row['write_distance_cache'],
                'Read Distance Cache': row['read_distance_cache'],
                'Pre-screening': row['pre_screening'],
                'Other': row['other'],
            }
        }

    return breakdown_results

def compact_labelspacing():
    labelspacing_reduction = 0.2 * 72 / FONT_SIZE_LEGEND
    return max(0.1, 0.5 - labelspacing_reduction)


def row_major(items, ncol):
    nrow = int(np.ceil(len(items) / ncol))
    reordered = []
    for col in range(ncol):
        for row in range(nrow):
            idx = row * ncol + col
            if idx < len(items):
                reordered.append(items[idx])
    return reordered


def add_legend_above(ax, handles, labels, ncol, x_offset, y_offset):
    handles = row_major(handles, ncol)
    labels = row_major(labels, ncol)
    ax.legend(
        handles,
        labels,
        loc='lower left',
        bbox_to_anchor=(x_offset, 1.0 + y_offset),
        frameon=False,
        fontsize=FONT_SIZE_LEGEND,
        ncol=ncol,
        labelspacing=compact_labelspacing(),
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
        borderpad=0.0,
        borderaxespad=0.0,
    )


def plot_ablation_subplot(ax, total_times):
    recall_thresholds = RECALL_THRESHOLDS
    strategies = STRATEGY_ORDER
    legend_labels = STRATEGY_SHORT_LABELS

    x = np.arange(len(recall_thresholds))
    width = 0.2

    for i, strategy in enumerate(strategies):
        values = [total_times[recall][strategy] for recall in recall_thresholds]
        offset = (i - len(strategies) / 2 + 0.5) * width
        ax.bar(x + offset, values, width,
               label=legend_labels[i],
               color=STRATEGY_COLORS[strategy],
               alpha=0.8, edgecolor='black', linewidth=0.5)

        if i == 0:
            continue
        y_pos = BAR_DELTA_Y_BASE + (len(strategies) - 1 - i) * BAR_DELTA_Y_STEP
        gridsearch_values = [total_times[recall][strategies[0]] for recall in recall_thresholds]
        for j, (val, grid_val) in enumerate(zip(values, gridsearch_values)):
            if grid_val <= 0:
                continue
            reduction_pct = ((grid_val - val) / grid_val) * 100
            ax.text(
                x[j] + offset,
                y_pos / Y_AXIS_MAX,
                f'-{reduction_pct:.0f}%',
                transform=ax.get_xaxis_transform(),
                ha='center',
                va='bottom',
                fontsize=FONT_SIZE_BAR_DELTA_LABEL,
                fontweight=fontweight_from_bool(BOLD_BAR_DELTA_LABEL),
                color='darkred',
            )

    ax.set_xlabel('Recall', fontsize=FONT_SIZE_AXES_LABEL, fontweight=fontweight_from_bool(BOLD_AXES_LABEL), labelpad=X_LABELPAD)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{r:.2f}' for r in recall_thresholds])
    ax.set_xlim(-BAR_X_PAD_LEFT, len(recall_thresholds) - 1 + BAR_X_PAD_RIGHT)
    ax.tick_params(axis='x', pad=X_TICK_PAD)

    ax.set_ylabel('Tuning time (s)', fontsize=FONT_SIZE_AXES_LABEL, fontweight=fontweight_from_bool(BOLD_AXES_LABEL), labelpad=Y_LABELPAD)

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format_y_value(x)))

    handles, labels = ax.get_legend_handles_labels()
    add_legend_above(ax, handles, labels, LEGEND_NCOL_A, LEGEND_X_OFFSET_A, LEGEND_Y_OFFSET_A)

    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)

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

def plot_breakdown_subplot(ax, breakdown_data):
    strategies = STRATEGY_ORDER
    part_names = ['Distance Calculation', 'Write Distance Cache', 'Read Distance Cache', 'Pre-screening', 'Other']
    legend_labels = ['Dist', 'Write', 'Read', 'Pre', 'Other']
    
    x = np.arange(len(strategies))
    width = 0.4
    
    bottoms = np.zeros(len(strategies))
    
    for i, part_name in enumerate(part_names):
        values = [breakdown_data[strategy]['parts'][part_name] for strategy in strategies]
        bars = ax.bar(x, values, width,
                     bottom=bottoms,
                     label=legend_labels[i],
                     color=BREAKDOWN_COLORS[part_name],
                     alpha=0.8, edgecolor='black', linewidth=0.5)
        bottoms += values
    
    ax.set_xlabel('Strategy', fontsize=FONT_SIZE_AXES_LABEL, fontweight=fontweight_from_bool(BOLD_AXES_LABEL), labelpad=X_LABELPAD)
    ax.set_xticks(x)
    ax.set_xticklabels(
        STRATEGY_SHORT_LABELS,
        fontweight=fontweight_from_bool(BOLD_STRATEGY_TICK_LABEL),
    )
    ax.tick_params(axis='x', pad=X_TICK_PAD)
    
    
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format_y_value(x)))

    ax.set_yticklabels([])
    ax.set_ylabel('')
    
    handles, labels = ax.get_legend_handles_labels()
    add_legend_above(ax, handles, labels, LEGEND_NCOL_B, LEGEND_X_OFFSET_B, LEGEND_Y_OFFSET_B)
    
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)

    cp_index = len(strategies) - 1
    cp_strategy = strategies[cp_index]
    cp_parts = breakdown_data[cp_strategy]['parts']
    cp_total = breakdown_data[cp_strategy]['total']

    inset_ax = ax.inset_axes([0.70, 0.42, 0.16, 0.50])

    inset_x = [0]
    inset_width = 0.3
    inset_bottom = 0.0
    for part_name in part_names:
        val = cp_parts[part_name]
        inset_ax.bar(inset_x, val, inset_width,
                     bottom=inset_bottom,
                     color=BREAKDOWN_COLORS[part_name],
                     alpha=0.8, edgecolor='black', linewidth=0.5)
        inset_bottom += val

    inset_ax.set_xticks([])
    inset_ax.set_xlim(-0.35, 0.35)
    inset_ax.set_ylim(0, cp_total * 1.05)
    inset_ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format_y_value(x)))
    inset_ax.tick_params(axis='y', labelsize=FONT_SIZE_YTICK, length=2, pad=1)
    inset_ax.set_axisbelow(True)
    inset_ax.grid(True, alpha=0.2, linestyle='--', axis='y')
    for spine in inset_ax.spines.values():
        spine.set_linewidth(0.8)

    ax.annotate(
        '',
        xy=(0.78, 0.42),
        xytext=(cp_index, cp_total),
        xycoords='axes fraction',
        textcoords='data',
        arrowprops=dict(
            arrowstyle='->,head_width=0.15,head_length=0.1',
            color='black',
            lw=0.8,
        ),
    )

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

def plot_exp4_ablation():
    total_times = load_total_build_times()
    breakdown_data = load_breakdown_data()
    
    fig_width = 3.5
    fig_height = 1.40
    
    from matplotlib import gridspec
    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1, 1], wspace=0.15)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
    
    plt.subplots_adjust(left=0.10, right=0.95, top=SUBPLOTS_TOP, bottom=SUBPLOTS_BOTTOM)
    
    pos0 = axes[0].get_position()
    axes[0].set_position([pos0.x0 + SUBPLOT_A_SHIFT, pos0.y0, pos0.width, pos0.height])
    pos1 = axes[1].get_position()
    axes[1].set_position([pos1.x0 + SUBPLOT_B_SHIFT, pos1.y0, pos1.width, pos1.height])

    plot_breakdown_subplot(axes[1], breakdown_data)
    plot_ablation_subplot(axes[0], total_times)
    peak = max(ax.dataLim.ymax for ax in axes)
    upper = max(Y_AXIS_MAX, np.ceil(peak * 1.15 / 1000) * 1000)
    for ax in axes:
        ax.set_ylim(0, upper)
        ax.set_yticks(np.arange(0, upper, 5000))
    
    output_path = os.path.join(output_dir, 'ablation.pdf')
    replaced = save_pdf_if_size_changed(plt, output_path, dpi=300)
    print(f"Saved {output_path}" if replaced else f"Unchanged: {output_path}")

    preview_path = os.environ.get('ABLATION_PREVIEW_PNG')
    if preview_path:
        plt.savefig(preview_path, format='png', dpi=400)
        print(f"Saved preview to {preview_path}")

    plt.close()

if __name__ == '__main__':
    plot_exp4_ablation()
