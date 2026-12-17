#!/usr/bin/env python3
import csv
import random

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import FuncFormatter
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
FONT_SIZE_SUBPLOT_TITLE = 9
FONT_SIZE_SUBPLOT_TAG = 9
FONT_SIZE_TURNING_POINT_LABEL = 9

BOLD_AXES_LABEL = False
BOLD_GLOBAL_XLABEL = False
BOLD_SUBPLOT_TITLE = False
BOLD_SUBPLOT_TAG = True
BOLD_TURNING_POINT_LABEL = True
BOLD_AXES_TITLE = False
BOLD_XTICK = False
BOLD_YTICK = False
BOLD_LEGEND = False


def fontweight_from_bool(is_bold: bool) -> str:
    return 'semibold' if is_bold else 'normal'


def _subplot_tag_fontprop():
    from matplotlib.font_manager import FontProperties
    return FontProperties(
        family='Gill Sans',
        weight='semibold' if BOLD_SUBPLOT_TAG else 'normal',
        size=FONT_SIZE_SUBPLOT_TAG,
    )


X_LABEL_TUNING_TIME = 'Cumulative Tuning time (s)'
Y_LABEL_BEST_THROUGHPUT = 'Best QPS'
Y_LABEL_BEST_LATENCY = 'Best Latency (ms)'

Y_LABEL_X_AXESFRAC = -0.25
Y_LABEL_Y_AXESFRAC = 0.30

LINE_WIDTH_AXES = 1.2
LINE_WIDTH_PLOT = 1.0
LINE_WIDTH_GRID = 0.8
LINE_WIDTH_LEGEND = 1.2

PLOT_LINE_ALPHA = 0.85
PLOT_MARKER_SIZE = 2
PLOT_MARKER_EVERY = 9

enforce_gill_sans()
matplotlib.rcParams['font.size'] = FONT_SIZE_DEFAULT_TEXT
matplotlib.rcParams['axes.linewidth'] = LINE_WIDTH_AXES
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
project_root = os.path.abspath(os.path.join(script_dir, '../..'))

MULTI_ORDER_BASELINES = {
    0.90: Path(__file__).resolve().parent / 'sift1b_0.01_hnsw_baseline_topk100_recall0.9_225.csv',
    0.95: Path(__file__).resolve().parent / 'sift1b_0.01_hnsw_baseline_topk100_recall0.95_225.csv',
}
MULTI_ORDER_RANDOM_SEED = 20260821
MULTI_ORDER_BATCH_SIZE = 10

X_AXIS_LOG_SCALE = True

X_AXIS_SYMLOG_LINTHRESH = 150
X_AXIS_RIGHT_MARGIN_FACTOR = 1.80

STRATEGY_COLORS = {
    'Bayesian Optimization': '#4A90B8',
    'GArena w/o Pruning': '#D4953A',
    'GArena w/ Pruning': '#95A75D',
    'Random Search': '#C77CFF',
    'Coarse-to-Fine': '#D95F59',
}

STRATEGY_DISPLAY_NAMES = {
    'Bayesian Optimization': 'VDTuner',
    'GArena w/o Pruning': 'GA w/o Pruning',
    'GArena w/ Pruning': 'GA w/ Pruning',
    'Random Search': 'Random Search',
    'Coarse-to-Fine': 'Coarse-to-Fine',
}

STRATEGY_ORDER = [
    'Bayesian Optimization',
    'GArena w/o Pruning',
    'GArena w/ Pruning',
    'Random Search',
    'Coarse-to-Fine',
]

LEGEND_STRATEGY_ORDER = [
    'Bayesian Optimization',
    'GArena w/ Pruning',
    'Coarse-to-Fine',
    'GArena w/o Pruning',
    'Random Search',
]

GARENA_STRATEGIES = {'GArena w/o Pruning', 'GArena w/ Pruning'}

STRATEGY_LINESTYLE = '-'

SHOW_TURNING_POINT_MARKERS = True
TURNING_POINT_LINESTYLE = '--'
TURNING_POINT_LINEWIDTH = 0.8
TURNING_POINT_LINE_ALPHA = 0.55
TURNING_POINT_LABEL_ROTATION = 45
TURNING_POINT_LABEL_Y_BASE_AXESFRAC = 0.04
TURNING_POINT_LABEL_Y_STEP_AXESFRAC = 0.12
TURNING_POINT_GARENA_LABEL_Y_OFFSET_AXESFRAC = -0.165
TURNING_POINT_GARENA_PRUNING_EXTRA_OFFSET_AXESFRAC = -0.04
TURNING_POINT_RANDOM_SEARCH_OFFSET_AXESFRAC = 0.06
SUBPLOT_TITLE_BELOW_AXES_IN = 0.22
LEGEND_Y_OFFSET_IN = 0.03


def format_time_label(seconds: float) -> str:
    if seconds is None or pd.isna(seconds):
        return ''
    seconds = float(seconds)
    if seconds >= 3600:
        value, suffix = seconds / 3600.0, 'h'
    else:
        value, suffix = seconds / 60.0, 'min'
    if abs(value - round(value)) < 0.05:
        return f'{round(value):.0f}{suffix}'
    return f'{value:.1f}{suffix}'


def find_first_point_reaching_final_best(strategy_df: pd.DataFrame, metric_type: str):
    if len(strategy_df) == 0:
        return None, None

    strategy_df = strategy_df.sort_values('cumulative_time').reset_index(drop=True)
    final_best = strategy_df['best_performance'].iloc[-1]

    eps = 1e-9
    if metric_type == 'QPS':
        mask = strategy_df['best_performance'] >= (final_best - eps)
    else:
        mask = strategy_df['best_performance'] <= (final_best + eps)

    if mask.any():
        idx = int(np.argmax(mask.to_numpy()))
        return float(strategy_df['cumulative_time'].iloc[idx]), float(strategy_df['best_performance'].iloc[idx])

    if metric_type == 'QPS':
        idx = int(strategy_df['best_performance'].to_numpy().argmax())
    else:
        idx = int(strategy_df['best_performance'].to_numpy().argmin())
    return float(strategy_df['cumulative_time'].iloc[idx]), float(strategy_df['best_performance'].iloc[idx])


def format_y_value(value):
    if value == 0:
        return '0'
    elif abs(value) >= 1000:
        k_value = round(value / 1000)
        return f'{k_value}k'
    else:
        return f'{int(round(value))}'


def _baseline_order_rows(rows, coarse_to_fine=False):
    if coarse_to_fine:
        by_m = {}
        for row in rows:
            by_m.setdefault(int(row['M']), []).append(row)
        anchor_qps = {
            m: next(r['performance_value'] for r in group
                    if r['efConstruction'] == 32)
            for m, group in by_m.items()
        }
        ranked_m = sorted(by_m, key=lambda m: (-anchor_qps[m], m))
        ordered = [next(r for r in by_m[m] if r['efConstruction'] == 32)
                   for m in ranked_m]
        for m in ranked_m:
            ordered.extend(sorted(
                (r for r in by_m[m] if r['efConstruction'] != 32),
                key=lambda r: r['efConstruction']))
        return ordered
    return random.Random(MULTI_ORDER_RANDOM_SEED).sample(rows, len(rows))


def load_multi_order_baselines() -> pd.DataFrame:
    if not all(path.exists() for path in MULTI_ORDER_BASELINES.values()):
        return pd.DataFrame()
    records = []
    for recall, baseline_path in MULTI_ORDER_BASELINES.items():
        with baseline_path.open(newline='') as handle:
            source_rows = list(csv.DictReader(handle))
        required = {'M', 'efConstruction', 'build_time', 'performance_value'}
        if not source_rows or not required.issubset(source_rows[0]):
            return pd.DataFrame()
        rows = [
            {
                'M': int(r['M']),
                'efConstruction': int(r['efConstruction']),
                'build_time': float(r['build_time']),
                'performance_value': float(r['performance_value']),
            }
            for r in source_rows
        ]
        for strategy, coarse in (('Random Search', False), ('Coarse-to-Fine', True)):
            ordered = _baseline_order_rows(rows, coarse_to_fine=coarse)
            elapsed = 0.0
            best = 0.0
            for start in range(0, len(ordered), MULTI_ORDER_BATCH_SIZE):
                batch = ordered[start:start + MULTI_ORDER_BATCH_SIZE]
                elapsed += sum(r['build_time'] for r in batch)
                best = max(best, *(r['performance_value'] for r in batch))
                records.append({
                    'dataset': 'sift10m',
                    'query_threads': 384,
                    'topK': 100,
                    'recall_threshold': recall,
                    'metric_type': 'QPS',
                    'strategy': strategy,
                    'cumulative_time': elapsed,
                    'best_performance': best,
                })
    return pd.DataFrame.from_records(records)


def format_symlog_xtick(value, _pos=None):
    if value == 0:
        return '0'
    if value < 0:
        return ''
    try:
        k = int(round(np.log10(value)))
    except Exception:
        return ''
    if abs(value - (10 ** k)) > 1e-6:
        return ''
    return rf'$10^{{{k}}}$'


def prepare_curve_points(strategy_df: pd.DataFrame, strategy: str):
    strategy_df = strategy_df.sort_values('cumulative_time').reset_index(drop=True)
    positive = strategy_df['cumulative_time'] > 0
    if not positive.any():
        return strategy_df

    first_idx = int(np.flatnonzero(positive.to_numpy())[0])
    first = strategy_df.iloc[first_idx]
    tail = strategy_df.iloc[first_idx:].copy()
    prefix = pd.DataFrame(
        {
            'cumulative_time': [0.0, float(first['cumulative_time'])]
            if strategy in GARENA_STRATEGIES
            else [0.0],
            'best_performance': [0.0, 0.0]
            if strategy in GARENA_STRATEGIES
            else [0.0],
        }
    )
    return pd.concat([prefix, tail], ignore_index=True)


def set_symlog_xticks(ax, max_x: float):
    if max_x is None or pd.isna(max_x) or max_x <= 0:
        xticks = [0, 10**2]
    else:
        max_pow = int(np.floor(np.log10(max_x)))
        max_pow = max(max_pow, 2)
        xticks = [0] + [10 ** p for p in range(2, max_pow + 1)]
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(FuncFormatter(format_symlog_xtick))
    ax.minorticks_off()


def plot_performance_buildtime(df, ax, dataset_name, query_config, show_legend=True, show_ylabel=True, show_xlabel=True, show_title=True):
    query_threads, topK, recall_threshold, metric_type = query_config
    
    query_threads_int = int(query_threads) if isinstance(query_threads, str) else query_threads
    
    plot_df = df[
        (df['dataset'] == dataset_name) &
        (df['query_threads'] == query_threads_int) &
        (df['topK'] == topK) &
        (df['recall_threshold'] == recall_threshold) &
        (df['metric_type'] == metric_type)
    ].copy()
    
    if len(plot_df) == 0:
        print(f"Warning: no data for {dataset_name} with {query_config}")
        return
    
    strategies = plot_df['strategy'].unique().tolist()
    strategies = [s for s in STRATEGY_ORDER if s in strategies]

    turning_points = {}
    for strategy in strategies:
        strategy_df = plot_df[plot_df['strategy'] == strategy].copy()
        strategy_df = prepare_curve_points(strategy_df, strategy)
        turning_points[strategy] = find_first_point_reaching_final_best(strategy_df, metric_type)[0]
    time_order = sorted(
        strategies,
        key=lambda s: (turning_points.get(s, float('inf')), STRATEGY_ORDER.index(s)),
    )
    turning_point_rank = {
        strategy: len(time_order) - 1 - rank
        for rank, strategy in enumerate(time_order)
    }
    
    for strategy_idx, strategy in enumerate(strategies):
        strategy_df = plot_df[plot_df['strategy'] == strategy].copy()
        
        if len(strategy_df) == 0:
            continue
        
        strategy_df = strategy_df.sort_values('cumulative_time').reset_index(drop=True)

        strategy_df = prepare_curve_points(strategy_df, strategy)

        strategy_color = STRATEGY_COLORS.get(strategy, '#808080')
        
        ax.plot(
            strategy_df['cumulative_time'],
            strategy_df['best_performance'],
            label=STRATEGY_DISPLAY_NAMES.get(strategy, strategy),
            color=strategy_color,
            linestyle=STRATEGY_LINESTYLE,
            marker=None,
            linewidth=LINE_WIDTH_PLOT,
            alpha=PLOT_LINE_ALPHA
        )

        if SHOW_TURNING_POINT_MARKERS:
            turning_time, turning_y = find_first_point_reaching_final_best(strategy_df, metric_type)
            if turning_time is not None and turning_y is not None:
                y0 = 0.0
                y1 = float(turning_y)
                if y1 < y0:
                    y0, y1 = y1, y0
                ax.vlines(
                    turning_time,
                    y0,
                    y1,
                    colors=strategy_color,
                    linestyles=TURNING_POINT_LINESTYLE,
                    linewidth=TURNING_POINT_LINEWIDTH,
                    alpha=TURNING_POINT_LINE_ALPHA,
                    zorder=0,
                )

                ax.annotate(
                    format_time_label(turning_time),
                    xy=(
                        turning_time,
                        TURNING_POINT_LABEL_Y_BASE_AXESFRAC
                        + turning_point_rank.get(strategy, 0) * TURNING_POINT_LABEL_Y_STEP_AXESFRAC
                        + (TURNING_POINT_GARENA_LABEL_Y_OFFSET_AXESFRAC if strategy in GARENA_STRATEGIES else 0.0)
                        + (TURNING_POINT_GARENA_PRUNING_EXTRA_OFFSET_AXESFRAC
                           if strategy == 'GArena w/ Pruning' else 0.0)
                        + (TURNING_POINT_RANDOM_SEARCH_OFFSET_AXESFRAC
                           if strategy == 'Random Search' else 0.0),
                    ),
                    xycoords=('data', 'axes fraction'),
                    ha='center',
                    va='bottom',
                    fontsize=FONT_SIZE_TURNING_POINT_LABEL,
                    fontweight=fontweight_from_bool(BOLD_TURNING_POINT_LABEL),
                    color=strategy_color,
                    rotation=TURNING_POINT_LABEL_ROTATION,
                    rotation_mode='anchor',
                    clip_on=True,
                )
    
    if show_xlabel:
        ax.set_xlabel(
            X_LABEL_TUNING_TIME,
            fontweight=fontweight_from_bool(BOLD_AXES_LABEL),
            labelpad=FONT_SIZE_AXES_LABEL,
        )
    else:
        ax.set_xlabel('')
    
    if X_AXIS_LOG_SCALE:
        ax.set_xscale('symlog', linthresh=X_AXIS_SYMLOG_LINTHRESH)
        max_x = float(plot_df['cumulative_time'].max())
        right_x = max(max_x * X_AXIS_RIGHT_MARGIN_FACTOR, 1.6e4)
        ax.set_xlim(left=0, right=right_x)
        set_symlog_xticks(ax, plot_df['cumulative_time'].max())
    else:
        ax.set_xlim(left=0)
    
    if show_ylabel:
        if metric_type == "QPS":
            ax.set_ylabel(Y_LABEL_BEST_THROUGHPUT, fontweight=fontweight_from_bool(BOLD_AXES_LABEL))
        else:
            ax.set_ylabel(Y_LABEL_BEST_LATENCY, fontweight=fontweight_from_bool(BOLD_AXES_LABEL))

        ax.yaxis.set_label_coords(Y_LABEL_X_AXESFRAC, Y_LABEL_Y_AXESFRAC)
    else:
        ax.set_ylabel('')
    
    if show_title:
        dataset_short = dataset_name.replace('10m', '').replace('100m', '').capitalize()
        ax.set_title(f'{dataset_short} K={topK}, R={recall_threshold}', 
                     fontsize=FONT_SIZE_AXES_LABEL, pad=8)
    
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=LINE_WIDTH_GRID)
    ax.set_axisbelow(True)

    ax.set_ylim(bottom=0, top=400000)
    ax.set_yticks([0, 200000, 400000])
    
    if metric_type == "QPS":
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format_y_value(x)))
    else:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format_y_value(x)))

    fw_xtick = fontweight_from_bool(BOLD_XTICK)
    fw_ytick = fontweight_from_bool(BOLD_YTICK)
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontweight(fw_xtick)
    for tick_label in ax.get_yticklabels():
        tick_label.set_fontweight(fw_ytick)
    
    if show_legend:
        legend = ax.legend(loc='best', frameon=False)
        fw_legend = fontweight_from_bool(BOLD_LEGEND)
        for t in legend.get_texts():
            t.set_fontweight(fw_legend)


def plot_subplot_mode(dimension_type, dataset_name, target_configs, title_map, output_filename, sharey=False):
    data_file = os.path.join(data_dir, 'performance_buildtime.csv')
    if not os.path.exists(data_file):
        print(f"Missing plotting data: {data_file}")
        print("Generate the plotting data with the corresponding AE script first.")
        sys.exit(1)
    
    df = pd.read_csv(data_file)
    baseline_df = load_multi_order_baselines()
    if not baseline_df.empty:
        df = pd.concat([df, baseline_df], ignore_index=True)
    
    ncols = len(target_configs)
    nrows = 1

    all_strategies_in_data = df['strategy'].unique().tolist()
    strategies_in_figure = [s for s in LEGEND_STRATEGY_ORDER if s in all_strategies_in_data]
    legend_columns = len(strategies_in_figure) if len(strategies_in_figure) <= 3 else 3

    if ncols <= 2:
        fig_width = 3.5
    else:
        fig_width = 7.2
    fig_height = 1.4
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height), 
                             squeeze=False, sharey=sharey)
    
    char_width_inch = FONT_SIZE_AXES_LABEL / 72.0 * 0.6
    three_chars_width_inch = 3 * char_width_inch
    subplot_width_inch = (0.95 - 0.08) / ncols * fig_width
    wspace_increase = three_chars_width_inch / subplot_width_inch
    wspace_decrease = 0.4 / subplot_width_inch
    base_wspace = 0.25
    axes_height_in = 0.68
    bottom_margin_in = 0.36
    bottom_frac = bottom_margin_in / fig_height
    top_frac = bottom_frac + axes_height_in / fig_height
    plt.subplots_adjust(
        left=0.14,
        right=0.985,
        top=top_frac,
        bottom=bottom_frac,
        wspace=base_wspace + wspace_increase - wspace_decrease,
        hspace=0.3,
    )

    subplot_title_y_axes = -SUBPLOT_TITLE_BELOW_AXES_IN / max(axes_height_in, 1e-6)
    
    for idx, config in enumerate(target_configs):
        if idx >= ncols:
            break
        
        col_idx = idx
        ax = axes[0, col_idx]
        
        query_threads, topK, recall_threshold, metric_type = config
        query_config = (query_threads, topK, recall_threshold, metric_type)
        
        show_ylabel = (idx == 0)
        
        show_xlabel = False
        
        show_legend = False
        show_title = False
        
        plot_performance_buildtime(df, ax, dataset_name, query_config, 
                                  show_legend=show_legend, show_ylabel=show_ylabel, 
                                  show_xlabel=show_xlabel, show_title=show_title)

        if idx > 0:
            ax.tick_params(axis='y', which='both', left=True, right=False,
                           labelleft=False, labelright=False)
        
        label_letters = ['(a)', '(b)', '(c)', '(d)']
        if dimension_type == 'recall':
            title_text = title_map.get(recall_threshold, f'Recall={recall_threshold}')
        else:
            title_text = title_map.get(topK, f'K={topK}')

        ax.text(
            0.02, 0.98,
            f'{label_letters[idx]} {title_text}',
            transform=ax.transAxes,
            fontproperties=_subplot_tag_fontprop(),
            color='darkred',
            verticalalignment='top',
            horizontalalignment='left',
        )
    
    strategies = strategies_in_figure
    
    from matplotlib.lines import Line2D
    legend_elements = []
    for strategy in strategies:
        legend_elements.append(Line2D([0], [0], 
                                      color=STRATEGY_COLORS.get(strategy, '#808080'),
                                      linestyle=STRATEGY_LINESTYLE,
                                      marker=None,
                                      linewidth=LINE_WIDTH_LEGEND,
                                      label=STRATEGY_DISPLAY_NAMES.get(strategy, strategy)))
    ncol = legend_columns
    legend_anchor_y = 0.99 + (LEGEND_Y_OFFSET_IN / fig_height)
    legend = fig.legend(
        handles=legend_elements,
        loc='upper center',
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=(0.5, legend_anchor_y),
        borderaxespad=0.0,
        columnspacing=0.8,
        handlelength=1.2,
        handletextpad=0.4,
    )
    fw_legend = fontweight_from_bool(BOLD_LEGEND)
    for t in legend.get_texts():
        t.set_fontweight(fw_legend)
    
    fig.text(
        0.555,
        0.06,
        X_LABEL_TUNING_TIME,
        ha='center',
        va='center',
        fontsize=FONT_SIZE_AXES_LABEL,
        fontweight=fontweight_from_bool(BOLD_GLOBAL_XLABEL),
    )
    
    output_path = os.path.join(output_dir, output_filename)
    replaced = save_pdf_if_size_changed(plt, output_path, dpi=300)
    rel_path = os.path.relpath(output_path, project_root)
    print(f"Saved {rel_path}" if replaced else f"Unchanged: {rel_path}")
    
    plt.close()


def main():
    recall_configs = [
        (384, 100, 0.9, 'QPS'),
        (384, 100, 0.95, 'QPS'),
    ]

    recall_title_map = {
        0.9: 'Recall=0.9',
        0.95: 'Recall=0.95',
    }

    print("\nPlotting SIFT-10M results by recall...")
    plot_subplot_mode('recall', 'sift10m', recall_configs, recall_title_map,
                     'performance_buildtime.pdf', sharey=True)


if __name__ == '__main__':
    main()
