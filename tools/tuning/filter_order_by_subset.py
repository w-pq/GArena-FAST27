#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from garena.formats import (
    DEFAULT_ORDER_TARGET,
    SerialTable,
    TargetSpec,
    format_config,
    parse_single_target,
    read_curve_csv,
    read_order,
    read_serial_csv,
    write_order,
)
from garena.grid import config_key
from garena.scoring import DEFAULT_PERFORMANCE_WEIGHT, rank_subset_configs, retention_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        usage=(
            "%(prog)s (--subset-results SUBSET_CSV | --subset-order ORDER) "
            "--base-order ORDER "
            "--keep COUNT_OR_RATIO --output OUTPUT "
            "[--serial-results SERIAL_CSV]"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/filter_order_by_subset.py \\
    --subset-order AE/results/runs/example/subset/order-qps_10_100_0.9.txt \\
    --base-order orders/bo.txt \\
    --keep 0.25 \\
    --output orders/bo_subset.txt
""",
    )
    inputs = parser.add_argument_group("Selection inputs")
    ranking = inputs.add_mutually_exclusive_group(required=True)
    ranking.add_argument(
        "--subset-results",
        type=Path,
        help="Subset serial CSV from benchmark_subset.py covering the base order and the selected target",
    )
    ranking.add_argument(
        "--subset-order",
        type=Path,
        help="Subset order ranked best first. Retain the first --keep entries.",
    )
    inputs.add_argument(
        "--base-order",
        type=Path,
        required=True,
        help="Base order TXT file. Preserve the relative order of retained configurations.",
    )
    inputs.add_argument(
        "--target",
        help=(
            "One selection target in OBJECTIVE:RESULT_K:GT_K:RECALL format. "
            "The subset CSV must include its column. Defaults to qps:100:1000:0.9."
        ),
    )
    inputs.add_argument(
        "--curves-results",
        type=Path,
        help="Subset curves.csv for combined performance and gradient ranking with --subset-results",
    )
    inputs.add_argument(
        "--performance-weight",
        type=float,
        default=DEFAULT_PERFORMANCE_WEIGHT,
        help="Performance weight in the combined score, in [0,1] (default 0.5)",
    )

    output = parser.add_argument_group("Selection and output")
    output.add_argument(
        "--keep",
        type=float,
        required=True,
        help="Positive integer count up to the grid size, or a fraction in (0,1) rounded up to a count",
    )
    output.add_argument(
        "--serial-results",
        type=Path,
        help="Full serial CSV for reporting whether pruning removed the optimum and how much performance was lost",
    )
    output.add_argument(
        "--output", type=Path, required=True, help="Output order TXT file. Create parent directories as needed."
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        if args.subset_results is not None:
            subset_table = read_serial_csv(args.subset_results)
            param_names = subset_table.param_names
        else:
            assert args.subset_order is not None
            first_line = next(
                (
                    line.strip()
                    for line in args.subset_order.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ),
                None,
            )
            if first_line is None:
                raise ValueError(f"order file contains no configs: {args.subset_order}")
            param_names = [part.split("=", 1)[0].strip() for part in first_line.split(",")]
        base_order = read_order(args.base_order, param_names)
        target = parse_single_target(args.target)
        if args.curves_results is not None and args.subset_results is None:
            raise ValueError("--curves-results requires --subset-results")
        if args.subset_order is not None:
            ranked_order = read_order(args.subset_order, param_names)
            configs = filter_by_ranked_order(base_order, ranked_order, args.keep)
        else:
            configs = make_subset_order(
                base_order,
                subset_table,
                args.keep,
                source=args.subset_results,
                target=target,
                curve_table=(
                    read_curve_csv(args.curves_results)
                    if args.curves_results is not None
                    else None
                ),
                performance_weight=args.performance_weight,
            )
        if args.serial_results is not None:
            report_pruning_effect(
                args.serial_results,
                param_names,
                base_order,
                configs,
                target,
            )
        write_order(args.output, configs, param_names)
        print(
            f"[GArena subset] wrote {len(configs)} configs to {args.output}",
            file=sys.stderr,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[GArena subset] {exc}", file=sys.stderr)
        return 2
    return 0


def filter_by_ranked_order(base_order, ranked_order, keep: float):
    base_keys = {config_key(config) for config in base_order}
    ranked_keys = {config_key(config) for config in ranked_order}
    if ranked_keys != base_keys:
        missing = sorted(base_keys - ranked_keys)
        extra = sorted(ranked_keys - base_keys)
        raise ValueError(
            "subset order must cover exactly the base order: "
            f"missing_count={len(missing)}, extra_count={len(extra)}"
        )
    keep_count = resolve_keep_count(keep, len(ranked_order))
    selected_keys = {
        config_key(config) for config in ranked_order[:keep_count]
    }
    return [config for config in base_order if config_key(config) in selected_keys]


def make_subset_order(
    base_order,
    subset_table: SerialTable,
    keep: float,
    *,
    source: Path | str = "subset CSV",
    target: TargetSpec = DEFAULT_ORDER_TARGET,
    curve_table=None,
    performance_weight: float = DEFAULT_PERFORMANCE_WEIGHT,
):
    keep_count = resolve_keep_count(keep, len(base_order))
    if target.column not in {item.column for item in subset_table.targets}:
        raise ValueError(f"subset pruning requires {target.column} in {source}")

    required = {config_key(config) for config in base_order}
    missing = sorted(required - set(subset_table.rows))
    if missing:
        raise ValueError(
            "subset CSV does not cover the base order: "
            f"missing_count={len(missing)}, examples={missing[:5]}"
        )
    scores = {
        key: float(subset_table.rows[key]["targets"][target.column])
        for key in required
    }
    invalid = sorted(key for key, score in scores.items() if not math.isfinite(score))
    if invalid:
        raise ValueError(
            "subset pruning requires finite scores: "
            f"invalid_count={len(invalid)}, examples={invalid[:5]}"
        )

    if curve_table is not None:
        ranked = [
            score.config
            for score in rank_subset_configs(
                subset_table,
                curve_table,
                base_order,
                target,
                performance_weight=performance_weight,
            )
        ]
    else:
        ranked = sorted(
            base_order,
            key=lambda config: (
                -scores[config_key(config)]
                if target.objective == "qps"
                else scores[config_key(config)],
                config_key(config),
            ),
        )
    selected_keys = {config_key(config) for config in ranked[:keep_count]}
    return [config for config in base_order if config_key(config) in selected_keys]


def resolve_keep_count(keep: float, order_size: int) -> int:
    keep = float(keep)
    if not math.isfinite(keep) or keep <= 0:
        raise ValueError("--keep must be positive")
    if keep < 1:
        return retention_count(order_size, keep)
    if not keep.is_integer():
        raise ValueError("--keep must be a positive integer count or a ratio between 0 and 1")
    keep_count = int(keep)
    if keep_count > order_size:
        raise ValueError(f"--keep={keep:g} exceeds order size {order_size}")
    return keep_count


def report_pruning_effect(
    serial_results: Path,
    param_names: list[str],
    base_order,
    selected,
    target: TargetSpec = DEFAULT_ORDER_TARGET,
) -> None:
    table = read_serial_csv(serial_results)
    if table.param_names != param_names:
        raise ValueError(
            "serial CSV parameter order does not match preset: "
            f"expected={param_names}, actual={table.param_names}"
        )
    if target.column not in {item.column for item in table.targets}:
        raise ValueError(
            f"pruning evaluation requires {target.column} in {serial_results}"
        )

    required = {config_key(config) for config in base_order}
    missing = sorted(required - set(table.rows))
    if missing:
        raise ValueError(
            "serial CSV does not cover the base order: "
            f"missing_count={len(missing)}, examples={missing[:5]}"
        )
    scores = {
        key: float(table.rows[key]["targets"][target.column])
        for key in required
    }
    invalid = sorted(key for key, score in scores.items() if not math.isfinite(score))
    if invalid:
        raise ValueError(
            "pruning evaluation requires finite scores: "
            f"invalid_count={len(invalid)}, examples={invalid[:5]}"
        )

    select_best = max if target.objective == "qps" else min
    before_best = select_best(base_order, key=lambda config: scores[config_key(config)])
    after_best = select_best(selected, key=lambda config: scores[config_key(config)])
    before_score = scores[config_key(before_best)]
    after_score = scores[config_key(after_best)]
    degradation = (
        before_score - after_score
        if target.objective == "qps"
        else after_score - before_score
    )
    relative_degradation = (
        0.0 if before_score == 0.0 else degradation / before_score * 100.0
    )
    optimal_pruned = config_key(before_best) not in {
        config_key(config) for config in selected
    }
    unit = "kqps" if target.objective == "qps" else "ms"
    print(
        "[GArena subset] Pruning results: "
        f"full optimum pruned={'yes' if optimal_pruned else 'no'}, "
        f"best before={format_config(before_best, param_names)} "
        f"({before_score:g} {unit})；"
        f"best after={format_config(after_best, param_names)} "
        f"({after_score:g} {unit})；"
        f"performance loss={degradation:g} {unit} ({relative_degradation:.2f}%), "
        f"target={target.column}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    raise SystemExit(main())
