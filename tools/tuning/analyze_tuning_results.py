#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from garena.formats import (
    SerialTable,
    TargetSpec,
    format_config,
    parse_config_values,
    read_order,
    read_serial_csv,
)
from garena.grid import Config, config_key
from tools.tuning.filter_order_by_subset import filter_by_ranked_order
from tools.tuning.run_e2e import (
    FIXED_BATCH_SIZE,
    FIXED_SUBSET_KEEP,
    Experiment,
    load_experiment,
)


METHOD_COLUMNS = (
    "garena_without_pruning",
    "garena_with_pruning",
    "vdtuner_budget_1",
    "vdtuner_budget_2",
)
TABLE_FIELDS = [
    "dataset",
    "metric",
    "top_k",
    "recall",
    "grid_search_perf",
    "grid_search_time_s",
    *[
        field
        for method in METHOD_COLUMNS
        for field in (f"{method}_perf", f"{method}_loss_pct", f"{method}_time_s")
    ],
]


@dataclass(frozen=True)
class ParallelBatch:
    configs: list[Config]
    build_s: float


@dataclass(frozen=True)
class MethodResult:
    performance: float | None
    time_s: float
    best_config: Config | None
    configs_seen: int


def _required_positive_float(raw: str | None, name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def read_parallel_batches(
    path: Path, param_names: list[str], expected_order: list[Config]
) -> list[ParallelBatch]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        expected_config_header = f"batch_configs[{','.join(param_names)}]"
        if reader.fieldnames is None or len(reader.fieldnames) < 2:
            raise ValueError(f"parallel CSV has no valid header: {path}")
        if reader.fieldnames[:2] != [
            expected_config_header,
            "parallel_build_time_s",
        ]:
            raise ValueError(f"parallel CSV has unexpected leading columns: {path}")
        batches: list[ParallelBatch] = []
        flattened: list[Config] = []
        for line_number, raw in enumerate(reader, 2):
            try:
                configs = [
                    parse_config_values(item, param_names)
                    for item in raw[expected_config_header].split("|")
                    if item.strip()
                ]
                build_s = _required_positive_float(
                    raw["parallel_build_time_s"], "parallel_build_time_s"
                )
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if not configs:
                raise ValueError(f"{path}:{line_number}: batch has no configs")
            flattened.extend(configs)
            batches.append(ParallelBatch(configs, build_s))
    if not batches:
        raise ValueError(f"parallel CSV contains no batches: {path}")
    if len(flattened) > len(expected_order):
        raise ValueError(f"parallel CSV contains more configs than its order: {path}")
    expected_prefix = expected_order[: len(flattened)]
    if [config_key(config) for config in flattened] != [
        config_key(config) for config in expected_prefix
    ]:
        raise ValueError(
            f"parallel CSV configuration prefix does not match {path}"
        )
    return batches


def synthesize_parallel_batches(
    serial: SerialTable,
    order: list[Config],
    fixed_speedup: float,
) -> list[ParallelBatch]:
    speedup = _required_positive_float(str(fixed_speedup), "fixed_speedup")
    if not order:
        raise ValueError("cannot synthesize parallel batches for an empty order")
    batches: list[ParallelBatch] = []
    for offset in range(0, len(order), FIXED_BATCH_SIZE):
        configs = order[offset : offset + FIXED_BATCH_SIZE]
        serial_build_s = sum(
            float(serial.rows[config_key(config)]["build_s"])
            for config in configs
        )
        batches.append(ParallelBatch(configs, serial_build_s / speedup))
    return batches


def _score(serial: SerialTable, config: Config, target: TargetSpec) -> float:
    return float(serial.rows[config_key(config)]["targets"][target.column])


def _best_config(
    serial: SerialTable, configs: list[Config], target: TargetSpec
) -> Config:
    choose = max if target.objective == "qps" else min
    return choose(configs, key=lambda config: _score(serial, config, target))


def _loss_pct(baseline: float, value: float | None, target: TargetSpec) -> float | None:
    if value is None:
        return None
    degradation = (
        baseline - value if target.objective == "qps" else value - baseline
    )
    return max(0.0, degradation / baseline * 100.0)


def garena_time_to_best(
    serial: SerialTable,
    target: TargetSpec,
    order: list[Config],
    batches: list[ParallelBatch],
) -> MethodResult:
    best = _best_config(serial, order, target)
    best_value = _score(serial, best, target)
    best_keys = {
        config_key(config)
        for config in order
        if _score(serial, config, target) == best_value
    }
    elapsed = 0.0
    seen = 0
    for batch in batches:
        elapsed += batch.build_s
        seen += len(batch.configs)
        matching = [
            config for config in batch.configs if config_key(config) in best_keys
        ]
        if matching:
            return MethodResult(best_value, elapsed, matching[0], seen)
    raise ValueError("parallel batches never reached the best configuration")


def vdtuner_at_budget(
    serial: SerialTable,
    target: TargetSpec,
    order: list[Config],
    budget_s: float,
) -> MethodResult:
    elapsed = 0.0
    seen: list[Config] = []
    best: Config | None = None
    for config in order:
        build_time = float(serial.rows[config_key(config)]["build_s"])
        if elapsed + build_time > budget_s + 1e-9:
            break
        elapsed += build_time
        seen.append(config)
        best = _best_config(serial, seen, target)
    performance = (
        _score(serial, best, target)
        if best is not None
        else None
    )
    return MethodResult(performance, budget_s, best, len(seen))


def _dataset_name(experiment: Experiment) -> str:
    return experiment.data_path.parent.name or experiment.data_path.stem


def _display_dataset(name: str) -> str:
    match = re.fullmatch(r"([A-Za-z]+)(\d+)([KkMmBb])", name)
    if match is None:
        return name.upper()
    family, size, suffix = match.groups()
    return f"{family.upper()}-{size}{suffix.upper()}"


def _format_time(seconds: float) -> str:
    if seconds >= 3600.0:
        return f"{seconds / 3600.0:.1f}h"
    if seconds >= 60.0:
        return f"{seconds / 60.0:.1f}m"
    return f"{seconds:.1f}s"


def _format_perf(value: float | None, target: TargetSpec) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f}k" if target.objective == "qps" else f"{value:.1f}"


def _format_perf_loss(
    value: float | None, loss_pct: float | None, target: TargetSpec
) -> str:
    formatted = _format_perf(value, target)
    if loss_pct is not None and loss_pct >= 0.05:
        return f"{formatted} ↓{loss_pct:.1f}%"
    return formatted


def analyze_experiment(
    experiment: Experiment,
    *,
    subset_attempt_dir: Path | None = None,
    fixed_speedup: float | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if "bo" not in experiment.orders:
        raise ValueError("analysis requires orders to include 'bo'")
    if not experiment.subset:
        raise ValueError("analysis requires subset = true")

    if (subset_attempt_dir is None) != (fixed_speedup is None):
        raise ValueError(
            "subset_attempt_dir and fixed_speedup must be provided together"
        )

    serial = read_serial_csv(experiment.serial_path)
    full_order = read_order(experiment.full_order_path("bo"), serial.param_names)
    full_batches = (
        read_parallel_batches(
            experiment.parallel_path("bo-full"), serial.param_names, full_order
        )
        if fixed_speedup is None
        else synthesize_parallel_batches(serial, full_order, fixed_speedup)
    )
    grid_time_s = sum(float(row["build_s"]) for row in serial.rows.values())
    dataset = _dataset_name(experiment)
    rows: list[dict[str, Any]] = []
    details: list[str] = []

    print(
        f"[ANALYSIS] dataset={dataset} targets={len(experiment.targets)} "
        f"configs={len(serial.rows)} batch_size={FIXED_BATCH_SIZE}",
        file=sys.stderr,
        flush=True,
    )
    for index, target in enumerate(experiment.targets, 1):
        print(
            f"[ANALYSIS] target {index}/{len(experiment.targets)} {target.name}",
            file=sys.stderr,
            flush=True,
        )
        global_best = _best_config(serial, full_order, target)
        baseline = _score(serial, global_best, target)
        garena_full = garena_time_to_best(
            serial, target, full_order, full_batches
        )

        if subset_attempt_dir is None:
            subset_order = read_order(
                experiment.filtered_order_path("bo", target), serial.param_names
            )
            subset_batches = read_parallel_batches(
                experiment.parallel_path(f"bo-subset-{target.name}"),
                serial.param_names,
                subset_order,
            )
        else:
            ranked_order = read_order(
                subset_attempt_dir / f"order-{target.name}.txt",
                serial.param_names,
            )
            subset_order = filter_by_ranked_order(
                full_order, ranked_order, FIXED_SUBSET_KEEP
            )
            assert fixed_speedup is not None
            subset_batches = synthesize_parallel_batches(
                serial, subset_order, fixed_speedup
            )
        garena_subset = garena_time_to_best(
            serial, target, subset_order, subset_batches
        )
        vdtuner_budget_1 = vdtuner_at_budget(
            serial,
            target,
            full_order,
            garena_full.time_s,
        )
        vdtuner_budget_2 = vdtuner_at_budget(
            serial,
            target,
            full_order,
            garena_subset.time_s,
        )
        methods = {
            "garena_without_pruning": garena_full,
            "garena_with_pruning": garena_subset,
            "vdtuner_budget_1": vdtuner_budget_1,
            "vdtuner_budget_2": vdtuner_budget_2,
        }
        row: dict[str, Any] = {
            "dataset": dataset,
            "metric": "QPS" if target.objective == "qps" else "Latency (ms)",
            "top_k": target.result_k,
            "recall": target.recall,
            "grid_search_perf": baseline,
            "grid_search_time_s": grid_time_s,
        }
        detail_parts = [
            f"[{target.name}]",
            f"grid_best={format_config(global_best, serial.param_names)}",
        ]
        for method, result in methods.items():
            loss = _loss_pct(baseline, result.performance, target)
            row[f"{method}_perf"] = result.performance
            row[f"{method}_loss_pct"] = loss
            row[f"{method}_time_s"] = result.time_s
            best_text = (
                format_config(result.best_config, serial.param_names)
                if result.best_config is not None
                else "N/A"
            )
            detail_parts.append(
                f"{method}=best:{best_text},configs_seen:{result.configs_seen}"
            )
        rows.append(row)
        details.append(" ".join(detail_parts))
    return rows, details


def write_table_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TABLE_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        ""
                        if row.get(field) is None
                        else f"{row[field]:.10g}"
                        if isinstance(row[field], float)
                        else row[field]
                    )
                    for field in TABLE_FIELDS
                }
            )


def write_table_txt(
    path: Path, experiment: Experiment, rows: list[dict[str, Any]]
) -> None:
    targets = {target.name: target for target in experiment.targets}
    headers = [
        "Dataset",
        "Metric",
        "top-k",
        "Recall",
        "Grid Search Perf / Time",
        "GARena w/o Pruning Perf / Time",
        "GARena w/ Pruning Perf / Time",
        "VDTuner Budget 1 Perf / Time",
        "VDTuner Budget 2 Perf / Time",
    ]
    rendered: list[list[str]] = []
    for row, target in zip(rows, targets.values()):
        baseline = float(row["grid_search_perf"])
        cells = [
            _display_dataset(str(row["dataset"])),
            str(row["metric"]),
            str(row["top_k"]),
            f"{float(row['recall']):g}",
            f"{_format_perf(baseline, target)} / {_format_time(float(row['grid_search_time_s']))}",
        ]
        for method in METHOD_COLUMNS:
            cells.append(
                f"{_format_perf_loss(row[f'{method}_perf'], row[f'{method}_loss_pct'], target)}"
                f" / {_format_time(float(row[f'{method}_time_s']))}"
            )
        rendered.append(cells)
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rendered))
        for column in range(len(headers))
    ]
    lines = [
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)),
        "-+-".join("-" * width for width in widths),
    ]
    lines.extend(
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rendered
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    experiment: Experiment,
    rows: list[dict[str, Any]],
    details: list[str],
    *,
    metadata: list[str] | None = None,
) -> None:
    warnings: list[str] = []
    for row, target in zip(rows, experiment.targets):
        for method in ("vdtuner_budget_1", "vdtuner_budget_2"):
            if row[f"{method}_perf"] is None:
                warnings.append(
                    f"{target.name}/{method}: budget is shorter than the first "
                    "serial configuration"
                )
    lines = [
        "GArena tuning analysis",
        f"config={experiment.output_dir}",
        f"serial={experiment.serial_path}",
        f"batch_size={FIXED_BATCH_SIZE}",
        "baseline=grid_search_global_best",
        "loss_pct=qps:(baseline-value)/baseline; latency:(value-baseline)/baseline",
        "vdtuner=serial BO order; each completed config within the wall-clock budget is visible",
        *(metadata or []),
        "",
        *details,
    ]
    if warnings:
        lines.extend(["", "Warnings:", *(f"- {warning}" for warning in warnings)])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_analysis_outputs(
    output_dir: Path,
    experiment: Experiment,
    rows: list[dict[str, Any]],
    details: list[str],
    *,
    metadata: list[str] | None = None,
) -> None:
    write_table_csv(output_dir / "table.csv", rows)
    write_table_txt(output_dir / "table.txt", experiment, rows)
    write_summary(
        output_dir / "summary.txt",
        experiment,
        rows,
        details,
        metadata=metadata,
    )


def analyze_subset_attempt(
    experiment: Experiment,
    attempt_dir: Path,
    *,
    fixed_speedup: float = 7.0,
) -> Path:
    if not attempt_dir.is_dir():
        raise FileNotFoundError(f"subset attempt directory not found: {attempt_dir}")
    rows, details = analyze_experiment(
        experiment,
        subset_attempt_dir=attempt_dir,
        fixed_speedup=fixed_speedup,
    )
    output_dir = attempt_dir / "analysis"
    write_analysis_outputs(
        output_dir,
        experiment,
        rows,
        details,
        metadata=[
            f"subset_attempt={attempt_dir}",
            f"parallel_timing=synthetic_fixed_speedup_{fixed_speedup:g}x",
            "parallel_batch_time=sum(serial_build_s_in_batch)/fixed_speedup",
        ],
    )
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/analyze_tuning_results.py tools/experiments/sift50k-vamana.toml
  python tools/tuning/analyze_tuning_results.py tools/experiments/sift10m-vamana.toml \\
    --output-dir AE/results/runs/example/sift10m-vamana/analysis
""",
    )
    parser.add_argument("config", type=Path, help="TOML experiment config")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory; defaults to <experiment output_dir>/analysis",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        experiment = load_experiment(args.config.resolve())
        output_dir = (
            args.output_dir.resolve()
            if args.output_dir is not None
            else experiment.output_dir / "analysis"
        )
        rows, details = analyze_experiment(experiment)
        write_analysis_outputs(output_dir, experiment, rows, details)
        print(
            f"[ANALYSIS] wrote {output_dir / 'table.csv'}, "
            f"{output_dir / 'table.txt'}, {output_dir / 'summary.txt'}",
            file=sys.stderr,
            flush=True,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
