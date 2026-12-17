#!/usr/bin/env python3
"""1D subset-prune sensitivity on the 225-config SIFT-10M HNSW grid.

The full grid and all subset datasets are prepared by the shared AE workflow.
This script only builds indexes, evaluates queries, and ranks configurations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from garena.config import load_backend_preset
from garena.formats import TargetSpec, read_curve_csv, read_serial_csv, write_curve_csv, write_serial_csv
from garena.grid import config_key, generate_grid
from garena.runner import DatasetArgs, RunOptions
from garena.scoring import rank_subset_configs, retention_count
from tools.tuning.run_serial import run_serial_measurements

try:
    from .config import SEED, resolve_dataset, validate_dataset
except ImportError:
    from config import SEED, resolve_dataset, validate_dataset


PAPER_TARGETS = [
    TargetSpec("qps", 100, 1000, 0.9),
    TargetSpec("qps", 10, 1000, 0.9),
    TargetSpec("qps", 1000, 1000, 0.9),
    TargetSpec("qps", 100, 1000, 0.85),
    TargetSpec("qps", 100, 1000, 0.95),
    TargetSpec("qps", 100, 1000, 0.99),
    TargetSpec("latency", 100, 1000, 0.9),
]
GRID_VALUES = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 52, 56, 60, 64)
FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20)
REMEASURE_FRACTIONS = (0.01, 0.02, 0.10, 0.20)
RETENTIONS = (0.25, 0.50, 0.75, 1.00)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_FRACTION = 0.05
DEFAULT_RETENTION = 0.50
DEFAULT_ALPHA = 0.5
BUILD_THREADS = 128
QUERY_THREADS = 128
QUALITY_FIELDS = [
    "target",
    "parameter",
    "value",
    "selected_performance",
    "optimal_performance",
    "kept_global_best",
    "selected_config",
    "n_retained",
    "n_reachable",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "AE/results/runs/sensitivity/fig15/sift10m-subset-prune-7t",
    )
    parser.add_argument("--ranking-only", action="store_true")
    parser.add_argument("--full-serial", type=Path, required=True)
    parser.add_argument("--build-threads", type=int, default=BUILD_THREADS)
    parser.add_argument("--query-threads", type=int, default=QUERY_THREADS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = resolve_dataset(REPO_ROOT, "sift10m")
    validate_dataset(dataset)
    if dataset.sensitivity_subset_root is None:
        raise ValueError("sift10m must define sensitivity_subset_root")
    output_dir = args.output_dir.resolve()
    subset_root = output_dir / "subset"
    subset_root.mkdir(parents=True, exist_ok=True)
    configs = generate_grid({"M": list(GRID_VALUES), "efConstruction": list(GRID_VALUES)})
    full = _load_full_grid(args.full_serial, configs)

    if not args.ranking_only:
        measured_inputs: dict[tuple[Path, Path, Path], tuple[Path, Path]] = {}
        backend = load_backend_preset("faiss_hnsw")
        for fraction in FRACTIONS:
            case_dir = subset_root / f"fraction-{_fraction_label(fraction)}"
            serial_path = case_dir / "serial.csv"
            curves_path = case_dir / "curves.csv"
            if serial_path.is_file() and curves_path.is_file():
                _progress(f"reuse subset fraction={_fraction_label(fraction)}")
                continue
            case_dir.mkdir(parents=True, exist_ok=True)
            prepared = dataset.sensitivity_subset_root / f"fraction-{_fraction_label(fraction)}"
            source_key = tuple(
                (prepared / name).resolve() for name in ("base.bin", "query.bin", "gt.bin")
            )
            if source_key in measured_inputs:
                source_serial, source_curves = measured_inputs[source_key]
                serial_path.symlink_to(source_serial)
                curves_path.symlink_to(source_curves)
                _progress(f"reuse identical prepared subset fraction={_fraction_label(fraction)}")
                continue
            _progress(f"measure prepared subset fraction={_fraction_label(fraction)}")
            _measure_subset_fraction(
                prepared / "base.bin",
                prepared / "query.bin",
                prepared / "gt.bin",
                dataset.data_type,
                fraction,
                configs,
                backend,
                serial_path,
                curves_path,
                args.build_threads,
                args.query_threads,
            )
            measured_inputs[source_key] = (serial_path.resolve(), curves_path.resolve())

    tables: dict[float, tuple[Any, Any]] = {}
    for fraction in FRACTIONS:
        case_dir = subset_root / f"fraction-{_fraction_label(fraction)}"
        serial_path = case_dir / "serial.csv"
        curves_path = case_dir / "curves.csv"
        if not (serial_path.is_file() and curves_path.is_file()):
            _progress(f"missing subset outputs for {_fraction_label(fraction)}")
            continue
        tables[fraction] = (read_serial_csv(serial_path), read_curve_csv(curves_path))

    rows = _rank_all(tables, configs, full)
    _write_quality(output_dir / "sensitivity_quality_7t.csv", rows)
    _write_json(
        output_dir / "collection_manifest.json",
        {
            "dataset": "sift10m",
            "algorithm": "hnsw",
            "grid": {"M": list(GRID_VALUES), "efConstruction": list(GRID_VALUES), "count": len(configs)},
            "targets": [target.name for target in PAPER_TARGETS],
            "fractions": list(FRACTIONS),
            "remeasure_fractions": list(REMEASURE_FRACTIONS),
            "reused_fraction": DEFAULT_FRACTION,
            "retentions": list(RETENTIONS),
            "alphas": list(ALPHAS),
            "default": {
                "subset_fraction": DEFAULT_FRACTION,
                "retention": DEFAULT_RETENTION,
                "alpha": DEFAULT_ALPHA,
                "seed": SEED,
            },
            "full_grid_source": str(args.full_serial),
            "prepared_subset_root": str(dataset.sensitivity_subset_root),
            "indexes_persisted": False,
            "rows": len(rows),
        },
    )
    _progress(f"wrote {output_dir / 'sensitivity_quality_7t.csv'} rows={len(rows)}")
    return 0


def _copy_retained_file(source: Path, dest: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(source.read_bytes())


def _load_full_grid(
    path: Path, configs: list[dict[str, int]]
) -> dict[str, dict[tuple[int, int], float]]:
    allowed = {(int(cfg["M"]), int(cfg["efConstruction"])) for cfg in configs}
    by_target: dict[str, dict[tuple[int, int], float]] = {t.name: {} for t in PAPER_TARGETS}
    table = read_serial_csv(path)
    for row in table.rows.values():
        key = (int(row["config"]["M"]), int(row["config"]["efConstruction"]))
        if key not in allowed:
            continue
        for target in PAPER_TARGETS:
            value = float(row["targets"][target.column])
            by_target[target.name][key] = value * 1000.0 if target.objective == "qps" else value
    for target in PAPER_TARGETS:
        if len(by_target[target.name]) != len(allowed):
            raise ValueError(
                f"{path.name}: {target.name} has {len(by_target[target.name])} "
                f"grid rows, expected {len(allowed)}"
            )
    return by_target


def _row_to_target(row: dict[str, str]) -> TargetSpec | None:
    metric = row["metric_type"].upper()
    objective = "qps" if metric == "QPS" else "latency" if metric == "LATENCY" else None
    if objective is None:
        return None
    candidate = TargetSpec(objective, int(row["topK"]), 1000, float(row["recall_threshold"]))
    names = {item.name for item in PAPER_TARGETS}
    return candidate if candidate.name in names else None


def _convert_archived_subset(
    path: Path,
    configs: list[dict[str, int]],
    serial_path: Path,
    curves_path: Path,
) -> None:
    allowed = {(int(cfg["M"]), int(cfg["efConstruction"])) for cfg in configs}
    by_config: dict[tuple[int, int], dict[str, Any]] = {}
    curve_rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["M"]), int(row["efConstruction"]))
            if key not in allowed:
                continue
            target = _row_to_target(row)
            if target is None:
                continue
            config = {"M": key[0], "efConstruction": key[1]}
            bucket = by_config.setdefault(
                key, {"config": config, "build_s": float(row["build_time"]), "targets": {}}
            )
            performance = float(row["performance_value"])
            recall = float(row["recall"])
            if not math.isfinite(performance) or performance <= 0.0:
                bucket["targets"][target.column] = 0.0
                curve_rows.append(
                    {
                        "config": config,
                        "target_name": target.name,
                        "search_param": 1,
                        "recall": 0.0,
                        "qps": 1e-9 if target.objective == "qps" else None,
                        "query_batch_latency_ms": 1e-9 if target.objective == "latency" else None,
                        "is_anchor": True,
                    }
                )
                continue
            bucket["targets"][target.column] = performance
            search_param = max(1, int(float(row["ef"])))
            curve_rows.append(
                {
                    "config": config,
                    "target_name": target.name,
                    "search_param": search_param,
                    "recall": recall,
                    "qps": performance if target.objective == "qps" else None,
                    "query_batch_latency_ms": performance if target.objective == "latency" else None,
                    "is_anchor": True,
                }
            )
    serial_rows = []
    for config in configs:
        key = (int(config["M"]), int(config["efConstruction"]))
        bucket = by_config.get(key)
        if bucket is None:
            raise ValueError(f"{path.name} missing config {key}")
        serial_rows.append(bucket)
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream,
            param_names=["M", "efConstruction"],
            targets=PAPER_TARGETS,
            rows=serial_rows,
        )
    with curves_path.open("w", newline="", encoding="utf-8") as stream:
        write_curve_csv(stream, param_names=["M", "efConstruction"], rows=curve_rows)


def _measure_subset_fraction(
    base: Path,
    query: Path,
    gt: Path,
    data_type: str,
    fraction: float,
    configs: list[dict[str, int]],
    backend: Any,
    serial_path: Path,
    curves_path: Path,
    build_threads: int,
    query_threads: int,
) -> None:
    missing = [str(path) for path in (base, query, gt) if not path.is_file()]
    if missing:
        raise FileNotFoundError("prepared subset inputs missing: " + ", ".join(missing))
    options = RunOptions(
            target_recall=0.9,
            recall_at=100,
            build_threads=build_threads,
            query_threads=query_threads,
            cache_capacity=0,
            evaluate=True,
            curve_probe_ratio=0.1,
            query_repeats=1,
        )
    start = time.perf_counter()
    csv_rows, measurement_rows = run_serial_measurements(
        backend, configs, DatasetArgs(base, query, gt, data_type), options, PAPER_TARGETS
    )
    for row in csv_rows:
        if row.get("build_s") is None:
            row["build_s"] = 1.0
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream,
            param_names=["M", "efConstruction"],
            targets=PAPER_TARGETS,
            rows=csv_rows,
        )
    curve_rows = [row for row in measurement_rows if row.get("type") == "curve_point"]
    with curves_path.open("w", newline="", encoding="utf-8") as stream:
        write_curve_csv(stream, param_names=["M", "efConstruction"], rows=curve_rows)
    _progress(f"subset {_fraction_label(fraction)} elapsed={time.perf_counter() - start:.1f}s")


def _rank_all(
    tables: dict[float, tuple[Any, Any]],
    configs: list[dict[str, int]],
    full: dict[str, dict[tuple[int, int], float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in PAPER_TARGETS:
        default_serial, default_curves = tables[DEFAULT_FRACTION]
        for fraction in FRACTIONS:
            if fraction not in tables:
                continue
            serial, curves = tables[fraction]
            scores = rank_subset_configs(
                serial, curves, configs, target, performance_weight=DEFAULT_ALPHA
            )
            rows.append(
                _quality_row(
                    target,
                    "subset_fraction",
                    _fraction_label(fraction),
                    scores,
                    full[target.name],
                    DEFAULT_RETENTION,
                )
            )
        default_scores = rank_subset_configs(
            default_serial,
            default_curves,
            configs,
            target,
            performance_weight=DEFAULT_ALPHA,
        )
        for retention in RETENTIONS:
            rows.append(
                _quality_row(
                    target,
                    "retention_ratio",
                    f"{retention:g}",
                    default_scores,
                    full[target.name],
                    retention,
                )
            )
        for alpha in ALPHAS:
            scores = rank_subset_configs(
                default_serial, default_curves, configs, target, performance_weight=alpha
            )
            rows.append(
                _quality_row(
                    target,
                    "alpha",
                    f"{alpha:g}",
                    scores,
                    full[target.name],
                    DEFAULT_RETENTION,
                )
            )
    return rows


def _quality_row(
    target: TargetSpec,
    parameter: str,
    value: str,
    scores: list[Any],
    full: dict[tuple[int, int], float],
    retention: float,
) -> dict[str, Any]:
    keep = retention_count(len(scores), retention)
    retained = scores[:keep]
    choose = min if target.objective == "latency" else max
    selected_score = choose(
        retained,
        key=lambda score: full[(int(score.config["M"]), int(score.config["efConstruction"]))],
    )
    selected_key = (
        int(selected_score.config["M"]),
        int(selected_score.config["efConstruction"]),
    )
    selected = full[selected_key]
    optimal = choose(full.values())
    optimal_keys = {key for key, val in full.items() if val == optimal}
    return {
        "target": target.name,
        "parameter": parameter,
        "value": value,
        "selected_performance": selected,
        "optimal_performance": optimal,
        "kept_global_best": int(any(
            (int(score.config["M"]), int(score.config["efConstruction"])) in optimal_keys
            for score in retained
        )),
        "selected_config": f"M={selected_key[0]},efConstruction={selected_key[1]}",
        "n_retained": keep,
        "n_reachable": sum(1 for score in scores if score.reachable),
    }


def _write_quality(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=QUALITY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fraction_label(fraction: float) -> str:
    return f"{fraction * 100:g}pct"


def _progress(message: str) -> None:
    print(f"[subset-prune-7t] {message}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
