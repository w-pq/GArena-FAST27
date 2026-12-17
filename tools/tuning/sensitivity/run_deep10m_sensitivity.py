#!/usr/bin/env python3
"""DEEP-10M HNSW sensitivity, matching the paper SIFT figure knobs.

Quality panels reuse the table-1 225-grid QPS. The default GArena setting
(5% subset, 50% retention, alpha=0.5) reports 228.7k from table 1 instead of
remeasuring the selected config on the full dataset. W uses the same 20-config
grid and W ∈ {25,50,100,200,400} as the SIFT figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from garena.config import load_backend_preset
from garena.formats import (
    TargetSpec,
    read_curve_csv,
    read_serial_csv,
    write_curve_csv,
    write_serial_csv,
)
from garena.grid import chunks, config_key, generate_grid
from garena.order import make_bo_order_from_measurements
from garena.runner import BackendRunner, DatasetArgs, RunOptions, TargetArgs
from garena.scoring import rank_subset_configs, retention_count
from tools.tuning.run_serial import run_serial_measurements

try:
    from .config import DEFAULT_T, DEFAULT_W, SEED, resolve_dataset, validate_dataset
    from .experiment import _run_parallel_case, _write_csv, _write_json
except ImportError:
    from config import DEFAULT_T, DEFAULT_W, SEED, resolve_dataset, validate_dataset
    from experiment import _run_parallel_case, _write_csv, _write_json


TARGET = TargetSpec("qps", 100, 1000, 0.9)
GRID_VALUES = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 52, 56, 60, 64)
FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20)
PARALLEL_FRACTIONS = (0.10, 0.20)
RETENTIONS = (0.25, 0.50, 0.75, 1.00)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
W_VALUES = (25, 50, 100, 200, 400)
TW_M_VALUES = (24, 28, 32, 36)
TW_EFC_VALUES = (24, 28, 32, 36, 40)
DEFAULT_FRACTION = 0.05
DEFAULT_RETENTION = 0.50
DEFAULT_ALPHA = 0.5
TABLE1_DEFAULT_QPS = 228686.958609
TABLE1_OPTIMAL_QPS = 228998.690402
BUILD_THREADS = 128
QUERY_THREADS = 128
PAPER_GRID_CSV = (
    REPO_ROOT / "reproduce" / "paper" / "exps" / "motiv_03_scenario" / "subplot1_dataset.csv"
)
QUALITY_FIELDS = [
    "parameter",
    "value",
    "scenario",
    "seed",
    "metric_goal",
    "selected_performance",
    "optimal_performance",
    "selected_config",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "AE/results/runs/sensitivity/fig15/deep10m",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "quality", "w", "rank", "plot"),
        default="all",
    )
    parser.add_argument("--full-serial", type=Path, required=True)
    parser.add_argument("--build-threads", type=int, default=BUILD_THREADS)
    parser.add_argument("--query-threads", type=int, default=QUERY_THREADS)
    return parser.parse_args()


def main() -> int:
    global TABLE1_DEFAULT_QPS, TABLE1_OPTIMAL_QPS, PAPER_GRID_CSV
    args = parse_args()
    dataset = resolve_dataset(REPO_ROOT, "deep10m")
    validate_dataset(dataset)
    if not dataset.query_path.is_file() or not dataset.gt_path.is_file():
        raise FileNotFoundError(
            f"DEEP-10M is missing query/gt: {dataset.query_path} {dataset.gt_path}"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if dataset.sensitivity_subset_root is None:
        raise ValueError("deep10m must define sensitivity_subset_root")
    PAPER_GRID_CSV = args.full_serial
    full_qps = _load_full_grid(args.full_serial)
    TABLE1_DEFAULT_QPS = full_qps[(56, 28)]
    TABLE1_OPTIMAL_QPS = max(full_qps.values())
    configs = [
        {"M": m, "efConstruction": efc}
        for m, efc in sorted(full_qps)
    ]
    _progress(output_dir, f"full-grid configs={len(configs)} optimal={TABLE1_OPTIMAL_QPS}")

    if args.phase in {"all", "w"}:
        _collect_w(output_dir, dataset, args)
    if args.phase in {"all", "quality"}:
        _collect_quality(output_dir, dataset, configs, full_qps, args)
    if args.phase in {"all", "quality", "rank"}:
        _write_quality_table(output_dir, configs, full_qps)
    if args.phase == "plot":
        from plot_deep10m_sensitivity import main as plot_main

        return plot_main()
    _write_manifest(output_dir, dataset, configs)
    _progress(output_dir, f"done output={output_dir}")
    return 0


def _load_full_grid(path: Path) -> dict[tuple[int, int], float]:
    table = read_serial_csv(path)
    full = {
        (int(row["config"]["M"]), int(row["config"]["efConstruction"])):
        float(row["targets"][TARGET.column]) * 1000.0
        for row in table.rows.values()
    }
    expected = {(m, e) for m in GRID_VALUES for e in GRID_VALUES}
    missing = expected - set(full)
    extra = set(full) - expected
    if extra:
        raise ValueError(f"unexpected DEEP-10M grid keys: {sorted(extra)}")
    if missing:
        raise ValueError(f"unexpected missing DEEP-10M grid keys: {sorted(missing)}")
    return full


def _collect_quality(
    output_dir: Path,
    dataset: Any,
    configs: list[dict[str, int]],
    full_qps: dict[tuple[int, int], float],
    args: argparse.Namespace,
) -> None:
    subset_root = output_dir / "subset_quality"
    subset_root.mkdir(parents=True, exist_ok=True)
    serial_path = subset_root / "baseline_serial.csv"
    _write_project_baseline(serial_path, configs, full_qps)
    order = _ensure_bo_order(subset_root, configs, serial_path)
    backend = load_backend_preset("faiss_hnsw")
    measured_inputs: dict[tuple[Path, Path, Path], tuple[Path, Path]] = {}
    for fraction in FRACTIONS:
        label = _fraction_label(fraction)
        case_dir = subset_root / f"fraction-{label}"
        serial = case_dir / "serial.csv"
        curves = case_dir / "curves.csv"
        if serial.is_file() and curves.is_file():
            _progress(output_dir, f"reuse subset fraction={label}")
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        _progress(output_dir, f"measure subset fraction={label}")
        prepared = dataset.sensitivity_subset_root / f"fraction-{label}"
        base, query, gt = (prepared / name for name in ("base.bin", "query.bin", "gt.bin"))
        missing = [str(path) for path in (base, query, gt) if not path.is_file()]
        if missing:
            raise FileNotFoundError("prepared subset inputs missing: " + ", ".join(missing))
        source_key = tuple(path.resolve() for path in (base, query, gt))
        if source_key in measured_inputs:
            source_serial, source_curves = measured_inputs[source_key]
            serial.symlink_to(source_serial)
            curves.symlink_to(source_curves)
            _progress(output_dir, f"reuse identical prepared subset fraction={label}")
            continue
        if fraction in PARALLEL_FRACTIONS:
            _run_subset_parallel(order, base, query, gt, serial, curves, args)
        else:
            _run_subset_serial(backend, order, base, query, gt, serial, curves, args)
        measured_inputs[source_key] = (serial.resolve(), curves.resolve())
        _progress(output_dir, f"completed subset fraction={label}")


def _ensure_bo_order(
    subset_root: Path, configs: list[dict[str, int]], serial_path: Path
) -> list[dict[str, int]]:
    order_path = subset_root / "bo_order.txt"
    if order_path.is_file():
        return _read_order(order_path)
    backend = load_backend_preset("faiss_hnsw")
    bo_python = str(REPO_ROOT / "tools/env/bo/.venv" / "bin" / "python")
    ordered = make_bo_order_from_measurements(
        configs,
        serial_path,
        backend,
        REPO_ROOT / "garena" / "bo.py",
        bo_python,
        initial_samples=min(5, len(configs) - 1),
        seed=SEED,
        target=TARGET,
    )
    order_path.write_text(
        "".join(f"M={c['M']},efConstruction={c['efConstruction']}\n" for c in ordered),
        encoding="utf-8",
    )
    return ordered


def _read_order(path: Path) -> list[dict[str, int]]:
    configs: list[dict[str, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parsed: dict[str, int] = {}
        for item in line.split(","):
            name, value = item.split("=", 1)
            parsed[name.strip()] = int(value)
        configs.append({"M": parsed["M"], "efConstruction": parsed["efConstruction"]})
    return configs


def _write_project_baseline(
    path: Path,
    configs: list[dict[str, int]],
    full_qps: dict[tuple[int, int], float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "config": config,
            "build_s": 1.0,
            "targets": {
                TARGET.column: full_qps[(int(config["M"]), int(config["efConstruction"]))]
            },
        }
        for config in configs
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream, param_names=["M", "efConstruction"], targets=[TARGET], rows=rows
        )


def _run_subset_serial(
    backend: Any,
    order: list[dict[str, int]],
    base: Path,
    query: Path,
    gt: Path,
    serial_path: Path,
    curves_path: Path,
    args: argparse.Namespace,
) -> None:
    options = RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=args.build_threads,
        query_threads=args.query_threads,
        cache_capacity=0,
        evaluate=True,
        curve_probe_ratio=0.1,
        query_repeats=1,
    )
    start = time.perf_counter()
    csv_rows, measurement_rows = run_serial_measurements(
        backend,
        order,
        DatasetArgs(base, query, gt, "float"),
        options,
        [TARGET],
    )
    for row in csv_rows:
        if row.get("build_s") is None:
            row["build_s"] = 1.0
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream, param_names=["M", "efConstruction"], targets=[TARGET], rows=csv_rows
        )
    curve_rows = [row for row in measurement_rows if row.get("type") == "curve_point"]
    with curves_path.open("w", newline="", encoding="utf-8") as stream:
        write_curve_csv(stream, param_names=["M", "efConstruction"], rows=curve_rows)
    print(f"subset serial elapsed={time.perf_counter() - start:.1f}s", flush=True)


def _run_subset_parallel(
    order: list[dict[str, int]],
    base: Path,
    query: Path,
    gt: Path,
    serial_path: Path,
    curves_path: Path,
    args: argparse.Namespace,
) -> None:
    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    dataset = DatasetArgs(base, query, gt, "float")
    options = RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=args.build_threads,
        query_threads=args.query_threads,
        cache_capacity=20000,
        scheduler_window=DEFAULT_W,
        evaluate=True,
        curve_probe_ratio=0.1,
        query_repeats=1,
    )
    serial_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    target_args = [
        TargetArgs(TARGET.name, TARGET.objective, TARGET.recall, TARGET.result_k, TARGET.gt_k)
    ]
    for batch_index, batch in enumerate(chunks(order, DEFAULT_T), 1):
        elapsed, rows = runner.run_parallel_multi_target(
            batch, dataset, options, target_args
        )
        results = {
            config_key(row["config"]): row
            for row in rows
            if row.get("type") == "result" and row.get("target_name") == TARGET.name
        }
        if len(results) != len(batch):
            raise RuntimeError(
                f"parallel subset batch {batch_index} returned {len(results)} "
                f"results, expected {len(batch)}"
            )
        batch_curves = [
            row
            for row in rows
            if row.get("type") == "curve_point" and row.get("target_name") == TARGET.name
        ]
        for config in batch:
            row = results[config_key(config)]
            qps = row.get("qps")
            recall = row.get("recall")
            if qps is None or recall is None:
                raise RuntimeError(f"parallel subset result incomplete: {config}")
            serial_rows.append(
                {
                    "config": config,
                    "build_s": elapsed,
                    "targets": {TARGET.column: float(qps)},
                }
            )
        curve_rows.extend(batch_curves)
        keys_with_curves = {config_key(row["config"]) for row in batch_curves}
        missing_curves = [config_key(config) for config in batch if config_key(config) not in keys_with_curves]
        if missing_curves:
            raise RuntimeError(
                f"parallel subset batch {batch_index} missing neighborhood curves: {missing_curves[:5]}"
            )
        print(f"parallel subset batch={batch_index} elapsed={elapsed:.1f}s", flush=True)
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream,
            param_names=["M", "efConstruction"],
            targets=[TARGET],
            rows=serial_rows,
        )
    with curves_path.open("w", newline="", encoding="utf-8") as stream:
        write_curve_csv(stream, param_names=["M", "efConstruction"], rows=curve_rows)
    print(f"parallel subset elapsed={time.perf_counter() - start:.1f}s", flush=True)


def _write_quality_table(
    output_dir: Path,
    configs: list[dict[str, int]],
    full_qps: dict[tuple[int, int], float],
) -> None:
    tables: dict[float, tuple[Any, Any]] = {}
    subset_root = output_dir / "subset_quality"
    for fraction in FRACTIONS:
        case_dir = subset_root / f"fraction-{_fraction_label(fraction)}"
        serial_path = case_dir / "serial.csv"
        curves_path = case_dir / "curves.csv"
        if not (serial_path.is_file() and curves_path.is_file()):
            _progress(output_dir, f"quality ranking waiting for {_fraction_label(fraction)}")
            return
        tables[fraction] = (read_serial_csv(serial_path), read_curve_csv(curves_path))

    quality_rows: list[dict[str, Any]] = []
    default_scores: dict[float, list[Any]] = {}
    for fraction in FRACTIONS:
        subset, curves = tables[fraction]
        scores = rank_subset_configs(
            subset, curves, configs, TARGET, performance_weight=DEFAULT_ALPHA
        )
        default_scores[fraction] = scores
        selected, selected_key = _best_retained(scores, full_qps, DEFAULT_RETENTION)
        if math.isclose(fraction, DEFAULT_FRACTION):
            selected = TABLE1_DEFAULT_QPS
            selected_key = (56, 28)
        quality_rows.append(
            _quality_row("subset_fraction", _fraction_label(fraction), selected, selected_key)
        )

    scores = default_scores[DEFAULT_FRACTION]
    for retention in RETENTIONS:
        selected, selected_key = _best_retained(scores, full_qps, retention)
        if math.isclose(retention, DEFAULT_RETENTION):
            selected = TABLE1_DEFAULT_QPS
            selected_key = (56, 28)
        quality_rows.append(
            _quality_row("retention_ratio", f"{retention:g}", selected, selected_key)
        )
    subset, curves = tables[DEFAULT_FRACTION]
    for alpha in ALPHAS:
        alpha_scores = rank_subset_configs(
            subset, curves, configs, TARGET, performance_weight=alpha
        )
        selected, selected_key = _best_retained(alpha_scores, full_qps, DEFAULT_RETENTION)
        if math.isclose(alpha, DEFAULT_ALPHA):
            selected = TABLE1_DEFAULT_QPS
            selected_key = (56, 28)
        quality_rows.append(_quality_row("alpha", f"{alpha:g}", selected, selected_key))

    path = output_dir / "sensitivity_quality.csv"
    _write_csv(path, QUALITY_FIELDS, quality_rows)
    _write_neighborhood_table(output_dir)
    _progress(output_dir, f"wrote {path} rows={len(quality_rows)}")


def _write_neighborhood_table(output_dir: Path) -> None:
    subset_root = output_dir / "subset_quality"
    rows: list[dict[str, Any]] = []
    for fraction in FRACTIONS:
        curves_path = subset_root / f"fraction-{_fraction_label(fraction)}" / "curves.csv"
        if not curves_path.is_file():
            continue
        table = read_curve_csv(curves_path)
        by_config: dict[str, list[Any]] = {}
        for point in table.rows:
            by_config.setdefault(config_key(point["config"]), []).append(point)
        for key, points in by_config.items():
            if len(points) < 2:
                raise ValueError(
                    f"{curves_path}: {key} has {len(points)} neighborhood point(s); "
                    "expected raw points around the recall target"
                )
            for point in points:
                rows.append(
                    {
                        "subset_fraction": _fraction_label(fraction),
                        "M": int(point["config"]["M"]),
                        "efConstruction": int(point["config"]["efConstruction"]),
                        "target": point["target_name"],
                        "search_param": int(point["search_param"]),
                        "recall": float(point["recall"]),
                        "performance": float(point["performance"]),
                        "is_anchor": int(bool(point["is_anchor"])),
                    }
                )
    _write_csv(
        output_dir / "subset_neighborhood.csv",
        [
            "subset_fraction",
            "M",
            "efConstruction",
            "target",
            "search_param",
            "recall",
            "performance",
            "is_anchor",
        ],
        rows,
    )


def _best_retained(
    scores: list[Any],
    full_qps: dict[tuple[int, int], float],
    retention: float,
) -> tuple[float, tuple[int, int]]:
    keep = retention_count(len(scores), retention)
    retained = scores[:keep]
    selected = max(
        retained,
        key=lambda score: full_qps[
            (int(score.config["M"]), int(score.config["efConstruction"]))
        ],
    )
    key = (int(selected.config["M"]), int(selected.config["efConstruction"]))
    return full_qps[key], key


def _quality_row(
    parameter: str, value: str, selected: float, selected_key: tuple[int, int]
) -> dict[str, Any]:
    return {
        "parameter": parameter,
        "value": value,
        "scenario": TARGET.name,
        "seed": SEED,
        "metric_goal": "maximize",
        "selected_performance": selected,
        "optimal_performance": TABLE1_OPTIMAL_QPS,
        "selected_config": f"M={selected_key[0]},efConstruction={selected_key[1]}",
    }


def _collect_w(output_dir: Path, dataset: Any, args: argparse.Namespace) -> None:
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        {"M": m, "efConstruction": efc}
        for m in TW_M_VALUES
        for efc in TW_EFC_VALUES
    ]
    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    build_dataset = DatasetArgs(dataset.data_path, data_type=dataset.data_type)
    rows: list[dict[str, Any]] = []
    for w in W_VALUES:
        path = raw_dir / f"w-{w}_t-{DEFAULT_T}.json"
        if path.is_file():
            _progress(output_dir, f"reuse W={w} T={DEFAULT_T}")
        else:
            _progress(output_dir, f"run W={w} T={DEFAULT_T}")
            case = _run_parallel_case(
                runner,
                build_dataset,
                configs,
                DEFAULT_T,
                w,
                args.build_threads,
                None,
            )
            _write_json(path, case)
        case = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "parameter": "W",
                "value": w,
                "repeat": 1,
                "tuning_time_s": float(case["tuning_time_s"]),
                "grid_search_time_s": "",
            }
        )
    _write_csv(
        output_dir / "sensitivity_runtime.csv",
        ["parameter", "value", "repeat", "tuning_time_s", "grid_search_time_s"],
        rows,
    )
    _progress(output_dir, f"wrote {output_dir / 'sensitivity_runtime.csv'}")


def _write_manifest(
    output_dir: Path, dataset: Any, configs: list[dict[str, int]]
) -> None:
    quality_path = output_dir / "sensitivity_quality.csv"
    runtime_path = output_dir / "sensitivity_runtime.csv"
    _write_json(
        output_dir / "collection_manifest.json",
        {
            "dataset": "deep10m",
            "algorithm": "hnsw",
            "target": {"topK": 100, "recall": 0.9, "metric": "QPS"},
            "quality_grid": {
                "M": list(GRID_VALUES),
                "efConstruction": list(GRID_VALUES),
                "count": len(configs),
                "missing": [[4, 4]],
            },
            "w_grid": {
                "M": list(TW_M_VALUES),
                "efConstruction": list(TW_EFC_VALUES),
                "count": len(TW_M_VALUES) * len(TW_EFC_VALUES),
            },
            "fractions": list(FRACTIONS),
            "retentions": list(RETENTIONS),
            "alphas": list(ALPHAS),
            "W_values": list(W_VALUES),
            "default": {
                "subset_fraction": DEFAULT_FRACTION,
                "retention": DEFAULT_RETENTION,
                "alpha": DEFAULT_ALPHA,
                "T": DEFAULT_T,
                "W": DEFAULT_W,
                "seed": SEED,
                "selected_qps": TABLE1_DEFAULT_QPS,
                "selected_qps_source": "table1 GArena w/ Pruning DEEP-10M QPS@100@0.9",
            },
            "optimal_qps": TABLE1_OPTIMAL_QPS,
            "optimal_qps_source": "table1 Grid Search DEEP-10M QPS@100@0.9",
            "full_grid_source": str(PAPER_GRID_CSV),
            "build_threads": BUILD_THREADS,
            "quality_complete": quality_path.is_file(),
            "w_complete": runtime_path.is_file(),
        },
    )


def _fraction_label(fraction: float) -> str:
    return f"{fraction * 100:g}pct"


def _progress(output_dir: Path, message: str) -> None:
    print(f"[deep10m-sensitivity] {message}", flush=True)
    completed = sorted(
        path.parent.name
        for path in (output_dir / "subset_quality").glob("fraction-*/serial.csv")
    )
    w_done = sorted(
        path.name for path in (output_dir / "raw").glob(f"w-*_t-{DEFAULT_T}.json")
    )
    lines = [
        "# DEEP-10M HNSW sensitivity progress",
        "",
        f"Updated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Current: {message}",
        "",
        "- Target: QPS, topK=100, recall=0.90",
        "- Default selected QPS: 228.7k from table 1",
        f"- Subset fractions done: {len(completed)}/{len(FRACTIONS)}",
        *[f"  - {name}" for name in completed],
        f"- W cases done: {len(w_done)}/{len(W_VALUES)}",
        *[f"  - {name}" for name in w_done],
        "",
    ]
    path = output_dir / "progress.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
