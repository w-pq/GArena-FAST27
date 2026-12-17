from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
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


OUTPUT = REPO_ROOT / "AE/results/runs/sensitivity/fig15" / "sift10m"
BASELINE = OUTPUT / "hnsw_sift10m_baseline_topk100_recall0.9_225.csv"
DATASET = REPO_ROOT / "dataset" / "sift10m"
TARGET = TargetSpec("qps", 100, 1000, 0.9)
FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.20)
RETENTIONS = (0.25, 0.50, 0.75, 1.00)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 1234
BUILD_THREADS = 128
QUERY_THREADS = 128


def main() -> int:
    baseline = _read_baseline()
    configs = [
        {"M": m, "efConstruction": e}
        for m in sorted({int(row["M"]) for row in baseline})
        for e in sorted({int(row["efConstruction"]) for row in baseline})
    ]
    full_qps = {
        (int(row["M"]), int(row["efConstruction"])): float(row["performance_value"])
        for row in baseline
    }
    optimal = max(full_qps.values())
    subset_root = OUTPUT / "subset_quality"
    subset_root.mkdir(parents=True, exist_ok=True)
    serial_path = subset_root / "baseline_serial.csv"
    _write_project_baseline(serial_path, configs, full_qps)
    backend = load_backend_preset("faiss_hnsw")
    bo_order = make_bo_order_from_measurements(
        configs,
        serial_path,
        backend,
        REPO_ROOT / "garena" / "bo.py",
        str(REPO_ROOT / "tools/env/bo/.venv" / "bin" / "python"),
        initial_samples=min(5, len(configs) - 1),
        seed=SEED,
        target=TARGET,
    )
    order_path = subset_root / "bo_order.txt"
    order_path.write_text(
        "".join(f"M={c['M']},efConstruction={c['efConstruction']}\n" for c in bo_order),
        encoding="utf-8",
    )

    tables: dict[float, tuple[Any, Any]] = {}
    for fraction in FRACTIONS:
        label = _fraction_label(fraction)
        case_dir = subset_root / f"fraction-{label}"
        serial = case_dir / "serial.csv"
        curves = case_dir / "curves.csv"
        subset_base = case_dir / "base.bin"
        subset_query = case_dir / "query.bin"
        subset_gt = case_dir / "gt.bin"
        if not (serial.is_file() and curves.is_file()):
            case_dir.mkdir(parents=True, exist_ok=True)
            _progress(f"Generating subset fraction={label}")
            _run_create_subset(subset_base, subset_query, subset_gt, fraction)
            _progress(f"Benchmarking 225 HNSW configs for fraction={label}")
            if fraction >= 0.20:
                _run_subset_benchmark_parallel(
                    bo_order, subset_base, subset_query, subset_gt, serial, curves
                )
            else:
                _run_subset_benchmark(
                    bo_order, subset_base, subset_query, subset_gt, serial, curves
                )
        else:
            _progress(f"Reusing completed subset fraction={label}")
        tables[fraction] = (read_serial_csv(serial), read_curve_csv(curves))
        _progress(f"Completed subset fraction={label}")

    quality_rows: list[dict[str, Any]] = []
    default_scores: dict[float, list[Any]] = {}
    for fraction in FRACTIONS:
        subset, curves = tables[fraction]
        scores = rank_subset_configs(
            subset, curves, configs, TARGET, performance_weight=0.5
        )
        default_scores[fraction] = scores
        selected = _best_retained(scores, full_qps, 0.5)
        quality_rows.append(_quality_row("subset_fraction", _fraction_label(fraction), selected, optimal))

    reference_fraction = 0.05
    scores = default_scores[reference_fraction]
    for retention in RETENTIONS:
        selected = _best_retained(scores, full_qps, retention)
        quality_rows.append(_quality_row("retention_ratio", f"{retention:g}", selected, optimal))
    subset, curves = tables[reference_fraction]
    for alpha in ALPHAS:
        alpha_scores = rank_subset_configs(
            subset, curves, configs, TARGET, performance_weight=alpha
        )
        selected = _best_retained(alpha_scores, full_qps, 0.5)
        quality_rows.append(_quality_row("alpha", f"{alpha:g}", selected, optimal))

    quality_path = OUTPUT / "sensitivity_quality.csv"
    with quality_path.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "parameter", "value", "scenario", "seed", "metric_goal",
            "selected_performance", "optimal_performance",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(quality_rows)

    manifest_path = OUTPUT / "collection_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    manifest.update({
        "subset_quality_status": "complete",
        "subset_quality_reason": "Actual SIFT10M HNSW subset builds and QPS evaluations",
        "subset_fractions": list(FRACTIONS),
        "subset_retention_ratios": list(RETENTIONS),
        "subset_alphas": list(ALPHAS),
        "subset_seed": SEED,
        "subset_order": "BO",
        "subset_quality_rows": len(quality_rows),
    })
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _update_progress("Actual subset quality complete")
    print(f"wrote {quality_path} ({len(quality_rows)} rows)")
    return 0


def _read_baseline() -> list[dict[str, str]]:
    with BASELINE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows = [
        row for row in rows
        if int(row["topK"]) == 100
        and abs(float(row["recall_threshold"]) - 0.9) < 1e-9
        and row["metric_type"].upper() == "QPS"
    ]
    if len(rows) != 225:
        raise ValueError(f"expected 225 baseline rows, got {len(rows)}")
    return rows


def _write_project_baseline(path: Path, configs: list[dict[str, int]], full_qps: dict[tuple[int, int], float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    target_column = TARGET.column
    rows = [
        {
            "config": config,
            "build_s": 1.0,
            "targets": {target_column: full_qps[(int(config["M"]), int(config["efConstruction"]))]},
        }
        for config in configs
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(stream, param_names=["M", "efConstruction"], targets=[TARGET], rows=rows)


def _run_create_subset(base: Path, query: Path, gt: Path, fraction: float) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / "tools/tuning/create_subset_dataset.py"),
        "--data-path", str(DATASET / "base.bin"),
        "--query-path", str(DATASET / "query.bin"),
        "--data-type", "uint8",
        "--subset-ratio", str(fraction),
        "--gt-k", "1000",
        "--seed", str(SEED),
        "--output-data-path", str(base),
        "--output-query-path", str(query),
        "--output-gt-path", str(gt),
    ]
    if cache_dir := os.environ.get("GARENA_SUBSET_CACHE_DIR"):
        command.extend(["--cache-dir", cache_dir])
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _run_subset_benchmark(
    order: list[dict[str, int]],
    base: Path,
    query: Path,
    gt: Path,
    serial_path: Path,
    curves_path: Path,
) -> None:
    backend = load_backend_preset("faiss_hnsw")
    dataset = DatasetArgs(base, query, gt, "uint8")
    options = RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=BUILD_THREADS,
        query_threads=QUERY_THREADS,
        cache_capacity=0,
        evaluate=True,
        curve_probe_ratio=0.1,
        query_repeats=1,
    )
    start = time.perf_counter()
    csv_rows, measurement_rows = run_serial_measurements(
        backend, order, dataset, options, [TARGET]
    )
    serial_path.parent.mkdir(parents=True, exist_ok=True)
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(stream, param_names=backend.param_names, targets=[TARGET], rows=csv_rows)
    curve_rows = [row for row in measurement_rows if row.get("type") == "curve_point"]
    with curves_path.open("w", newline="", encoding="utf-8") as stream:
        write_curve_csv(stream, param_names=backend.param_names, rows=curve_rows)
    print(f"subset benchmark elapsed={time.perf_counter() - start:.1f}s", flush=True)


def _run_subset_benchmark_parallel(
    order: list[dict[str, int]],
    base: Path,
    query: Path,
    gt: Path,
    serial_path: Path,
    curves_path: Path,
) -> None:
    """Build/evaluate real subset indexes in BO-order batches to reduce wall time."""
    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    dataset = DatasetArgs(base, query, gt, "uint8")
    options = RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=BUILD_THREADS,
        query_threads=QUERY_THREADS,
        cache_capacity=20000,
        scheduler_window=100,
        evaluate=True,
        query_repeats=1,
    )
    serial_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    for batch_index, batch in enumerate(chunks(order, 10), 1):
        elapsed, rows = runner.run_parallel_multi_target(
            batch,
            dataset,
            options,
            [TargetArgs(TARGET.name, TARGET.objective, TARGET.recall, TARGET.result_k, TARGET.gt_k)],
        )
        results = {
            config_key(row["config"]): row
            for row in rows
            if row.get("type") == "result" and row.get("target_name") == TARGET.name
        }
        if len(results) != len(batch):
            raise RuntimeError(
                f"parallel subset batch {batch_index} returned {len(results)} results, "
                f"expected {len(batch)}"
            )
        for config in batch:
            row = results[config_key(config)]
            qps = row.get("qps")
            recall = row.get("recall")
            if qps is None or recall is None:
                raise RuntimeError(f"parallel subset result missing qps/recall: {config}")
            serial_rows.append({
                "config": config,
                "build_s": elapsed,
                "targets": {TARGET.column: float(qps)},
            })
            curve_rows.append({
                "config": config,
                "target_name": TARGET.name,
                "search_param": int(row["search_param"]),
                "recall": float(recall),
                "qps": float(qps),
                "is_anchor": True,
            })
        print(f"parallel subset batch={batch_index} elapsed={elapsed:.1f}s", flush=True)
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(stream, param_names=["M", "efConstruction"], targets=[TARGET], rows=serial_rows)
    with curves_path.open("w", newline="", encoding="utf-8") as stream:
        write_curve_csv(stream, param_names=["M", "efConstruction"], rows=curve_rows)
    print(f"parallel subset benchmark elapsed={time.perf_counter() - start:.1f}s", flush=True)


def _best_retained(scores: list[Any], full_qps: dict[tuple[int, int], float], retention: float) -> float:
    keep = retention_count(len(scores), retention)
    retained = scores[:keep]
    return max(full_qps[(int(score.config["M"]), int(score.config["efConstruction"]))] for score in retained)


def _quality_row(parameter: str, value: str, selected: float, optimal: float) -> dict[str, Any]:
    return {
        "parameter": parameter,
        "value": value,
        "scenario": TARGET.name,
        "seed": SEED,
        "metric_goal": "maximize",
        "selected_performance": selected,
        "optimal_performance": optimal,
    }


def _fraction_label(fraction: float) -> str:
    return f"{fraction * 100:g}pct"


def _progress(message: str) -> None:
    print(f"[subset-quality] {message}", flush=True)
    _update_progress(message)


def _update_progress(message: str) -> None:
    path = OUTPUT / "subset_progress.md"
    completed = sorted(p.name for p in (OUTPUT / "subset_quality").glob("fraction-*/serial.csv"))
    lines = [
        "# SIFT10M HNSW subset quality progress",
        "",
        f"Current: {message}",
        "",
        "- Target: QPS, topK=100, recall=0.90",
        "- Candidate configs: 225",
        "- Build/query threads: 128/128",
        "- Seed: 1234",
        "- Order: BO",
        "",
        f"Completed fraction outputs: {len(completed)}/5",
        *[f"- {name}" for name in completed],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
