from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from garena.binio import inspect_vector_file
from garena.config import load_backend_preset
from garena.formats import read_serial_csv
from garena.grid import chunks
from garena.runner import BackendRunner, DatasetArgs, RunOptions

try:
    from .config import (
        ALPHA_DEFAULT,
        BASELINE_NAME,
        CALIBRATION_CONFIGS,
        CONFIGS,
        DEFAULT_T,
        DEFAULT_W,
        M_VALUES,
        EFC_VALUES,
        REPEAT,
        SEED,
        T_VALUES,
        TARGET_METRIC,
        TARGET_RECALL,
        TARGET_TOPK,
        W_VALUES,
        DatasetSpec,
    )
except ImportError:
    from config import (
        ALPHA_DEFAULT,
        BASELINE_NAME,
        CALIBRATION_CONFIGS,
        CONFIGS,
        DEFAULT_T,
        DEFAULT_W,
        M_VALUES,
        EFC_VALUES,
        REPEAT,
        SEED,
        T_VALUES,
        TARGET_METRIC,
        TARGET_RECALL,
        TARGET_TOPK,
        W_VALUES,
        DatasetSpec,
    )


RESOURCE_FIELDS = [
    "T", "repeat", "method", "num_batches", "peak_rss_gb",
    "tuning_time_s", "best_config", "best_performance",
]
RUNTIME_FIELDS = [
    "parameter", "value", "repeat", "tuning_time_s", "grid_search_time_s",
]
MEMORY_FIELDS = ["parameter", "value", "repeat", "peak_rss_gb"]
QUALITY_FIELDS = [
    "parameter", "value", "scenario", "seed", "metric_goal",
    "selected_performance", "optimal_performance",
]


def run_collection(
    dataset: DatasetSpec,
    output_dir: Path,
    *,
    baseline_path: Path,
    build_threads: int,
    query_threads: int | None,
    force: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_progress(output_dir, "Preparing baseline and calibration")
    baseline = _read_baseline(baseline_path)
    selected = _select_configs(baseline)
    vector_info = inspect_vector_file(dataset.data_path, dataset.data_type)
    dataset_bytes = dataset.data_path.stat().st_size
    max_degree = max(int(c["M"]) for c in selected)
    graph_bytes = max_degree * vector_info.npts * 4
    best = max(selected, key=lambda row: float(row["performance_value"]))

    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    dataset_args = DatasetArgs(dataset.data_path, data_type=dataset.data_type)
    calibration = _calibrate_serial_times(
        runner=runner,
        dataset=dataset_args,
        selected=selected,
        raw_path=raw_dir / "calibration_128_threads.json",
        build_threads=build_threads,
        force=force,
    )
    scale_128_from_384 = float(calibration["scale_128_from_384"])
    grid_time_384_s = sum(float(row["build_time"]) for row in selected)
    grid_time_s = grid_time_384_s * scale_128_from_384
    _write_progress(output_dir, "Calibration complete; starting Resource T sweep")

    resource_rows: list[dict[str, Any]] = []
    resource_cases: dict[int, dict[str, Any]] = {}
    for t in T_VALUES:
        raw_path = raw_dir / f"resource_t-{t}.json"
        if t == 1:
            case = {
                "mode": "derived_baseline",
                "T": 1,
                "W": DEFAULT_W,
                "build_threads": build_threads,
                "configs": selected,
                "batches": [],
                "tuning_time_s": grid_time_s,
                "source": "scaled 384-thread serial baseline",
            }
            _write_json(raw_path, case)
        elif raw_path.exists() and not force:
            case = _read_raw_case(raw_path, build_threads)
        else:
            _write_progress(output_dir, f"Running Resource T={t}")
            case = _run_parallel_case(
                runner, dataset_args, selected, t, DEFAULT_W,
                build_threads, query_threads,
            )
            _write_json(raw_path, case)
        _write_progress(output_dir, f"Completed Resource T={t}")
        resource_cases[t] = case
        resource_rows.append(_resource_row(case, t, dataset_bytes, graph_bytes, best, "GArena"))
        resource_rows.append(_resource_baseline_row(t, dataset_bytes, graph_bytes, grid_time_s, best))

    runtime_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    for w in W_VALUES:
        raw_path = raw_dir / f"w-{w}_t-{DEFAULT_T}.json"
        if w == DEFAULT_W and not force:
            case = resource_cases[DEFAULT_T]
            if not raw_path.exists():
                _write_json(raw_path, case)
        elif raw_path.exists() and not force:
            case = _read_raw_case(raw_path, build_threads)
        else:
            _write_progress(output_dir, f"Running W={w} at T={DEFAULT_T}")
            case = _run_parallel_case(
                runner, dataset_args, selected, DEFAULT_T, w,
                build_threads, query_threads,
            )
            _write_json(raw_path, case)
        _write_progress(output_dir, f"Completed W={w} at T={DEFAULT_T}")
        runtime_rows.append({
            "parameter": "W",
            "value": w,
            "repeat": REPEAT,
            "tuning_time_s": case["tuning_time_s"],
            "grid_search_time_s": grid_time_s,
        })
        memory_rows.append({
            "parameter": "W",
            "value": w,
            "repeat": REPEAT,
            "peak_rss_gb": (dataset_bytes + DEFAULT_T * graph_bytes) / (1024**3),
        })

    _write_csv(output_dir / "resource_budget.csv", RESOURCE_FIELDS, resource_rows)
    _write_csv(output_dir / "sensitivity_runtime.csv", RUNTIME_FIELDS, runtime_rows)
    _write_csv(output_dir / "sensitivity_memory.csv", MEMORY_FIELDS, memory_rows)
    _write_csv(output_dir / "sensitivity_quality.csv", QUALITY_FIELDS, [])
    _write_json(output_dir / "collection_manifest.json", {
        "dataset": dataset.name,
        "target": {"topK": TARGET_TOPK, "recall": TARGET_RECALL, "metric": TARGET_METRIC},
        "configs": {"M": list(M_VALUES), "efConstruction": list(EFC_VALUES), "count": len(selected)},
        "T_values": list(T_VALUES),
        "W_values": list(W_VALUES),
        "default": {"T": DEFAULT_T, "W": DEFAULT_W, "alpha": ALPHA_DEFAULT, "seed": SEED},
        "dataset_bytes": dataset_bytes,
        "vector_count": vector_info.npts,
        "max_outdegree": max_degree,
        "graph_index_bytes": graph_bytes,
        "memory_model": "dataset_bytes + active_index_count * max_outdegree * vector_count * 4",
        "grid_search_time_s": grid_time_s,
        "grid_search_time_384_s": grid_time_384_s,
        "scale_128_from_384": scale_128_from_384,
        "calibration_configs": list(CALIBRATION_CONFIGS),
        "build_threads": build_threads,
        "subset_quality_status": "missing",
        "subset_quality_reason": "No verified SIFT10M HNSW BO/subset-stage results were found; no values were fabricated.",
        "baseline_source": str(baseline_path),
    })
    _write_progress(output_dir, "Resource and W collection complete; subset quality remains missing")


def _run_parallel_case(
    runner: BackendRunner,
    dataset: DatasetArgs,
    configs: list[dict[str, int]],
    t: int,
    w: int,
    build_threads: int,
    query_threads: int | None,
) -> dict[str, Any]:
    options = RunOptions(
        target_recall=TARGET_RECALL,
        recall_at=TARGET_TOPK,
        build_threads=build_threads,
        query_threads=query_threads,
        cache_capacity=20000,
        scheduler_window=w,
        measure_peak_rss=False,
        evaluate=False,
    )
    batches = []
    start = time.perf_counter()
    for batch_configs in chunks(configs, t):
        elapsed, rows = runner.run_parallel(batch_configs, dataset, options)
        batches.append({"configs": batch_configs, "backend_elapsed_s": elapsed, "rows": rows})
    return {
        "mode": "parallel", "T": t, "W": w,
        "build_threads": build_threads,
        "configs": configs, "batches": batches,
        "tuning_time_s": time.perf_counter() - start,
    }


def _calibrate_serial_times(
    runner: BackendRunner,
    dataset: DatasetArgs,
    selected: list[dict[str, str]],
    raw_path: Path,
    build_threads: int,
    force: bool,
) -> dict[str, Any]:
    baseline = {
        (int(row["M"]), int(row["efConstruction"])): row
        for row in selected
    }
    measurements: list[dict[str, Any]] = []
    if raw_path.exists() and not force:
        saved = json.loads(raw_path.read_text(encoding="utf-8"))
        if int(saved.get("build_threads", -1)) != build_threads:
            raise ValueError(
                f"{raw_path} was collected with build_threads={saved.get('build_threads')}; "
                f"requested {build_threads}"
            )
        measurements = list(saved.get("measurements", []))

    measured_keys = {
        (int(item["M"]), int(item["efConstruction"]))
        for item in measurements
    }
    options = RunOptions(
        target_recall=TARGET_RECALL,
        recall_at=TARGET_TOPK,
        build_threads=build_threads,
        query_threads=None,
        cache_capacity=0,
        evaluate=False,
    )
    for config in CALIBRATION_CONFIGS:
        key = (int(config["M"]), int(config["efConstruction"]))
        if key in measured_keys:
            continue
        baseline_row = baseline.get(key)
        if baseline_row is None:
            raise ValueError(f"calibration config missing from baseline: {config}")
        _, rows = runner.run_serial([config], dataset, options)
        result = next((row for row in rows if row.get("type") == "build_result"), None)
        if result is None:
            raise ValueError(f"serial calibration emitted no build_result for {config}")
        build_384 = float(baseline_row["build_time"])
        build_128 = float(result["build_s"])
        measurements.append({
            "M": key[0],
            "efConstruction": key[1],
            "build_time_384_s": build_384,
            "build_time_128_s": build_128,
            "ratio_128_over_384": build_128 / build_384,
        })
        _write_json(raw_path, {
            "build_threads": build_threads,
            "measurements": measurements,
            "status": "partial",
        })
        _write_progress(
            raw_path.parent.parent,
            f"Completed 128-thread calibration {len(measurements)}/{len(CALIBRATION_CONFIGS)}: "
            f"M={key[0]}, efConstruction={key[1]}",
        )

    ratios = [float(item["ratio_128_over_384"]) for item in measurements]
    if len(ratios) != len(CALIBRATION_CONFIGS):
        raise ValueError("serial calibration is incomplete")
    value = {
        "build_threads": build_threads,
        "measurements": measurements,
        "scale_128_from_384": statistics.median(ratios),
        "aggregation": "median of per-config build_time_128/build_time_384 ratios",
        "status": "complete",
    }
    _write_json(raw_path, value)
    return value


def _read_raw_case(path: Path, build_threads: int) -> dict[str, Any]:
    case = json.loads(path.read_text(encoding="utf-8"))
    if int(case.get("build_threads", -1)) != build_threads:
        raise ValueError(
            f"{path} was collected with build_threads={case.get('build_threads')}; "
            f"requested {build_threads}"
        )
    return case


def _write_progress(output_dir: Path, current: str) -> None:
    raw_dir = output_dir / "raw"
    calibration_path = raw_dir / "calibration_128_threads.json"
    calibration_count = 0
    calibration_status = "pending"
    if calibration_path.is_file():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        calibration_count = len(calibration.get("measurements", []))
        calibration_status = str(calibration.get("status", "partial"))

    resource_done = {
        int(path.stem.split("-")[-1])
        for path in raw_dir.glob("resource_t-*.json")
    }
    w_done = {
        int(path.name.split("_", 1)[0].split("-")[1])
        for path in raw_dir.glob(f"w-*_t-{DEFAULT_T}.json")
    }
    lines = [
        "# SIFT10M HNSW collection progress",
        "",
        f"Updated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Current: {current}",
        "",
        "## Fixed scope",
        "",
        "- Dataset/index: SIFT10M HNSW",
        "- Target: QPS, topK=100, recall=0.90",
        "- Build threads: 128",
        "- Launch mode: nohup",
        "- Estimated runtime after calibration: 45-70 minutes",
        "- Check interval: 10 minutes",
        f"- Configs: M={list(M_VALUES)}, efConstruction={list(EFC_VALUES)}",
        f"- Resource T: {list(T_VALUES)}, W={DEFAULT_W}",
        f"- W sensitivity: {list(W_VALUES)}, T={DEFAULT_T}",
        f"- Defaults: alpha={ALPHA_DEFAULT}, seed={SEED}",
        "",
        "## Progress",
        "",
        f"- Calibration: {calibration_count}/{len(CALIBRATION_CONFIGS)} ({calibration_status})",
        *[
            f"- [{'x' if t in resource_done else ' '}] Resource T={t}"
            for t in T_VALUES
        ],
        *[
            f"- [{'x' if w in w_done else ' '}] W={w} at T={DEFAULT_T}"
            for w in W_VALUES
        ],
        "",
        "## Data policy",
        "",
        "- No-reuse times are the supplied 384-thread CSV build times scaled by the measured 128/384 ratio.",
        "- Resource T=1 reuses the same scaled serial baseline and is not rebuilt.",
        "- QPS values are reused unchanged from the supplied CSV.",
        "- Peak memory uses dataset bytes plus active graph indexes; graph bytes = max outdegree * vector count * 4.",
        "- Subset quality is emitted only when verified SIFT10M HNSW BO/subset results exist.",
        "",
    ]
    path = output_dir / "progress.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def _resource_row(case: dict[str, Any], t: int, dataset_bytes: int, graph_bytes: int, best: dict[str, str], method: str) -> dict[str, Any]:
    return {
        "T": t, "repeat": REPEAT, "method": method,
        "num_batches": math.ceil(len(CONFIGS) / t),
        "peak_rss_gb": (dataset_bytes + min(t, len(CONFIGS)) * graph_bytes) / (1024**3),
        "tuning_time_s": case["tuning_time_s"],
        "best_config": f"M={best['M']},efConstruction={best['efConstruction']}",
        "best_performance": float(best["performance_value"]),
    }


def _resource_baseline_row(t: int, dataset_bytes: int, graph_bytes: int, grid_time_s: float, best: dict[str, str]) -> dict[str, Any]:
    return {
        "T": t, "repeat": REPEAT, "method": "No-reuse",
        "num_batches": math.ceil(len(CONFIGS) / t),
        "peak_rss_gb": (dataset_bytes + graph_bytes) / (1024**3),
        "tuning_time_s": grid_time_s,
        "best_config": f"M={best['M']},efConstruction={best['efConstruction']}",
        "best_performance": float(best["performance_value"]),
    }


def _read_baseline(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if rows and "topK" not in rows[0]:
        table = read_serial_csv(path)
        target = next(
            target for target in table.targets
            if target.objective == "qps"
            and target.result_k == TARGET_TOPK
            and target.gt_k == 1000
            and abs(target.recall - TARGET_RECALL) < 1e-9
        )
        return [
            {
                "M": str(row["config"]["M"]),
                "efConstruction": str(row["config"]["efConstruction"]),
                "build_time": str(row["build_s"]),
                "performance_value": str(float(row["targets"][target.column]) * 1000.0),
            }
            for row in table.rows.values()
        ]
    rows = [
        row for row in rows
        if int(row["topK"]) == TARGET_TOPK
        and abs(float(row["recall_threshold"]) - TARGET_RECALL) < 1e-9
        and row["metric_type"].upper() == TARGET_METRIC
    ]
    if len(rows) != 225:
        raise ValueError(f"baseline target rows expected 225, got {len(rows)}")
    return rows


def _select_configs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    wanted = {(m, e) for m in M_VALUES for e in EFC_VALUES}
    selected = [r for r in rows if (int(r["M"]), int(r["efConstruction"])) in wanted]
    if len(selected) != len(CONFIGS):
        raise ValueError(f"selected baseline rows expected {len(CONFIGS)}, got {len(selected)}")
    return sorted(selected, key=lambda r: (int(r["M"]), int(r["efConstruction"])))


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
