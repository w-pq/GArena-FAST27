#!/usr/bin/env python3
"""Collect 1D T/W sensitivity under per-target VDTuner (BO) orders.

Config grid is M,efC ∈ {8,16,32,48,64} (25 points). BO initial samples are
a seeded random subset, then EHVI; each target uses a distinct seed so the
first batches are not identical. T/W builds do not evaluate queries. A
one-time 25-config multi-target measurement is used only to generate the
seven BO orders. T=1 reuses the measured 128-thread serial baseline. Cache
occupancy uses W * 20000 * 8 bytes.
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

from garena.binio import inspect_vector_file
from garena.config import load_backend_preset
from garena.formats import TargetSpec, write_order, write_serial_csv
from garena.grid import chunks
from garena.order import make_bo_order_from_measurements
from garena.runner import BackendRunner, DatasetArgs, RunOptions, TargetArgs
from tools.tuning.make_bo_order_isolated import ensure_bo_env
from tools.tuning.run_serial import pivot_results

TW_M_VALUES = (8, 16, 32, 48, 64)
TW_EFC_VALUES = (8, 16, 32, 48, 64)
TW_CONFIGS = [
    {"M": m, "efConstruction": efc}
    for m in TW_M_VALUES
    for efc in TW_EFC_VALUES
]

try:
    from .config import (
        BASELINE_NAME,
        DEFAULT_T,
        DEFAULT_W,
        resolve_dataset,
        validate_dataset,
    )
    from .experiment import (
        _read_baseline,
        _run_parallel_case,
        _write_csv,
        _write_json,
    )
except ImportError:
    from config import (
        BASELINE_NAME,
        DEFAULT_T,
        DEFAULT_W,
        resolve_dataset,
        validate_dataset,
    )
    from experiment import (
        _read_baseline,
        _run_parallel_case,
        _write_csv,
        _write_json,
    )


PAPER_TARGETS = [
    TargetSpec("qps", 100, 1000, 0.9),
    TargetSpec("qps", 10, 1000, 0.9),
    TargetSpec("qps", 1000, 1000, 0.9),
    TargetSpec("qps", 100, 1000, 0.85),
    TargetSpec("qps", 100, 1000, 0.95),
    TargetSpec("qps", 100, 1000, 0.99),
    TargetSpec("latency", 100, 1000, 0.9),
]
T_VALUES = (1, 2, 5, 10, 20)
W_VALUES = (25, 50, 100, 200, 400)
BO_SEED = 1234
BO_INITIAL_SAMPLES = 5
BO_INIT_STRATEGY = "random"
CACHE_ENTRIES_PER_UNIT = 20000
CACHE_ENTRY_BYTES = 8
BUILD_THREADS = 128
QUERY_THREADS = 128
ROW_FIELDS = [
    "target",
    "parameter",
    "value",
    "tuning_time_s",
    "grid_search_time_s",
    "peak_memory_gb",
    "cache_mb",
    "num_batches",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "AE/results/runs/sensitivity/fig15" / "sift10m-vdtuner-tw-25-random",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=REPO_ROOT / "AE/results/runs/sensitivity/fig15" / "sift10m" / BASELINE_NAME,
    )
    parser.add_argument("--build-threads", type=int, default=BUILD_THREADS)
    parser.add_argument("--query-threads", type=int, default=QUERY_THREADS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.build_threads <= 0 or args.query_threads <= 0:
        raise ValueError("thread counts must be positive")
    dataset = resolve_dataset(REPO_ROOT, "sift10m")
    validate_dataset(dataset)
    if not args.baseline.is_file():
        raise FileNotFoundError(args.baseline)

    output_dir = args.output_dir.resolve()
    raw_dir = output_dir / "raw"
    orders_dir = output_dir / "orders"
    raw_dir.mkdir(parents=True, exist_ok=True)
    orders_dir.mkdir(parents=True, exist_ok=True)

    baseline = _read_baseline(args.baseline)
    selected = _select_tw_configs(baseline)
    configs = [
        {"M": int(row["M"]), "efConstruction": int(row["efConstruction"])}
        for row in selected
    ]
    if configs != list(TW_CONFIGS):
        raise ValueError("selected baseline configs do not match the 25-point grid")

    vector_info = inspect_vector_file(dataset.data_path, dataset.data_type)
    dataset_bytes = dataset.data_path.stat().st_size
    grid_time_s = sum(float(row["build_time"]) for row in selected)

    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    build_dataset = DatasetArgs(dataset.data_path, data_type=dataset.data_type)
    eval_dataset = DatasetArgs(
        dataset.data_path, dataset.query_path, dataset.gt_path, dataset.data_type
    )
    backend = load_backend_preset("faiss_hnsw")
    serial_path = output_dir / "serial.csv"
    _progress(f"output={output_dir}")
    _ensure_order_scores(runner, eval_dataset, configs, serial_path, args)

    bo_python = str(
        ensure_bo_env(
            REPO_ROOT / "tools/env/bo/.venv",
            REPO_ROOT / "tools/env/bo/requirements.txt",
            rebuild=False,
            upgrade_deps=False,
        )
    )
    orders: dict[str, list[dict[str, int]]] = {}
    for target_index, target in enumerate(PAPER_TARGETS):
        order_seed = BO_SEED + target_index
        order_path = orders_dir / f"{target.name}.txt"
        if order_path.is_file():
            _progress(f"reuse order {target.name}")
        else:
            _progress(
                f"BO order {target.name} seed={order_seed} init={BO_INIT_STRATEGY}"
            )
            ordered = make_bo_order_from_measurements(
                configs,
                serial_path,
                backend,
                REPO_ROOT / "garena" / "bo.py",
                bo_python,
                BO_INITIAL_SAMPLES,
                order_seed,
                target=target,
                init_strategy=BO_INIT_STRATEGY,
            )
            write_order(order_path, ordered, backend.param_names)
        orders[target.name] = _read_order(order_path)

    derived_path = raw_dir / "derived_t-1.json"
    if not derived_path.is_file():
        _write_json(
            derived_path,
            {
                "mode": "derived_baseline",
                "T": 1,
                "W": DEFAULT_W,
                "build_threads": args.build_threads,
                "configs": configs,
                "batches": [],
                "tuning_time_s": grid_time_s,
                "source": "measured 128-thread serial baseline",
            },
        )

    for target_index, target in enumerate(PAPER_TARGETS):
        ordered = orders[target.name]
        target_raw = raw_dir / target.name
        target_raw.mkdir(parents=True, exist_ok=True)
        default_path = target_raw / f"t-{DEFAULT_T}_w-{DEFAULT_W}.json"
        for t in T_VALUES:
            path = derived_path if t == 1 else target_raw / f"t-{t}_w-{DEFAULT_W}.json"
            if path.is_file():
                _progress(f"reuse {target.name} T={t} W={DEFAULT_W}")
                continue
            _progress(f"run {target.name} T={t} W={DEFAULT_W}")
            case = _run_parallel_case(
                runner,
                build_dataset,
                ordered,
                t,
                DEFAULT_W,
                args.build_threads,
                None,
            )
            case["target"] = target.name
            case["order_seed"] = BO_SEED + target_index
            case["init_strategy"] = BO_INIT_STRATEGY
            _write_json(path, case)
            _write_tables(output_dir, dataset_bytes, vector_info.npts, grid_time_s)
        if not default_path.is_file():
            raise FileNotFoundError(default_path)
        for w in W_VALUES:
            if w == DEFAULT_W:
                continue
            path = target_raw / f"t-{DEFAULT_T}_w-{w}.json"
            if path.is_file():
                _progress(f"reuse {target.name} T={DEFAULT_T} W={w}")
                continue
            _progress(f"run {target.name} T={DEFAULT_T} W={w}")
            case = _run_parallel_case(
                runner,
                build_dataset,
                ordered,
                DEFAULT_T,
                w,
                args.build_threads,
                None,
            )
            case["target"] = target.name
            case["order_seed"] = BO_SEED + target_index
            case["init_strategy"] = BO_INIT_STRATEGY
            _write_json(path, case)
            _write_tables(output_dir, dataset_bytes, vector_info.npts, grid_time_s)

    rows = _write_tables(output_dir, dataset_bytes, vector_info.npts, grid_time_s)
    _write_json(
        output_dir / "collection_manifest.json",
        {
            "dataset": "sift10m",
            "algorithm": "hnsw",
            "scope": "vdtuner_order_1d_t_w_25_random_init",
            "configs": {
                "M": list(TW_M_VALUES),
                "efConstruction": list(TW_EFC_VALUES),
                "count": len(TW_CONFIGS),
            },
            "targets": [target.name for target in PAPER_TARGETS],
            "T_values": list(T_VALUES),
            "W_values": list(W_VALUES),
            "default": {
                "T": DEFAULT_T,
                "W": DEFAULT_W,
                "seed": BO_SEED,
                "order_seed": "BO_SEED + target_index",
            },
            "evaluate_tw": False,
            "t1_source": "measured serial baseline",
            "cache_model": "W * 20000 * 8 bytes",
            "memory_model": "dataset_bytes + max_batch_sum(M * vector_count * 4)",
            "dataset_bytes": dataset_bytes,
            "vector_count": vector_info.npts,
            "grid_search_time_s": grid_time_s,
            "baseline_source": str(args.baseline.resolve()),
            "bo_initial_samples": BO_INITIAL_SAMPLES,
            "bo_init_strategy": BO_INIT_STRATEGY,
            "rows": len(rows),
            "status": "complete",
        },
    )
    _progress(f"completed={output_dir} rows={len(rows)}")
    return 0


def _ensure_order_scores(
    runner: BackendRunner,
    dataset: DatasetArgs,
    configs: list[dict[str, int]],
    serial_path: Path,
    args: argparse.Namespace,
) -> None:
    if serial_path.is_file():
        _progress(f"reuse order scores {serial_path}")
        return
    _progress("measure 25 configs x 7 targets for BO orders only")
    options = RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=args.build_threads,
        query_threads=args.query_threads,
        cache_capacity=CACHE_ENTRIES_PER_UNIT,
        scheduler_window=DEFAULT_W,
        evaluate=True,
        query_repeats=1,
    )
    target_args = [
        TargetArgs(
            name=target.name,
            objective=target.objective,
            target_recall=target.recall,
            result_k=target.result_k,
            gt_k=target.gt_k,
        )
        for target in PAPER_TARGETS
    ]
    result_rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    for batch_index, batch in enumerate(chunks(configs, DEFAULT_T), 1):
        _, rows = runner.run_parallel_multi_target(
            batch, dataset, options, target_args
        )
        result_rows.extend(rows)
        _progress(f"order-score batch {batch_index} done")
    for row in result_rows:
        if row.get("type") == "result" and row.get("build_s") is None:
            row["build_s"] = row.get("batch_build_s") or 1.0
    csv_rows = pivot_results(configs, PAPER_TARGETS, result_rows)
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream,
            param_names=["M", "efConstruction"],
            targets=PAPER_TARGETS,
            rows=csv_rows,
        )
    _write_json(
        serial_path.with_suffix(".meta.json"),
        {
            "purpose": "BO order scores only; not used as T/W tuning time",
            "elapsed_s": time.perf_counter() - start,
            "T": DEFAULT_T,
            "W": DEFAULT_W,
            "evaluate": True,
        },
    )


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
    if len(configs) != len(TW_CONFIGS):
        raise ValueError(f"{path} expected {len(TW_CONFIGS)} configs, got {len(configs)}")
    return configs


def _write_tables(
    output_dir: Path,
    dataset_bytes: int,
    vector_count: int,
    grid_time_s: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in PAPER_TARGETS:
        target_raw = output_dir / "raw" / target.name
        for t in T_VALUES:
            path = (
                output_dir / "raw" / "derived_t-1.json"
                if t == 1
                else target_raw / f"t-{t}_w-{DEFAULT_W}.json"
            )
            if path.is_file():
                rows.append(
                    _metric_row(
                        path,
                        target.name,
                        "T",
                        t,
                        dataset_bytes,
                        vector_count,
                        grid_time_s,
                    )
                )
        for w in W_VALUES:
            path = target_raw / f"t-{DEFAULT_T}_w-{w}.json"
            if path.is_file():
                rows.append(
                    _metric_row(
                        path,
                        target.name,
                        "W",
                        w,
                        dataset_bytes,
                        vector_count,
                        grid_time_s,
                    )
                )
    _write_csv(output_dir / "sensitivity_tw.csv", ROW_FIELDS, rows)
    _write_csv(
        output_dir / "sensitivity_runtime.csv",
        ["target", "parameter", "value", "tuning_time_s", "grid_search_time_s"],
        [
            {
                "target": row["target"],
                "parameter": row["parameter"],
                "value": row["value"],
                "tuning_time_s": row["tuning_time_s"],
                "grid_search_time_s": row["grid_search_time_s"],
            }
            for row in rows
        ],
    )
    _write_csv(
        output_dir / "sensitivity_memory.csv",
        ["target", "parameter", "value", "peak_memory_gb"],
        [
            {
                "target": row["target"],
                "parameter": row["parameter"],
                "value": row["value"],
                "peak_memory_gb": row["peak_memory_gb"],
            }
            for row in rows
        ],
    )
    _write_csv(
        output_dir / "sensitivity_cache.csv",
        ["target", "parameter", "value", "cache_mb"],
        [
            {
                "target": row["target"],
                "parameter": row["parameter"],
                "value": row["value"],
                "cache_mb": row["cache_mb"],
            }
            for row in rows
        ],
    )
    return rows


def _metric_row(
    path: Path,
    target_name: str,
    parameter: str,
    value: int,
    dataset_bytes: int,
    vector_count: int,
    grid_time_s: float,
) -> dict[str, Any]:
    case = json.loads(path.read_text(encoding="utf-8"))
    width = int(case["W"]) if parameter == "T" else value
    return {
        "target": target_name,
        "parameter": parameter,
        "value": value,
        "tuning_time_s": float(case["tuning_time_s"]),
        "grid_search_time_s": grid_time_s,
        "peak_memory_gb": _peak_memory_gb(case, dataset_bytes, vector_count),
        "cache_mb": width * CACHE_ENTRIES_PER_UNIT * CACHE_ENTRY_BYTES / 1024 / 1024,
        "num_batches": math.ceil(len(TW_CONFIGS) / int(case["T"])),
    }


def _peak_memory_gb(
    case: dict[str, Any], dataset_bytes: int, vector_count: int
) -> float:
    configs = case["configs"]
    if case.get("mode") == "derived_baseline" or not case.get("batches"):
        graph_bytes = max(_graph_bytes(config, vector_count) for config in configs)
        return (dataset_bytes + graph_bytes) / (1024**3)
    batch_bytes = [
        sum(_graph_bytes(config, vector_count) for config in batch["configs"])
        for batch in case["batches"]
    ]
    return (dataset_bytes + max(batch_bytes)) / (1024**3)


def _graph_bytes(config: dict[str, Any], vector_count: int) -> int:
    return int(config["M"]) * vector_count * 4


def _progress(message: str) -> None:
    print(f"[vdtuner-tw] {message}", flush=True)


def _select_tw_configs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    wanted = {(m, e) for m in TW_M_VALUES for e in TW_EFC_VALUES}
    selected = [r for r in rows if (int(r["M"]), int(r["efConstruction"])) in wanted]
    if len(selected) != len(TW_CONFIGS):
        raise ValueError(
            f"selected baseline rows expected {len(TW_CONFIGS)}, got {len(selected)}"
        )
    return sorted(selected, key=lambda r: (int(r["M"]), int(r["efConstruction"])))


if __name__ == "__main__":
    raise SystemExit(main())
