#!/usr/bin/env python3
"""HNSW build-time sweep with per-target BO orders.

Grid: M ∈ {16,24,32,40} × efC ∈ {16,24,32,40,48} (20 configs).
Datasets: SIFT-10M and DEEP-10M. Targets: QPS@100@1000 at recall 0.85/0.90/0.95.
T is the outer loop. T=1 uses the Faiss serial/baseline builder, not GArena
parallel. Both SIFT and DEEP serial scores are measured in this experiment.
T>1 builds do not evaluate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from garena.formats import TargetSpec, write_order, write_serial_csv
from garena.grid import generate_grid
from garena.order import make_bo_order_from_measurements
from garena.runner import BackendRunner, DatasetArgs, RunOptions, TargetArgs
from tools.tuning.make_bo_order_isolated import ensure_bo_env
from tools.tuning.run_serial import pivot_results

try:
    from .config import resolve_dataset, validate_dataset
    from .experiment import _run_parallel_case, _write_json
except ImportError:
    from config import resolve_dataset, validate_dataset
    from experiment import _run_parallel_case, _write_json


M_VALUES = (16, 24, 32, 40)
EFC_VALUES = (16, 24, 32, 40, 48)
T_VALUES = (1, 2, 5, 10)
BUILD_THREADS = 128
QUERY_THREADS = 128
DEFAULT_W = 100
BO_SEED = 1234
BO_INITIAL_SAMPLES = 5
BO_INIT_STRATEGY = "random"
DATASETS = ("sift10m", "deep10m")
MEASURE_DATASETS = ("sift10m", "deep10m")
TARGETS = (
    TargetSpec("qps", 100, 1000, 0.85),
    TargetSpec("qps", 100, 1000, 0.9),
    TargetSpec("qps", 100, 1000, 0.95),
)
CSV_FIELDS = [
    "T",
    "dataset",
    "target",
    "build_time_s",
    "num_configs",
    "num_batches",
    "build_threads",
    "mode",
]
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "AE/results/runs/sensitivity/fig14",
    )
    parser.add_argument("--build-threads", type=int, default=BUILD_THREADS)
    parser.add_argument("--query-threads", type=int, default=QUERY_THREADS)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.build_threads <= 0 or args.query_threads <= 0:
        raise ValueError("thread counts must be positive")

    configs = generate_grid({"M": list(M_VALUES), "efConstruction": list(EFC_VALUES)})
    if len(configs) != 20:
        raise ValueError("expected 20 grid configs")

    output_dir = args.output_dir.resolve()
    raw_dir = output_dir / "raw"
    orders_dir = output_dir / "orders"
    raw_dir.mkdir(parents=True, exist_ok=True)
    orders_dir.mkdir(parents=True, exist_ok=True)

    datasets: dict[str, tuple[DatasetArgs, DatasetArgs]] = {}
    for name in DATASETS:
        spec = resolve_dataset(REPO_ROOT, name)
        validate_dataset(spec)
        build_args = DatasetArgs(spec.data_path, data_type=spec.data_type)
        eval_args = DatasetArgs(
            spec.data_path, spec.query_path, spec.gt_path, spec.data_type
        )
        datasets[name] = (build_args, eval_args)
        info = inspect_vector_file(spec.data_path, spec.data_type)
        _progress(f"dataset={name} npts={info.npts} dim={info.dim} type={spec.data_type}")

    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    backend = load_backend_preset("faiss_hnsw")
    bo_python = str(
        ensure_bo_env(
            REPO_ROOT / "tools/env/bo/.venv",
            REPO_ROOT / "tools/env/bo/requirements.txt",
            rebuild=False,
            upgrade_deps=False,
        )
    )

    orders: dict[str, dict[str, list[dict[str, int]]]] = {}

    rows: list[dict[str, Any]] = []
    _write_manifest(output_dir, args.build_threads, "running", rows)

    for t in T_VALUES:
        _progress(f"==== T={t} start ====")
        t_rows: list[dict[str, Any]] = []
        if t == 1:
            for dataset_name in MEASURE_DATASETS:
                serial_path = output_dir / f"{dataset_name}_serial.csv"
                case = _ensure_serial(
                    runner=runner,
                    dataset=datasets[dataset_name][1],
                    dataset_name=dataset_name,
                    configs=configs,
                    serial_path=serial_path,
                    raw_path=raw_dir / f"{dataset_name}_t-1.json",
                    build_threads=args.build_threads,
                    query_threads=args.query_threads,
                    force=args.force,
                )
                orders[dataset_name] = _ensure_orders(
                    configs, serial_path, backend, orders_dir / dataset_name, bo_python
                )
                for target in TARGETS:
                    t_rows.append(
                        _row(
                            t,
                            dataset_name,
                            target,
                            float(case["tuning_time_s"]),
                            configs,
                            args.build_threads,
                            "serial_baseline",
                        )
                    )
        else:
            for dataset_name in MEASURE_DATASETS:
                build_args = datasets[dataset_name][0]
                for target_index, target in enumerate(TARGETS):
                    ordered = orders[dataset_name][target.name]
                    raw_path = raw_dir / f"{dataset_name}_{target.name}_t-{t}.json"
                    if raw_path.is_file() and not args.force:
                        case = json.loads(raw_path.read_text(encoding="utf-8"))
                        _progress(f"reuse {dataset_name} {target.name} T={t}")
                    else:
                        _progress(f"run {dataset_name} {target.name} T={t}")
                        case = _run_parallel_case(
                            runner,
                            build_args,
                            ordered,
                            t,
                            DEFAULT_W,
                            args.build_threads,
                            None,
                        )
                        case["dataset"] = dataset_name
                        case["target"] = target.name
                        case["order_seed"] = BO_SEED + target_index
                        _write_json(raw_path, case)
                    t_rows.append(
                        _row(
                            t,
                            dataset_name,
                            target,
                            float(case["tuning_time_s"]),
                            configs,
                            args.build_threads,
                            "garena_parallel",
                        )
                    )
        rows.extend(t_rows)
        _write_csv(output_dir / "build_time.csv", rows)
        _write_manifest(output_dir, args.build_threads, "running", rows)
        _report_t(output_dir, t, t_rows)
        _progress(f"==== T={t} done ====")

    _write_manifest(output_dir, args.build_threads, "complete", rows)
    _progress(f"completed={output_dir} rows={len(rows)}")
    return 0


def _ensure_serial(
    *,
    runner: BackendRunner,
    dataset: DatasetArgs,
    dataset_name: str,
    configs: list[dict[str, int]],
    serial_path: Path,
    raw_path: Path,
    build_threads: int,
    query_threads: int,
    force: bool,
) -> dict[str, Any]:
    if serial_path.is_file() and raw_path.is_file() and not force:
        _progress(f"reuse {dataset_name} serial {serial_path}")
        return json.loads(raw_path.read_text(encoding="utf-8"))

    _progress(f"run {dataset_name} T=1 serial baseline (Faiss IndexHNSW, 3 targets)")
    options = RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=build_threads,
        query_threads=query_threads,
        cache_capacity=0,
        evaluate=True,
    )
    target_args = [
        TargetArgs(
            name=target.name,
            objective=target.objective,
            target_recall=target.recall,
            result_k=target.result_k,
            gt_k=target.gt_k,
        )
        for target in TARGETS
    ]
    start = time.perf_counter()
    _, result_rows = runner.run_serial_multi_target(configs, dataset, options, target_args)
    csv_rows = pivot_results(configs, list(TARGETS), result_rows)
    with serial_path.open("w", newline="", encoding="utf-8") as stream:
        write_serial_csv(
            stream,
            param_names=["M", "efConstruction"],
            targets=list(TARGETS),
            rows=csv_rows,
        )
    tuning_time_s = sum(float(row["build_s"]) for row in csv_rows)
    case = {
        "mode": "serial_baseline",
        "T": 1,
        "build_threads": build_threads,
        "query_threads": query_threads,
        "configs": configs,
        "rows": result_rows,
        "tuning_time_s": tuning_time_s,
        "wall_s": time.perf_counter() - start,
        "evaluate": True,
    }
    _write_json(raw_path, case)
    _progress(f"{dataset_name} T=1 serial build_time={tuning_time_s:.3f}s")
    return case


def _ensure_orders(
    configs: list[dict[str, int]],
    serial_path: Path,
    backend: Any,
    orders_dir: Path,
    bo_python: str,
) -> dict[str, list[dict[str, int]]]:
    orders_dir.mkdir(parents=True, exist_ok=True)
    orders: dict[str, list[dict[str, int]]] = {}
    for target_index, target in enumerate(TARGETS):
        order_path = orders_dir / f"{target.name}.txt"
        if order_path.is_file():
            _progress(f"reuse order {orders_dir.name}/{target.name}")
            ordered = _read_order(order_path)
        else:
            seed = BO_SEED + target_index
            _progress(f"BO order {orders_dir.name}/{target.name} seed={seed}")
            ordered = make_bo_order_from_measurements(
                configs,
                serial_path,
                backend,
                REPO_ROOT / "garena" / "bo.py",
                bo_python,
                BO_INITIAL_SAMPLES,
                seed,
                target=target,
                init_strategy=BO_INIT_STRATEGY,
            )
            write_order(order_path, ordered, backend.param_names)
        if len(ordered) != 20:
            raise ValueError(f"{order_path} expected 20 configs, got {len(ordered)}")
        orders[target.name] = ordered
    return orders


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


def _row(
    t: int,
    dataset: str,
    target: TargetSpec,
    build_time_s: float,
    configs: list[dict[str, int]],
    build_threads: int,
    mode: str,
) -> dict[str, Any]:
    return {
        "T": t,
        "dataset": dataset,
        "target": target.name,
        "build_time_s": build_time_s,
        "num_configs": len(configs),
        "num_batches": math.ceil(len(configs) / t),
        "build_threads": build_threads,
        "mode": mode,
    }


def _report_t(output_dir: Path, t: int, rows: list[dict[str, Any]]) -> None:
    lines = [
        f"# T={t} HNSW build-time report",
        f"updated={datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "dataset    target                 mode                build_time_s  batches",
    ]
    for row in rows:
        lines.append(
            f"{row['dataset']:<10} {row['target']:<22} {row['mode']:<18} "
            f"{row['build_time_s']:12.3f}  {row['num_batches']}"
        )
    lines.append("")
    text = "\n".join(lines)
    (output_dir / f"report_t-{t}.txt").write_text(text + "\n", encoding="utf-8")
    _progress("\n" + text)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_manifest(
    output_dir: Path, build_threads: int, status: str, rows: list[dict[str, Any]]
) -> None:
    _write_json(
        output_dir / "collection_manifest.json",
        {
            "scope": "hnsw_bo_buildtime_20",
            "algorithm": "hnsw",
            "datasets": list(MEASURE_DATASETS),
            "targets": [target.name for target in TARGETS],
            "configs": {
                "M": list(M_VALUES),
                "efConstruction": list(EFC_VALUES),
                "count": 20,
                "order": "bo",
            },
            "T_values": list(T_VALUES),
            "T1": "faiss serial/baseline measured independently for both datasets",
            "T_gt_1": "garena parallel, no evaluate",
            "build_threads": build_threads,
            "W": DEFAULT_W,
            "y_axis": "build_time_s",
            "rows": len(rows),
            "status": status,
        },
    )


def _progress(message: str) -> None:
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
