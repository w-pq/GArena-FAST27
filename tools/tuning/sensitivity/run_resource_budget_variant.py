"""Collect an isolated SIFT10M HNSW resource-budget T sweep.

Existing raw cases can be reused from a prior collection, while missing T
values are measured into a separate output directory. This script intentionally
does not run the W/quality sweeps or write a progress ledger.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from garena.binio import inspect_vector_file
from garena.config import load_backend_preset
from garena.runner import BackendRunner, DatasetArgs

try:
    from .config import BASELINE_NAME, DEFAULT_W, resolve_dataset, validate_dataset
    from .experiment import (
        REPO_ROOT,
        RESOURCE_FIELDS,
        _read_baseline,
        _read_raw_case,
        _resource_baseline_row,
        _resource_row,
        _run_parallel_case,
        _select_configs,
        _write_csv,
        _write_json,
    )
except ImportError:
    from config import BASELINE_NAME, DEFAULT_W, resolve_dataset, validate_dataset
    from experiment import (
        REPO_ROOT,
        RESOURCE_FIELDS,
        _read_baseline,
        _read_raw_case,
        _resource_baseline_row,
        _resource_row,
        _run_parallel_case,
        _select_configs,
        _write_csv,
        _write_json,
    )


DEFAULT_SOURCE = REPO_ROOT / "AE/results/runs/sensitivity/fig15" / "sift10m"
DEFAULT_OUTPUT = REPO_ROOT / "AE/results/runs/sensitivity/fig15" / "sift10m-t1-2-5-10-20"
DEFAULT_T_VALUES = (1, 2, 5, 10, 20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect a separate SIFT10M HNSW Resource-budget T sweep"
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--t-values", type=int, nargs="+", default=DEFAULT_T_VALUES)
    parser.add_argument("--build-threads", type=int, default=128)
    parser.add_argument("--query-threads", type=int)
    args = parser.parse_args()
    if args.build_threads <= 0 or (args.query_threads is not None and args.query_threads <= 0):
        parser.error("thread counts must be positive")
    if not args.t_values or any(t <= 0 for t in args.t_values):
        parser.error("T values must be positive")
    if len(set(args.t_values)) != len(args.t_values):
        parser.error("T values must be unique")
    if args.source_dir.resolve() == args.output_dir.resolve():
        parser.error("output-dir must differ from source-dir")
    return args


def main() -> int:
    args = parse_args()
    t_values = tuple(sorted(args.t_values))
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    source_raw_dir = source_dir / "raw"
    output_raw_dir = output_dir / "raw"
    baseline_path = source_dir / BASELINE_NAME
    calibration_path = source_raw_dir / "calibration_128_threads.json"

    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)
    if not calibration_path.is_file():
        raise FileNotFoundError(calibration_path)

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if int(calibration.get("build_threads", -1)) != args.build_threads:
        raise ValueError(
            f"{calibration_path} used build_threads={calibration.get('build_threads')}; "
            f"requested {args.build_threads}"
        )
    scale = float(calibration["scale_128_from_384"])

    dataset = resolve_dataset(REPO_ROOT, "sift10m")
    validate_dataset(dataset)
    baseline = _read_baseline(baseline_path)
    selected = _select_configs(baseline)
    best = max(selected, key=lambda row: float(row["performance_value"]))
    grid_time_384_s = sum(float(row["build_time"]) for row in selected)
    grid_time_s = grid_time_384_s * scale
    vector_info = inspect_vector_file(dataset.data_path, dataset.data_type)
    dataset_bytes = dataset.data_path.stat().st_size
    max_degree = max(int(config["M"]) for config in selected)
    graph_bytes = max_degree * vector_info.npts * 4

    output_raw_dir.mkdir(parents=True, exist_ok=True)
    runner = BackendRunner(REPO_ROOT, load_backend_preset("faiss_hnsw"))
    dataset_args = DatasetArgs(dataset.data_path, data_type=dataset.data_type)
    resource_rows = []
    reused_sources: dict[str, str] = {}
    collected_values: list[int] = []

    for t in t_values:
        raw_path = output_raw_dir / f"resource_t-{t}.json"
        source_path = source_raw_dir / raw_path.name
        if raw_path.exists():
            case = _read_raw_case(raw_path, args.build_threads)
            print(f"[resume] T={t}: {raw_path}")
        elif source_path.exists():
            shutil.copy2(source_path, raw_path)
            case = _read_raw_case(raw_path, args.build_threads)
            reused_sources[str(t)] = str(source_path)
            print(f"[reuse] T={t}: {source_path}")
        elif t == 1:
            case = {
                "mode": "derived_baseline",
                "T": 1,
                "W": DEFAULT_W,
                "build_threads": args.build_threads,
                "configs": selected,
                "batches": [],
                "tuning_time_s": grid_time_s,
                "source": "scaled 384-thread serial baseline",
            }
            _write_json(raw_path, case)
            collected_values.append(t)
            print(f"[derive] T=1: {raw_path}")
        else:
            print(f"[run] T={t}", flush=True)
            case = _run_parallel_case(
                runner,
                dataset_args,
                selected,
                t,
                DEFAULT_W,
                args.build_threads,
                args.query_threads,
            )
            _write_json(raw_path, case)
            collected_values.append(t)
            print(f"[done] T={t}: {case['tuning_time_s']:.3f} s", flush=True)

        resource_rows.append(
            _resource_row(case, t, dataset_bytes, graph_bytes, best, "GArena")
        )
        resource_rows.append(
            _resource_baseline_row(t, dataset_bytes, graph_bytes, grid_time_s, best)
        )

    csv_path = output_dir / "resource_budget.csv"
    _write_csv(csv_path, RESOURCE_FIELDS, resource_rows)
    _write_json(
        output_dir / "collection_manifest.json",
        {
            "dataset": "sift10m",
            "scope": "resource_budget_only",
            "T_values": list(t_values),
            "W": DEFAULT_W,
            "build_threads": args.build_threads,
            "dataset_bytes": dataset_bytes,
            "vector_count": vector_info.npts,
            "max_outdegree": max_degree,
            "graph_index_bytes": graph_bytes,
            "memory_model": (
                "dataset_bytes + active_index_count * max_outdegree * vector_count * 4"
            ),
            "grid_search_time_s": grid_time_s,
            "grid_search_time_384_s": grid_time_384_s,
            "scale_128_from_384": scale,
            "baseline_source": str(baseline_path),
            "calibration_source": str(calibration_path),
            "reused_raw_sources": reused_sources,
            "newly_collected_T_values": collected_values,
        },
    )
    print(f"[wrote] {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
