#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from garena.binio import inspect_vector_file, validate_dataset_files
from garena.config import backend_preset_names, load_backend_preset
from garena.formats import (
    parse_targets,
    read_order,
    read_serial_csv,
    write_parallel_csv,
)
from garena.grid import chunks, config_key
from garena.runner import BackendRunner, DatasetArgs, RunOptions, TargetArgs


class ParallelNotRun(ValueError):
    """A recoverable coverage mismatch for which no parallel run should start."""


def _label(name: str, color: str) -> str:
    if not sys.stderr.isatty():
        return f"[{name}]"
    return f"\033[1;{color}m[{name}]\033[0m"


def build_parser() -> argparse.ArgumentParser:
    preset_names = backend_preset_names()
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/run_parallel.py \\
    --preset faiss_hnsw \\
    --data-path /absolute/path/to/sift/base.fbin \\
    --data-type float \\
    --order-file orders/bo_subset.txt \\
    --batch-size 2 \\
    --build-threads 64 \\
    --targets "qps:100:1000:0.9,latency:10:100:0.95" \\
    --serial-results AE/results/runs/example/serial.csv \\
    --output AE/results/runs/example/parallel.csv
""",
    )
    parser.add_argument(
        "--data-path", type=Path, required=True, help="Base vectors (.fbin)"
    )
    parser.add_argument(
        "--data-type",
        choices=["float", "uint8", "int8"],
        required=True,
        help="Base element type (float32, unsigned 8-bit or signed 8-bit)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate each configuration and target after the parallel build. By default, reuse serial CSV measurements.",
    )
    parser.add_argument(
        "--query-path",
        type=Path,
        help="Query vectors (.fbin), required with --evaluate",
    )
    parser.add_argument(
        "--gt-path",
        type=Path,
        help="Ground-truth IDs (.ibin), required with --evaluate",
    )
    parser.add_argument(
        "--preset",
        choices=preset_names,
        required=True,
        help=f"Backend preset ({', '.join(preset_names)})",
    )
    parser.add_argument(
        "--order-file",
        type=Path,
        required=True,
        help="Configuration order TXT file with parameter names and ordering matching --preset",
    )
    parser.add_argument(
        "--batch-size", type=int, required=True, help="Positive number of configurations per parallel batch"
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        help="Build only the first N batches. Defaults to all batches.",
    )
    parser.add_argument(
        "--targets",
        help=(
            "Comma-separated targets to aggregate from the serial CSV. Use "
            "OBJECTIVE:RESULT_K:GT_K:RECALL with qps or latency, "
            "0 < RESULT_K <= GT_K and RECALL in (0,1]. OBJECTIVE:K:RECALL is also accepted. "
            "Defaults to qps:100:1000:0.9."
        ),
    )
    parser.add_argument(
        "--serial-results",
        type=Path,
        required=True,
        help=(
            "Serial CSV with build_time_s for every configuration in the order. "
            "The selected targets are required unless --evaluate is set."
        ),
    )
    parser.add_argument(
        "--output", type=Path, help="Parallel CSV output file. Defaults to stdout, with logs on stderr."
    )
    parser.add_argument(
        "--batch-cache",
        type=Path,
        help="Shared JSON timing cache for batches with identical configurations in identical order",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Validate OUTPUT.tmp and resume. Requires --output.",
    )
    parser.add_argument(
        "--cache-capacity",
        type=int,
        default=20000,
        help="Positive number of entries the backend can cache (default 20000)",
    )
    parser.add_argument(
        "--scheduler-window",
        type=int,
        default=100,
        help="Maximum number of tasks the HNSW producer may run ahead of consumers (default 100)",
    )
    parser.add_argument(
        "--method",
        choices=["queue", "private_cache", "queue_no_cache", "global_cache", "shared_cache"],
        default="queue",
        help="HNSW parallel construction/cache implementation (default: queue)",
    )
    parser.add_argument(
        "--analysis-mode", action="store_true", help="enable HNSW technical-analysis counters"
    )
    parser.add_argument(
        "--analysis-output", type=Path,
        help="optional per-batch CSV for HNSW timing breakdown counters",
    )
    parser.add_argument("--hit-ratio-log", type=Path, help="optional periodic HNSW hit-ratio CSV")
    parser.add_argument(
        "--hit-ratio-interval", type=float, default=0.0, help="hit-ratio sampling interval in seconds"
    )
    parser.add_argument(
        "--build-threads", type=int, help="Positive parallel build thread count. Defaults to the backend setting."
    )
    parser.add_argument(
        "--query-threads",
        type=int,
        help="Positive query thread count for --evaluate",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without running the parallel build"
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        if args.resume and args.output is None:
            raise ValueError("--resume requires --output")
        if args.evaluate and args.batch_cache is not None:
            raise ValueError("--batch-cache cannot be used with --evaluate")
        if args.analysis_output is not None and not args.analysis_mode:
            raise ValueError("--analysis-output requires --analysis-mode")
        if not args.resume and args.output is not None and args.output.exists():
            print(
                f"[GArena parallel] Output already exists, skipping run: {args.output}",
                file=sys.stderr,
            )
            return 0
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive")
        if args.max_batches is not None and args.max_batches <= 0:
            raise ValueError("--max-batches must be positive")
        if args.cache_capacity <= 0:
            raise ValueError("--cache-capacity must be positive")
        if args.scheduler_window <= 0:
            raise ValueError("--scheduler-window must be positive")
        backend = load_backend_preset(args.preset)
        targets = parse_targets(args.targets)
        _validate_evaluation_args(args, targets)
        order = read_order(args.order_file, backend.param_names)
        serial = read_serial_csv(args.serial_results)
        _validate_inputs(
            backend.param_names,
            order,
            targets,
            serial,
            args.serial_results,
            require_targets=not args.evaluate,
        )

        first_target = targets[0]
        options = RunOptions(
            target_recall=first_target.recall,
            recall_at=first_target.result_k,
            build_threads=args.build_threads,
            query_threads=args.query_threads,
            cache_capacity=args.cache_capacity,
            scheduler_window=args.scheduler_window,
            dry_run=args.dry_run,
            evaluate=args.evaluate,
            method=args.method,
            analysis_mode=args.analysis_mode,
            hit_ratio_log_path=args.hit_ratio_log,
            hit_ratio_interval=args.hit_ratio_interval,
        )
        dataset = DatasetArgs(
            data_path=args.data_path,
            query_path=args.query_path,
            gt_path=args.gt_path,
            data_type=args.data_type,
        )
        runner = BackendRunner(REPO_ROOT, backend)
        runner_targets = [
            TargetArgs(
                name=target.name,
                objective=target.objective,
                target_recall=target.recall,
                result_k=target.result_k,
                gt_k=target.gt_k,
            )
            for target in targets
        ]
        batches = chunks(order, args.batch_size)
        if args.max_batches is not None:
            if args.max_batches > len(batches):
                raise ValueError(
                    f"--max-batches={args.max_batches} exceeds available "
                    f"batch count {len(batches)}"
                )
            batches = batches[: args.max_batches]

        if args.resume and args.output.exists():
            _read_parallel_checkpoint(
                args.output,
                backend.param_names,
                targets,
                batches,
                require_complete=True,
            )
            print(
                f"[GArena parallel] Verified complete output, skipping run: {args.output}",
                file=sys.stderr,
            )
            return 0

        cache = None
        if args.batch_cache is not None:
            fingerprint = _batch_cache_fingerprint(args, backend)
            cache = _load_batch_cache(args.batch_cache, fingerprint)
        checkpoint = _checkpoint_path(args.output) if args.output is not None else None
        output_rows: list[dict[str, Any]] = []
        if args.resume and checkpoint is not None and checkpoint.exists():
            output_rows = _read_parallel_checkpoint(
                checkpoint,
                backend.param_names,
                targets,
                batches,
                require_complete=False,
            )
        elif checkpoint is not None and checkpoint.exists():
            checkpoint.unlink()

        for index, batch in enumerate(batches[len(output_rows) :], len(output_rows) + 1):
            serial_build_sum = sum(
                float(serial.rows[config_key(config)]["build_s"])
                for config in batch
            )
            print(
                f"=== {_label('BATCH', '36')} {index}/{len(batches)} starting parallel build: "
                f"configs={len(batch)} serial_build_sum={serial_build_sum:.3f}s ===",
                file=sys.stderr,
            )
            cache_key = _batch_cache_key(batch, backend.param_names)
            cached = cache["entries"].get(cache_key) if cache is not None else None
            if cached is not None:
                timing = _validate_cache_entry(cached, batch, backend.param_names)
                backend_elapsed = 0.0
                backend_rows: list[dict[str, Any]] = []
                print(
                    f"{_label('CACHE', '34')} Batch {index}/{len(batches)} shared cache hit",
                    file=sys.stderr,
                )
            else:
                if args.evaluate:
                    backend_elapsed, backend_rows = runner.run_parallel_multi_target(
                        batch, dataset, options, runner_targets
                    )
                else:
                    backend_elapsed, backend_rows = runner.run_parallel(
                        batch, dataset, options
                    )
                timing = _extract_batch_timing(backend_rows, backend.algorithm)
                if cache is not None:
                    cache["entries"][cache_key] = {
                        "configs": [
                            {name: config[name] for name in backend.param_names}
                            for config in batch
                        ],
                        **timing,
                    }

            parallel_build_s = _reported_build_s(
                timing, backend.algorithm, is_first_batch=index == 1
            )
            speedup = (
                f"{serial_build_sum / parallel_build_s:.2f}x"
                if parallel_build_s > 0.0
                else "N/A"
            )
            print(
                f"{_label('SPEEDUP', '32')} Batch {index}/{len(batches)} "
                f"serial={serial_build_sum:.3f}s parallel={parallel_build_s:.3f}s "
                f"speedup={speedup}",
                file=sys.stderr,
            )
            print(
                f"{_label('TOTAL', '35')} Batch wall time: {backend_elapsed:.2f}s",
                file=sys.stderr,
            )
            finished = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
            print(f"[TIME] Batch completed at {finished}\n", file=sys.stderr)
            if args.evaluate and cached is None:
                values = _aggregate_measured_targets(batch, targets, backend_rows)
            else:
                values = _aggregate_serial_targets(batch, targets, serial)
            output_rows.append(
                {
                    "configs": batch,
                    "build_s": parallel_build_s,
                    "targets": values,
                    "analysis": timing,
                }
            )
            if cache is not None:
                _atomic_write_json(args.batch_cache, cache)
            if checkpoint is not None:
                _atomic_write_parallel_csv(
                    checkpoint,
                    backend.param_names,
                    targets,
                    output_rows,
                )

        if args.output is None:
            write_parallel_csv(
                sys.stdout,
                param_names=backend.param_names,
                targets=targets,
                rows=output_rows,
            )
        else:
            if checkpoint is None:
                raise AssertionError("output checkpoint path was not initialized")
            if not checkpoint.exists():
                _atomic_write_parallel_csv(
                    checkpoint, backend.param_names, targets, output_rows
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            os.replace(checkpoint, args.output)
        if args.analysis_output is not None:
            args.analysis_output.parent.mkdir(parents=True, exist_ok=True)
            with args.analysis_output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "batch", "build_s", "distance_compute_time_ms",
                    "cache_read_time_ms", "cache_write_time_ms",
                ], lineterminator="\n")
                writer.writeheader()
                for batch_index, row in enumerate(output_rows, 1):
                    analysis = row.get("analysis", {})
                    writer.writerow({
                        "batch": batch_index,
                        "build_s": row["build_s"],
                        "distance_compute_time_ms": analysis.get("distance_compute_time_ms", 0.0),
                        "cache_read_time_ms": analysis.get("cache_read_time_ms", 0.0),
                        "cache_write_time_ms": analysis.get("cache_write_time_ms", 0.0),
                    })
            print(f"[GArena parallel] wrote {args.output}", file=sys.stderr)
    except ParallelNotRun as exc:
        print(f"[GArena parallel] {exc}", file=sys.stderr)
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


def _checkpoint_path(output: Path) -> Path:
    return Path(f"{output}.tmp")


def _batch_cache_fingerprint(args, backend) -> dict[str, Any]:
    stat = args.data_path.resolve().stat()
    backend_binary = BackendRunner(REPO_ROOT, backend)._binary(
        backend.parallel_command
    ).resolve()
    binary_stat = backend_binary.stat() if backend_binary.is_file() else None
    return {
        "preset": args.preset,
        "backend": backend.backend,
        "algorithm": backend.algorithm,
        "data": {
            "path": str(args.data_path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "data_type": args.data_type,
        "binary": {
            "path": str(backend_binary),
            "size": binary_stat.st_size if binary_stat is not None else None,
            "mtime_ns": binary_stat.st_mtime_ns if binary_stat is not None else None,
        },
        "build_threads": args.build_threads,
        "cache_capacity": args.cache_capacity,
        "scheduler_window": args.scheduler_window,
        "method": args.method,
        "analysis_mode": args.analysis_mode,
        "batch_size": args.batch_size,
    }


def _batch_cache_key(batch, param_names: list[str]) -> str:
    ordered = [[config[name] for name in param_names] for config in batch]
    return json.dumps(ordered, separators=(",", ":"), ensure_ascii=True)


def _load_batch_cache(path: Path, fingerprint: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "fingerprint": fingerprint, "entries": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid batch cache JSON {path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError(f"batch cache {path} has unsupported schema")
    if value.get("fingerprint") != fingerprint:
        raise ValueError(f"batch cache fingerprint mismatch: {path}")
    if not isinstance(value.get("entries"), dict):
        raise ValueError(f"batch cache {path} entries must be an object")
    return value


def _finite_nonnegative(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be numeric") from exc
    if not math.isfinite(number) or number < 0.0:
        raise RuntimeError(f"{name} must be finite and non-negative")
    return number


def _validate_cache_entry(entry, batch, param_names: list[str]) -> dict[str, float]:
    if not isinstance(entry, dict):
        raise ValueError("batch cache entry must be an object")
    expected = [{name: config[name] for name in param_names} for config in batch]
    if entry.get("configs") != expected:
        raise ValueError("batch cache entry configs do not match its ordered key")
    try:
        return {
            "pq_prepare_s": _finite_nonnegative(
                entry["pq_prepare_s"], "cached pq_prepare_s"
            ),
            "graph_build_s": _finite_nonnegative(
                entry["graph_build_s"], "cached graph_build_s"
            ),
            "build_s": _finite_nonnegative(entry["build_s"], "cached build_s"),
        }
    except KeyError as exc:
        raise ValueError(f"batch cache entry missing field: {exc.args[0]}") from exc


def _extract_batch_timing(
    backend_rows: list[dict[str, Any]], algorithm: str
) -> dict[str, float]:
    summaries = [row for row in backend_rows if row.get("type") == "batch_summary"]
    if len(summaries) != 1:
        raise RuntimeError(
            f"parallel backend returned {len(summaries)} batch summaries; expected 1"
        )
    summary = summaries[0]
    if summary.get("mode") != "parallel":
        raise RuntimeError(
            "parallel backend batch summary has invalid mode: "
            f"{summary.get('mode')!r}"
        )
    build_s = _finite_nonnegative(summary.get("build_s"), "backend build_s")
    if algorithm == "vamana":
        if not summary.get("split_build_timing", False):
            raise RuntimeError(
                "Vamana batch summary does not expose split PQ/graph timing"
            )
        missing = [
            name
            for name in ("pq_prepare_s", "graph_build_s")
            if summary.get(name) is None
        ]
        if missing:
            raise RuntimeError(
                "Vamana batch summary is missing required timing field(s): "
                + ", ".join(missing)
            )
        pq_prepare_s = _finite_nonnegative(summary["pq_prepare_s"], "pq_prepare_s")
        graph_build_s = _finite_nonnegative(summary["graph_build_s"], "graph_build_s")
    else:
        pq_prepare_s = _finite_nonnegative(summary.get("pq_prepare_s", 0.0), "pq_prepare_s")
        graph_build_s = _finite_nonnegative(
            summary.get("graph_build_s", build_s), "graph_build_s"
        )
    return {
        "pq_prepare_s": pq_prepare_s,
        "graph_build_s": graph_build_s,
        "build_s": build_s,
        "distance_compute_time_ms": _finite_nonnegative(
            summary.get("distance_compute_time_ms", 0.0), "distance_compute_time_ms"
        ),
        "cache_read_time_ms": _finite_nonnegative(
            summary.get("cache_read_time_ms", 0.0), "cache_read_time_ms"
        ),
        "cache_write_time_ms": _finite_nonnegative(
            summary.get("cache_write_time_ms", 0.0), "cache_write_time_ms"
        ),
    }


def _reported_build_s(
    timing: dict[str, float], algorithm: str, *, is_first_batch: bool
) -> float:
    if algorithm != "vamana":
        return timing["build_s"]
    return timing["graph_build_s"] + (
        timing["pq_prepare_s"] if is_first_batch else 0.0
    )


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp_path = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _atomic_write_parallel_csv(
    path: Path,
    param_names: list[str],
    targets,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp_path = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            write_parallel_csv(
                stream, param_names=param_names, targets=targets, rows=rows
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _read_parallel_checkpoint(
    path: Path,
    param_names: list[str],
    targets,
    batches,
    *,
    require_complete: bool,
) -> list[dict[str, Any]]:
    expected_header = [
        f"batch_configs[{','.join(param_names)}]",
        "parallel_build_time_s",
        *(target.column for target in targets),
    ]
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header != expected_header:
            raise ValueError(
                f"parallel checkpoint header mismatch in {path}: "
                f"expected={expected_header}, actual={header}"
            )
        for line_number, values in enumerate(reader, 2):
            if len(values) != len(expected_header):
                raise ValueError(
                    f"{path}:{line_number}: expected {len(expected_header)} columns, "
                    f"got {len(values)}"
                )
            if len(rows) >= len(batches):
                raise ValueError(f"{path}:{line_number}: checkpoint has extra batch rows")
            expected_batch = batches[len(rows)]
            expected_configs = "|".join(
                ",".join(str(config[name]) for name in param_names)
                for config in expected_batch
            )
            if values[0] != expected_configs:
                raise ValueError(
                    f"{path}:{line_number}: checkpoint is not the required order batch prefix"
                )
            build_s = _checkpoint_number(values[1], "parallel_build_time_s", path, line_number)
            target_values = {
                target.column: _checkpoint_number(
                    raw, target.column, path, line_number
                )
                for target, raw in zip(targets, values[2:])
            }
            rows.append(
                {
                    "configs": expected_batch,
                    "build_s": build_s,
                    "targets": target_values,
                }
            )
    if require_complete and len(rows) != len(batches):
        raise ValueError(
            f"parallel output {path} is incomplete: "
            f"expected {len(batches)} rows, got {len(rows)}"
        )
    return rows


def _checkpoint_number(raw: str, name: str, path: Path, line_number: int) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: {name} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{path}:{line_number}: {name} must be finite")
    return value


def _validate_evaluation_args(args, targets):
    if args.evaluate:
        if args.query_path is None or args.gt_path is None:
            raise ValueError("--query-path and --gt-path are required with --evaluate")
        validate_dataset_files(
            args.data_path,
            args.query_path,
            args.gt_path,
            args.data_type,
            max(target.gt_k for target in targets),
            "parallel",
        )
        return
    if args.query_path is not None or args.gt_path is not None or args.query_threads is not None:
        raise ValueError(
            "--query-path, --gt-path, and --query-threads require --evaluate"
        )
    inspect_vector_file(args.data_path, args.data_type)


def _validate_inputs(
    param_names, order, targets, serial, serial_path, *, require_targets=True
):
    if serial.param_names != param_names:
        raise ValueError(
            "serial CSV parameter order does not match preset: "
            f"expected={param_names}, actual={serial.param_names}"
        )
    missing_configs = [
        config_key(config)
        for config in order
        if config_key(config) not in serial.rows
    ]
    available_targets = {target.column for target in serial.targets}
    missing_targets = (
        [target.column for target in targets if target.column not in available_targets]
        if require_targets
        else []
    )
    if missing_configs or missing_targets:
        raise ParallelNotRun(
            f"Serial CSV {serial_path} lacks required parallel build data: "
            f"missing configurations={missing_configs}, missing targets={missing_targets}. "
            "Regenerate the serial CSV with the required configurations and targets. "
            "The parallel build did not start. Existing files are unchanged."
        )


def _aggregate_serial_targets(batch, targets, serial):
    values = {}
    for target in targets:
        candidates = [
            serial.rows[config_key(config)]["targets"][target.column]
            for config in batch
        ]
        values[target.column] = (
            max(candidates) if target.objective == "qps" else min(candidates)
        )
    return values


def _aggregate_measured_targets(batch, targets, backend_rows):
    expected = {
        (config_key(config), target.name): (config, target)
        for config in batch
        for target in targets
    }
    measured = {}
    for row in backend_rows:
        if row.get("type") != "result":
            continue
        if row.get("mode") != "parallel":
            raise RuntimeError(
                "parallel backend result has invalid mode: "
                f"{row.get('mode')!r}"
            )
        key = (config_key(row["config"]), row.get("target_name"))
        if key not in expected:
            raise RuntimeError(f"parallel backend returned unexpected result: {key}")
        if key in measured:
            raise RuntimeError(f"parallel backend returned duplicate result: {key}")
        measured[key] = row

    missing = [
        f"{key}/{target}"
        for key, target in expected
        if (key, target) not in measured
    ]
    if missing:
        raise RuntimeError(
            "parallel backend did not return complete evaluated results; "
            f"missing_count={len(missing)}, examples={missing[:5]}"
        )

    values = {}
    for target in targets:
        field = "qps" if target.objective == "qps" else "query_batch_latency_ms"
        candidates = []
        for config in batch:
            row = measured[(config_key(config), target.name)]
            value = row.get(field)
            if value is None:
                raise RuntimeError(
                    "parallel backend result is missing metric "
                    f"{config_key(config)}/{target.name}:{field}"
                )
            candidates.append(float(value))
        aggregate = max(candidates) if target.objective == "qps" else min(candidates)
        values[target.column] = (
            aggregate / 1000.0 if target.objective == "qps" else aggregate
        )
    return values


if __name__ == "__main__":
    raise SystemExit(main())
