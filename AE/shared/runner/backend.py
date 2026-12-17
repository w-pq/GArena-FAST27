#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import tomllib
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from garena.binio import inspect_vector_file
from garena.config import load_backend_preset
from garena.datasets import DatasetRecord, load_dataset
from garena.runner import BackendRunner, DatasetArgs, RunOptions


METHODS = ("queue", "private_cache", "queue_no_cache", "global_cache", "shared_cache")


def parse_configs(value: str, names: list[str]) -> list[dict[str, int]]:
    configs: list[dict[str, int]] = []
    for raw_config in value.split(","):
        values = raw_config.strip().split(":")
        if len(values) != len(names):
            raise ValueError(
                f"config {raw_config!r} must contain {len(names)} colon-separated values "
                f"for {','.join(names)}"
            )
        parsed = [int(item) for item in values]
        if any(item <= 0 for item in parsed):
            raise ValueError("configuration values must be positive")
        configs.append(dict(zip(names, parsed)))
    if not configs:
        raise ValueError("at least one configuration is required")
    if len({tuple(config.items()) for config in configs}) != len(configs):
        raise ValueError("configurations must not contain duplicates")
    return configs


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    if isinstance(value, (int, float)):
        return str(value)
    raise ValueError(f"unsupported experiment TOML value: {value!r}")


def write_resolved_experiment(
    template: Path, dataset: DatasetRecord, output_dir: Path, destination: Path
) -> None:
    with template.open("rb") as stream:
        document = tomllib.load(stream)
    document.update(
        {
            "data_path": str(dataset.data_path),
            "query_path": str(dataset.query_path),
            "gt_path": str(dataset.gt_path),
            "data_type": dataset.data_type,
            "output_dir": str(output_dir.resolve()),
            "log_path": str((output_dir / "run.ansi.log").resolve()),
        }
    )
    destination.write_text(
        "".join(f"{key} = {toml_value(value)}\n" for key, value in document.items()),
        encoding="utf-8",
    )


def link_prepared_subset(dataset: DatasetRecord, output_dir: Path) -> None:
    sources = {
        "base.bin": dataset.subset_data_path,
        "query.bin": dataset.subset_query_path,
        "gt.bin": dataset.subset_gt_path,
    }
    missing_config = [name for name, source in sources.items() if source is None]
    if missing_config:
        raise ValueError(
            f"dataset {dataset.name!r} must define subset_data_path, "
            "subset_query_path, and subset_gt_path"
        )
    missing_files = [str(source) for source in sources.values() if not source.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "prepared subset inputs do not exist: " + ", ".join(missing_files)
        )
    subset_dir = output_dir / "subset"
    subset_dir.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        destination = subset_dir / name
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() and destination.resolve() == source:
                continue
            raise FileExistsError(f"refusing to replace prepared subset input: {destination}")
        destination.symlink_to(source)


def run_e2e(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.datasets, args.dataset, require_queries=True)
    template = args.experiment.resolve()
    if not template.is_file():
        raise FileNotFoundError(template)
    if args.stage == "subset" and args.reuse_subset_data and not args.dry_run:
        link_prepared_subset(dataset, args.output_dir)
    with tempfile.TemporaryDirectory(prefix="garena-ae-") as directory:
        resolved = Path(directory) / "experiment.toml"
        write_resolved_experiment(template, dataset, args.output_dir, resolved)
        command = [sys.executable, str(ROOT / "tools/tuning/run_e2e.py"), args.stage, str(resolved)]
        for enabled, flag in (
            (args.dry_run, "--dry-run"),
            (args.force, "--force"),
            (args.resume, "--resume"),
            (args.reuse_subset_data, "--reuse-subset-data"),
        ):
            if enabled:
                command.append(flag)
        if args.max_missed_targets is not None:
            command.extend(["--max-missed-targets", str(args.max_missed_targets)])
        print("[AE]", shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if not args.dry_run:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "experiment.resolved.toml").write_text(
                resolved.read_text(encoding="utf-8"), encoding="utf-8"
            )
    return 0


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def technical_options(args: argparse.Namespace, method: str, log: Path | None) -> RunOptions:
    return RunOptions(
        target_recall=0.9,
        recall_at=100,
        build_threads=args.build_threads,
        query_threads=None,
        cache_capacity=args.cache_capacity,
        scheduler_window=args.scheduler_window,
        dry_run=args.dry_run,
        evaluate=False,
        measure_peak_rss=True,
        method=method,
        analysis_mode=args.preset == "faiss_hnsw" and not args.hit_ratio_only,
        hit_ratio_log_path=log,
        hit_ratio_interval=args.hit_ratio_interval if log else 0.0,
        fig13_march=args.fig13_march,
    )


def batch_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matches = [row for row in rows if row.get("type") == "batch_summary"]
    if len(matches) != 1:
        raise RuntimeError(f"backend returned {len(matches)} batch summaries")
    return matches[0]


def command_from(row: dict[str, Any]) -> list[str]:
    return list(row.get("dry_run_command") or row.get("command") or [])


def common_manifest(
    args: argparse.Namespace, dataset: DatasetRecord, runner: BackendRunner
) -> dict[str, Any]:
    binary = runner._binary(runner.config.parallel_command).resolve()
    return {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "preset": args.preset,
        "dataset": dataset.name,
        "data_path": str(dataset.data_path),
        "data_type": dataset.data_type,
        "binary": str(binary),
        "binary_sha256": sha256(binary),
        "build_threads": args.build_threads,
        "cache_capacity": args.cache_capacity,
        "scheduler_window": None if args.fig13_march else args.scheduler_window,
    }


def run_cache_modes(
    args: argparse.Namespace,
    dataset: DatasetRecord,
    runner: BackendRunner,
    configs: list[dict[str, int]],
) -> tuple[list[dict[str, Any]], list[list[str]]]:
    if runner.config.algorithm != "hnsw":
        raise ValueError("cache-modes is supported by faiss_hnsw only")
    records: list[dict[str, Any]] = []
    commands: list[list[str]] = []
    for method in args.methods.split(","):
        method = method.strip()
        if method not in METHODS:
            raise ValueError(f"unknown cache method: {method}")
        log = (
            args.output_dir / f"hit-ratio-{method}.csv"
            if args.hit_ratio_interval > 0 and method in {"queue", "global_cache"}
            else None
        )
        if args.sample_insertions:
            os.environ["GARENA_FIG13_PROFILE"] = str(
                (args.output_dir / f"insertions-{method}.json").resolve()
            )
        sampling = nullcontext(())
        if args.cpu_profile and not args.dry_run:
            from AE.experiments.fig13.cpu_profile import sample_backend

            sampling = sample_backend(args.output_dir, method)
        if not args.dry_run:
            started = datetime.now(timezone.utc).isoformat()
            print(f"[AE] {method} started at {started}", flush=True)
        with sampling as prefix:
            options = technical_options(args, method, log)
            options.command_prefix = tuple(prefix)
            if prefix:
                options.measure_peak_rss = False
            elapsed, rows = runner.run_parallel(
                configs, DatasetArgs(dataset.data_path, data_type=dataset.data_type), options,
            )
        summary = batch_summary(rows)
        if args.fig13_march and method == "queue" and not args.dry_run:
            size = inspect_vector_file(dataset.data_path, dataset.data_type).npts
            if (summary["peak_scheduler_backlog"] or summary["window_throttles"]
                    or summary["produced_tasks"] != size or summary["consumed_tasks"] != size):
                raise ValueError("Figure 13 requires a complete consumer-first queue build")
        commands.append(command_from(summary))
        records.append(
            {
                "method": method,
                "wall_s": elapsed,
                "build_s": summary["build_s"],
                "cache_hit_ratio": summary["cache_hit_ratio"],
                "cache_hits": summary["cache_hits"],
                "cache_queries": summary["cache_queries"],
                "worker_idle_time_ms": summary.get("worker_idle_time_ms", 0.0),
                "barrier_wait_time_ms": summary.get("barrier_wait_time_ms", 0.0),
                "distance_compute_time_ms": summary.get("distance_compute_time_ms", 0.0),
                "cache_read_time_ms": summary.get("cache_read_time_ms", 0.0),
                "cache_write_time_ms": summary.get("cache_write_time_ms", 0.0),
                "peak_rss_kb": summary.get("peak_rss_kb", 0),
            }
        )
        if args.fig13_march:
            for key in ("produced_tasks", "consumed_tasks", "peak_scheduler_backlog",
                        "window_throttles", "empty_polls"):
                records[-1][key] = summary.get(key, 0)
    return records, commands


def config_label(config: dict[str, int], names: list[str]) -> str:
    return ":".join(str(config[name]) for name in names)


def run_overlap(
    args: argparse.Namespace,
    dataset: DatasetRecord,
    runner: BackendRunner,
    configs: list[dict[str, int]],
) -> tuple[list[dict[str, Any]], list[list[str]], list[list[Any]]]:
    records: list[dict[str, Any]] = []
    commands: list[list[str]] = []
    matrix: list[list[Any]] = [["config", *(config_label(c, runner.config.param_names) for c in configs)]]
    values = [[1.0 if i == j else None for j in range(len(configs))] for i in range(len(configs))]
    for left in range(len(configs)):
        for right in range(left + 1, len(configs)):
            _, rows = runner.run_parallel(
                [configs[left], configs[right]],
                DatasetArgs(dataset.data_path, data_type=dataset.data_type),
                technical_options(args, "queue", None),
            )
            summary = batch_summary(rows)
            ratio = float(summary["cache_hit_ratio"])
            values[left][right] = values[right][left] = ratio
            commands.append(command_from(summary))
            records.append(
                {
                    "left": config_label(configs[left], runner.config.param_names),
                    "right": config_label(configs[right], runner.config.param_names),
                    "overlap": ratio,
                    "cache_hits": summary["cache_hits"],
                    "cache_queries": summary["cache_queries"],
                }
            )
    for config, row in zip(configs, values):
        matrix.append([config_label(config, runner.config.param_names), *row])
    return records, commands, matrix


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        raise ValueError("refusing to write an empty result table")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_technical(args: argparse.Namespace) -> int:
    for key in ("GARENA_FIG13_PROFILE", "GARENA_FIG13_PRODUCER_COUNTS", "CPUPROFILE"):
        os.environ.pop(key, None)
    if args.fig13_march and (args.kind != "cache-modes" or args.preset != "faiss_hnsw"
                             or not args.hit_ratio_only or args.hit_ratio_interval != 0
                             or args.sample_insertions
                             or not set(args.methods.split(",")) <= {"queue", "shared_cache"}):
        raise ValueError("Figure 13 uses queue and shared_cache without window or insertion timers")
    if args.cpu_profile and (not args.fig13_march or not args.packed_shared_cache
                             or args.methods != "queue,shared_cache"):
        raise ValueError("CPU sampling requires the Figure 13 queue,shared_cache configuration")
    if args.sample_insertions and (args.kind != "cache-modes" or not args.hit_ratio_only):
        raise ValueError("sampled profiling requires cache-modes without full operation timers")
    if args.fig13_march and not args.dry_run:
        for key in ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY"):
            os.environ.pop(key, None)
        os.environ["OMP_DYNAMIC"] = "FALSE"
    if args.packed_shared_cache:
        os.environ["GARENA_PACKED_SHARED_CACHE"] = "1"
    if args.packed_global_cache:
        os.environ["GARENA_PACKED_GLOBAL_CACHE"] = "1"
    dataset = load_dataset(args.datasets, args.dataset)
    backend = load_backend_preset(args.preset)
    configs = parse_configs(args.configs, backend.param_names)
    runner = BackendRunner(ROOT, backend)
    if args.fig13_march:
        runner.build_dir = runner.backend_root / "build-fig13"
        if not args.dry_run and not runner._binary(backend.parallel_command).is_file():
            raise ValueError("Figure 13 backend missing. Run make ae-fig13 once before collecting.")
    if not args.dry_run:
        inspect_vector_file(dataset.data_path, dataset.data_type)
        if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.force:
            raise ValueError(f"output directory is not empty: {args.output_dir}; pass --force")
        args.output_dir.mkdir(parents=True, exist_ok=True)

    matrix = None
    if args.kind == "cache-modes":
        records, commands = run_cache_modes(args, dataset, runner, configs)
    else:
        records, commands, matrix = run_overlap(args, dataset, runner, configs)
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return 0

    write_csv(args.output_dir / f"{args.kind}.csv", records)
    if matrix is not None:
        with (args.output_dir / "overlap-matrix.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(matrix)
    manifest = common_manifest(args, dataset, runner)
    if args.fig13_march:
        manifest.update(queue_scheduler="consumer_first", worker_placement="even_by_socket")
    if args.kind == "cache-modes" and "shared_cache" in args.methods.split(","):
        manifest["packed_shared_cache"] = os.environ.get("GARENA_PACKED_SHARED_CACHE") == "1"
        manifest["sample_insertions"] = args.sample_insertions
        if args.cpu_profile:
            from AE.experiments.fig13.cpu_profile import SETTINGS

            manifest["cpu_profile"] = SETTINGS
    if args.kind == "cache-modes" and "global_cache" in args.methods.split(","):
        manifest["packed_global_cache"] = os.environ.get("GARENA_PACKED_GLOBAL_CACHE") == "1"
    manifest.update(
        {
            "kind": args.kind,
            "configs": configs,
            "commands": commands,
            "result": f"{args.kind}.csv",
        }
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[AE] wrote {args.output_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stable entry point for GArena paper measurements and technical analyses."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    e2e = subparsers.add_parser("e2e", help="run one end-to-end workflow stage")
    e2e.add_argument("stage", choices=("serial", "subset", "order", "parallel"))
    e2e.add_argument("experiment", type=Path)
    e2e.add_argument("--datasets", type=Path, required=True)
    e2e.add_argument("--dataset", required=True)
    e2e.add_argument("--output-dir", type=Path, required=True)
    e2e.add_argument("--dry-run", action="store_true")
    e2e.add_argument("--force", action="store_true")
    e2e.add_argument("--resume", action="store_true")
    e2e.add_argument("--reuse-subset-data", action="store_true")
    e2e.add_argument("--max-missed-targets", type=int)
    e2e.set_defaults(handler=run_e2e)

    technical = subparsers.add_parser("technical", help="collect cache/overlap measurements")
    technical.add_argument("kind", choices=("cache-modes", "overlap"))
    technical.add_argument("--datasets", type=Path, required=True)
    technical.add_argument("--dataset", required=True)
    technical.add_argument("--preset", choices=("faiss_hnsw", "faiss_nsg"), required=True)
    technical.add_argument("--configs", required=True, help="comma-separated P1:P2 configs")
    technical.add_argument("--output-dir", type=Path, required=True)
    technical.add_argument("--methods", default="queue,shared_cache,global_cache")
    technical.add_argument("--build-threads", type=int, default=128)
    technical.add_argument("--cache-capacity", type=int, default=20000)
    scheduler = technical.add_mutually_exclusive_group()
    scheduler.add_argument("--scheduler-window", type=int, default=100)
    scheduler.add_argument("--fig13-march", action="store_true",
                           help="use the March consumer-first queue and balance workers by socket")
    technical.add_argument("--hit-ratio-interval", type=float, default=1.0)
    technical.add_argument("--hit-ratio-only", action="store_true",
                           help="collect cache counters without per-operation timing")
    technical.add_argument("--packed-shared-cache", action="store_true",
                           help="store inactive R/W-lock cache rows losslessly in blocks")
    profiling = technical.add_mutually_exclusive_group()
    profiling.add_argument("--cpu-profile", action="store_true",
                           help="record perf cycles and queue producer distances")
    profiling.add_argument("--sample-insertions", action="store_true",
                           help="profile one in 128 source IDs in a separate cache run")
    technical.add_argument("--packed-global-cache", action="store_true",
                           help="store exact distance pairs in blocks between configurations")
    technical.add_argument("--dry-run", action="store_true")
    technical.add_argument("--force", action="store_true")
    technical.set_defaults(handler=run_technical)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (FileNotFoundError, OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
