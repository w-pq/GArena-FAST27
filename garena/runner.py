from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from garena.config import BackendConfig
from garena.grid import Config, format_backend_configs
from garena.results import parse_tsv


@dataclass
class DatasetArgs:
    data_path: Path
    query_path: Path | None = None
    gt_path: Path | None = None
    data_type: str = "float"


@dataclass
class RunOptions:
    target_recall: float
    recall_at: int
    build_threads: int | None
    query_threads: int | None
    cache_capacity: int
    scheduler_window: int = 100
    dry_run: bool = False
    evaluate: bool = True
    curve_probe_ratio: float = 0.0
    curve_probe_ratios: tuple[float, ...] = ()
    query_repeats: int = 1
    measure_peak_rss: bool = False
    method: str = "queue"
    analysis_mode: bool = False
    hit_ratio_log_path: Path | None = None
    hit_ratio_interval: float = 0.0
    fig13_march: bool = False
    command_prefix: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.build_threads is not None and self.build_threads <= 0:
            raise ValueError("build_threads must be positive")
        if self.query_threads is not None and self.query_threads <= 0:
            raise ValueError("query_threads must be positive")
        if self.scheduler_window <= 0:
            raise ValueError("scheduler_window must be positive")
        if not 0.0 <= self.curve_probe_ratio < 1.0:
            raise ValueError("curve_probe_ratio must be in [0, 1)")
        if any(not 0.0 < ratio < 1.0 for ratio in self.curve_probe_ratios):
            raise ValueError("curve_probe_ratios must contain values in (0, 1)")
        if self.curve_probe_ratio > 0.0 and self.curve_probe_ratios:
            raise ValueError(
                "curve_probe_ratio and curve_probe_ratios are mutually exclusive"
            )
        if self.query_repeats <= 0:
            raise ValueError("query_repeats must be positive")
        allowed_methods = {
            "queue", "private_cache", "queue_no_cache", "global_cache", "shared_cache"
        }
        if self.method not in allowed_methods:
            raise ValueError(f"unsupported parallel method: {self.method!r}")
        if self.hit_ratio_interval < 0.0:
            raise ValueError("hit_ratio_interval must be non-negative")
        if self.hit_ratio_log_path is not None and self.hit_ratio_interval <= 0.0:
            raise ValueError("hit_ratio_log_path requires a positive hit_ratio_interval")


@dataclass(frozen=True)
class TargetArgs:
    name: str
    objective: str
    target_recall: float
    result_k: int
    gt_k: int

    def __post_init__(self) -> None:
        if self.objective not in {"qps", "latency"}:
            raise ValueError(f"unsupported target objective: {self.objective!r}")
        if self.result_k <= 0 or self.gt_k < self.result_k:
            raise ValueError("target must satisfy 1 <= result_k <= gt_k")


class BackendRunner:
    def __init__(self, repo_root: Path, config: BackendConfig) -> None:
        self.repo_root = repo_root
        self.config = config
        self.backend_root = repo_root / config.root
        self.build_dir = self.backend_root / config.build_dir

    def _binary(self, command: str) -> Path:
        matches = list(self.build_dir.rglob(command))
        if matches:
            return matches[0]
        return self.build_dir / command

    def _base_args(self, dataset: DatasetArgs, options: RunOptions) -> list[str]:
        args = [
            "--data_path",
            str(dataset.data_path),
            "--data_type",
            dataset.data_type,
            "--recall_at",
            str(options.recall_at),
            "--target_recall",
            str(options.target_recall),
            "--tsv",
        ]
        if options.evaluate:
            if dataset.query_path is None or dataset.gt_path is None:
                raise ValueError("query_path and gt_path are required when evaluate=True")
            args.extend(
                [
                    "--query_path",
                    str(dataset.query_path),
                    "--gt_path",
                    str(dataset.gt_path),
                ]
            )
        if options.build_threads is not None:
            args.extend(["--build_threads", str(options.build_threads)])
        if options.query_threads is not None:
            args.extend(["--query_threads", str(options.query_threads)])
        extended_subset_probes = self.config.algorithm == "vamana"
        if options.query_repeats != 1 and extended_subset_probes:
            args.extend(["--query_repeats", str(options.query_repeats)])
        if options.curve_probe_ratios:
            if extended_subset_probes:
                args.extend(
                    [
                        "--curve_probe_ratios",
                        ",".join(f"{ratio:g}" for ratio in options.curve_probe_ratios),
                    ]
                )
            else:
                args.extend(
                    ["--curve_probe_ratio", str(options.curve_probe_ratios[0])]
                )
        elif options.curve_probe_ratio > 0.0:
            args.extend(["--curve_probe_ratio", str(options.curve_probe_ratio)])
        return args

    def run_serial(self, configs: list[Config], dataset: DatasetArgs, options: RunOptions) -> tuple[float, list[dict[str, Any]]]:
        config_arg = format_backend_configs(configs, self.config.algorithm)
        cmd = [
            str(self._binary(self.config.serial_command)),
            *self._base_args(dataset, options),
            "--configs",
            config_arg,
        ]
        return self._run(cmd, mode="serial", configs=configs, options=options)

    def run_serial_multi_target(
        self,
        configs: list[Config],
        dataset: DatasetArgs,
        options: RunOptions,
        targets: list[TargetArgs],
    ) -> tuple[float, list[dict[str, Any]]]:
        if not targets:
            raise ValueError("run_serial_multi_target requires at least one target")
        config_arg = format_backend_configs(configs, self.config.algorithm)
        target_arg = ",".join(
            f"{target.name}:{target.objective}:{target.result_k}:{target.gt_k}:"
            f"{target.target_recall:g}"
            for target in targets
        )
        cmd = [
            str(self._binary(self.config.serial_command)),
            *self._base_args(dataset, options),
            "--targets",
            target_arg,
            "--configs",
            config_arg,
        ]
        return self._run(
            cmd,
            mode="serial",
            configs=configs,
            options=options,
            targets=targets,
        )

    def run_parallel(self, configs: list[Config], dataset: DatasetArgs, options: RunOptions) -> tuple[float, list[dict[str, Any]]]:
        config_arg = format_backend_configs(configs, self.config.algorithm)
        scheduler_args = self._hnsw_parallel_args(options)
        cmd = [
            *options.command_prefix,
            str(self._binary(self.config.parallel_command)),
            *self._base_args(dataset, options),
            "--cache_capacity",
            str(options.cache_capacity),
            *scheduler_args,
            "--configs",
            config_arg,
        ]
        return self._run(cmd, mode="parallel", configs=configs, options=options)

    def run_parallel_multi_target(
        self,
        configs: list[Config],
        dataset: DatasetArgs,
        options: RunOptions,
        targets: list[TargetArgs],
    ) -> tuple[float, list[dict[str, Any]]]:
        if not targets:
            raise ValueError("run_parallel_multi_target requires at least one target")
        config_arg = format_backend_configs(configs, self.config.algorithm)
        scheduler_args = self._hnsw_parallel_args(options)
        target_arg = ",".join(
            f"{target.name}:{target.objective}:{target.result_k}:{target.gt_k}:"
            f"{target.target_recall:g}"
            for target in targets
        )
        cmd = [
            str(self._binary(self.config.parallel_command)),
            *self._base_args(dataset, options),
            "--targets",
            target_arg,
            "--cache_capacity",
            str(options.cache_capacity),
            *scheduler_args,
            "--configs",
            config_arg,
        ]
        return self._run(
            cmd,
            mode="parallel",
            configs=configs,
            options=options,
            targets=targets,
        )

    def _hnsw_parallel_args(self, options: RunOptions) -> list[str]:
        if options.fig13_march:
            if self.config.algorithm != "hnsw" or options.method not in {"queue", "shared_cache"}:
                raise ValueError("Figure 13 requires an HNSW queue or shared cache")
            return ["--method", "fig13_" + options.method]
        if self.config.algorithm != "hnsw":
            if options.method != "queue" or options.analysis_mode or options.hit_ratio_log_path:
                raise ValueError("cache method/analysis flags are currently supported by HNSW only")
            return []
        args = [
            "--scheduler_window", str(options.scheduler_window),
            "--method", options.method,
        ]
        if options.analysis_mode:
            args.append("--analysis_mode")
        if options.hit_ratio_log_path is not None:
            args.extend(
                [
                    "--hit_ratio_log_path", str(options.hit_ratio_log_path),
                    "--hit_ratio_interval", str(options.hit_ratio_interval),
                ]
            )
        return args

    def _run(
        self,
        cmd: list[str],
        mode: str,
        configs: list[Config],
        options: RunOptions,
        targets: list[TargetArgs] | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        if options.dry_run:
            rows: list[dict[str, Any]] = []
            if mode == "parallel":
                rows.append(
                    {
                        "type": "batch_summary",
                        "backend": self.config.backend,
                        "algorithm": self.config.algorithm,
                        "mode": mode,
                        "configs": len(configs),
                        "build_s": 0.0,
                        "cache_hit_ratio": 0.0,
                        "cache_hits": 0,
                        "cache_queries": 0,
                        "peak_scheduler_backlog": 0,
                        "produced_tasks": 0,
                        "consumed_tasks": 0,
                        "window_throttles": 0,
                        "empty_polls": 0,
                        "worker_idle_time_ms": 0.0,
                        "barrier_wait_time_ms": 0.0,
                        "peak_cache_count": 0,
                        "peak_cache_entries": 0,
                        "dry_run_command": cmd,
                    }
                )
            elif not options.evaluate:
                rows.extend(
                    {
                        "type": "build_result",
                        "backend": self.config.backend,
                        "algorithm": self.config.algorithm,
                        "mode": mode,
                        "config": config,
                        "build_s": 0.0,
                        "dry_run_command": cmd,
                    }
                    for config in configs
                )

            if options.evaluate:
                dry_targets = targets or [
                    TargetArgs(
                        name="default",
                        objective="qps",
                        target_recall=options.target_recall,
                        result_k=options.recall_at,
                        gt_k=options.recall_at,
                    )
                ]
                for c in configs:
                    for target in dry_targets:
                        rows.append(
                            {
                                "type": "result",
                                "backend": self.config.backend,
                                "algorithm": self.config.algorithm,
                                "mode": mode,
                                "target_name": target.name,
                                "target_recall": target.target_recall,
                                "recall_at": target.result_k,
                                "result_k": target.result_k,
                                "gt_k": target.gt_k,
                                "config": c,
                                "build_s": 0.0 if mode == "serial" else None,
                                "batch_build_s": 0.0 if mode == "parallel" else None,
                                "eval_s": 0.0,
                                "recall": 0.0,
                                "qps": 0.0 if target.objective == "qps" else None,
                                "query_batch_latency_ms": (
                                    0.0 if target.objective == "latency" else None
                                ),
                                "search_param": target.result_k,
                                "dry_run_command": cmd,
                            }
                        )
                        if (
                            options.curve_probe_ratio > 0.0
                            or options.curve_probe_ratios
                        ) and mode == "serial":
                            rows.append(
                                {
                                    "type": "curve_point",
                                    "backend": self.config.backend,
                                    "algorithm": self.config.algorithm,
                                    "mode": mode,
                                    "target_name": target.name,
                                    "target_recall": target.target_recall,
                                    "recall_at": target.result_k,
                                    "config": c,
                                    "search_param": target.result_k,
                                    "recall": 0.0,
                                    "qps": 0.0 if target.objective == "qps" else None,
                                    "query_batch_latency_ms": (
                                        0.0 if target.objective == "latency" else None
                                    ),
                                    "is_anchor": True,
                                    "dry_run_command": cmd,
                                }
                            )
            return 0.0, rows

        start = time.perf_counter()
        peak_rss_kb = 0
        if options.measure_peak_rss:
            process = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE)
            monitor_done = threading.Event()

            def monitor_rss() -> None:
                nonlocal peak_rss_kb
                status_path = Path(f"/proc/{process.pid}/status")
                while not monitor_done.wait(0.01):
                    try:
                        for line in status_path.read_text(
                            encoding="utf-8"
                        ).splitlines():
                            if line.startswith("VmRSS:"):
                                peak_rss_kb = max(
                                    peak_rss_kb, int(line.split()[1])
                                )
                                break
                    except (FileNotFoundError, ProcessLookupError):
                        break

            monitor = threading.Thread(target=monitor_rss, daemon=True)
            monitor.start()
            stdout, _ = process.communicate()
            monitor_done.set()
            monitor.join()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, cmd)
        else:
            completed = subprocess.run(
                cmd, check=True, text=True, stdout=subprocess.PIPE
            )
            stdout = completed.stdout
        elapsed = time.perf_counter() - start
        rows = parse_tsv(stdout or "", self.config.param_names)
        for row in rows:
            row.setdefault("backend", self.config.backend)
            row.setdefault("algorithm", self.config.algorithm)
            row.setdefault("mode", mode)
            row.setdefault("peak_rss_kb", peak_rss_kb)
            row.setdefault("command", cmd)
        return elapsed, rows


# Backward compatibility for callers that imported the original backend-specific name.
FaissRunner = BackendRunner
