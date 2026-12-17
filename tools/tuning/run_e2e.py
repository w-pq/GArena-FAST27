#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import errno
import math
import os
import pty
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from garena.binio import validate_dataset_files
from garena.config import load_backend_preset
from garena.formats import (
    SerialTable,
    TargetSpec,
    format_config,
    parse_config_values,
    parse_params,
    parse_single_target,
    parse_targets,
    read_curve_csv,
    read_order,
    read_serial_csv,
    write_order,
)
from garena.grid import Config, chunks, config_key, generate_grid
from garena.scoring import (
    DEFAULT_PERFORMANCE_WEIGHT,
    retention_count,
    rank_subset_configs,
)


ALGORITHM_PRESETS = {
    "hnsw": "faiss_hnsw",
    "nsg": "faiss_nsg",
    "vamana": "diskann_vamana",
}
ORDER_TYPES = {"grid", "random", "bo"}
STAGES = ("serial", "subset", "order", "parallel")
FIXED_BUILD_JOBS = 64
FIXED_INDEX_BUILD_THREADS = 128
FIXED_QUERY_THREADS = 128
FIXED_BATCH_SIZE = 10
FIXED_CACHE_CAPACITY = 20000
FIXED_RANDOM_SEED = 42
FIXED_SUBSET_RATIO = 0.05
FIXED_SUBSET_KEEP = 0.5
FIXED_SUBSET_SEED = 42
FIXED_CURVE_PROBE_RATIOS = (0.1, 0.2, 0.4)
FIXED_SUBSET_QUERY_REPEATS = 3
FIXED_BO_INITIAL_SAMPLES = 5
FIXED_SUBSET_MAX_ATTEMPTS = 5
MAX_MISSED_GLOBAL_BEST_TARGETS = 1


def configured_subset_ratio() -> float:
    raw = os.environ.get("GARENA_SUBSET_RATIO")
    if raw is None:
        return FIXED_SUBSET_RATIO
    try:
        ratio = float(raw)
    except ValueError as exc:
        raise ValueError("GARENA_SUBSET_RATIO must be numeric") from exc
    if not 0.0 < ratio <= 1.0:
        raise ValueError("GARENA_SUBSET_RATIO must be in (0,1]")
    return ratio
ALLOWED_KEYS = {
    "algorithm",
    "params",
    "targets",
    "orders",
    "bo_target",
    "subset",
    "subset_performance_weight",
    "analysis_mode",
    "data_path",
    "query_path",
    "gt_path",
    "data_type",
    "output_dir",
    "log_path",
}


@dataclass(frozen=True)
class OrderVariant:
    name: str
    order_type: str
    kind: str
    target: TargetSpec | None
    order_path: Path
    parallel_path: Path


@dataclass(frozen=True)
class Experiment:
    algorithm: str
    preset: str
    params_raw: str
    configs: list[Config]
    targets: list[TargetSpec]
    all_targets: list[TargetSpec]
    orders: list[str]
    bo_target: TargetSpec | None
    subset: bool
    subset_performance_weight: float
    analysis_mode: bool
    data_path: Path
    query_path: Path
    gt_path: Path
    data_type: str
    output_dir: Path
    log_path: Path

    @property
    def serial_path(self) -> Path:
        return self.output_dir / "serial.csv"

    @property
    def orders_dir(self) -> Path:
        return self.output_dir / "orders"

    def full_order_path(self, order_type: str) -> Path:
        return self.orders_dir / f"{order_type}-full.txt"

    def filtered_order_path(self, order_type: str, target: TargetSpec) -> Path:
        return self.orders_dir / f"{order_type}-subset-{target.name}.txt"

    @property
    def parallel_dir(self) -> Path:
        return self.output_dir / "parallel"

    def parallel_path(self, variant: str) -> Path:
        return self.parallel_dir / f"{variant}.csv"

    @property
    def subset_dir(self) -> Path:
        return self.output_dir / "subset"

    @property
    def subset_results_path(self) -> Path:
        return self.subset_dir / "serial.csv"

    @property
    def subset_curves_path(self) -> Path:
        return self.subset_dir / "curves.csv"

    def subset_order_path(self, target: TargetSpec) -> Path:
        return self.subset_dir / f"order-{target.name}.txt"

    @property
    def order_summary_path(self) -> Path:
        return self.output_dir / "order-summary.txt"

    @property
    def order_manifest_path(self) -> Path:
        return self.orders_dir / "manifest.csv"

    def order_variants(self) -> list[OrderVariant]:
        variants: list[OrderVariant] = []
        for order_type in self.orders:
            name = f"{order_type}-full"
            variants.append(
                OrderVariant(
                    name,
                    order_type,
                    "full",
                    None,
                    self.full_order_path(order_type),
                    self.parallel_path(name),
                )
            )
            if self.subset:
                for target in self.targets:
                    name = f"{order_type}-subset-{target.name}"
                    variants.append(
                        OrderVariant(
                            name,
                            order_type,
                            "subset",
                            target,
                            self.filtered_order_path(order_type, target),
                            self.parallel_path(name),
                        )
                    )
        return variants


def _resolve_path(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty path string")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _resolve_dataset_path(value: Any, name: str) -> Path:
    path = _resolve_path(value, name)
    if not Path(str(value)).expanduser().is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return path


def _required_string(data: dict[str, Any], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _parse_target_list(value: Any) -> list[TargetSpec]:
    if isinstance(value, str):
        return parse_targets(value)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ValueError("targets must be a non-empty string array")
    return parse_targets(",".join(value))


def _parse_orders(value: Any) -> list[str]:
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError("orders must be a non-empty string array")
    orders = [item.strip().lower() for item in value]
    invalid = sorted(set(orders) - ORDER_TYPES)
    if invalid:
        raise ValueError(
            f"orders entries must be one of {', '.join(sorted(ORDER_TYPES))}: {invalid}"
        )
    if len(set(orders)) != len(orders):
        raise ValueError("orders must not contain duplicates")
    return orders


def _target_cli(target: TargetSpec) -> str:
    return f"{target.objective}:{target.result_k}:{target.gt_k}:{target.recall:g}"


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _deduplicate_targets(groups: list[list[TargetSpec]]) -> list[TargetSpec]:
    result: list[TargetSpec] = []
    seen: set[str] = set()
    for group in groups:
        for target in group:
            if target.column not in seen:
                seen.add(target.column)
                result.append(target)
    return result


def load_experiment(path: Path) -> Experiment:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    unknown = sorted(set(data) - ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unknown experiment keys: {unknown}")

    algorithm = _required_string(data, "algorithm").lower()
    if algorithm not in ALGORITHM_PRESETS:
        raise ValueError(f"algorithm must be one of: {', '.join(ALGORITHM_PRESETS)}")
    preset = ALGORITHM_PRESETS[algorithm]
    backend = load_backend_preset(preset)
    params_raw = _required_string(data, "params")
    params = parse_params(params_raw, backend.param_names)
    assert params is not None
    configs = generate_grid(params)
    targets = _parse_target_list(data.get("targets"))

    orders = _parse_orders(data.get("orders"))
    bo_target = (
        parse_single_target(str(data["bo_target"])) if "bo_target" in data else None
    )
    if "bo" in orders and bo_target is None:
        raise ValueError("bo_target is required when orders contains 'bo'")
    if "bo" in orders and len(configs) < 2:
        raise ValueError("BO order requires at least two configurations")

    subset = data.get("subset", False)
    if not isinstance(subset, bool):
        raise ValueError("subset must be a boolean")
    subset_performance_weight = data.get(
        "subset_performance_weight", DEFAULT_PERFORMANCE_WEIGHT
    )
    if (
        isinstance(subset_performance_weight, bool)
        or not isinstance(subset_performance_weight, (int, float))
        or not math.isfinite(float(subset_performance_weight))
        or not 0.0 <= float(subset_performance_weight) <= 1.0
    ):
        raise ValueError("subset_performance_weight must be a finite number in [0,1]")
    analysis_mode = data.get("analysis_mode", False)
    if not isinstance(analysis_mode, bool):
        raise ValueError("analysis_mode must be a boolean")

    data_type = str(data.get("data_type", "float")).lower()
    if data_type not in {"float", "uint8", "int8"}:
        raise ValueError("data_type must be float, uint8, or int8")
    output_dir = _resolve_path(data.get("output_dir"), "output_dir")
    log_path = _resolve_path(
        data.get("log_path", str(output_dir / "run.ansi.log")), "log_path"
    )
    all_targets = _deduplicate_targets(
        [targets, [bo_target] if bo_target else []]
    )
    return Experiment(
        algorithm=algorithm,
        preset=preset,
        params_raw=params_raw,
        configs=configs,
        targets=targets,
        all_targets=all_targets,
        orders=orders,
        bo_target=bo_target,
        subset=subset,
        subset_performance_weight=float(subset_performance_weight),
        analysis_mode=analysis_mode,
        data_path=_resolve_dataset_path(data.get("data_path"), "data_path"),
        query_path=_resolve_dataset_path(data.get("query_path"), "query_path"),
        gt_path=_resolve_dataset_path(data.get("gt_path"), "gt_path"),
        data_type=data_type,
        output_dir=output_dir,
        log_path=log_path,
    )


def validate_preflight(experiment: Experiment) -> None:
    max_gt_k = max(target.gt_k for target in experiment.all_targets)
    validate_dataset_files(
        experiment.data_path,
        experiment.query_path,
        experiment.gt_path,
        experiment.data_type,
        max_gt_k,
        "e2e",
    )
    protected = {Path("/").resolve(), REPO_ROOT.resolve(), Path.home().resolve()}
    if experiment.output_dir.resolve() in protected:
        raise ValueError(f"unsafe output_dir: {experiment.output_dir}")
    if experiment.log_path.resolve() == experiment.output_dir.resolve():
        raise ValueError("log_path cannot be the output directory")


def _serial_commands(experiment: Experiment) -> list[tuple[str, list[str]]]:
    python = sys.executable
    targets = ",".join(_target_cli(target) for target in experiment.all_targets)
    return [
        ("Build backends", ["make", "-j", f"BUILD_JOBS={FIXED_BUILD_JOBS}"]),
        (
            "Measure the full grid serially",
            [
                python,
                "tools/tuning/run_serial.py",
                "--preset",
                experiment.preset,
                "--data-path",
                str(experiment.data_path),
                "--query-path",
                str(experiment.query_path),
                "--gt-path",
                str(experiment.gt_path),
                "--data-type",
                experiment.data_type,
                "--params",
                experiment.params_raw,
                "--targets",
                targets,
                "--build-threads",
                str(FIXED_INDEX_BUILD_THREADS),
                "--query-threads",
                str(FIXED_QUERY_THREADS),
                "--output",
                str(experiment.serial_path),
            ],
        ),
    ]


def _subset_commands(
    experiment: Experiment, *, reuse_subset_data: bool = False
) -> list[tuple[str, list[str]]]:
    if not experiment.subset:
        raise ValueError("subset stage requires subset = true")
    python = sys.executable
    subset_base = experiment.subset_dir / "base.bin"
    subset_query = experiment.subset_dir / "query.bin"
    subset_gt = experiment.subset_dir / "gt.bin"
    commands: list[tuple[str, list[str]]] = []
    if not reuse_subset_data:
        prepare_command = [
            python,
            "tools/tuning/create_subset_dataset.py",
            "--data-path",
            str(experiment.data_path),
            "--query-path",
            str(experiment.query_path),
            "--data-type",
            experiment.data_type,
            "--subset-ratio",
            str(configured_subset_ratio()),
            "--gt-k",
            str(max(target.gt_k for target in experiment.targets)),
            "--seed",
            str(FIXED_SUBSET_SEED),
            "--output-data-path",
            str(subset_base),
            "--output-query-path",
            str(subset_query),
            "--output-gt-path",
            str(subset_gt),
        ]
        subset_cache = os.environ.get("GARENA_SUBSET_CACHE_DIR")
        if subset_cache:
            prepare_command.extend(["--cache-dir", subset_cache])
        commands.append((
            "Prepare subset data",
            prepare_command,
        ))
    commands.append((
            "Measure subset configurations",
            [
                python,
                "tools/tuning/benchmark_subset.py",
                "--preset",
                experiment.preset,
                "--subset-data-path",
                str(subset_base),
                "--subset-query-path",
                str(subset_query),
                "--subset-gt-path",
                str(subset_gt),
                "--data-type",
                experiment.data_type,
                "--params",
                experiment.params_raw,
                "--targets",
                ",".join(_target_cli(target) for target in experiment.targets),
                "--build-threads",
                str(FIXED_INDEX_BUILD_THREADS),
                "--query-threads",
                str(FIXED_QUERY_THREADS),
                "--output",
                str(experiment.subset_results_path),
                "--curves-output",
                str(experiment.subset_curves_path),
                "--curve-probe-ratios",
                ",".join(f"{ratio:g}" for ratio in FIXED_CURVE_PROBE_RATIOS),
                "--query-repeats",
                str(FIXED_SUBSET_QUERY_REPEATS),
            ],
        ))
    return commands


def _order_commands(experiment: Experiment) -> list[tuple[str, list[str]]]:
    python = sys.executable
    commands: list[tuple[str, list[str]]] = []
    for order_type in experiment.orders:
        full_path = experiment.full_order_path(order_type)
        command = [
            python,
            "tools/tuning/make_order.py",
            "--order",
            order_type,
            "--preset",
            experiment.preset,
            "--params",
            experiment.params_raw,
            "--output",
            str(full_path),
        ]
        if order_type == "random":
            command.extend(["--seed", str(FIXED_RANDOM_SEED)])
        elif order_type == "bo":
            assert experiment.bo_target is not None
            command.extend(
                [
                    "--serial-results",
                    str(experiment.serial_path),
                    "--target",
                    _target_cli(experiment.bo_target),
                    "--bo-initial-samples",
                    str(min(FIXED_BO_INITIAL_SAMPLES, len(experiment.configs) - 1)),
                    "--seed",
                    str(FIXED_RANDOM_SEED),
                ]
            )
        commands.append((f"Generate {order_type}-full order", command))
        if experiment.subset:
            for target in experiment.targets:
                commands.append(
                    (
                        f"Generate {order_type}-subset-{target.name} order",
                        [
                            python,
                            "tools/tuning/filter_order_by_subset.py",
                            "--base-order",
                            str(full_path),
                            "--subset-order",
                            str(experiment.subset_order_path(target)),
                            "--keep",
                            str(FIXED_SUBSET_KEEP),
                            "--output",
                            str(experiment.filtered_order_path(order_type, target)),
                        ],
                    )
                )
    return commands


def _parallel_commands(
    experiment: Experiment, *, resume: bool = False
) -> list[tuple[str, list[str]]]:
    python = sys.executable
    parallel_targets = ",".join(_target_cli(target) for target in experiment.targets)
    commands: list[tuple[str, list[str]]] = []
    serial = (
        _validate_serial(experiment)
        if experiment.serial_path.is_file()
        else None
    )
    for variant in read_order_manifest(experiment):
        command = [
            python,
            "tools/tuning/run_parallel.py",
            "--preset",
            experiment.preset,
            "--data-path",
            str(experiment.data_path),
            "--data-type",
            experiment.data_type,
            "--order-file",
            str(variant.order_path),
            "--batch-size",
            str(FIXED_BATCH_SIZE),
            "--build-threads",
            str(FIXED_INDEX_BUILD_THREADS),
            "--targets",
            parallel_targets,
            "--serial-results",
            str(experiment.serial_path),
            "--cache-capacity",
            str(FIXED_CACHE_CAPACITY),
            "--output",
            str(variant.parallel_path),
        ]
        if resume:
            command.append("--resume")
        if experiment.analysis_mode:
            command.extend([
                "--analysis-mode",
                "--analysis-output",
                str(experiment.parallel_dir / f"{variant.name}.analysis.csv"),
            ])
        if serial is not None and variant.order_path.is_file():
            backend = load_backend_preset(experiment.preset)
            order = read_order(variant.order_path, backend.param_names)
            required_batches = _required_batch_count(
                serial,
                order,
                experiment.targets if variant.target is None else [variant.target],
            )
            command.extend(["--max-batches", str(required_batches)])
        commands.append(
            (
                f"Build {variant.name} in parallel using serial performance measurements",
                command,
            )
        )
    return commands


def build_commands(
    experiment: Experiment,
    stage: str,
    *,
    reuse_subset_data: bool = False,
    resume: bool = False,
) -> list[tuple[str, list[str]]]:
    if stage == "subset":
        return _subset_commands(
            experiment, reuse_subset_data=reuse_subset_data
        )
    if stage == "parallel":
        return _parallel_commands(experiment, resume=resume)
    builders = {"serial": _serial_commands, "order": _order_commands}
    try:
        return builders[stage](experiment)
    except KeyError as exc:
        raise ValueError(f"unknown stage: {stage}") from exc


class TerminalLog:
    def __init__(self, path: Path) -> None:
        self._stream = path.open("ab")

    def close(self) -> None:
        self._stream.close()

    def write(self, data: bytes, *, mirror_stdout: bool = True) -> None:
        if mirror_stdout:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        self._stream.write(data)
        self._stream.flush()

    def line(self, text: str) -> None:
        self.write((text + "\n").encode())

    def run(
        self,
        label: str,
        command: list[str],
        *,
        dry_run: bool,
        mirror_output: bool = True,
    ) -> None:
        self.line(f"\n=== [STAGE] {label} ===")
        self.line(f"[COMMAND] {shlex.join(command)}")
        if not mirror_output:
            self.line("[OUTPUT] Logging to file. Use --show-subset-output to also print to stdout.")
        if dry_run:
            return
        master, slave = pty.openpty()
        environment = os.environ.copy()
        environment.setdefault("TERM", "xterm-256color")
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=slave,
            stderr=slave,
            env=environment,
            start_new_session=True,
        )
        os.close(slave)
        try:
            while True:
                try:
                    data = os.read(master, 65536)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not data:
                    break
                self.write(data, mirror_stdout=mirror_output)
        except KeyboardInterrupt:
            process.terminate()
            raise
        finally:
            os.close(master)
        return_code = process.wait()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)


def _validate_serial(experiment: Experiment) -> SerialTable:
    serial = read_serial_csv(experiment.serial_path)
    backend = load_backend_preset(experiment.preset)
    if serial.param_names != backend.param_names:
        raise ValueError("serial CSV parameter names do not match the backend")
    expected = {config_key(config) for config in experiment.configs}
    if set(serial.rows) != expected:
        raise ValueError("serial CSV does not exactly cover the parameter grid")
    columns = {target.column for target in serial.targets}
    missing = [target.column for target in experiment.all_targets if target.column not in columns]
    if missing:
        raise ValueError(f"serial CSV is missing targets: {missing}")
    for key, row in serial.rows.items():
        values = [float(row["build_s"]), *(float(value) for value in row["targets"].values())]
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError(f"serial CSV has a non-positive or non-finite value: {key}")
    return serial


def _validate_parallel(
    experiment: Experiment,
    order: list[Config],
    serial: SerialTable,
    parallel_path: Path,
    stop_targets: list[TargetSpec],
) -> int:
    with parallel_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("parallel CSV has no header")
        expected_header = f"batch_configs[{','.join(serial.param_names)}]"
        if reader.fieldnames[0] != expected_header:
            raise ValueError(f"unexpected parallel config header: {reader.fieldnames[0]!r}")
        if reader.fieldnames[1:] != [
            "parallel_build_time_s",
            *(target.column for target in experiment.targets),
        ]:
            raise ValueError("parallel CSV target columns do not match the experiment")
        rows = list(reader)
    required_batches = _required_batch_count(serial, order, stop_targets)
    expected_batches = chunks(order, FIXED_BATCH_SIZE)[:required_batches]
    if len(rows) != len(expected_batches):
        raise ValueError("parallel CSV has an unexpected batch count")
    flattened: list[Config] = []
    for row, expected_batch in zip(rows, expected_batches):
        configs = [
            parse_config_values(item, serial.param_names)
            for item in row[expected_header].split("|")
        ]
        flattened.extend(configs)
        if [config_key(c) for c in configs] != [config_key(c) for c in expected_batch]:
            raise ValueError("parallel CSV configuration order does not match order.txt")
        build_s = float(row["parallel_build_time_s"])
        if not math.isfinite(build_s) or build_s <= 0.0:
            raise ValueError("parallel CSV contains an invalid build time")
        for target in experiment.targets:
            candidates = [
                float(serial.rows[config_key(config)]["targets"][target.column])
                for config in expected_batch
            ]
            expected = max(candidates) if target.objective == "qps" else min(candidates)
            actual = float(row[target.column])
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"parallel CSV did not reuse serial value for {target.column}")
    expected_prefix = order[: len(flattened)]
    if [config_key(c) for c in flattened] != [
        config_key(c) for c in expected_prefix
    ]:
        raise ValueError("parallel CSV does not preserve the required order prefix")
    return len(rows)


def _validate_subset_results(experiment: Experiment) -> SerialTable:
    table = read_serial_csv(experiment.subset_results_path)
    backend = load_backend_preset(experiment.preset)
    if table.param_names != backend.param_names:
        raise ValueError("subset CSV parameter names do not match the backend")
    expected = {config_key(config) for config in experiment.configs}
    if set(table.rows) != expected:
        raise ValueError("subset CSV does not exactly cover the parameter grid")
    columns = {target.column for target in table.targets}
    missing = [target.column for target in experiment.targets if target.column not in columns]
    if missing:
        raise ValueError(f"subset CSV is missing targets: {missing}")
    return table


def _score(
    table: SerialTable, config: Config, target: TargetSpec
) -> float:
    value = float(table.rows[config_key(config)]["targets"][target.column])
    if not math.isfinite(value):
        raise ValueError(f"non-finite value for {config_key(config)}/{target.column}")
    return value


def _required_batch_count(
    serial: SerialTable,
    order: list[Config],
    targets: list[TargetSpec],
) -> int:
    if not order:
        raise ValueError("cannot plan parallel batches for an empty order")
    required = 0
    for target in targets:
        choose = max if target.objective == "qps" else min
        best_score = choose(_score(serial, config, target) for config in order)
        first_best = next(
            index
            for index, config in enumerate(order)
            if _score(serial, config, target) == best_score
        )
        required = max(required, first_best // FIXED_BATCH_SIZE + 1)
    return required


def _performance_line(
    name: str,
    candidates: list[Config],
    serial: SerialTable,
    target: TargetSpec,
) -> str:
    choose = max if target.objective == "qps" else min
    global_best = choose(
        [row["config"] for row in serial.rows.values()],
        key=lambda config: _score(serial, config, target),
    )
    best = choose(candidates, key=lambda config: _score(serial, config, target))
    global_score = _score(serial, global_best, target)
    best_score = _score(serial, best, target)
    degradation = (
        global_score - best_score
        if target.objective == "qps"
        else best_score - global_score
    )
    loss = 0.0 if global_score == 0.0 else degradation / global_score * 100.0
    unit = "kqps" if target.objective == "qps" else "ms"
    return (
        f"{name}: best={format_config(best, serial.param_names)} "
        f"({best_score:g} {unit}); "
        f"global_best={format_config(global_best, serial.param_names)} "
        f"({global_score:g} {unit}); loss={loss:.2f}%; target={target.column}"
    )


def missed_global_best_targets(experiment: Experiment) -> list[TargetSpec]:
    serial = _validate_serial(experiment)
    backend = load_backend_preset(experiment.preset)
    keep_count = retention_count(len(experiment.configs), FIXED_SUBSET_KEEP)
    missed: list[TargetSpec] = []
    for target in experiment.targets:
        ranked = read_order(
            experiment.subset_order_path(target), backend.param_names
        )
        retained = ranked[:keep_count]
        choose = max if target.objective == "qps" else min
        global_best = choose(
            (_score(serial, config, target) for config in experiment.configs)
        )
        if not any(
            _score(serial, config, target) == global_best for config in retained
        ):
            missed.append(target)
    return missed


def finalize_subset(experiment: Experiment) -> str:
    subset = _validate_subset_results(experiment)
    curves = read_curve_csv(experiment.subset_curves_path)
    if curves.param_names != subset.param_names:
        raise ValueError("subset curve parameter names do not match the backend")
    serial = _validate_serial(experiment)
    lines = [
        "GArena subset complete",
        f"performance_weight={experiment.subset_performance_weight:g} "
        "curve_probe_ratios="
        + ",".join(f"{ratio:g}" for ratio in FIXED_CURVE_PROBE_RATIOS)
        + f" query_repeats={FIXED_SUBSET_QUERY_REPEATS}",
    ]
    timing_rows = []
    for target in experiment.targets:
        ranking_start = time.perf_counter()
        scores = rank_subset_configs(
            subset,
            curves,
            experiment.configs,
            target,
            performance_weight=experiment.subset_performance_weight,
        )
        configs = [score.config for score in scores]
        write_order(experiment.subset_order_path(target), configs, subset.param_names)
        timing_rows.append({
            "target": target.name,
            "query_ranking_s": time.perf_counter() - ranking_start,
        })
        keep_count = retention_count(len(configs), FIXED_SUBSET_KEEP)
        lines.append(
            f"[{target.name}] ranked={len(configs)} kept={keep_count}"
        )
        lines.append(
            _performance_line(
                f"subset-{target.name}", configs[:keep_count], serial, target
            )
        )
    missed = missed_global_best_targets(experiment)
    lines.append(f"missed_global_best_targets={len(missed)}")
    lines.append(
        "missed_targets="
        + (",".join(target.name for target in missed) if missed else "none")
    )
    summary = "\n".join(lines) + "\n"
    (experiment.subset_dir / "summary.txt").write_text(summary, encoding="utf-8")
    with (experiment.subset_dir / "prescreening-times.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["target", "query_ranking_s"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(timing_rows)
    return summary


def snapshot_subset_attempt(experiment: Experiment, attempt: int) -> Path:
    if attempt <= 0:
        raise ValueError("subset attempt number must be positive")
    destination = experiment.subset_dir / "attempts" / f"attempt-{attempt:02d}"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    artifacts = [
        experiment.subset_results_path,
        experiment.subset_curves_path,
        experiment.subset_dir / "summary.txt",
        *(
            experiment.subset_order_path(target)
            for target in experiment.targets
        ),
    ]
    for source in artifacts:
        if not source.is_file():
            raise FileNotFoundError(
                f"cannot snapshot subset attempt; missing artifact: {source}"
            )
        shutil.copy2(source, destination / source.name)
    return destination


def restore_subset_attempt(experiment: Experiment, attempt: int) -> None:
    if attempt <= 0:
        raise ValueError("subset attempt number must be positive")
    source_dir = experiment.subset_dir / "attempts" / f"attempt-{attempt:02d}"
    destinations = [
        experiment.subset_results_path,
        experiment.subset_curves_path,
        experiment.subset_dir / "summary.txt",
        *(experiment.subset_order_path(target) for target in experiment.targets),
    ]
    sources = [source_dir / destination.name for destination in destinations]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "cannot restore subset attempt; missing artifacts: " + ", ".join(missing)
        )

    temporary_paths: list[Path] = []
    try:
        for source, destination in zip(sources, destinations):
            temporary = destination.with_name(f".{destination.name}.restore-{os.getpid()}")
            shutil.copy2(source, temporary)
            temporary_paths.append(temporary)
        for temporary, destination in zip(temporary_paths, destinations):
            temporary.replace(destination)
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


MANIFEST_FIELDS = [
    "variant",
    "order_type",
    "kind",
    "target",
    "order_file",
    "parallel_file",
]


def _manifest_rows(experiment: Experiment) -> list[dict[str, str]]:
    return [
        {
            "variant": variant.name,
            "order_type": variant.order_type,
            "kind": variant.kind,
            "target": _target_cli(variant.target) if variant.target else "",
            "order_file": str(variant.order_path.relative_to(experiment.output_dir)),
            "parallel_file": str(
                variant.parallel_path.relative_to(experiment.output_dir)
            ),
        }
        for variant in experiment.order_variants()
    ]


def write_order_manifest(experiment: Experiment) -> None:
    with experiment.order_manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_manifest_rows(experiment))


def read_order_manifest(experiment: Experiment) -> list[OrderVariant]:
    with experiment.order_manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError("order manifest has an unexpected header")
        actual = list(reader)
    expected = _manifest_rows(experiment)
    if actual != expected:
        raise ValueError("order manifest does not match the current experiment")
    return experiment.order_variants()


def validate_orders(experiment: Experiment) -> str:
    serial = _validate_serial(experiment)
    backend = load_backend_preset(experiment.preset)
    expected = {config_key(config) for config in experiment.configs}
    expected_keep = retention_count(len(expected), FIXED_SUBSET_KEEP)
    selected_by_target: dict[str, set[str]] = {}
    if experiment.subset:
        for target in experiment.targets:
            subset_order = read_order(
                experiment.subset_order_path(target), backend.param_names
            )
            if {config_key(config) for config in subset_order} != expected:
                raise ValueError(
                    f"subset order {target.name} does not exactly cover the parameter grid"
                )
            selected_by_target[target.name] = {
                config_key(config) for config in subset_order[:expected_keep]
            }

    lines = ["GArena orders complete"]
    for order_type in experiment.orders:
        lines.append(f"[{order_type}]")
        full = read_order(experiment.full_order_path(order_type), backend.param_names)
        if {config_key(config) for config in full} != expected:
            raise ValueError(
                f"{order_type}-full does not exactly cover the parameter grid"
            )
        positions = {config_key(config): index for index, config in enumerate(full)}
        for target in experiment.targets:
            lines.append(
                _performance_line(
                    f"{order_type}-full/{target.name}", full, serial, target
                )
            )
            if not experiment.subset:
                continue
            filtered = read_order(
                experiment.filtered_order_path(order_type, target),
                backend.param_names,
            )
            if {
                config_key(config) for config in filtered
            } != selected_by_target[target.name]:
                raise ValueError(
                    f"{order_type}-subset-{target.name} does not use its fixed selection"
                )
            filtered_positions = [
                positions[config_key(config)] for config in filtered
            ]
            if filtered_positions != sorted(filtered_positions):
                raise ValueError(
                    f"{order_type}-subset-{target.name} does not preserve the full order"
                )
            lines.append(
                _performance_line(
                    f"{order_type}-subset/{target.name}",
                    filtered,
                    serial,
                    target,
                )
            )
    summary = "\n".join(lines) + "\n"
    experiment.order_summary_path.write_text(summary, encoding="utf-8")
    write_order_manifest(experiment)
    return summary


def validate_parallel_results(experiment: Experiment) -> str:
    serial = _validate_serial(experiment)
    backend = load_backend_preset(experiment.preset)
    lines = ["GArena parallel complete"]
    for variant in read_order_manifest(experiment):
        order = read_order(variant.order_path, backend.param_names)
        batches = _validate_parallel(
            experiment,
            order,
            serial,
            variant.parallel_path,
            experiment.targets if variant.target is None else [variant.target],
        )
        built_configs = min(len(order), batches * FIXED_BATCH_SIZE)
        lines.append(
            f"{variant.name}: order_configs={len(order)} "
            f"built_configs={built_configs} parallel_batches={batches}"
        )
    lines.append("parallel_metrics=serial_reuse")
    return "\n".join(lines) + "\n"


def _validate_stage_inputs(
    experiment: Experiment,
    stage: str,
    max_missed_targets: int = MAX_MISSED_GLOBAL_BEST_TARGETS,
) -> None:
    if max_missed_targets < 0:
        raise ValueError("--max-missed-targets must be non-negative")
    if stage == "serial":
        return
    _validate_serial(experiment)
    if stage == "subset":
        if not experiment.subset:
            raise ValueError("subset stage requires subset = true")
        return
    if stage == "order" and experiment.subset:
        _validate_subset_results(experiment)
        backend = load_backend_preset(experiment.preset)
        for target in experiment.targets:
            read_order(experiment.subset_order_path(target), backend.param_names)
        missed = missed_global_best_targets(experiment)
        if len(missed) > max_missed_targets:
            raise ValueError(
                "subset pruning gate failed: missed global-best configurations "
                f"for {len(missed)} targets ({','.join(t.name for t in missed)}); "
                "rerun subset benchmark before order"
            )
    if stage == "parallel":
        backend = load_backend_preset(experiment.preset)
        for variant in read_order_manifest(experiment):
            read_order(variant.order_path, backend.param_names)


def _prepare_stage_outputs(
    experiment: Experiment,
    stage: str,
    *,
    force: bool,
    dry_run: bool,
    reuse_subset_data: bool = False,
    resume: bool = False,
) -> None:
    if stage != "serial" and force:
        raise ValueError("--force is only used by the serial stage")
    if stage != "subset" and reuse_subset_data:
        raise ValueError("--reuse-subset-data is only used by the subset stage")
    if stage != "parallel" and resume:
        raise ValueError("--resume is only used by the parallel stage")
    if dry_run:
        return
    if stage == "serial":
        if experiment.output_dir.exists():
            if not force:
                raise FileExistsError(
                    f"output_dir already exists: {experiment.output_dir}; "
                    "use --force to replace it"
                )
            shutil.rmtree(experiment.output_dir)
        if experiment.log_path.exists() and not experiment.log_path.is_relative_to(
            experiment.output_dir
        ):
            if not force:
                raise FileExistsError(
                    f"log_path already exists: {experiment.log_path}; "
                    "use --force to replace it"
                )
            experiment.log_path.unlink()
        experiment.output_dir.mkdir(parents=True)
    elif stage == "subset":
        if not reuse_subset_data:
            if experiment.subset_dir.exists():
                shutil.rmtree(experiment.subset_dir)
            experiment.subset_dir.mkdir(parents=True)
        else:
            required = [
                experiment.subset_dir / "base.bin",
                experiment.subset_dir / "query.bin",
                experiment.subset_dir / "gt.bin",
            ]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "--reuse-subset-data requires existing fixed subset files: "
                    + ", ".join(missing)
                )
            for path in (
                experiment.subset_results_path,
                experiment.subset_curves_path,
                experiment.subset_dir / "summary.txt",
                experiment.subset_dir / "prescreening-times.csv",
                *(
                    experiment.subset_order_path(target)
                    for target in experiment.targets
                ),
            ):
                path.unlink(missing_ok=True)
    elif stage == "order":
        experiment.orders_dir.mkdir(parents=True, exist_ok=True)
        for path in experiment.orders_dir.glob("*.txt"):
            path.unlink()
        if experiment.order_manifest_path.exists():
            experiment.order_manifest_path.unlink()
        if experiment.order_summary_path.exists():
            experiment.order_summary_path.unlink()
    elif stage == "parallel":
        experiment.parallel_dir.mkdir(parents=True, exist_ok=True)
        if not resume:
            for path in experiment.parallel_dir.glob("*.csv"):
                path.unlink()
    experiment.log_path.parent.mkdir(parents=True, exist_ok=True)


def _finish_stage(experiment: Experiment, stage: str) -> str:
    if stage == "serial":
        serial = _validate_serial(experiment)
        return (
            "GArena serial complete\n"
            f"algorithm={experiment.algorithm}\n"
            f"serial_configs={len(serial.rows)}\n"
        )
    if stage == "subset":
        return finalize_subset(experiment)
    if stage == "order":
        return validate_orders(experiment)
    summary = validate_parallel_results(experiment)
    (experiment.output_dir / "summary.txt").write_text(summary, encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/run_e2e.py serial tools/experiments/sift1m-hnsw.toml
  python tools/tuning/run_e2e.py subset tools/experiments/sift1m-hnsw.toml
  python tools/tuning/run_e2e.py order tools/experiments/sift1m-hnsw.toml
  python tools/tuning/run_e2e.py parallel tools/experiments/sift1m-hnsw.toml
""",
    )
    parser.add_argument("stage", choices=STAGES, help="Stage to run")
    parser.add_argument("config", type=Path, help="Experiment configuration in TOML")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove and recreate the existing output directory for the serial stage",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate the configuration and print commands without running them")
    parser.add_argument(
        "--show-subset-output",
        action="store_true",
        help="Also print subset backend logs to stdout. By default, write them only to the log file.",
    )
    parser.add_argument(
        "--reuse-subset-data",
        action="store_true",
        help="Reuse base vectors, queries and ground truth when rerunning subset measurements",
    )
    parser.add_argument(
        "--max-missed-targets",
        type=_non_negative_int,
        default=MAX_MISSED_GLOBAL_BEST_TARGETS,
        help="Maximum targets for which subset selection may miss the global optimum during ordering",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the parallel stage using existing CSV files",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        experiment = load_experiment(args.config.resolve())
        validate_preflight(experiment)
        if not args.dry_run:
            _validate_stage_inputs(
                experiment,
                args.stage,
                max_missed_targets=args.max_missed_targets,
            )
        _prepare_stage_outputs(
            experiment,
            args.stage,
            force=args.force,
            dry_run=args.dry_run,
            reuse_subset_data=args.reuse_subset_data,
            resume=args.resume,
        )
        if args.dry_run:
            for label, command in build_commands(
                experiment,
                args.stage,
                reuse_subset_data=args.reuse_subset_data,
                resume=args.resume,
            ):
                print(f"[{label}] {shlex.join(command)}")
            return 0
        log = TerminalLog(experiment.log_path)
        try:
            log.line(
                f"\n[E2E] stage={args.stage} algorithm={experiment.algorithm} "
                f"configs={len(experiment.configs)} "
                f"orders={','.join(experiment.orders)} "
                f"subset={str(experiment.subset).lower()}"
            )
            for label, command in build_commands(
                experiment,
                args.stage,
                reuse_subset_data=args.reuse_subset_data,
                resume=args.resume,
            ):
                log.run(
                    label,
                    command,
                    dry_run=False,
                    mirror_output=args.stage != "subset" or args.show_subset_output,
                )
            summary = _finish_stage(experiment, args.stage)
            log.line("\n=== [VALIDATION] PASS ===")
            for line in summary.rstrip().splitlines():
                log.line(line)
            log.line(f"log={experiment.log_path}")
        finally:
            log.close()
    except (FileNotFoundError, OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
