from __future__ import annotations

import math
import random
import shlex
import subprocess
import sys
from pathlib import Path

from garena.config import BackendConfig
from garena.formats import (
    DEFAULT_ORDER_TARGET,
    TargetSpec,
    read_order,
    read_serial_csv,
    write_order,
)
from garena.grid import Config, config_key, format_backend_configs


class OrderNotGenerated(RuntimeError):
    """A recoverable input mismatch for which no order should be written."""


def make_grid_order(grid: list[Config], param_names: list[str]) -> list[Config]:
    return sorted(grid, key=lambda config: tuple(float(config[name]) for name in param_names))


def make_random_order(grid: list[Config], seed: int) -> list[Config]:
    ordered = list(grid)
    random.Random(seed).shuffle(ordered)
    return ordered


def validate_order_configs(
    order_configs: list[Config],
    grid: list[Config],
    *,
    require_complete: bool = True,
) -> None:
    grid_keys = [config_key(config) for config in grid]
    order_keys = [config_key(config) for config in order_configs]
    missing = sorted(set(grid_keys) - set(order_keys)) if require_complete else []
    extra = sorted(set(order_keys) - set(grid_keys))
    duplicates = sorted(key for key in set(order_keys) if order_keys.count(key) > 1)
    if missing or extra or duplicates:
        raise ValueError(
            "order file does not match config grid: "
            f"missing={missing}, extra={extra}, duplicates={duplicates}"
        )
    if require_complete and len(order_keys) != len(grid_keys):
        raise ValueError(
            f"order file expected {len(grid_keys)} configs, got {len(order_keys)}"
        )


def make_bo_order_from_measurements(
    grid: list[Config],
    measurement_file: Path,
    backend_config: BackendConfig,
    bo_script: Path,
    bo_python: str,
    initial_samples: int,
    seed: int,
    *,
    target: TargetSpec = DEFAULT_ORDER_TARGET,
    init_strategy: str = "product",
) -> list[Config]:
    table = read_serial_csv(measurement_file)
    if table.param_names != backend_config.param_names:
        raise ValueError(
            "serial CSV parameter order does not match preset: "
            f"expected={backend_config.param_names}, actual={table.param_names}"
        )
    available = {item.column for item in table.targets}
    if target.column not in available:
        raise OrderNotGenerated(
            f"BO requires fixed target {target.column}; missing from {measurement_file}"
        )
    missing = [config_key(config) for config in grid if config_key(config) not in table.rows]
    if missing:
        raise OrderNotGenerated(
            "The BO grid does not match the serial CSV. "
            f"Expected {len(grid)} configurations, measured {len(table.rows)}. "
            f"Missing {len(missing)} configurations, including {missing[:5]}. "
            "Use the same --preset and --params as the serial run. "
            "No order generated. Existing files are unchanged."
        )
    raw_scores = [
        float(table.rows[config_key(config)]["targets"][target.column])
        for config in grid
    ]
    invalid = [
        config_key(config)
        for config, score in zip(grid, raw_scores)
        if not math.isfinite(score)
    ]
    if invalid:
        raise ValueError(
            "BO requires finite fixed-target scores; "
            f"invalid_count={len(invalid)}, examples={invalid[:5]}"
        )
    scores = raw_scores if target.objective == "qps" else [-score for score in raw_scores]

    command = [
        bo_python,
        str(bo_script),
        f"--configs={format_backend_configs(grid, backend_config.algorithm)}",
        f"--performances={','.join(format(score, '.17g') for score in scores)}",
        f"--recalls={','.join(format(target.recall, '.17g') for _ in scores)}",
        "--initial_samples",
        str(initial_samples),
        "--seed",
        str(seed),
        "--init-strategy",
        init_strategy,
    ]
    try:
        completed = subprocess.run(command, check=True, text=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        details = [
            f"BO order script failed with exit code {exc.returncode}",
            f"command: {shlex.join(command)}",
        ]
        if exc.stdout:
            details.append(f"stdout:\n{exc.stdout.rstrip()}")
        if exc.stderr:
            details.append(f"stderr:\n{exc.stderr.rstrip()}")
        raise RuntimeError("\n".join(details)) from exc
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")

    pair_to_config = {
        tuple(int(config[name]) for name in backend_config.param_names): config
        for config in grid
    }
    ordered: list[Config] = []
    for line_number, line in enumerate(completed.stdout.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 3:
            raise RuntimeError(f"invalid BO output line {line_number}: {line!r}")
        pair = (int(parts[1]), int(parts[2]))
        try:
            ordered.append(pair_to_config[pair])
        except KeyError as exc:
            raise RuntimeError(
                f"BO output line {line_number} references unknown config {pair}"
            ) from exc
    validate_order_configs(ordered, grid)
    return ordered


__all__ = [
    "make_bo_order_from_measurements",
    "make_grid_order",
    "make_random_order",
    "OrderNotGenerated",
    "read_order",
    "validate_order_configs",
    "write_order",
]
