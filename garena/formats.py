from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, TextIO

from garena.grid import Config, config_key


@dataclass(frozen=True)
class TargetSpec:
    objective: str
    result_k: int
    gt_k: int
    recall: float

    def __post_init__(self) -> None:
        if self.objective not in {"qps", "latency"}:
            raise ValueError(f"unsupported target objective: {self.objective!r}")
        if self.result_k <= 0:
            raise ValueError("target result_k must be positive")
        if self.gt_k < self.result_k:
            raise ValueError("target must satisfy result_k <= gt_k")
        if not 0.0 < self.recall <= 1.0:
            raise ValueError("target recall must be in (0, 1]")

    @property
    def name(self) -> str:
        return (
            f"{self.objective}_{self.result_k}_{self.gt_k}_"
            f"{format_number(self.recall)}"
        )

    @property
    def column(self) -> str:
        unit = "kqps" if self.objective == "qps" else "ms"
        return (
            f"{self.objective}@{self.result_k}@{self.gt_k}@"
            f"{format_number(self.recall)}[{unit}]"
        )


DEFAULT_ORDER_TARGET = TargetSpec("qps", 100, 1000, 0.9)


def format_number(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid numeric parameters")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"numeric value must be finite: {value!r}")
    return f"{number:g}"


def parse_targets(raw: str | None) -> list[TargetSpec]:
    if raw is None or not raw.strip():
        return [DEFAULT_ORDER_TARGET]
    targets: list[TargetSpec] = []
    seen: set[str] = set()
    for item in raw.split(","):
        parts = [part.strip() for part in item.split(":")]
        if len(parts) not in {3, 4} or any(not part for part in parts):
            raise ValueError(
                "targets must use OBJECTIVE:RESULT_K:GT_K:RECALL (or legacy "
                "OBJECTIVE:K:RECALL) comma-separated format; "
                f"bad target: {item!r}"
            )
        try:
            objective = parts[0].lower()
            if len(parts) == 3:
                result_k = gt_k = int(parts[1])
                recall = float(parts[2])
            else:
                result_k, gt_k = int(parts[1]), int(parts[2])
                recall = float(parts[3])
            target = TargetSpec(objective, result_k, gt_k, recall)
        except ValueError as exc:
            raise ValueError(f"invalid target {item!r}: {exc}") from exc
        if target.column in seen:
            raise ValueError(f"duplicate target: {item!r}")
        seen.add(target.column)
        targets.append(target)
    return targets


def parse_single_target(raw: str | None) -> TargetSpec:
    targets = parse_targets(raw)
    if len(targets) != 1:
        raise ValueError("exactly one target is required")
    return targets[0]


def parse_params(raw: str | None, param_names: list[str]) -> dict[str, list[int]] | None:
    if raw is None:
        return None
    parsed: dict[str, list[int]] = {}
    for item in raw.split(";"):
        name, sep, values_raw = item.partition("=")
        name = name.strip()
        if not sep or not name or not values_raw.strip():
            raise ValueError(
                "params must use NAME=v1,v2;NAME=v1,v2 format; "
                f"bad entry: {item!r}"
            )
        if name in parsed:
            raise ValueError(f"duplicate parameter: {name}")
        values: list[int] = []
        for token in values_raw.split(","):
            token = token.strip()
            if not token:
                raise ValueError(f"parameter {name!r} contains an empty value")
            values.extend(_parse_param_values(name, token))
        if len(values) != len(set(values)):
            raise ValueError(f"parameter {name!r} expands to duplicate values")
        parsed[name] = values
    if list(parsed) != param_names:
        raise ValueError(
            f"parameters must be provided in order {param_names}; got {list(parsed)}"
        )
    return parsed


def _parse_param_values(name: str, token: str) -> list[int]:
    parts = token.split(":")
    if len(parts) not in {1, 3}:
        raise ValueError(
            f"parameter {name!r} value {token!r} must be an integer or START:END:STEP"
        )
    try:
        numbers = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(
            f"parameter {name!r} has non-integer value {token!r}"
        ) from exc
    if any(number <= 0 for number in numbers):
        raise ValueError(f"parameter {name!r} must contain positive integers: {token!r}")
    if len(numbers) == 1:
        return numbers
    start, end, step = numbers
    if abs(end - start) % step != 0:
        raise ValueError(
            f"parameter {name!r} range end must be reachable by step: {token!r}"
        )
    if start <= end:
        return list(range(start, end + 1, step))
    return list(range(start, end - 1, -step))


def format_config(config: Config, param_names: list[str]) -> str:
    _validate_config_names(config, param_names)
    return ",".join(f"{name}={format_number(config[name])}" for name in param_names)


def format_config_values(config: Config, param_names: list[str]) -> str:
    _validate_config_names(config, param_names)
    return ",".join(format_number(config[name]) for name in param_names)


def parse_config(raw: str, param_names: list[str]) -> Config:
    config: Config = {}
    for item in raw.split(","):
        name, sep, value_raw = item.partition("=")
        name = name.strip()
        value_raw = value_raw.strip()
        if not sep or not name or not value_raw:
            raise ValueError(f"invalid config entry: {item!r}")
        if name in config:
            raise ValueError(f"duplicate config parameter: {name}")
        try:
            value = float(value_raw)
        except ValueError as exc:
            raise ValueError(f"config parameter {name!r} is not numeric") from exc
        if not math.isfinite(value):
            raise ValueError(f"config parameter {name!r} must be finite")
        if not value.is_integer() or value <= 0:
            raise ValueError(f"config parameter {name!r} must be a positive integer")
        config[name] = int(value)
    _validate_config_names(config, param_names)
    return config


def parse_config_values(raw: str, param_names: list[str]) -> Config:
    values = [value.strip() for value in raw.split(",")]
    if len(values) != len(param_names):
        raise ValueError(
            f"config value count mismatch: expected {len(param_names)}, got {len(values)}"
        )
    return parse_config(
        ",".join(f"{name}={value}" for name, value in zip(param_names, values)),
        param_names,
    )


def write_order(path: Path, configs: Iterable[Config], param_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [format_config(config, param_names) for config in configs]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def read_order(path: Path, param_names: list[str]) -> list[Config]:
    configs: list[Config] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            config = parse_config(line, param_names)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        key = config_key(config)
        if key in seen:
            raise ValueError(f"{path}:{line_number}: duplicate config {line!r}")
        seen.add(key)
        configs.append(config)
    if not configs:
        raise ValueError(f"order file contains no configs: {path}")
    return configs


@dataclass(frozen=True)
class SerialTable:
    param_names: list[str]
    targets: list[TargetSpec]
    rows: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class CurveTable:
    param_names: list[str]
    rows: list[dict[str, Any]]


_TARGET_COLUMN_RE = re.compile(
    r"^(qps|latency)@([1-9][0-9]*)@(?:([1-9][0-9]*)@)?([^[]+)\[(kqps|ms)\]$"
)


def target_from_column(column: str) -> TargetSpec:
    match = _TARGET_COLUMN_RE.fullmatch(column)
    if match is None:
        raise ValueError(f"invalid target column: {column!r}")
    objective, result_k, gt_k, recall, unit = match.groups()
    expected_unit = "kqps" if objective == "qps" else "ms"
    if unit != expected_unit:
        raise ValueError(
            f"target column {column!r} uses unit {unit!r}; expected {expected_unit!r}"
        )
    # Three-segment columns were emitted before GT scope was explicit.
    parsed_result_k = int(result_k)
    return TargetSpec(
        objective,
        parsed_result_k,
        int(gt_k) if gt_k is not None else parsed_result_k,
        float(recall),
    )


def write_serial_csv(
    stream: TextIO,
    *,
    param_names: list[str],
    targets: list[TargetSpec],
    rows: Iterable[dict[str, Any]],
) -> None:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow([_config_header(param_names), "build_time_s", *(t.column for t in targets)])
    for row in rows:
        values: list[Any] = [
            format_config_values(row["config"], param_names),
            _csv_number(row["build_s"]),
        ]
        target_values = row["targets"]
        for target in targets:
            raw_value = target_values[target.column]
            if target.objective == "qps":
                raw_value = float(raw_value) / 1000.0
            values.append(_csv_number(raw_value))
        writer.writerow(values)


def read_serial_csv(path: Path) -> SerialTable:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) < 2:
            raise ValueError(f"serial CSV has no valid header: {path}")
        param_names = _parse_config_header(reader.fieldnames[0], "config")
        if reader.fieldnames[1] != "build_time_s":
            raise ValueError("serial CSV second column must be 'build_time_s'")
        target_columns = reader.fieldnames[2:]
        targets = [target_from_column(column) for column in target_columns]
        rows: dict[str, dict[str, Any]] = {}
        for line_number, raw in enumerate(reader, 2):
            try:
                config_text = raw[reader.fieldnames[0]]
                config = (
                    parse_config(config_text, param_names)
                    if "=" in config_text
                    else parse_config_values(config_text, param_names)
                )
                build_s = _required_float(raw["build_time_s"], "build_time_s")
                values = {
                    target.column: _required_float(raw[source_column], source_column)
                    for target, source_column in zip(targets, target_columns)
                }
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            key = config_key(config)
            if key in rows:
                raise ValueError(f"{path}:{line_number}: duplicate config {key}")
            rows[key] = {"config": config, "build_s": build_s, "targets": values}
    if not rows:
        raise ValueError(f"serial CSV contains no data rows: {path}")
    return SerialTable(param_names, targets, rows)


def write_curve_csv(
    stream: TextIO,
    *,
    param_names: list[str],
    rows: Iterable[dict[str, Any]],
) -> None:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            _config_header(param_names),
            "target",
            "search_param",
            "recall",
            "performance",
            "is_anchor",
        ]
    )
    for row in rows:
        performance = (
            row.get("qps")
            if row.get("qps") is not None
            else row.get("query_batch_latency_ms")
        )
        writer.writerow(
            [
                format_config_values(row["config"], param_names),
                row["target_name"],
                _csv_number(row["search_param"]),
                _csv_number(row["recall"]),
                _csv_number(performance),
                "1" if row.get("is_anchor") else "0",
            ]
        )


def read_curve_csv(path: Path) -> CurveTable:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        expected_tail = [
            "target",
            "search_param",
            "recall",
            "performance",
            "is_anchor",
        ]
        if reader.fieldnames is None or len(reader.fieldnames) != 6:
            raise ValueError(f"curve CSV has no valid header: {path}")
        param_names = _parse_config_header(reader.fieldnames[0], "config")
        if reader.fieldnames[1:] != expected_tail:
            raise ValueError(
                f"curve CSV columns must be {expected_tail}; got {reader.fieldnames[1:]}"
            )
        rows: list[dict[str, Any]] = []
        seen: set[tuple[str, str, int]] = set()
        anchors: set[tuple[str, str]] = set()
        for line_number, raw in enumerate(reader, 2):
            try:
                config_text = raw[reader.fieldnames[0]]
                config = (
                    parse_config(config_text, param_names)
                    if "=" in config_text
                    else parse_config_values(config_text, param_names)
                )
                target_name = raw["target"].strip()
                if not target_name:
                    raise ValueError("target must not be empty")
                search_value = _required_float(raw["search_param"], "search_param")
                if not search_value.is_integer() or search_value <= 0:
                    raise ValueError("search_param must be a positive integer")
                search_param = int(search_value)
                recall = _required_float(raw["recall"], "recall")
                performance = _required_float(raw["performance"], "performance")
                if not 0.0 <= recall <= 1.0:
                    raise ValueError("recall must be in [0,1]")
                if performance <= 0.0:
                    raise ValueError("performance must be positive")
                anchor_raw = raw["is_anchor"]
                if anchor_raw not in {"0", "1"}:
                    raise ValueError("is_anchor must be 0 or 1")
                is_anchor = anchor_raw == "1"
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            key = (config_key(config), target_name, search_param)
            if key in seen:
                raise ValueError(f"{path}:{line_number}: duplicate curve point {key}")
            seen.add(key)
            anchor_key = (key[0], target_name)
            if is_anchor and anchor_key in anchors:
                raise ValueError(f"{path}:{line_number}: duplicate anchor {anchor_key}")
            if is_anchor:
                anchors.add(anchor_key)
            rows.append(
                {
                    "config": config,
                    "target_name": target_name,
                    "search_param": search_param,
                    "recall": recall,
                    "performance": performance,
                    "is_anchor": is_anchor,
                }
            )
    if not rows:
        raise ValueError(f"curve CSV contains no data rows: {path}")
    return CurveTable(param_names, rows)


def write_parallel_csv(
    stream: TextIO,
    *,
    param_names: list[str],
    targets: list[TargetSpec],
    rows: Iterable[dict[str, Any]],
) -> None:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [_config_header(param_names, prefix="batch_configs"), "parallel_build_time_s", *(t.column for t in targets)]
    )
    for row in rows:
        configs = "|".join(format_config_values(c, param_names) for c in row["configs"])
        writer.writerow(
            [
                configs,
                _csv_number(row["build_s"]),
                *(_csv_number(row["targets"][target.column]) for target in targets),
            ]
        )


def _config_header(param_names: list[str], prefix: str = "config") -> str:
    return f"{prefix}[{','.join(param_names)}]"


def _parse_config_header(value: str, prefix: str) -> list[str]:
    marker = f"{prefix}["
    if not value.startswith(marker) or not value.endswith("]"):
        raise ValueError(f"invalid {prefix} header: {value!r}")
    names = [name.strip() for name in value[len(marker) : -1].split(",")]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"invalid parameter names in header: {value!r}")
    return names


def _validate_config_names(config: Config, param_names: list[str]) -> None:
    if set(config) != set(param_names):
        missing = sorted(set(param_names) - set(config))
        extra = sorted(set(config) - set(param_names))
        raise ValueError(f"config parameters mismatch: missing={missing}, extra={extra}")


def _required_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _csv_number(value: Any) -> str:
    return format_number(_required_float(value, "CSV value"))
