from __future__ import annotations

import math
from typing import Any


def parse_tsv(stdout: str, param_names: list[str]) -> list[dict[str, Any]]:
    if len(param_names) != 2:
        raise ValueError(f"TSV protocol requires exactly two config parameters: {param_names}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(stdout.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        fields = line.split("\t")
        if fields[0] == "result":
            if len(fields) != 14:
                raise ValueError(
                    f"invalid result TSV at line {line_number}: expected 14 fields, "
                    f"got {len(fields)}"
                )
            rows.append(
                {
                    "type": "result",
                    "mode": fields[1],
                    "target_name": fields[2],
                    "recall_at": _tsv_int(fields[3], "recall_at", line_number),
                    "target_recall": _tsv_float(fields[4], "target_recall", line_number),
                    "config": {
                        param_names[0]: _tsv_number(fields[5], param_names[0], line_number),
                        param_names[1]: _tsv_number(fields[6], param_names[1], line_number),
                    },
                    "build_s": _tsv_optional_float(fields[7], "build_s", line_number),
                    "batch_build_s": _tsv_optional_float(
                        fields[8], "batch_build_s", line_number
                    ),
                    "eval_s": _tsv_optional_float(fields[9], "eval_s", line_number),
                    "recall": _tsv_optional_float(fields[10], "recall", line_number),
                    "qps": _tsv_optional_float(fields[11], "qps", line_number),
                    "query_batch_latency_ms": _tsv_optional_float(
                        fields[12], "query_batch_latency_ms", line_number
                    ),
                    "search_param": _tsv_optional_int(
                        fields[13], "search_param", line_number
                    ),
                }
            )
        elif fields[0] == "build_result":
            if len(fields) != 4:
                raise ValueError(
                    f"invalid build_result TSV at line {line_number}: "
                    f"expected 4 fields, got {len(fields)}"
                )
            rows.append(
                {
                    "type": "build_result",
                    "mode": "serial",
                    "config": {
                        param_names[0]: _tsv_number(
                            fields[1], param_names[0], line_number
                        ),
                        param_names[1]: _tsv_number(
                            fields[2], param_names[1], line_number
                        ),
                    },
                    "build_s": _tsv_float(fields[3], "build_s", line_number),
                }
            )
        elif fields[0] == "curve_point":
            if len(fields) != 12:
                raise ValueError(
                    f"invalid curve_point TSV at line {line_number}: expected 12 fields, "
                    f"got {len(fields)}"
                )
            anchor = _tsv_int(fields[11], "is_anchor", line_number)
            if anchor not in {0, 1}:
                raise ValueError(
                    f"is_anchor must be 0 or 1 in TSV line {line_number}"
                )
            rows.append(
                {
                    "type": "curve_point",
                    "mode": fields[1],
                    "target_name": fields[2],
                    "recall_at": _tsv_int(fields[3], "recall_at", line_number),
                    "target_recall": _tsv_float(
                        fields[4], "target_recall", line_number
                    ),
                    "config": {
                        param_names[0]: _tsv_number(
                            fields[5], param_names[0], line_number
                        ),
                        param_names[1]: _tsv_number(
                            fields[6], param_names[1], line_number
                        ),
                    },
                    "search_param": _tsv_int(
                        fields[7], "search_param", line_number
                    ),
                    "recall": _tsv_float(fields[8], "recall", line_number),
                    "qps": _tsv_optional_float(fields[9], "qps", line_number),
                    "query_batch_latency_ms": _tsv_optional_float(
                        fields[10], "query_batch_latency_ms", line_number
                    ),
                    "is_anchor": bool(anchor),
                }
            )
        elif fields[0] == "batch_summary":
            if len(fields) not in {5, 7, 14, 17}:
                raise ValueError(
                    f"invalid batch_summary TSV at line {line_number}: "
                    f"expected 5, 7, 14, or 17 fields, got {len(fields)}"
                )
            build_s = _tsv_float(fields[1], "build_s", line_number)
            if len(fields) == 7:
                pq_prepare_s = _tsv_float(fields[2], "pq_prepare_s", line_number)
                graph_build_s = _tsv_float(fields[3], "graph_build_s", line_number)
                cache_offset = 4
            else:
                pq_prepare_s = 0.0
                graph_build_s = build_s
                cache_offset = 2
            summary = {
                "type": "batch_summary",
                "build_s": build_s,
                "pq_prepare_s": pq_prepare_s,
                "graph_build_s": graph_build_s,
                "split_build_timing": len(fields) == 7,
                "cache_hit_ratio": _tsv_float(
                    fields[cache_offset], "cache_hit_ratio", line_number
                ),
                "cache_hits": _tsv_int(
                    fields[cache_offset + 1], "cache_hits", line_number
                ),
                "cache_queries": _tsv_int(
                    fields[cache_offset + 2], "cache_queries", line_number
                ),
                "peak_scheduler_backlog": 0,
                "produced_tasks": 0,
                "consumed_tasks": 0,
                "window_throttles": 0,
                "empty_polls": 0,
                "worker_idle_time_ms": 0.0,
                "barrier_wait_time_ms": 0.0,
                "peak_cache_count": 0,
                "peak_cache_entries": 0,
                "distance_compute_time_ms": 0.0,
                "cache_read_time_ms": 0.0,
                "cache_write_time_ms": 0.0,
            }
            if len(fields) in {14, 17}:
                summary.update(
                    {
                        "peak_scheduler_backlog": _tsv_int(
                            fields[5], "peak_scheduler_backlog", line_number
                        ),
                        "produced_tasks": _tsv_int(
                            fields[6], "produced_tasks", line_number
                        ),
                        "consumed_tasks": _tsv_int(
                            fields[7], "consumed_tasks", line_number
                        ),
                        "window_throttles": _tsv_int(
                            fields[8], "window_throttles", line_number
                        ),
                        "empty_polls": _tsv_int(
                            fields[9], "empty_polls", line_number
                        ),
                        "worker_idle_time_ms": _tsv_float(
                            fields[10], "worker_idle_time_ms", line_number
                        ),
                        "barrier_wait_time_ms": _tsv_float(
                            fields[11], "barrier_wait_time_ms", line_number
                        ),
                        "peak_cache_count": _tsv_int(
                            fields[12], "peak_cache_count", line_number
                        ),
                        "peak_cache_entries": _tsv_int(
                            fields[13], "peak_cache_entries", line_number
                        ),
                    }
                )
                if len(fields) == 17:
                    summary.update(
                        {
                            "distance_compute_time_ms": _tsv_float(
                                fields[14], "distance_compute_time_ms", line_number
                            ),
                            "cache_read_time_ms": _tsv_float(
                                fields[15], "cache_read_time_ms", line_number
                            ),
                            "cache_write_time_ms": _tsv_float(
                                fields[16], "cache_write_time_ms", line_number
                            ),
                        }
                    )
            rows.append(summary)
        else:
            raise ValueError(
                f"unknown TSV record type at line {line_number}: {fields[0]!r}"
            )
    return rows


def normalize_result_row(row: dict[str, Any]) -> dict[str, Any]:
    return row


def _tsv_float(value: str, name: str, line_number: int) -> float:
    if value == "":
        raise ValueError(f"missing {name} in TSV line {line_number}")
    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f"invalid {name} in TSV line {line_number}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite {name} in TSV line {line_number}")
    return result


def _tsv_optional_float(value: str, name: str, line_number: int) -> float | None:
    return None if value == "" else _tsv_float(value, name, line_number)


def _tsv_int(value: str, name: str, line_number: int) -> int:
    number = _tsv_float(value, name, line_number)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer in TSV line {line_number}")
    return int(number)


def _tsv_optional_int(value: str, name: str, line_number: int) -> int | None:
    return None if value == "" else _tsv_int(value, name, line_number)


def _tsv_number(value: str, name: str, line_number: int) -> int | float:
    number = _tsv_float(value, name, line_number)
    return int(number) if number.is_integer() else number


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(converted):
        return None
    return converted


def objective_direction(objective: str) -> str:
    if objective == "qps":
        return "max"
    if objective == "latency":
        return "min"
    raise ValueError(f"unsupported objective: {objective}")


def objective_value(row: dict[str, Any], objective: str) -> float | None:
    if objective == "qps":
        return _finite_float(row.get("qps")) or 0.0
    if objective == "latency":
        latency = _finite_float(row.get("query_batch_latency_ms"))
        if latency is None:
            latency = _finite_float(row.get("query_latency_ms"))
        if latency is not None and latency > 0.0:
            return latency
        return None
    raise ValueError(f"unsupported objective: {objective}")


def objective_score(row: dict[str, Any], objective: str) -> float:
    value = objective_value(row, objective)
    if value is None:
        return -math.inf
    if objective == "qps":
        return value
    if objective == "latency":
        return -value
    raise ValueError(f"unsupported objective: {objective}")


def objective_summary(row: dict[str, Any] | None, objective: str) -> dict[str, Any]:
    if row is None:
        return {
            "objective_value": None,
            "qps": None,
            "query_latency_ms": None,
        }
    return {
        "objective_value": objective_value(row, objective),
        "qps": _finite_float(row.get("qps")),
        "query_latency_ms": objective_value(row, "latency"),
    }


def result_score(row: dict[str, Any], target_recall: float, objective: str = "qps") -> float:
    recall = float(row.get("recall", 0.0))
    if recall < target_recall:
        return -math.inf
    return objective_score(row, objective)


def best_result(
    rows: list[dict[str, Any]],
    target_recall: float,
    objective: str = "qps",
) -> dict[str, Any] | None:
    valid = [
        normalize_result_row(r)
        for r in rows
        if r.get("type") == "result" and float(r.get("recall", 0.0)) >= target_recall
    ]
    valid = [r for r in valid if math.isfinite(objective_score(r, objective))]
    if not valid:
        return None
    return max(valid, key=lambda r: result_score(r, target_recall, objective))
