from __future__ import annotations

import math
from dataclasses import dataclass

from garena.formats import CurveTable, SerialTable, TargetSpec
from garena.grid import Config, config_key


DEFAULT_PERFORMANCE_WEIGHT = 0.5
RECALL_EPSILON = 1e-10


@dataclass(frozen=True)
class SubsetObservation:
    config: Config
    performance: float
    actual_recall: float
    anchor_search_param: int
    curve: list[tuple[int, float]]


@dataclass(frozen=True)
class SubsetScore:
    config: Config
    reachable: bool
    anchor_search_param: int
    actual_recall: float
    recall_surplus: float
    performance: float
    gradient: float | None
    normalized_performance: float
    normalized_gradient: float
    normalized_recall_surplus: float
    composite_score: float


def retention_count(size: int, ratio: float) -> int:
    if not 0 < ratio <= 1:
        raise ValueError("Retention ratio must be in (0,1]")
    return max(1, int(size * ratio)) if size else 0


def recall_gradient(curve: list[tuple[int, float]], target: float) -> float | None:
    points = sorted(curve)
    effort = gain = 0.0
    for (x, a), (y, b) in zip(points, points[1:]):
        delta = abs(b - a)
        if delta < 1e-5:
            continue
        weight = 1 / (1 + 10 * abs(a - target))
        effort += weight * abs(y - x)
        gain += weight * delta
    return effort / gain if gain else None


def rank_observations(
    observations: list[SubsetObservation],
    target: TargetSpec,
    performance_weight: float = DEFAULT_PERFORMANCE_WEIGHT,
) -> list[SubsetScore]:
    alpha = performance_weight
    if not 0 <= alpha <= 1:
        raise ValueError("performance_weight must be in [0,1]")
    if not observations:
        return []
    widths = [float(x.config.get("efConstruction", x.config.get("L", 1))) for x in observations]
    max_width = max(widths)
    if not all(math.isfinite(w) and w > 0 for w in widths):
        raise ValueError("Construction search widths must be positive and finite")
    costs, gradients = [], []
    for x in observations:
        valid = (
            x.actual_recall + RECALL_EPSILON >= target.recall
            and math.isfinite(x.performance) and x.performance > 0
        )
        cost = 1 / x.performance if valid and target.objective == "qps" else x.performance
        costs.append(cost if valid else None)
        gradients.append(recall_gradient(x.curve, target.recall) if valid else None)
    max_cost = max((v for v in costs if v is not None), default=1)
    values = [g for g in gradients if g is not None]
    mean = math.fsum(values) / len(values) if values else 0
    scores = []
    for x, width, cost, gradient in zip(observations, widths, costs, gradients):
        sp = pp = surplus = score = 0.0
        if cost is not None:
            sp = 1 - cost / max_cost
            if gradient is not None:
                pp = 1 / (1 + gradient / mean) if mean else 1.0
            if target.recall < 1:
                surplus = min(1.0, max(0.0, (x.actual_recall - target.recall) / (1 - target.recall)))
            if alpha == 0:
                score = pp
            elif alpha == 1 or gradient is None:
                score = sp
            else:
                bias = math.sqrt(width / max_width * surplus)
                score = (2 * (alpha * sp + (1 - alpha) * pp) + bias) / 3
        scores.append(SubsetScore(
            config=x.config, reachable=cost is not None, anchor_search_param=x.anchor_search_param,
            actual_recall=x.actual_recall, recall_surplus=surplus, performance=x.performance,
            gradient=gradient, normalized_performance=sp, normalized_gradient=pp,
            normalized_recall_surplus=surplus, composite_score=score,
        ))
    return sorted(scores, key=lambda x: (not x.reachable, -x.composite_score))


def rank_subset_configs(
    serial: SerialTable,
    curves: CurveTable,
    configs: list[Config],
    target: TargetSpec,
    *,
    performance_weight: float = DEFAULT_PERFORMANCE_WEIGHT,
) -> list[SubsetScore]:
    if curves.param_names != serial.param_names:
        raise ValueError("curve CSV parameter names do not match subset serial CSV")
    if target.column not in {item.column for item in serial.targets}:
        raise ValueError(f"subset serial CSV is missing {target.column}")
    grouped: dict[str, list[dict]] = {}
    for point in curves.rows:
        if point["target_name"] == target.name:
            grouped.setdefault(config_key(point["config"]), []).append(point)
    observations = []
    for config in configs:
        key = config_key(config)
        points = grouped.get(key, [])
        anchors = [point for point in points if point["is_anchor"]]
        if len(anchors) != 1:
            raise ValueError(f"curve data requires exactly one anchor for {key}/{target.name}")
        anchor = anchors[0]
        observations.append(SubsetObservation(
            config=config, performance=float(serial.rows[key]["targets"][target.column]),
            actual_recall=float(anchor["recall"]), anchor_search_param=int(anchor["search_param"]),
            curve=[(int(p["search_param"]), float(p["recall"])) for p in points],
        ))
    return rank_observations(observations, target, performance_weight)
