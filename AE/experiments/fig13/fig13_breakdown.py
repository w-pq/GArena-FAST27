from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path


DIST, READ, WRITE, OTHER = "distance_calculation", "read_cache", "write_cache", "other"
PARTS = (DIST, READ, WRITE, OTHER)
QUEUE, LOCKS = "queue", "shared_cache"

RULES = (
    ("excluded", re.compile(r"perf_iterate_ctx|perf_event|__perf_|auditd_test_task")),
    (DIST, re.compile(r"fvec_L2sqr|fvec_inner_product|pairwise_L2sqr|fvec_L1|fvec_Linf|"
                      r"search_neighbors_to_add")),
    (WRITE, re.compile(r"RecordingDistanceComputer|try_emplace|unique_lock|pthread_rwlock_wrlock")),
    (READ, re.compile(r"CachedDistanceComputer|SharedCacheDistanceComputer|GlobalCacheDistanceComputer|"
                      r"raw_hash.*find|shared_lock|pthread_rwlock_rdlock")),
    ("contention", re.compile(r"pthread_rwlock_unlock|native_queued_spin_lock_slowpath|osq_lock|"
                              r"rwsem|futex|finish_task_switch|__rcu_read_(un)?lock|^schedule$|"
                              r"__schedule|_raw_spin_lock|__task_rq_lock|raw_spin_rq_lock|"
                              r"try_to_wake_up|wake_up_q|update_curr|dequeue_entity|enqueue_entity|"
                              r"pick_next_task|put_prev_task|set_next_entity|srso_alias_safe_ret|"
                              r"entry_SYSCALL_64|do_syscall_64|x64_sys_call|syscall_exit_to_user_mode|"
                              r"__audit_syscall")),
)


def _bucket(symbol: str) -> str:
    name = symbol.rsplit("]", 1)[-1].strip()
    if not name or name.startswith("0x"):
        return "excluded"
    for bucket, pattern in RULES:
        if pattern.search(name):
            return bucket
    return OTHER


def _samples(path: Path) -> Counter[str]:
    samples = Counter()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            weight = int(row["samples"])
            if weight <= 0:
                raise ValueError(f"Figure 13: invalid sample weight in {path}")
            samples[_bucket(row["symbol"])] += weight
    if min(samples[key] for key in (DIST, READ, WRITE)) <= 0:
        raise ValueError(f"Figure 13: missing distance, read or write samples in {path}")
    return samples


def _perf_weights(path: Path) -> Counter[str]:
    weights = Counter()
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r"^\s*[0-9.]+%\s+(\d+)\.(\d{2})%\s+(.+)", line)
        if not match:
            continue
        symbol = match[3].rsplit("]", 1)[-1].strip()
        if not symbol or symbol.startswith("0x"):
            continue
        weights[_bucket(symbol)] += 100 * int(match[1]) + int(match[2])
    if min(weights[k] for k in (DIST, READ, WRITE)) <= 0:
        raise ValueError(f"Figure 13: missing distance, read or write Self in {path}")
    return weights


def _fractions(samples: Counter[str], queue_read_fraction: float) -> dict[str, float]:
    weights = {key: samples[key] for key in PARTS}
    weights[READ] += samples["contention"] * queue_read_fraction
    weights[WRITE] += samples["contention"] * (1 - queue_read_fraction)
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def estimate_breakdown(
    profile: Path, wall: dict[str, float], counters: dict[str, tuple[int, int]],
    *, use_perf: bool = False,
) -> tuple[dict, dict]:
    if use_perf:
        samples = {m: _perf_weights(profile / f"perf-{m}.txt") for m in (QUEUE, LOCKS)}
        source = {
            "estimator": "perf-cycles-self-99hz-equal-other-v1",
            "self_percent_points": {
                m: {key: v / 100 for key, v in counts.items()} for m, counts in samples.items()
            },
        }
    else:
        samples = {m: _samples(profile / f"self-{m}.csv") for m in (QUEUE, LOCKS)}
        source = {"estimator": "gperftools-self-99hz-equal-other-v1", "self_samples": samples}
    queue = samples[QUEUE]
    read_fraction = queue[READ] / (queue[READ] + queue[WRITE])
    weights = {m: _fractions(s, read_fraction) for m, s in samples.items()}

    producer = int((profile / "producer-distances.txt").read_text())
    misses = {m: queries - hits for m, (queries, hits) in counters.items()}
    saved = misses[QUEUE] - misses[LOCKS]
    if producer <= 0 or producer <= saved:
        raise ValueError("Figure 13: invalid distance estimate from producer and consumer counts")

    ratio = (producer - saved) / producer
    q = {k: w * wall[QUEUE] for k, w in weights[QUEUE].items()}
    locked_distance = q[DIST] * ratio
    remaining = wall[LOCKS] - locked_distance
    if remaining <= 0:
        raise ValueError("Figure 13: estimated distance time exceeds the R/W-lock build")
    non_dist = sum(weights[LOCKS][key] for key in (READ, WRITE, OTHER))
    locked = {DIST: locked_distance}
    for key in (READ, WRITE, OTHER):
        locked[key] = remaining * weights[LOCKS][key] / non_dist

    q_plot = {k: round(v, 2) for k, v in q.items()}
    lock_plot = {k: round(v, 2) for k, v in locked.items()}
    subtotal = sum(lock_plot[k] for k in (DIST, READ, WRITE))
    if subtotal <= 0 or q_plot[OTHER] >= wall[LOCKS]:
        raise ValueError("Figure 13: cannot allocate the remaining lock time")
    scale = (wall[LOCKS] - q_plot[OTHER]) / subtotal
    for k in (DIST, READ, WRITE):
        lock_plot[k] = round(lock_plot[k] * scale, 2)
    lock_plot[OTHER] = q_plot[OTHER]
    parts = {QUEUE: q_plot, LOCKS: lock_plot}
    for method, values in parts.items():
        if any(not math.isfinite(v) or v < 0 for v in values.values()) or not math.isclose(
                sum(values.values()), wall[method], rel_tol=0, abs_tol=0.021):
            raise ValueError(f"Figure 13: inconsistent breakdown for {method}")

    return parts, {
        **source,
        "unprofiled_build_s": wall,
        "contention_read_fraction": read_fraction,
        "normalized_fractions": weights,
        "queue_producer_distances": producer,
        "consumer_cache_misses": misses,
        "consumer_distances_saved_with_locks": saved,
        "estimated_lock_to_queue_distance_ratio": ratio,
        "before_equal_other_s": {QUEUE: q, LOCKS: locked},
        "lock_rescale_factor": scale,
        "plot_s": parts,
        "queue_minus_locks_s": {k: round(q_plot[k] - lock_plot[k], 2) for k in PARTS},
    }
