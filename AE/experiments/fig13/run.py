import csv
import json
import math
from pathlib import Path

from AE.shared.runner.inputs import read
from AE.shared.runner.inputs import write as write_csv
from AE.shared.runner.measure import DEFAULT_BUILD_THREADS


def collect(run):
    if not run.dry:
        from .cpu_profile import check_support

        check_support()
    opts = ("--hit-ratio-interval", "0", "--packed-shared-cache", "--fig13-march")
    for ds in ("sift10m", "deep10m"):
        run.cache_modes(ds, "timing", "shared_cache,queue", *opts)
    run.cache_modes("sift10m", "profile", "queue,shared_cache", *opts, "--cpu-profile")
    if not run.dry:
        normalize_fig13(run.root, run.cache_threads)
        append_deep(run.root)


def append_deep(root):
    timing = root / "raw/timing"
    base = timing / "deep10m/faiss_hnsw"
    sift = json.loads((timing / "sift10m/faiss_hnsw/manifest.json").read_text())
    deep = json.loads((base / "manifest.json").read_text())
    settings = (
        "preset",
        "binary_sha256",
        "configs",
        "build_threads",
        "cache_capacity",
        "scheduler_window",
        "queue_scheduler",
        "worker_placement",
        "packed_shared_cache",
    )
    if (
        deep["dataset"] != "deep10m"
        or deep.get("sample_insertions")
        or deep.get("cpu_profile")
        or any(deep[k] != sift[k] for k in settings)
    ):
        raise ValueError("Figure 13 requires matching uninstrumented DEEP and SIFT passes")
    path = root / "data/contention_free.csv"
    rows = read(path)
    records = read(base / "cache-modes.csv")
    if sorted(r["method"] for r in records) != ["queue", "shared_cache"]:
        raise ValueError("Figure 13 requires both DEEP timings")
    for r in records:
        validate_measurement(r, True)
        label = "With R/W locks" if r["method"] == "shared_cache" else "Contention-free"
        rows.append(dict(dataset="DEEP-10M", strategy=label, tuning_time=r["build_s"]))
    write_csv(path, rows)


def validate_measurement(r, march):
    if march and r["method"] == "queue":
        expected = dict(
            produced_tasks=10_000_000,
            consumed_tasks=10_000_000,
            peak_scheduler_backlog=0,
            window_throttles=0,
        )
        if any(int(r.get(k, -1)) != v for k, v in expected.items()):
            raise ValueError("Figure 13: incomplete or windowed queue")
    hits, count = int(r["cache_hits"]), int(r["cache_queries"])
    duration = float(r["build_s"])
    if not (
        0 < hits <= count
        and math.isfinite(duration)
        and duration > 0
        and abs(float(r["cache_hit_ratio"]) - hits / count) <= 1e-6
    ):
        raise ValueError("Figure 13: invalid counters")
    return duration, hits, count


def normalize_fig13(root: Path, threads: int = DEFAULT_BUILD_THREADS) -> list[str]:
    from AE.experiments.fig13.cpu_profile import SETTINGS

    strategies = {"shared_cache": "With R/W locks", "queue": "Contention-free"}
    configs = [{"M": 32, "efConstruction": e} for e in (48, 40, 32)]
    methods = {}
    metadata = []
    counters = {}
    for phase in ("timing", "profile"):
        base = root / "raw" / phase / "sift10m/faiss_hnsw"
        meta = json.loads((base / "manifest.json").read_text())
        required = dict(
            dataset="sift10m",
            preset="faiss_hnsw",
            build_threads=threads,
            configs=configs,
            cache_capacity=20000,
            scheduler_window=100,
            packed_shared_cache=True,
        )
        march = "queue_scheduler" in meta or "worker_placement" in meta
        if march:
            required.update(
                queue_scheduler="consumer_first",
                scheduler_window=None,
                worker_placement="even_by_socket",
            )
        cpu = meta.get("cpu_profile")
        if phase == "timing" and (cpu or meta.get("sample_insertions")):
            raise ValueError("Figure 13: instrumented timing pass")
        if phase == "profile":
            if bool(cpu) == bool(meta.get("sample_insertions")):
                raise ValueError("Figure 13: select exactly one profile method")
            if cpu and cpu not in (
                SETTINGS,
                {"source": "gperftools", "hz": 99, "per_thread": True},
            ):
                raise ValueError("Figure 13: unexpected CPU profile settings")
        if any(meta.get(k) != v for k, v in required.items()) or not meta.get("binary_sha256"):
            raise ValueError(f"Figure 13: unexpected {phase} settings")
        metadata.append((meta["binary_sha256"], meta["data_path"], march))
        with (base / "cache-modes.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        if sorted(r["method"] for r in records) != sorted(strategies):
            raise ValueError(f"Figure 13: incomplete {phase} cache measurements")
        for r in records:
            duration, hits, count = validate_measurement(r, march)
            if phase == "timing":
                methods[r["method"]] = (duration, 100 * hits / count)
            else:
                counters[r["method"]] = (count, hits)
    if metadata[0] != metadata[1]:
        raise ValueError("Figure 13: different binaries, datasets or scheduling across passes")

    rows = []
    profile = root / "raw/profile/sift10m/faiss_hnsw"
    if cpu:
        from AE.experiments.fig13.fig13_breakdown import estimate_breakdown

        parts, details = estimate_breakdown(
            profile,
            {m: duration for m, (duration, _) in methods.items()},
            counters,
            use_perf=cpu == SETTINGS,
        )
        for method, label in strategies.items():
            seconds, ratio = methods[method]
            rows.append(
                dict(
                    dataset="SIFT-10M",
                    strategy=label,
                    tuning_time=seconds,
                    **parts[method],
                    hit_ratio=ratio,
                )
            )
        write_csv(root / "data/contention_free.csv", rows)
        (root / "data/breakdown.json").write_text(json.dumps(details, indent=2) + "\n")
        return ["contention_free.csv", "breakdown.json"]

    for method, label in strategies.items():
        seconds, ratio = methods[method]
        sample = json.loads((profile / f"insertions-{method}.json").read_text())
        elapsed = int(sample["total_ns"])
        parts = [int(sample[k]) for k in ("distance_ns", "read_ns", "write_ns")]
        if (
            sample["sample_modulus"] != 128
            or sample["tasks"] != 78_125 * len(configs)
            or min(parts) <= 0
            or sum(parts) > elapsed
        ):
            raise ValueError(f"Figure 13: invalid profile for {method}")
        distance, read, write = (seconds * t / elapsed for t in parts)
        rows.append(
            dict(
                dataset="SIFT-10M",
                strategy=label,
                tuning_time=seconds,
                distance_calculation=distance,
                read_cache=read,
                write_cache=write,
                other=seconds * (elapsed - sum(parts)) / elapsed,
                hit_ratio=ratio,
            )
        )
    write_csv(root / "data/contention_free.csv", rows)
    return ["contention_free.csv"]
