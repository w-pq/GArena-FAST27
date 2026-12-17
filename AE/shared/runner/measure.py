import csv
import json
import math
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from garena.binio import inspect_vector_file
from garena.config import load_backend_preset
from garena.datasets import load_dataset
from garena.results import parse_tsv
from garena.runner import BackendRunner, DatasetArgs, RunOptions

from .inputs import DATA, DATASETS, GRID, RECALLS, config, read, target

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUILD_THREADS = 128
SEARCH_TIMES = DATA / "search_times.csv"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def append(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def duration(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid measurement {value}")
    return value


def search_times(path=SEARCH_TIMES):
    times = {}
    for row in read(path):
        key = row["dataset"], target(row)
        if key in times or int(row["build_threads"]) != 128:
            raise ValueError(f"Unexpected search timing for {key}")
        times[key] = {
            False: duration(row["cache_time_s"]),
            True: duration(row["cache_pruning_time_s"]),
        }
    if set(times) != {("sift10m", (100, r, "QPS")) for r in RECALLS}:
        raise ValueError("Expected SIFT search times for all three recall targets")
    if len({pair[False] for pair in times.values()}) != 1:
        raise ValueError("Inconsistent unpruned search time")
    return times


def serial_times(path, threads=DEFAULT_BUILD_THREADS):
    values = {ds: {} for ds in DATASETS}
    for row in read(path):
        ds, k = row["dataset"], config(row)
        if ds not in DATASETS or k in values[ds] or int(row["build_threads"]) != threads:
            raise ValueError(f"Unexpected serial timing for {ds} {k}")
        values[ds][k] = duration(row["build_s"])
    if any(set(times) != set(GRID) for times in values.values()):
        raise ValueError("Expected both complete 225-configuration serial grids")
    return values


def read_trace(folder, threads=DEFAULT_BUILD_THREADS, *, origin="table01", serial_only=False):
    label = {"table01": "Table 1", "fig10": "Figure 10"}[origin]
    shared = {}
    for line in (folder / "raw/measurements.jsonl").read_text().splitlines():
        r = json.loads(line)
        if serial_only:
            if r["window"] is not None:
                continue
        elif r["dataset"] != "sift10m":
            continue
        group = tuple(map(tuple, r["configs"]))
        key = (r["dataset"], r["threads"], r["window"], group)
        if key in shared or key[1] != threads or key[2] not in (None, 100):
            raise ValueError(f"Inconsistent {label} trace")
        if r["window"] is None:
            value = [duration(sec) for sec in r["seconds"]]
            if list(group) != GRID or len(value) != len(group):
                raise ValueError(f"Incomplete {label} serial grid")
        else:
            value = duration(r["seconds"])
        shared[key] = value
    if serial_only and {key[0] for key in shared} != set(DATASETS):
        raise ValueError("Missing Table 1 serial grid")
    return shared


class Run:
    def __init__(
        self, root, inputs, registry, shared, serial_override=None, dry=False,
        table01_threads=DEFAULT_BUILD_THREADS, fig12_threads=DEFAULT_BUILD_THREADS,
        fig13_threads=DEFAULT_BUILD_THREADS,
    ):
        self.root = root
        self.asset = root.name
        self.raw, self.logs, self.data = (root / k for k in ("raw", "logs", "data"))
        for folder in (self.raw, self.logs, self.data):
            folder.mkdir(parents=True)
        self.inputs, self.registry = inputs, registry
        self.backend = BackendRunner(ROOT, load_backend_preset("faiss_hnsw"))
        self.dry = dry
        self.table01_threads = table01_threads
        self.cache_threads = fig12_threads if self.asset == "fig12" else fig13_threads
        self.override = serial_override
        self.shared = shared.copy()
        self.command_prefix = []
        self.search_times = None
        self.count = 0
        self.peak = 0
        self.datasets = {}
        self.replay_only = False
        (self.root / "commands.txt").touch()

    def dataset(self, ds):
        if ds not in self.datasets:
            record = load_dataset(self.registry, ds)
            if not self.dry:
                info = inspect_vector_file(record.data_path, record.data_type)
                dim, kind = {"sift10m": (128, "uint8"), "deep10m": (96, "float")}[ds]
                if (info.npts, info.dim, info.data_type) != (10_000_000, dim, kind):
                    raise ValueError(f"Unexpected vector file for {ds}: {info}")
            self.datasets[ds] = DatasetArgs(record.data_path, data_type=record.data_type)
        return self.datasets[ds]

    def execute(self, command, label, threads):
        self.count += 1
        stem = f"{self.count:03}-{label}"
        with (self.root / "commands.txt").open("a") as stream:
            stream.write(shlex.join(command) + "\n")
        if self.dry:
            return None, None
        print(f"  {stem}", flush=True)
        rss = self.logs / (stem + ".rss")
        output = self.raw / (stem + ".tsv")
        event = dict(step=stem, started=now())
        append(self.logs / "events.jsonl", event)
        start = time.monotonic()
        with output.open("w") as out, (self.logs / (stem + ".log")).open("w") as log:
            result = subprocess.run(
                ["/usr/bin/time", "-q", "-f", "%M", "-o", str(rss), *command],
                cwd=ROOT,
                stdout=out,
                stderr=log,
            )
        elapsed = time.monotonic() - start
        peak = int(rss.read_text().strip())
        rss.unlink()
        self.peak = max(self.peak, peak)
        record = dict(
            **event,
            finished=now(),
            wall_s=elapsed,
            threads=threads,
            peak_rss_kib=peak,
            exit_code=result.returncode,
            free_bytes=shutil.disk_usage(self.root).free,
            log=f"logs/{stem}.log",
        )
        append(self.logs / "events.jsonl", record)
        record["build_s"] = ""
        try:
            if not result.returncode:
                if "--output-dir" in command:
                    base = Path(command[command.index("--output-dir") + 1])
                    values = read(base / "cache-modes.csv")
                else:
                    values = parse_tsv(output.read_text(), self.backend.config.param_names)
                record["build_s"] = sum(float(r["build_s"]) for r in values if "build_s" in r)
        finally:
            with (self.root / "resources.csv").open("a") as stream:
                writer = csv.DictWriter(stream, list(record))
                if not stream.tell():
                    writer.writeheader()
                writer.writerow(record)
        result.check_returncode()
        return values, elapsed

    def measure(self, ds, group, threads, window):
        serial = window is None
        mode = "serial" if serial else "parallel"
        key = (ds, threads, window, tuple(group))
        if key in self.shared:
            return self.shared[key]

        if self.replay_only:
            raise ValueError(f"Missing Table 1 measurement for {group}")
        if serial and threads == self.table01_threads and self.override is not None:
            value = [self.override[ds][k] for k in group]
        else:
            options = RunOptions(
                0.90,
                100,
                threads,
                None,
                20000,
                scheduler_window=window or 100,
                evaluate=False,
                dry_run=True,
            )
            configs = [dict(M=m, efConstruction=e) for m, e in group]
            build = self.backend.run_serial if serial else self.backend.run_parallel
            _, plan = build(configs, self.dataset(ds), options)
            command = [*self.command_prefix, *plan[0]["dry_run_command"]]
            rows, elapsed = self.execute(command, f"{ds}-{mode}", threads)
            if self.dry:
                value = [100.0] * len(group) if serial else 200.0
            else:
                if serial:
                    rows = [r for r in rows if r["type"] == "build_result"]
                    if [config(r["config"]) for r in rows] != list(group):
                        raise ValueError(f"Incomplete or reordered serial build for {ds}")
                    value = [duration(r["build_s"]) for r in rows]
                else:
                    (summary,) = [r for r in rows if r["type"] == "batch_summary"]
                    build_s = duration(summary["build_s"])
                    value = elapsed if self.asset in ("fig14", "fig15") else build_s
        self.shared[key] = value
        append(
            self.raw / "measurements.jsonl",
            dict(
                dataset=ds,
                threads=threads,
                window=window,
                configs=group,
                seconds=value,
            ),
        )
        return value

    def serial(self, ds, group, threads):
        if self.asset == "fig14" and (ds, threads, None, tuple(GRID)) in self.shared:
            grid = dict(zip(GRID, self.measure(ds, GRID, threads, None), strict=True))
            return {k: grid[k] for k in group}
        return dict(zip(group, self.measure(ds, group, threads, None), strict=True))

    def batch(self, ds, group, threads, window=100):
        return self.measure(ds, group, threads, window)

    def sweep(self, ds, order, size, window=100):
        start = time.monotonic()
        reused = 0.0
        for i in range(0, len(order), size):
            group = order[i : i + size]
            seen = (ds, 128, window, tuple(group)) in self.shared
            seconds = self.batch(ds, group, 128, window)
            if seen or self.dry:
                reused += seconds
        total = time.monotonic() - start + reused
        append(
            self.raw / "sweeps.jsonl",
            dict(
                dataset=ds,
                threads=128,
                window=window,
                configs=order,
                batch_size=size,
                tuning_time_s=total,
                reused_s=reused,
            ),
        )
        return total

    def cache_modes(self, ds, phase, methods, *options):
        self.dataset(ds)
        threads = self.cache_threads
        out = self.raw / phase / ds / "faiss_hnsw"
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("backend.py")),
            "technical",
            "cache-modes",
            "--datasets",
            str(self.registry),
            "--dataset",
            ds,
            "--preset",
            "faiss_hnsw",
            "--configs",
            "32:48,32:40,32:32",
            "--output-dir",
            str(out),
            "--methods",
            methods,
            "--build-threads",
            str(threads),
            "--hit-ratio-only",
            *options,
        ]
        self.execute(cmd, f"{ds}-{phase or 'hit-ratio'}", threads)
        if self.dry:
            subprocess.run([*cmd, "--dry-run"], check=True)
