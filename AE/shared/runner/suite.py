import argparse
import fcntl
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from importlib import import_module
from pathlib import Path

import pymupdf

from AE.shared.plotting.render import AE, PLOTS, render

from .backend import sha256
from .inputs import DATA, Inputs
from .measure import (
    DEFAULT_BUILD_THREADS, ROOT, SEARCH_TIMES, Run, now, read_trace, search_times, serial_times,
)


def matching_inputs(recorded, current):
    expected = current.copy()
    if SEARCH_TIMES.name not in recorded:
        expected.pop(SEARCH_TIMES.name, None)
    return recorded == expected


def save(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path)


def publish_report(root, assets):
    report = root / "report"
    report.mkdir()
    with pymupdf.open() as merged:
        for asset in assets:
            figures = root / "experiments" / asset / "figures"
            for name in (asset + ".pdf", asset + ".png"):
                shutil.copy2(figures / name, report / name)
            with pymupdf.open(figures / (asset + ".pdf")) as page:
                merged.insert_pdf(page)
        merged.set_toc([[1, name, i] for i, name in enumerate(assets, 1)])
        merged.save(report / "report.pdf")


def run_suite(args, inputs, override, stage, root=None):
    assets = list(PLOTS) if args.asset == "all" else [args.asset]
    threads = getattr(args, "table01_threads", DEFAULT_BUILD_THREADS)
    fig12_threads = getattr(args, "fig12_threads", DEFAULT_BUILD_THREADS)
    fig13_threads = getattr(args, "fig13_threads", DEFAULT_BUILD_THREADS)
    shared = {}
    source = getattr(args, "table01_run", None)
    fig10_source = getattr(args, "fig10_run", None)
    fig14_sweeps = getattr(args, "fig14_sweeps", None)
    measure_missing = getattr(args, "measure_missing_batches", False)
    use_totals = threads == 128 and not measure_missing
    totals = None
    complete = []
    index = dict(
        started=now(),
        status="running",
        order=assets,
        experiments={},
        datasets=str(args.datasets),
        measure_missing_batches=measure_missing,
        table01_threads=threads,
        fig12_threads=fig12_threads,
        fig13_threads=fig13_threads,
        data_sha256={p.name: sha256(p) for p in sorted(DATA.glob("*.csv"))},
    )
    if fig14_sweeps:
        index.update(fig14_sweeps_sha256=sha256(fig14_sweeps))
    for origin, folder, label in (
        ("table01", source, "Table 1"),
        ("fig10", fig10_source, "Figure 10"),
    ):
        if not folder:
            continue
        experiment = folder / "experiments" / origin
        manifest = json.loads((experiment / "manifest.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError(f"Incomplete {label} run")
        metadata = json.loads((folder / "index.json").read_text())
        if not matching_inputs(metadata["data_sha256"], index["data_sha256"]):
            raise ValueError(f"{label} used different inputs")
        if metadata.get("table01_threads", threads) != threads:
            raise ValueError(f"{label} used different build threads")
        if origin == "fig10" and not manifest["commands"]:
            continue
        trace = read_trace(experiment, threads, origin=origin, serial_only=args.asset == "fig14")
        if origin == "table01" and measure_missing and not any(k[2] is None for k in trace):
            raise ValueError("Missing Table 1 serial grid")
        if shared.keys() & trace.keys():
            raise ValueError("Overlapping Table 1 and Figure 10 measurements")
        shared.update(trace)
    if root:
        (root / "experiments").mkdir(parents=True, exist_ok=False)

        def git(*options):
            if not shutil.which("git") or not (ROOT / ".git").exists():
                return None
            return subprocess.run(
                ["git", *options], cwd=ROOT, text=True, capture_output=True
            ).stdout.strip()

        index.update(
            revision=git("rev-parse", "HEAD"),
            worktree_dirty=bool(git("status", "--porcelain")),
            machine=platform.platform(),
            cpu_count=os.cpu_count(),
            host=platform.node(),
            registry_sha256=sha256(args.datasets),
            serial_times_sha256=sha256(args.serial_times) if override else None,
        )
        binaries = ROOT / "algorithms/faiss-garena"
        index["binary_sha256"] = {
            str(f.relative_to(ROOT)): sha256(f)
            for folder in ("build", "build-fig13")
            for f in (binaries / folder).rglob("garena_*_hnsw")
            if f.is_file()
        }
        save(root / "index.json", index)
    for asset in assets:
        record = index["experiments"][asset] = dict(status="running", started=now())
        if args.asset == "all" and asset in ("fig10", "fig11") and "table01" not in complete:
            record.update(status="blocked", reason="Table 1 trace unavailable")
            continue
        print(f"[{asset}]", flush=True)
        if asset == "fig14" and args.asset == "all":
            shared = {}
            if threads == 128 and "table01" in complete:
                shared = read_trace((root or stage) / "experiments/table01", 128, serial_only=True)
        if asset == "fig15":
            shared = {}
        run = Run(
            stage / "experiments" / asset,
            inputs,
            args.datasets,
            shared,
            override,
            args.dry_run,
            table01_threads=threads,
            fig12_threads=fig12_threads,
            fig13_threads=fig13_threads,
        )
        start = time.monotonic()
        if root:
            save(root / "index.json", index)
        try:
            experiment = import_module(f"AE.experiments.{asset}.run")
            if asset in ("fig10", "fig11"):
                if use_totals:
                    if totals is None:
                        totals = search_times()
                    run.search_times = totals
                run.replay_only = (source is not None and not measure_missing) or (
                    args.asset == "all" and use_totals
                )
            if asset == "fig14" and fig14_sweeps:
                run.replay_only = True
                experiment.collect(run, sweeps=fig14_sweeps)
            else:
                experiment.collect(run)
            if root:
                with (run.logs / "plot.log").open("w") as log:
                    render(asset, run.data, run.root / "figures", log)
            record.update(status="complete")
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            (run.logs / "error.log").write_text(traceback.format_exc())
            print(f"{asset} failed: {exc}", file=sys.stderr, flush=True)
            if args.dry_run:
                raise
        record.update(
            finished=now(),
            elapsed_s=time.monotonic() - start,
            commands=run.count,
            peak_rss_kib=run.peak,
        )
        print(f"  {record['status']}, {run.count} new commands", flush=True)
        if root:
            save(run.root / "manifest.json", record)
        if record["status"] == "complete":
            if root:
                run.root.rename(root / "experiments" / asset)
            complete.append(asset)
            if asset == "table01" and args.asset == "all":
                shared = read_trace((root or stage) / "experiments/table01", threads)
            else:
                shared = run.shared
        if root:
            save(root / "index.json", index)
    ok = assets == complete
    if root:
        if complete:
            publish_report(root, complete)
        index.update(status="complete" if ok else "failed", finished=now())
        save(root / "index.json", index)
        if ok:
            stage.joinpath("experiments").rmdir()
            stage.rmdir()
    return 0 if ok else 1


def main():
    cli = argparse.ArgumentParser(
        description="Run the HNSW experiments in paper order, or select one experiment."
    )
    cli.add_argument("asset", choices=["all", *PLOTS])
    cli.add_argument("--datasets", type=Path, default=AE / "datasets.local.toml")
    cli.add_argument("--results-root", type=Path, default=AE / "results")
    cli.add_argument("--run-id")
    cli.add_argument(
        "--dry-run", action="store_true", help="Check the plan without building or publishing"
    )
    cli.add_argument("--table01-run", type=Path, help="Reuse Table 1 timings for Figure 10, 11 or 14")
    cli.add_argument("--fig10-run", type=Path, help="Reuse additional Figure 10 batches for Figure 11")
    cli.add_argument(
        "--fig14-sweeps", type=Path, help="Replay Figure 14 parallel timings from sweeps.jsonl"
    )
    cli.add_argument(
        "--measure-missing-batches",
        action="store_true",
        help="Measure all remaining search batches for Figures 10 and 11",
    )
    cli.add_argument(
        "--table01-threads",
        type=int,
        choices=(128, 384),
        default=argparse.SUPPRESS,
        help=f"Build threads for Table 1 and Figures 10 and 11 (default: {DEFAULT_BUILD_THREADS})",
    )
    for number in (12, 13):
        cli.add_argument(
            f"--fig{number}-threads", type=int, choices=(128, 384), default=argparse.SUPPRESS,
            help=f"Build threads for Figure {number} (default: {DEFAULT_BUILD_THREADS})",
        )
    cli.add_argument(
        "--serial-times", type=Path, help="Optional serial measurements matching the build threads"
    )
    args = cli.parse_args()
    for number in (12, 13):
        if hasattr(args, f"fig{number}_threads") and args.asset not in ("all", f"fig{number}"):
            cli.error(f"--fig{number}-threads applies to Figure {number}")
    if hasattr(args, "table01_threads") and args.asset not in ("all", "table01", "fig10", "fig11", "fig14"):
        cli.error("--table01-threads applies to Table 1 and Figures 10, 11 and 14")
    args.table01_threads = getattr(args, "table01_threads", DEFAULT_BUILD_THREADS)
    if args.asset == "fig14" and args.table01_threads != 128:
        cli.error("Figure 14 requires 128 build threads")
    if args.measure_missing_batches and args.asset not in ("all", "fig10", "fig11"):
        cli.error("--measure-missing-batches applies to Figures 10 and 11")
    if not args.dry_run and not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", args.run_id or ""):
        cli.error("Supply a new --run-id using letters, digits, periods, underscores or hyphens")
    if args.dry_run and not args.datasets.exists() and args.datasets == AE / "datasets.local.toml":
        args.datasets = AE / "datasets.example.toml"
    args.datasets = args.datasets.resolve()
    if args.table01_run and (args.asset not in ("fig10", "fig11", "fig14") or args.serial_times):
        cli.error("--table01-run applies to Figures 10, 11 and 14 and includes serial measurements")
    if args.fig14_sweeps and (args.asset != "fig14" or not args.table01_run):
        cli.error("--fig14-sweeps requires Figure 14 with --table01-run")
    if args.fig10_run and (args.asset != "fig11" or not args.table01_run):
        cli.error("--fig10-run requires Figure 11 with --table01-run")
    inputs = Inputs()
    if args.serial_times and args.asset not in ("all", "table01", "fig10", "fig11"):
        cli.error("Serial times apply only to Table 1 and Figures 10 and 11")
    override = serial_times(args.serial_times, args.table01_threads) if args.serial_times else None
    if args.dry_run:
        print("Plan only. No measurements or results will be saved.")
        with tempfile.TemporaryDirectory() as temp:
            return run_suite(args, inputs, override, Path(temp))
    base = args.results_root.resolve()
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root = base / "runs" / args.run_id
        stage = base / ".staging" / args.run_id
        if root.exists() or stage.exists():
            cli.error("Run ID already exists. Use a new ID for an independent run.")
        if args.asset in ("all", "fig13"):
            from AE.experiments.fig13.cpu_profile import check_support

            try:
                check_support()
            except (OSError, ValueError) as exc:
                cli.error(f"Figure 13 perf check failed. See README sections C and D.1. {exc}")
        stage.mkdir(parents=True)
        return run_suite(args, inputs, override, stage, root)


if __name__ == "__main__":
    raise SystemExit(main())
