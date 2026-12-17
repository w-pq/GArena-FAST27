#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.tuning.run_e2e import (
    FIXED_SUBSET_MAX_ATTEMPTS,
    MAX_MISSED_GLOBAL_BEST_TARGETS,
    load_experiment,
    missed_global_best_targets,
    restore_subset_attempt,
    snapshot_subset_attempt,
)
from tools.tuning.analyze_tuning_results import analyze_subset_attempt

STAGES = ("serial", "subset", "order", "parallel")


def _timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def _run(label: str, command: list[str]) -> None:
    print(f"\n[FULL-E2E] {_timestamp()} START {label}", flush=True)
    print(f"[FULL-E2E] command={' '.join(command)}", flush=True)
    started = time.perf_counter()
    try:
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    except BaseException:
        wall_time_s = time.perf_counter() - started
        print(
            f"[FULL-E2E] {_timestamp()} FAILED {label} "
            f"wall_time_s={wall_time_s:.3f}",
            flush=True,
        )
        raise
    wall_time_s = time.perf_counter() - started
    print(
        f"[FULL-E2E] {_timestamp()} DONE {label} wall_time_s={wall_time_s:.3f}",
        flush=True,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/run_full_e2e.py tools/experiments/sift50k-vamana.toml
  python tools/tuning/run_full_e2e.py tools/experiments/sift50k-vamana.toml --force
""",
    )
    parser.add_argument("config", type=Path, help="TOML experiment config")
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow the serial stage to replace an existing output directory",
    )
    parser.add_argument(
        "--show-subset-output",
        action="store_true",
        help="also print detailed subset backend output; by default it is log-only",
    )
    parser.add_argument(
        "--start-stage",
        choices=STAGES,
        default="serial",
        help="resume from this stage (default: serial)",
    )
    parser.add_argument(
        "--subset-attempt",
        type=_positive_int,
        help="restore this subset attempt before starting from order",
    )
    parser.add_argument(
        "--max-missed-targets",
        type=_non_negative_int,
        default=MAX_MISSED_GLOBAL_BEST_TARGETS,
        help="maximum missed global-best targets allowed by the subset/order gate",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume parallel outputs instead of clearing them",
    )
    parser.add_argument(
        "--subset-only",
        action="store_true",
        help="stop after subset attempts and their per-attempt analyses",
    )
    parser.add_argument(
        "--force-subset-attempts",
        action="store_true",
        help="run all requested subset attempts without early gate exit",
    )
    parser.add_argument(
        "--subset-attempts",
        type=_positive_int,
        default=FIXED_SUBSET_MAX_ATTEMPTS,
        help=f"number of subset attempts to allow or force (default: {FIXED_SUBSET_MAX_ATTEMPTS})",
    )
    parser.add_argument(
        "--reuse-subset-data",
        action="store_true",
        help="reuse existing subset base/query/ground-truth data starting at attempt 1",
    )
    parser.add_argument(
        "--subset-fixed-speedup",
        type=_positive_float,
        default=7.0,
        help="assumed parallel batch speedup for per-attempt analysis (default: 7)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    config = args.config.resolve()
    try:
        start_index = STAGES.index(args.start_stage)
        if args.subset_only and start_index > STAGES.index("subset"):
            raise ValueError("--subset-only cannot start after the subset stage")
        if args.reuse_subset_data and args.start_stage != "subset":
            raise ValueError("--reuse-subset-data requires --start-stage subset")
        if args.subset_attempt is not None:
            if args.start_stage != "order":
                raise ValueError("--subset-attempt requires --start-stage order")
            restore_subset_attempt(load_experiment(config), args.subset_attempt)
        for stage in STAGES[start_index:]:
            if stage == "subset":
                experiment = load_experiment(config)
                for attempt in range(1, args.subset_attempts + 1):
                    command = [
                        sys.executable,
                        "tools/tuning/run_e2e.py",
                        "subset",
                        str(config),
                    ]
                    if attempt > 1 or args.reuse_subset_data:
                        command.append("--reuse-subset-data")
                    if args.show_subset_output:
                        command.append("--show-subset-output")
                    _run(f"subset attempt {attempt}", command)
                    snapshot = snapshot_subset_attempt(experiment, attempt)
                    analysis_dir = analyze_subset_attempt(
                        experiment,
                        snapshot,
                        fixed_speedup=args.subset_fixed_speedup,
                    )
                    missed = missed_global_best_targets(experiment)
                    print(
                        f"[FULL-E2E] subset attempt={attempt} "
                        f"missed_global_best_targets={len(missed)} "
                        f"targets={','.join(target.name for target in missed) or 'none'} "
                        f"snapshot={snapshot} analysis={analysis_dir}",
                        flush=True,
                    )
                    if (
                        not args.force_subset_attempts
                        and len(missed) <= args.max_missed_targets
                    ):
                        break
                    if (
                        not args.force_subset_attempts
                        and attempt == args.subset_attempts
                    ):
                        raise RuntimeError(
                            "subset pruning gate failed after "
                            f"{args.subset_attempts} attempts: "
                            f"missed {len(missed)} global-best targets"
                        )
                if args.subset_only:
                    break
                continue
            command = [
                sys.executable,
                "tools/tuning/run_e2e.py",
                stage,
                str(config),
            ]
            if stage == "serial" and args.force:
                command.append("--force")
            if stage == "order":
                command.extend(
                    ["--max-missed-targets", str(args.max_missed_targets)]
                )
            if stage == "parallel" and args.resume:
                command.append("--resume")
            _run(stage, command)
        if not args.subset_only:
            _run(
                "analysis",
                [
                    sys.executable,
                    "tools/tuning/analyze_tuning_results.py",
                    str(config),
                ],
            )
    except subprocess.CalledProcessError as exc:
        print(
            f"[FULL-E2E] {_timestamp()} FAILED returncode={exc.returncode}",
            file=sys.stderr,
            flush=True,
        )
        return exc.returncode
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"[FULL-E2E] {_timestamp()} FAILED {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    print(f"\n[FULL-E2E] {_timestamp()} COMPLETE config={config}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
