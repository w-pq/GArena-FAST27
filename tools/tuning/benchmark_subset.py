#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from garena.binio import validate_dataset_files
from garena.config import backend_preset_names, load_backend_preset, validate_backend_params
from garena.formats import (
    parse_params,
    parse_targets,
    write_curve_csv,
    write_serial_csv,
)
from garena.grid import generate_grid
from garena.runner import DatasetArgs, RunOptions
from tools.tuning.run_serial import run_serial_measurements


DEFAULT_CURVE_PROBE_RATIOS = (0.1, 0.2, 0.4)
DEFAULT_QUERY_REPEATS = 3


def _probe_ratios(value: str) -> tuple[float, ...]:
    try:
        ratios = tuple(float(token) for token in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("probe ratios must be numbers") from exc
    if not ratios or any(not 0.0 < ratio < 1.0 for ratio in ratios):
        raise argparse.ArgumentTypeError("probe ratios must be in (0,1)")
    return ratios


def build_parser() -> argparse.ArgumentParser:
    preset_names = backend_preset_names()
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/benchmark_subset.py \\
    --preset faiss_hnsw \\
    --params "M=16,32;efConstruction=100,200" \\
    --targets "qps:10:100:0.9,latency:10:100:0.9" \\
    --subset-data-path data/sub_base.fbin \\
    --subset-query-path data/sub_query.fbin \\
    --subset-gt-path data/sub_gt.ibin --data-type float \\
    --build-threads 64 --query-threads 16 \\
    --output AE/results/runs/example/subset.csv
""",
    )
    parser.add_argument(
        "--preset",
        choices=preset_names,
        required=True,
        help=f"Backend preset ({', '.join(preset_names)})",
    )
    parser.add_argument(
        "--params",
        help=(
            "Override the preset grid with NAME=v1,v2;NAME=v1,v2 in preset order. "
            "Use positive integers or inclusive START:END:STEP ranges. Defaults to the preset grid."
        ),
    )
    parser.add_argument(
        "--targets",
        help=(
            "Comma-separated subset targets in OBJECTIVE:RESULT_K:GT_K:RECALL format. "
            "Defaults to qps:100:1000:0.9."
        ),
    )
    parser.add_argument(
        "--subset-data-path",
        type=Path,
        required=True,
        help="Subset base vectors (.fbin)",
    )
    parser.add_argument(
        "--subset-query-path",
        type=Path,
        required=True,
        help="Subset query vectors (.fbin)",
    )
    parser.add_argument(
        "--subset-gt-path",
        type=Path,
        required=True,
        help="Subset ground-truth IDs (.ibin) with at least GT_K neighbors for every target",
    )
    parser.add_argument(
        "--data-type",
        choices=["float", "uint8", "int8"],
        required=True,
        help="Base and query element type (float32, unsigned 8-bit or signed 8-bit)",
    )
    parser.add_argument(
        "--build-threads", type=int, help="Positive build thread count. Defaults to the backend setting."
    )
    parser.add_argument(
        "--query-threads", type=int, help="Positive query thread count. Defaults to the backend setting."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print backend commands without building or querying"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Serial CSV for all subset targets. Skip the run if the file exists.",
    )
    parser.add_argument(
        "--curves-output",
        type=Path,
        help="Search performance curves. Defaults to curves.csv beside the output CSV.",
    )
    parser.add_argument(
        "--curve-probe-ratio",
        type=float,
        help="Sample one relative offset above the target search parameter for compatibility",
    )
    parser.add_argument(
        "--curve-probe-ratios",
        type=_probe_ratios,
        default=DEFAULT_CURVE_PROBE_RATIOS,
        help="Relative sample offsets above the target search parameter (default 0.1,0.2,0.4)",
    )
    parser.add_argument(
        "--query-repeats",
        type=int,
        default=DEFAULT_QUERY_REPEATS,
        help="Report the median over this many query measurements (default 3)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        curves_output = args.curves_output or args.output.with_name("curves.csv")
        if args.output.exists() and (
            args.curves_output is None or curves_output.exists()
        ):
            print(
                "[GArena subset] Output already exists, skipping run: "
                f"{args.output}, {curves_output}",
                file=sys.stderr,
            )
            return 0

        backend = load_backend_preset(args.preset)
        if args.curve_probe_ratio is not None:
            if not 0.0 < args.curve_probe_ratio < 1.0:
                raise ValueError("--curve-probe-ratio must be in (0,1)")
            probe_ratios = (args.curve_probe_ratio,)
        else:
            probe_ratios = args.curve_probe_ratios
        if args.query_repeats <= 0:
            raise ValueError("--query-repeats must be positive")
        params = parse_params(args.params, backend.param_names)
        if params is not None:
            backend = replace(backend, params=params)
        validate_backend_params(backend)

        targets = parse_targets(args.targets)
        validate_dataset_files(
            args.subset_data_path,
            args.subset_query_path,
            args.subset_gt_path,
            args.data_type,
            max(target.gt_k for target in targets),
            "subset",
        )
        grid = generate_grid(backend.params)
        dataset = DatasetArgs(
            data_path=args.subset_data_path,
            query_path=args.subset_query_path,
            gt_path=args.subset_gt_path,
            data_type=args.data_type,
        )
        first_target = targets[0]
        options = RunOptions(
            target_recall=first_target.recall,
            recall_at=first_target.result_k,
            build_threads=args.build_threads,
            query_threads=args.query_threads,
            cache_capacity=0,
            dry_run=args.dry_run,
            evaluate=True,
            curve_probe_ratios=probe_ratios,
            query_repeats=args.query_repeats,
        )
        print(
            f"[GArena subset] building {len(grid)} configs for {len(targets)} targets",
            file=sys.stderr,
        )
        csv_rows, measurement_rows = run_serial_measurements(
            backend, grid, dataset, options, targets
        )
        curve_rows = [
            row for row in measurement_rows if row.get("type") == "curve_point"
        ]
        expected_curves = len(grid) * len(targets)
        anchor_count = sum(bool(row.get("is_anchor")) for row in curve_rows)
        if anchor_count != expected_curves:
            raise RuntimeError(
                "backend did not return one curve anchor per config/target: "
                f"expected={expected_curves}, actual={anchor_count}"
            )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            write_serial_csv(
                stream,
                param_names=backend.param_names,
                targets=targets,
                rows=csv_rows,
            )
        curves_output.parent.mkdir(parents=True, exist_ok=True)
        with curves_output.open("w", newline="", encoding="utf-8") as stream:
            write_curve_csv(
                stream,
                param_names=backend.param_names,
                rows=curve_rows,
            )
        print(
            f"[GArena subset] wrote {args.output} and {curves_output}",
            file=sys.stderr,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[GArena subset] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
