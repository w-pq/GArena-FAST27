#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from garena.binio import validate_dataset_files
from garena.config import (
    BackendConfig,
    backend_preset_names,
    load_backend_preset,
    validate_backend_params,
)
from garena.formats import TargetSpec, parse_params, parse_targets, write_serial_csv
from garena.grid import config_key, generate_grid
from garena.runner import BackendRunner, DatasetArgs, RunOptions, TargetArgs


def build_parser() -> argparse.ArgumentParser:
    preset_names = backend_preset_names()
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/run_serial.py \\
    --preset faiss_hnsw \\
    --data-path /absolute/path/to/sift/base.fbin \\
    --query-path /absolute/path/to/sift/query.fbin \\
    --gt-path /absolute/path/to/sift/gt.ibin \\
    --data-type float \\
    --params "M=16,32;efConstruction=100,200" \\
    --targets "qps:100:1000:0.9,latency:10:100:0.95" \\
    --build-threads 64 --query-threads 16 \\
    --output AE/results/runs/example/serial.csv
""",
    )
    parser.add_argument(
        "--data-path", type=Path, required=True, help="Base vectors (.fbin)"
    )
    parser.add_argument(
        "--query-path", type=Path, required=True, help="Query vectors (.fbin)"
    )
    parser.add_argument(
        "--gt-path",
        type=Path,
        required=True,
        help="Ground-truth IDs (.ibin) with at least GT_K neighbors for every target",
    )
    parser.add_argument(
        "--data-type",
        choices=["float", "uint8", "int8"],
        required=True,
        help="Base and query element type (float32, unsigned 8-bit or signed 8-bit)",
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
            "Use positive integers or inclusive START:END:STEP ranges such as 64:4:4. "
            "Use a positive step magnitude for ascending and descending ranges. Defaults to the preset grid."
        ),
    )
    parser.add_argument(
        "--targets",
        help=(
            "Comma-separated targets in OBJECTIVE:RESULT_K:GT_K:RECALL format. "
            "Use qps or latency, 0 < RESULT_K <= GT_K and RECALL in (0,1]. "
            "OBJECTIVE:K:RECALL sets both K values to K. Defaults to qps:100:1000:0.9."
        ),
    )
    parser.add_argument(
        "--output", type=Path, help="Serial CSV output file. Defaults to stdout, with logs on stderr."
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
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        if args.output is not None and args.output.exists():
            print(
                f"[GArena serial] Output already exists, skipping run: {args.output}",
                file=sys.stderr,
            )
            return 0
        backend = load_backend_preset(args.preset)
        params = parse_params(args.params, backend.param_names)
        if params is not None:
            backend = replace(backend, params=params)
        validate_backend_params(backend)
        targets = parse_targets(args.targets)
        validate_dataset_files(
            args.data_path,
            args.query_path,
            args.gt_path,
            args.data_type,
            max(target.gt_k for target in targets),
            "serial",
        )
        grid = generate_grid(backend.params)
        dataset = DatasetArgs(
            data_path=args.data_path,
            query_path=args.query_path,
            gt_path=args.gt_path,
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
        )
        print(
            f"[GArena serial] building {len(grid)} configs for {len(targets)} targets",
            file=sys.stderr,
        )
        csv_rows = run_serial_grid(backend, grid, dataset, options, targets)
        if args.output is None:
            write_serial_csv(
                sys.stdout,
                param_names=backend.param_names,
                targets=targets,
                rows=csv_rows,
            )
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=targets,
                    rows=csv_rows,
                )
            print(f"[GArena serial] wrote {args.output}", file=sys.stderr)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


def run_serial_grid(
    backend: BackendConfig,
    grid,
    dataset: DatasetArgs,
    options: RunOptions,
    targets: list[TargetSpec],
):
    csv_rows, _ = run_serial_measurements(
        backend, grid, dataset, options, targets
    )
    return csv_rows


def run_serial_measurements(
    backend: BackendConfig,
    grid,
    dataset: DatasetArgs,
    options: RunOptions,
    targets: list[TargetSpec],
):
    runner_targets = [
        TargetArgs(
            name=target.name,
            objective=target.objective,
            target_recall=target.recall,
            result_k=target.result_k,
            gt_k=target.gt_k,
        )
        for target in targets
    ]
    _, result_rows = BackendRunner(REPO_ROOT, backend).run_serial_multi_target(
        grid, dataset, options, runner_targets
    )
    return pivot_results(grid, targets, result_rows), result_rows


def pivot_results(grid, targets, result_rows):
    measured = {
        (config_key(row["config"]), row["target_name"]): row
        for row in result_rows
        if row.get("type") == "result"
    }
    output = []
    missing: list[str] = []
    for config in grid:
        key = config_key(config)
        target_values = {}
        build_s = None
        for target in targets:
            row = measured.get((key, target.name))
            if row is None:
                missing.append(f"{key}/{target.name}")
                continue
            build_s = row.get("build_s") if build_s is None else build_s
            field = "qps" if target.objective == "qps" else "query_batch_latency_ms"
            value = row.get(field)
            if value is None:
                missing.append(f"{key}/{target.name}:{field}")
                continue
            target_values[target.column] = value
        if build_s is None:
            missing.append(f"{key}/build_s")
        output.append({"config": config, "build_s": build_s, "targets": target_values})
    if missing:
        raise RuntimeError(
            "backend did not return complete serial results; "
            f"missing_count={len(missing)}, examples={missing[:5]}"
        )
    return output


if __name__ == "__main__":
    raise SystemExit(main())
