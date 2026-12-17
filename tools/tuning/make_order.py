#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from garena.config import backend_preset_names, load_backend_preset, validate_backend_params
from garena.formats import parse_params, parse_single_target, write_order
from garena.grid import generate_grid
from garena.order import (
    OrderNotGenerated,
    make_bo_order_from_measurements,
    make_grid_order,
    make_random_order,
)
from tools.tuning.make_bo_order_isolated import ensure_bo_env


DEFAULT_BO_SCRIPT = REPO_ROOT / "garena/bo.py"


def build_parser() -> argparse.ArgumentParser:
    preset_names = backend_preset_names()
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/make_order.py --order grid --preset faiss_hnsw \\
    --params "M=16,32;efConstruction=100,200" --output orders/grid.txt
  python tools/tuning/make_order.py --order bo --preset diskann_vamana \\
    --params "R=32,64;L=100,200" --serial-results AE/results/runs/example/serial.csv \\
    --output orders/bo.txt
""",
    )
    parser.add_argument(
        "--order",
        choices=["grid", "random", "bo"],
        required=True,
        help="Order configurations numerically (grid), randomly (random) or by BO recommendations from the serial CSV (bo)",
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
        "--output", type=Path, required=True, help="Output order TXT file. Create parent directories as needed."
    )

    parser.add_argument(
        "--serial-results",
        type=Path,
        help="Serial CSV required for --order=bo and ignored for other orders",
    )
    parser.add_argument(
        "--target",
        help=(
            "One BO target in OBJECTIVE:RESULT_K:GT_K:RECALL format. "
            "The serial CSV must include its column. Defaults to qps:100:1000:0.9."
        ),
    )
    parser.add_argument(
        "--bo-script",
        type=Path,
        default=DEFAULT_BO_SCRIPT,
        help=f"BO subprocess script for --order=bo (default {DEFAULT_BO_SCRIPT})",
    )
    parser.add_argument(
        "--bo-python",
        help="Python executable for BO. By default, create or reuse --bo-venv.",
    )
    parser.add_argument(
        "--bo-venv",
        type=Path,
        default=REPO_ROOT / "tools/env/bo/.venv",
        help="Virtual environment for automatic BO execution",
    )
    parser.add_argument(
        "--bo-requirements",
        type=Path,
        default=REPO_ROOT / "tools/env/bo/requirements.txt",
        help="Requirements file for the BO virtual environment",
    )
    parser.add_argument(
        "--upgrade-bo-deps",
        action="store_true",
        help="Reinstall --bo-requirements even if the BO dependencies are available",
    )
    parser.add_argument(
        "--bo-initial-samples",
        type=int,
        default=5,
        help="Initial observations for BO (default 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1206,
        help="Integer seed for random ordering and BO (default 1206)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)
    try:
        backend = load_backend_preset(args.preset)
        params = parse_params(args.params, backend.param_names)
        if params is not None:
            backend = replace(backend, params=params)
        validate_backend_params(backend)
        grid = generate_grid(backend.params)

        if args.order == "grid":
            configs = make_grid_order(grid, backend.param_names)
        elif args.order == "random":
            configs = make_random_order(grid, args.seed)
        elif args.order == "bo":
            _require(parser, args.serial_results, "--serial-results is required for BO")
            target = parse_single_target(args.target)
            bo_python = args.bo_python
            if bo_python is None:
                bo_python = str(
                    ensure_bo_env(
                        args.bo_venv,
                        args.bo_requirements,
                        rebuild=False,
                        upgrade_deps=args.upgrade_bo_deps,
                    )
                )
            configs = make_bo_order_from_measurements(
                grid,
                args.serial_results,
                backend,
                args.bo_script,
                bo_python,
                args.bo_initial_samples,
                args.seed,
                target=target,
            )

        write_order(args.output, configs, backend.param_names)
        print(
            f"[GArena order] wrote {len(configs)} configs to {args.output}",
            file=sys.stderr,
        )
    except OrderNotGenerated as exc:
        print(f"[GArena order] {exc}", file=sys.stderr)
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[GArena order] {exc}", file=sys.stderr)
        return 2
    return 0


def _require(parser: argparse.ArgumentParser, value, message: str) -> None:
    if value is None:
        parser.error(message)


if __name__ == "__main__":
    raise SystemExit(main())
