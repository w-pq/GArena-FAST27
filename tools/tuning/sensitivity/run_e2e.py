from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .config import BASELINE_NAME, resolve_dataset, validate_dataset
    from .experiment import REPO_ROOT, run_collection
except ImportError:
    from config import BASELINE_NAME, resolve_dataset, validate_dataset
    from experiment import REPO_ROOT, run_collection


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect SIFT-10M HNSW resource and scheduler window measurements")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "AE/results/runs/sensitivity/fig15")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=REPO_ROOT / "AE/results/runs/sensitivity/fig15" / "sift10m" / BASELINE_NAME,
    )
    parser.add_argument("--build-threads", type=int, default=128)
    parser.add_argument("--query-threads", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.build_threads <= 0 or (args.query_threads is not None and args.query_threads <= 0):
        parser.error("thread counts must be positive")
    dataset = resolve_dataset(REPO_ROOT, "sift10m")
    validate_dataset(dataset)
    if not args.baseline.is_file():
        parser.error(f"baseline file not found: {args.baseline}")
    output_dir = args.output_root / "sift10m"
    print(f"[hnsw-sensitivity] output={output_dir}")
    run_collection(
        dataset,
        output_dir,
        baseline_path=args.baseline.resolve(),
        build_threads=args.build_threads,
        query_threads=args.query_threads,
        force=args.force,
    )
    print(f"[hnsw-sensitivity] completed={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
