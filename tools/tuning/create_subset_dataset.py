#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import faiss
except ImportError:  # pragma: no cover - numpy fallback remains available
    faiss = None

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from garena.binio import inspect_vector_file


NP_DTYPES = {
    "float": np.float32,
    "uint8": np.uint8,
    "int8": np.int8,
}


def mmap_vectors(path: Path, data_type: str) -> tuple[int, int, np.memmap]:
    info = inspect_vector_file(path, data_type)
    arr = np.memmap(
        path,
        dtype=NP_DTYPES[data_type],
        mode="r",
        offset=8,
        shape=(info.npts, info.dim),
    )
    return info.npts, info.dim, arr


def write_vectors(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<II", data.shape[0], data.shape[1]))
        f.write(np.ascontiguousarray(data).tobytes(order="C"))


def compute_gt_l2(
    queries: np.ndarray,
    base: np.ndarray,
    gt_k: int,
    query_block_size: int,
) -> np.ndarray:
    if gt_k <= 0:
        raise ValueError("gt_k must be positive")
    if gt_k > base.shape[0]:
        raise ValueError(f"gt_k={gt_k} is larger than subset base size {base.shape[0]}")

    base_f = np.asarray(base, dtype=np.float32)
    if faiss is not None:
        faiss.omp_set_num_threads(min(128, __import__("os").cpu_count() or 1))
        index = faiss.IndexFlatL2(base_f.shape[1])
        index.add(base_f)
        gt = np.empty((queries.shape[0], gt_k), dtype=np.uint32)
        for start in range(0, queries.shape[0], query_block_size):
            end = min(start + query_block_size, queries.shape[0])
            _, ids = index.search(np.asarray(queries[start:end], dtype=np.float32), gt_k)
            gt[start:end] = ids.astype(np.uint32)
            print(f"computed GT for queries {start}:{end}", file=sys.stderr)
        return gt

    base_norm = np.sum(base_f * base_f, axis=1)
    gt = np.empty((queries.shape[0], gt_k), dtype=np.uint32)

    for start in range(0, queries.shape[0], query_block_size):
        end = min(start + query_block_size, queries.shape[0])
        q = np.asarray(queries[start:end], dtype=np.float32)
        q_norm = np.sum(q * q, axis=1, keepdims=True)
        dists = q_norm + base_norm[None, :] - 2.0 * (q @ base_f.T)
        candidate = np.argpartition(dists, kth=gt_k - 1, axis=1)[:, :gt_k]
        candidate_dists = np.take_along_axis(dists, candidate, axis=1)
        order = np.argsort(candidate_dists, axis=1)
        gt[start:end] = np.take_along_axis(candidate, order, axis=1).astype(np.uint32)
        print(f"computed GT for queries {start}:{end}", file=sys.stderr)

    return gt


def write_gt(path: Path, gt: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<II", gt.shape[0], gt.shape[1]))
        f.write(np.ascontiguousarray(gt.astype(np.uint32)).tobytes(order="C"))


def source_identity(path: Path) -> dict[str, int | str]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def materialize(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if os.path.samefile(source, destination):
            return
        raise FileExistsError(f"refusing to replace prepared subset output: {destination}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def valid_cache(directory: Path, expected: dict) -> bool:
    metadata = directory / "metadata.json"
    files = [directory / name for name in ("base.bin", "query.bin", "gt.bin")]
    if not metadata.is_file() or not all(path.is_file() and path.stat().st_size > 8 for path in files):
        return False
    try:
        actual = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return actual.get("inputs") == expected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/tuning/create_subset_dataset.py \\
    --data-path /absolute/path/to/sift/base.fbin \\
    --query-path /absolute/path/to/sift/query.fbin \\
    --data-type float \\
    --output-data-path data/sub_base.fbin \\
    --output-query-path data/sub_query.fbin \\
    --output-gt-path data/sub_gt.ibin \\
    --gt-k 1000

  python tools/tuning/create_subset_dataset.py \\
    --data-path /absolute/path/to/sift/base.fbin --query-path /absolute/path/to/sift/query.fbin \\
    --data-type float --subset-size 50000 \\
    --output-data-path data/sub_base.fbin \\
    --output-query-path data/sub_query.fbin \\
    --output-gt-path data/sub_gt.ibin --gt-k 1000
""",
    )
    parser.add_argument(
        "--data-path", type=Path, required=True, help="Original base vectors (.fbin)"
    )
    parser.add_argument(
        "--query-path", type=Path, required=True, help="Original query vectors (.fbin)"
    )
    parser.add_argument(
        "--data-type",
        choices=["float", "uint8", "int8"],
        required=True,
        help="Base and query element type (float32, unsigned 8-bit or signed 8-bit)",
    )
    parser.add_argument(
        "--output-data-path",
        type=Path,
        help="Output file for sampled base vectors (.fbin)",
    )
    parser.add_argument(
        "--output-query-path",
        type=Path,
        help="Output file for the complete query set (.fbin)",
    )
    parser.add_argument(
        "--output-gt-path",
        type=Path,
        help="Output file for ground truth recomputed on the subset (.ibin)",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        help="Number of base vectors to sample without replacement, from 1 to the base size. Mutually exclusive with --subset-ratio.",
    )
    parser.add_argument(
        "--subset-ratio",
        type=float,
        help="Fraction to sample without replacement in (0,1]. Defaults to 0.05 if --subset-size is omitted.",
    )
    parser.add_argument(
        "--gt-k",
        type=int,
        required=True,
        help="Neighbors per query, from 1 to the subset size",
    )
    parser.add_argument(
        "--seed", type=int, default=12345, help="Seed for sampling without replacement (default 12345)"
    )
    parser.add_argument(
        "--query-block-size",
        type=int,
        default=256,
        help="Queries per ground-truth batch (default 256). Larger batches need more memory.",
    )
    parser.add_argument(
        "--query-size",
        type=int,
        help="use only the first N queries; intended for small workflow-validation datasets",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Prepared subset cache. Reuse entries with matching inputs, fraction, seed and gt-k.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Populate --cache-dir without creating hard links in the experiment directory",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["--help"] if len(sys.argv) == 1 else None)

    base_n, dim, base = mmap_vectors(args.data_path, args.data_type)
    query_n, query_dim, queries = mmap_vectors(args.query_path, args.data_type)
    if dim != query_dim:
        raise ValueError(f"base dim ({dim}) does not match query dim ({query_dim})")

    if args.subset_size is not None and args.subset_ratio is not None:
        raise ValueError("provide only one of --subset-size or --subset-ratio")

    if args.subset_size is not None:
        subset_size = args.subset_size
        subset_source = "size"
    else:
        subset_ratio = 0.05 if args.subset_ratio is None else args.subset_ratio
        if subset_ratio <= 0 or subset_ratio > 1:
            raise ValueError("--subset-ratio must be in (0, 1]")
        subset_size = max(1, int(base_n * subset_ratio))
        subset_source = f"ratio={subset_ratio:g}"

    if subset_size > base_n:
        raise ValueError(f"subset size {subset_size} is larger than base size {base_n}")
    if args.query_block_size <= 0:
        raise ValueError("--query-block-size must be positive")
    if args.query_size is not None:
        if args.query_size <= 0 or args.query_size > query_n:
            raise ValueError(f"--query-size must be in 1..{query_n}")
        query_n = args.query_size
        queries = queries[:query_n]

    if args.prepare_only and args.cache_dir is None:
        raise ValueError("--prepare-only requires --cache-dir")
    requested_values = (args.output_data_path, args.output_query_path, args.output_gt_path)
    if not args.prepare_only and any(path is None for path in requested_values):
        raise ValueError(
            "--output-data-path, --output-query-path, and --output-gt-path are required "
            "unless --prepare-only is used"
        )
    requested = tuple(path for path in requested_values if path is not None)
    expected = {
        "data": source_identity(args.data_path),
        "query": source_identity(args.query_path),
        "data_type": args.data_type,
        "subset_size": subset_size,
        "seed": args.seed,
        "gt_k": args.gt_k,
        "query_size": query_n,
    }
    generated = requested
    cache_directory: Path | None = None
    if args.cache_dir is not None:
        cache_root = args.cache_dir.expanduser()
        if not cache_root.is_absolute():
            raise ValueError("--cache-dir must be an absolute path")
        digest = hashlib.sha256(
            json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:20]
        cache_directory = cache_root / f"{args.data_path.stem}-{digest}"
        generated = tuple(cache_directory / name for name in ("base.bin", "query.bin", "gt.bin"))
        if valid_cache(cache_directory, expected):
            if not args.prepare_only:
                for source, destination in zip(generated, requested):
                    materialize(source, destination)
            print(f"reused prepared subset: {cache_directory}")
            return 0
        cache_directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    indices = np.sort(rng.choice(base_n, size=subset_size, replace=False))
    subset = np.asarray(base[indices])

    write_vectors(generated[0], subset)
    write_vectors(generated[1], np.asarray(queries))
    gt = compute_gt_l2(np.asarray(queries), subset, args.gt_k, args.query_block_size)
    write_gt(generated[2], gt)

    if cache_directory is not None:
        (cache_directory / "metadata.json").write_text(
            json.dumps({"schema": 1, "inputs": expected}, indent=2) + "\n",
            encoding="utf-8",
        )
        if not args.prepare_only:
            for source, destination in zip(generated, requested):
                materialize(source, destination)

    display = generated if args.prepare_only else requested
    print(
        f"wrote subset: base={display[0]} ({subset_size}x{dim}), "
        f"query={display[1]} ({query_n}x{query_dim}), "
        f"gt={display[2]} (k={args.gt_k}), source={subset_source}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
