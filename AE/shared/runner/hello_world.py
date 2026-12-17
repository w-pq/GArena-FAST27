"""Build the NSG pair from Figure 5(b) and measure reader-side cache hits."""

import argparse
import math
import subprocess
from pathlib import Path

from garena.binio import inspect_vector_file
from garena.datasets import load_dataset
from garena.results import parse_tsv

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "algorithms/faiss-garena/build/garena/nsg/garena_parallel_nsg"
WRITER = (32, 48)
READER = (32, 40)


def cache_result(stdout: str) -> str:
    rows = parse_tsv(stdout, ["R", "L"])
    if len(rows) != 1 or rows[0]["type"] != "batch_summary":
        raise ValueError("Expected one NSG batch summary")
    row = rows[0]
    hits, lookups = row["cache_hits"], row["cache_queries"]
    if not 0 < hits <= lookups:
        raise ValueError(f"Check distance reuse: {hits:,} cache hits in {lookups:,} lookups")
    ratio = hits / lookups
    if not math.isclose(ratio, row["cache_hit_ratio"], abs_tol=1e-6):
        raise ValueError("Cache hit rate disagrees with the backend counters")
    return f"Cache hits       {hits:,} / {lookups:,}\nHit rate         {ratio:.2%}"


def run(registry: Path) -> None:
    if not BINARY.is_file():
        raise FileNotFoundError("NSG backend missing. Run ./AE/scripts/build.sh first.")
    if not registry.is_file():
        raise FileNotFoundError(f"Set the SIFT path in {registry} or pass --datasets PATH.")
    dataset = load_dataset(registry, "sift10m")
    info = inspect_vector_file(dataset.data_path, dataset.data_type)
    if (info.npts, info.dim, info.data_type) != (10_000_000, 128, "uint8"):
        raise ValueError(f"Expected SIFT-10M (10,000,000 × 128 uint8) at {info.path}")

    print("GArena / NSG     SIFT-10M, 128 threads")
    print(f"Writer / Reader  {WRITER} -> {READER}", flush=True)
    configs = ",".join(f"{r}:{l}" for r, l in (READER, WRITER))
    result = subprocess.run(
        [
            str(BINARY), "--data_path", str(info.path), "--data_type", info.data_type,
            "--configs", configs, "--build_threads", "128", "--cache_capacity", "20000",
            "--tsv",
        ],
        capture_output=True, text=True, check=True,
    )
    print(cache_result(result.stdout))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=ROOT / "AE/datasets.local.toml")
    try:
        run(parser.parse_args().datasets)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"NSG build failed ({error.returncode})\n{error.stderr.strip()}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Hello World: {error}\n")
