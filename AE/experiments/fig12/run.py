import csv
import shutil
from pathlib import Path


def collect(run):
    run.cache_modes("sift10m", "", "global_cache,queue", "--packed-global-cache")
    if not run.dry:
        normalize_fig12(run.root)


def normalize_fig12(root: Path) -> list[str]:
    source = root / "raw/sift10m/faiss_hnsw/cache-modes.csv"
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(row["method"] for row in rows) != ["global_cache", "queue"]:
        raise ValueError("Figure 12 requires one global_cache and one queue measurement")
    for row in rows:
        method = row["method"]
        hits, queries = int(row["cache_hits"]), int(row["cache_queries"])
        if not (0 <= hits <= queries and queries > 0 and float(row["build_s"]) > 0):
            raise ValueError(f"{method}: invalid cache summary")
        timeline = source.with_name(f"hit-ratio-{method}.csv")
        with timeline.open(newline="") as stream:
            samples = list(csv.DictReader(stream))
        if not samples or (int(samples[-1]["hits"]), int(samples[-1]["total"])) != (hits, queries):
            raise ValueError(f"{method}: final sample disagrees with the cache counters")
        for ratio in (row["cache_hit_ratio"], samples[-1]["hit_ratio"]):
            if not abs(float(ratio) - hits / queries) <= 1e-6:
                raise ValueError(f"{method}: invalid cumulative hit ratio")
    destination = root / "data/cache-modes.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return ["cache-modes.csv"]
