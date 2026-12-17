from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from garena.datasets import load_dataset

M_VALUES = (24, 28, 32, 36)
EFC_VALUES = (24, 28, 32, 36, 40)
CONFIGS = [
    {"M": m, "efConstruction": efc}
    for m in M_VALUES
    for efc in EFC_VALUES
]

W_VALUES = (25, 50, 100, 200, 400)
T_VALUES = (1, 2, 4, 10, 16)
DEFAULT_W = 100
DEFAULT_T = 10
TARGET_TOPK = 100
TARGET_RECALL = 0.90
TARGET_METRIC = "QPS"
REPEAT = 1
SEED = 1234
ALPHA_DEFAULT = 0.5
BASELINE_NAME = "hnsw_sift10m_baseline_topk100_recall0.9_225.csv"
CALIBRATION_CONFIGS = (
    {"M": 24, "efConstruction": 24},
    {"M": 24, "efConstruction": 40},
    {"M": 32, "efConstruction": 32},
    {"M": 36, "efConstruction": 24},
    {"M": 36, "efConstruction": 40},
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    data_path: Path
    query_path: Path
    gt_path: Path
    data_type: str = "float"
    sensitivity_subset_root: Path | None = None


def resolve_dataset(repo_root: Path, name: str) -> DatasetSpec:
    registry = os.environ.get("GARENA_DATASETS")
    if registry:
        record = load_dataset(Path(registry), name, require_queries=True)
        assert record.query_path is not None and record.gt_path is not None
        return DatasetSpec(
            record.name,
            record.data_path,
            record.query_path,
            record.gt_path,
            record.data_type,
            record.sensitivity_subset_root,
        )
    roots = [repo_root / "dataset" / name, repo_root / name]
    data_path = _first_existing(roots, ("base.fbin", "base.bin"))
    query_path = _first_existing(roots, ("query.fbin", "query.bin"))
    gt_path = _first_existing(roots, ("gt-1000.ibin", "gt-1000.bin", "gt.bin"))
    return DatasetSpec(name, data_path, query_path, gt_path, "uint8" if name == "sift10m" else "float")


def validate_dataset(dataset: DatasetSpec) -> None:
    missing = [path for path in (dataset.data_path,) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing dataset files:\n" + "\n".join(f"  - {p}" for p in missing))


def _first_existing(roots: list[Path], names: tuple[str, ...]) -> Path:
    for root in roots:
        for name in names:
            candidate = root / name
            if candidate.is_file():
                return candidate
    return roots[0] / names[0]
