from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetRecord:
    name: str
    data_path: Path
    query_path: Path | None
    gt_path: Path | None
    data_type: str
    subset_data_path: Path | None
    subset_query_path: Path | None
    subset_gt_path: Path | None
    sensitivity_subset_root: Path | None


def load_subset_cache_dir(path: Path) -> Path | None:
    """Return the optional external cache for deterministic prepared subsets."""
    path = path.resolve()
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    value = document.get("subset_cache_dir")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("subset_cache_dir must be a non-empty absolute path")
    cache = Path(value).expanduser()
    if not cache.is_absolute():
        raise ValueError("subset_cache_dir must be an absolute path")
    return cache.resolve()


def _path(value: Any, *, key: str, required: bool) -> Path | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"dataset {key} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"dataset {key} must be an absolute path, got {value!r}")
    return path.resolve()


def load_dataset(path: Path, name: str, *, require_queries: bool = False) -> DatasetRecord:
    path = path.resolve()
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    try:
        raw = document[name]
    except KeyError as exc:
        available = ", ".join(sorted(document))
        raise ValueError(f"unknown dataset {name!r}; available: {available}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"dataset {name!r} must be a TOML table")
    data_type = str(raw.get("data_type", "float")).lower()
    if data_type not in {"float", "uint8", "int8"}:
        raise ValueError(f"dataset {name!r} has unsupported data_type {data_type!r}")
    return DatasetRecord(
        name=name,
        data_path=_path(raw.get("data_path"), key="data_path", required=True),
        query_path=_path(raw.get("query_path"), key="query_path", required=require_queries),
        gt_path=_path(raw.get("gt_path"), key="gt_path", required=require_queries),
        data_type=data_type,
        subset_data_path=_path(
            raw.get("subset_data_path"), key="subset_data_path", required=False
        ),
        subset_query_path=_path(
            raw.get("subset_query_path"), key="subset_query_path", required=False
        ),
        subset_gt_path=_path(
            raw.get("subset_gt_path"), key="subset_gt_path", required=False
        ),
        sensitivity_subset_root=_path(
            raw.get("sensitivity_subset_root"),
            key="sensitivity_subset_root",
            required=False,
        ),
    )
