from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


VECTOR_DTYPES: dict[str, int] = {
    "float": 4,
    "uint8": 1,
    "int8": 1,
}


@dataclass(frozen=True)
class VectorFileInfo:
    path: Path
    npts: int
    dim: int
    data_type: str


@dataclass(frozen=True)
class GroundTruthInfo:
    path: Path
    nqueries: int
    gt_k: int


def _read_u32_pair(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(8)
    if len(header) != 8:
        raise ValueError(f"{path} is too small to contain a uint32,uint32 header")
    return struct.unpack("<II", header)


def inspect_vector_file(path: Path, data_type: str) -> VectorFileInfo:
    if data_type not in VECTOR_DTYPES:
        allowed = ", ".join(sorted(VECTOR_DTYPES))
        raise ValueError(f"unsupported data type '{data_type}', expected one of: {allowed}")
    if not path.exists():
        raise FileNotFoundError(path)

    npts, dim = _read_u32_pair(path)
    item_size = VECTOR_DTYPES[data_type]
    expected = 8 + npts * dim * item_size
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"{path} size mismatch for data_type={data_type}: "
            f"header says npts={npts}, dim={dim}, expected {expected} bytes, got {actual}"
        )
    return VectorFileInfo(path=path, npts=npts, dim=dim, data_type=data_type)


def inspect_gt_file(path: Path) -> GroundTruthInfo:
    if not path.exists():
        raise FileNotFoundError(path)

    nqueries, gt_k = _read_u32_pair(path)
    expected = 8 + nqueries * gt_k * 4
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"{path} size mismatch: header says nq={nqueries}, gt_k={gt_k}, "
            f"expected {expected} bytes, got {actual}"
        )
    return GroundTruthInfo(path=path, nqueries=nqueries, gt_k=gt_k)


def validate_dataset_files(
    data_path: Path,
    query_path: Path,
    gt_path: Path,
    data_type: str,
    recall_at: int,
    label: str,
) -> tuple[VectorFileInfo, VectorFileInfo, GroundTruthInfo]:
    if recall_at <= 0:
        raise ValueError("--recall-at must be positive")

    base = inspect_vector_file(data_path, data_type)
    query = inspect_vector_file(query_path, data_type)
    gt = inspect_gt_file(gt_path)

    if base.dim != query.dim:
        raise ValueError(
            f"{label}: base dim ({base.dim}) does not match query dim ({query.dim})"
        )
    if gt.nqueries != query.npts:
        raise ValueError(
            f"{label}: GT query count ({gt.nqueries}) does not match query file npts ({query.npts})"
        )
    if gt.gt_k < recall_at:
        raise ValueError(
            f"{label}: GT has gt_k={gt.gt_k}, but recall@{recall_at} was requested"
        )

    return base, query, gt
