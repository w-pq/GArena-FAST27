from __future__ import annotations

from itertools import product
from typing import Any


Config = dict[str, Any]


def generate_grid(params: dict[str, list[Any]]) -> list[Config]:
    names = list(params.keys())
    return [dict(zip(names, values)) for values in product(*(params[n] for n in names))]


def chunks(items: list[Config], size: int) -> list[list[Config]]:
    if size <= 0:
        raise ValueError("batch size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]


def config_key(config: Config) -> str:
    return ",".join(f"{k}={config[k]}" for k in sorted(config))


def format_backend_configs(configs: list[Config], algorithm: str) -> str:
    if algorithm == "hnsw":
        return ",".join(f"{c['M']}:{c['efConstruction']}" for c in configs)
    if algorithm in {"nsg", "vamana"}:
        return ",".join(f"{c['R']}:{c['L']}" for c in configs)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


# Kept for callers outside this repository.
format_faiss_configs = format_backend_configs
