from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BackendConfig:
    backend: str
    algorithm: str
    root: Path
    build_dir: Path
    serial_command: str
    parallel_command: str
    params: dict[str, list[Any]]
    search_param: str

    @property
    def param_names(self) -> list[str]:
        return list(self.params.keys())


BACKEND_PRESETS: dict[str, dict[str, Any]] = {
    "faiss_hnsw": {
        "backend": "faiss",
        "algorithm": "hnsw",
        "root": "algorithms/faiss-garena",
        "build_dir": "build",
        "commands": {
            "serial": "garena_serial_hnsw",
            "parallel": "garena_parallel_hnsw",
        },
        "params": {
            "M": [16, 32, 48, 64],
            "efConstruction": [100, 200, 400],
        },
        "search_param": "efSearch",
    },
    "faiss_nsg": {
        "backend": "faiss",
        "algorithm": "nsg",
        "root": "algorithms/faiss-garena",
        "build_dir": "build",
        "commands": {
            "serial": "garena_serial_nsg",
            "parallel": "garena_parallel_nsg",
        },
        "params": {
            "R": [32, 48, 64, 96],
            "L": [100, 150, 200, 300],
        },
        "search_param": "search_L",
    },
    "diskann_vamana": {
        "backend": "diskann",
        "algorithm": "vamana",
        "root": "algorithms/diskann-garena",
        "build_dir": "build",
        "commands": {
            "serial": "garena_serial_vamana",
            "parallel": "garena_parallel_vamana",
        },
        "params": {
            "R": [32, 48, 64, 96],
            "L": [100, 150, 200, 300],
        },
        "search_param": "search_L",
    },
}

REQUIRED_PARAMS_BY_ALGORITHM: dict[str, set[str]] = {
    "hnsw": {"M", "efConstruction"},
    "nsg": {"R", "L"},
    "vamana": {"R", "L"},
}


def backend_preset_names() -> list[str]:
    return sorted(BACKEND_PRESETS)


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        return ast.literal_eval(value)
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def load_simple_yaml(path: Path) -> dict[str, Any]:
    """Parse the small YAML subset used by configs without external deps."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if not sep:
            raise ValueError(f"Bad config line in {path}: {raw}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value.strip():
            parent[key] = _parse_scalar(value)
        else:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return root


def _backend_config_from_dict(data: dict[str, Any]) -> BackendConfig:
    commands = data["commands"]
    return BackendConfig(
        backend=str(data["backend"]),
        algorithm=str(data["algorithm"]),
        root=Path(str(data["root"])),
        build_dir=Path(str(data.get("build_dir", "build"))),
        serial_command=str(commands["serial"]),
        parallel_command=str(commands["parallel"]),
        params={str(k): list(v) for k, v in data["params"].items()},
        search_param=str(data["search_param"]),
    )


def load_backend_config(path: Path) -> BackendConfig:
    data = load_simple_yaml(path)
    return _backend_config_from_dict(data)


def load_backend_preset(name: str) -> BackendConfig:
    try:
        data = BACKEND_PRESETS[name]
    except KeyError as exc:
        allowed = ", ".join(backend_preset_names())
        raise ValueError(f"unknown backend preset {name!r}; expected one of: {allowed}") from exc
    return _backend_config_from_dict(data)


def parse_param_specs(specs: list[str] | None) -> dict[str, list[Any]] | None:
    if specs is None:
        return None
    params: dict[str, list[Any]] = {}
    for spec in specs:
        name, sep, raw_values = spec.partition("=")
        name = name.strip()
        raw_values = raw_values.strip()
        if not sep or not name or not raw_values:
            raise ValueError(
                "--params entries must use KEY=v1,v2,... format; "
                f"bad entry: {spec!r}"
            )
        if raw_values.startswith("[") and raw_values.endswith("]"):
            parsed = _parse_scalar(raw_values)
            if not isinstance(parsed, list):
                raise ValueError(f"--params {name}=... must contain a list of values")
            values = parsed
        else:
            tokens = raw_values.split(",")
            if any(not token.strip() for token in tokens):
                raise ValueError(f"--params {name}=... contains an empty value")
            values = [_parse_scalar(v) for v in tokens]
        if not values:
            raise ValueError(f"--params {name}=... must contain at least one value")
        if name in params:
            raise ValueError(f"duplicate --params entry for {name!r}")
        params[name] = values
    return params


def validate_backend_params(config: BackendConfig) -> None:
    required = REQUIRED_PARAMS_BY_ALGORITHM.get(config.algorithm, set())
    missing = sorted(required - set(config.params))
    if missing:
        raise ValueError(
            f"{config.algorithm} requires parameter(s): {', '.join(sorted(required))}; "
            f"missing: {', '.join(missing)}"
        )
    unexpected = sorted(set(config.params) - required)
    if required and unexpected:
        raise ValueError(
            f"{config.algorithm} only supports parameter(s): {', '.join(sorted(required))}; "
            f"unexpected: {', '.join(unexpected)}"
        )
    empty = [name for name, values in config.params.items() if not values]
    if empty:
        raise ValueError(f"backend params must not be empty: {empty}")


def resolve_backend_config(
    *,
    config_path: Path | None,
    preset: str | None,
    param_specs: list[str] | None,
) -> BackendConfig:
    if config_path is None and preset is None:
        raise ValueError("pass either --config or --preset")
    if config_path is not None and preset is not None:
        raise ValueError("pass only one of --config or --preset")

    config = load_backend_config(config_path) if config_path is not None else load_backend_preset(str(preset))
    params = parse_param_specs(param_specs)
    if params is not None:
        config = replace(config, params=params)
    validate_backend_params(config)
    return config
