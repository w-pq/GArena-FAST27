from __future__ import annotations

import argparse
from pathlib import Path


def validate(output_dir: Path) -> None:
    expected = {
        "resource_budget.csv": 11,
        "sensitivity_runtime.csv": 6,
        "sensitivity_memory.csv": 6,
        "sensitivity_quality.csv": 1,
    }
    for name, expected_lines in expected.items():
        path = output_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != expected_lines:
            raise ValueError(f"{name}: expected {expected_lines - 1} data rows, got {max(0, len(lines) - 1)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    validate(args.output_dir)
    print(f"validated {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
