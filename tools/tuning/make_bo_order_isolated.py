#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import venv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run(cmd: list[str]) -> None:
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"command failed with exit code {exc.returncode}: {shlex.join(cmd)}"
        ) from exc


def bo_deps_available(python: Path) -> bool:
    completed = subprocess.run(
        [
            str(python),
            "-c",
            "import numpy, torch, botorch, gpytorch",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def ensure_bo_env(
    venv_dir: Path,
    requirements: Path,
    rebuild: bool,
    upgrade_deps: bool,
) -> Path:
    python = venv_python(venv_dir)
    if rebuild and venv_dir.exists():
        raise ValueError(
            f"--rebuild requested but BO venv already exists: {venv_dir}; "
            "delete it first to avoid accidental data loss"
        )
    created = False
    if not python.exists():
        print(f"[GArena] creating BO environment: {venv_dir}", file=sys.stderr)
        venv.EnvBuilder(with_pip=True).create(venv_dir)
        python = venv_python(venv_dir)
        created = True
    if created or upgrade_deps or not bo_deps_available(python):
        print(f"[GArena] installing BO dependencies from {requirements}", file=sys.stderr)
        run([str(python), "-m", "pip", "install", "-r", str(requirements)])
    else:
        print(f"[GArena] reusing BO environment: {venv_dir}", file=sys.stderr)
    return python


def normalize_make_order_args(args: list[str]) -> list[str]:
    normalized: list[str] = []
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--bo-python" or arg.startswith("--bo-python="):
            raise ValueError("make_bo_order_isolated.py owns --bo-python")
        if arg == "--order":
            if idx + 1 >= len(args):
                raise ValueError("--order requires a value")
            value = args[idx + 1]
            if value != "bo":
                raise ValueError("make_bo_order_isolated.py only supports --order bo")
            idx += 2
            continue
        if arg.startswith("--order="):
            value = arg.partition("=")[2]
            if value != "bo":
                raise ValueError("make_bo_order_isolated.py only supports --order bo")
            idx += 1
            continue
        normalized.append(arg)
        idx += 1
    return normalized


def forwarded_make_order_help() -> str:
    from tools.tuning.make_order import build_parser as build_make_order_parser

    parser = build_make_order_parser()
    excluded = {
        "--help",
        "--order",
        "--bo-python",
        "--bo-venv",
        "--bo-requirements",
        "--upgrade-bo-deps",
    }
    actions = [
        action
        for action in parser._actions
        if action.option_strings and excluded.isdisjoint(action.option_strings)
    ]
    formatter = parser._get_formatter()
    formatter.start_section("Arguments forwarded to make_order.py")
    formatter.add_arguments(actions)
    formatter.end_section()
    return formatter.format_help().rstrip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            """\
Examples:
  python tools/tuning/make_bo_order_isolated.py \\
    --bo-venv tools/env/bo/.venv \\
    --preset diskann_vamana \\
    --params "R=32,64;L=100,200" \\
    --serial-results AE/results/runs/example/serial.csv \\
    --output orders/bo.txt
"""
            + "\n"
            + forwarded_make_order_help()
        ),
    )
    parser.add_argument(
        "--bo-venv",
        type=Path,
        default=REPO_ROOT / "tools/env/bo/.venv",
        help="BO virtual environment to create or reuse",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=REPO_ROOT / "tools/env/bo/requirements.txt",
        help="Requirements file to install in --bo-venv",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Fail if --bo-venv exists. Leave the existing directory intact.",
    )
    parser.add_argument(
        "--upgrade-deps",
        action="store_true",
        help="Reinstall --requirements even if the BO modules are already available",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args, make_order_args = parser.parse_known_args(
        ["--help"] if len(sys.argv) == 1 else None
    )
    if not make_order_args:
        raise ValueError("pass tools/tuning/make_order.py arguments after the wrapper options")

    make_order_args = normalize_make_order_args(make_order_args)
    bo_python = ensure_bo_env(
        args.bo_venv,
        args.requirements,
        args.rebuild,
        args.upgrade_deps,
    )
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools/tuning/make_order.py"),
        "--order",
        "bo",
        "--bo-python",
        str(bo_python),
        *make_order_args,
    ]
    print(f"[GArena] generating BO order with {bo_python}", file=sys.stderr)
    completed = subprocess.run(cmd)
    if completed.returncode != 0:
        print(
            "[GArena] BO order was not generated. Ensure --preset and --params "
            "exactly match the values used to create --serial-results.",
            file=sys.stderr,
        )
    return completed.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
