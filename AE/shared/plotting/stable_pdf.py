from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Union


PathLike = Union[str, os.PathLike]

_PDF_DATE = re.compile(rb"/(CreationDate|ModDate) \([^)]*\)")
_PDF_ID = re.compile(rb"/ID\s*\[\s*<[^>]*>\s*<[^>]*>\s*\]")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _normalized_digest(data: bytes) -> bytes:
    data = _PDF_DATE.sub(br"/\1 ()", data)
    data = _PDF_ID.sub(b"/ID []", data)
    return hashlib.sha256(data).digest()


def _file_digest(path: Path) -> bytes:
    return _normalized_digest(path.read_bytes())


def _same_content(left: Path, right: Path) -> bool:
    return left.exists() and right.exists() and _file_digest(left) == _file_digest(right)


def _restore_if_same_content_as_head(path: Path) -> None:
    repo = _repo_root()
    try:
        rel = path.resolve().relative_to(repo).as_posix()
    except ValueError:
        return
    try:
        head_bytes = subprocess.check_output(
            ["git", "show", f"HEAD:{rel}"],
            cwd=str(repo),
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    if _normalized_digest(head_bytes) != _file_digest(path):
        return
    subprocess.run(
        ["git", "restore", "--source=HEAD", "--worktree", "--", rel],
        cwd=str(repo),
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def save_pdf_if_size_changed(fig: Any, dest: PathLike, **savefig_kwargs: Any) -> bool:
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(suffix=".pdf", dir=str(dest_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    savefig_kwargs.setdefault("format", "pdf")

    try:
        fig.savefig(tmp_path, **savefig_kwargs)
        if _same_content(dest_path, tmp_path):
            digest = _file_digest(tmp_path).hex()[:12]
            tmp_path.unlink()
            _restore_if_same_content_as_head(dest_path)
            print(f"[skip] same content ({digest}...), keep {dest_path}")
            return False
        os.replace(tmp_path, dest_path)
        return True
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def copy_if_size_changed(src: PathLike, dst: PathLike) -> bool:
    src_path = Path(src)
    dst_path = Path(dst)
    if not src_path.exists():
        raise FileNotFoundError(src_path)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if _same_content(src_path, dst_path):
        digest = _file_digest(src_path).hex()[:12]
        _restore_if_same_content_as_head(dst_path)
        print(f"[skip] same content ({digest}...), keep {dst_path}")
        return False

    shutil.copy2(src_path, dst_path)
    return True
