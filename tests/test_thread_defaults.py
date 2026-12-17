from __future__ import annotations

import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SOURCE_ROOTS = [
    REPO_ROOT / "algorithms/faiss-garena/garena/hnsw",
    REPO_ROOT / "algorithms/faiss-garena/garena/nsg",
    REPO_ROOT / "algorithms/diskann-garena/garena/vamana",
]
SOURCE_SUFFIXES = {".cc", ".cpp", ".h", ".hh", ".hpp"}


def _backend_source_text(root: Path) -> str:
    sources = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and "garena" in path.as_posix()
    )
    shared_driver = root.parent / "driver"
    if shared_driver.is_dir():
        sources.extend(
            path
            for path in shared_driver.rglob("*")
            if path.is_file() and path.suffix in SOURCE_SUFFIXES
        )
    return "\n".join(path.read_text(encoding="utf-8") for path in dict.fromkeys(sources))


class ThreadDefaultTests(unittest.TestCase):
    def test_all_garena_clis_use_bounded_thread_defaults(self) -> None:
        for source_root in BACKEND_SOURCE_ROOTS:
            with self.subTest(source_root=source_root):
                text = _backend_source_text(source_root)
                modern_default = (
                    "build_threads = std::min("
                    "128u, std::max(1u, std::thread::hardware_concurrency()))"
                )
                legacy_default = "build_threads = std::min(128, omp_get_max_threads())"
                self.assertTrue(
                    modern_default in text or legacy_default in text,
                    "build thread default must be capped at 128",
                )
                self.assertTrue(
                    "query_threads = build_threads" in text
                    or "query_threads = std::min(128, omp_get_max_threads())" in text,
                    "query thread default must use the same bounded default",
                )
                self.assertIn(
                    "build_threads",
                    text,
                )
                self.assertIn(
                    "query_threads",
                    text,
                )


if __name__ == "__main__":
    unittest.main()
