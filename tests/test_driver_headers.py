from __future__ import annotations

import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
class BackendSourceLayoutTests(unittest.TestCase):
    def test_backend_sources_are_vendored(self) -> None:
        self.assertFalse((REPO_ROOT / ".gitmodules").exists())
        for backend in ("faiss-garena", "diskann-garena"):
            root = REPO_ROOT / "algorithms" / backend
            with self.subTest(backend=backend):
                self.assertTrue((root / "CMakeLists.txt").is_file())
                self.assertTrue((root / "garena" / "driver" / "common.h").is_file())
                self.assertTrue((root / "garena" / "driver" / "runner.h").is_file())
                self.assertFalse((root / ".git").exists())

    def test_top_level_makefile_builds_both_vendored_backends(self) -> None:
        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("algorithms/faiss-garena", makefile)
        self.assertIn("algorithms/diskann-garena", makefile)
        self.assertIn("ae-build", makefile)

    def test_hnsw_driver_exposes_analysis_logging_flags(self) -> None:
        header = (
            REPO_ROOT / "algorithms" / "faiss-garena" / "garena" / "driver" / "common.h"
        ).read_text(encoding="utf-8")
        self.assertIn('"hit_ratio_log_path"', header)
        self.assertIn('"hit_ratio_interval"', header)


if __name__ == "__main__":
    unittest.main()
