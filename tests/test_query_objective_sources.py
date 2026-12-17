from __future__ import annotations

import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOTS = {
    "hnsw": REPO_ROOT / "algorithms/faiss-garena/garena/hnsw",
    "nsg": REPO_ROOT / "algorithms/faiss-garena/garena/nsg",
    "vamana": REPO_ROOT / "algorithms/diskann-garena/garena/vamana",
}
SOURCE_SUFFIXES = {".cc", ".cpp", ".h", ".hh", ".hpp"}


def _source_text(algorithm: str) -> str:
    root = BACKEND_ROOTS[algorithm]
    sources = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and "garena" in path.as_posix()
    ]
    shared_driver = root.parent / "driver"
    if shared_driver.is_dir():
        sources.extend(
            path
            for path in shared_driver.rglob("*")
            if path.is_file() and path.suffix in SOURCE_SUFFIXES
        )
    return "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(set(sources))
    )


class QueryObjectiveSourceTests(unittest.TestCase):
    def test_sources_dispatch_qps_and_latency_searches(self) -> None:
        for algorithm in BACKEND_ROOTS:
            with self.subTest(algorithm=algorithm):
                source = _source_text(algorithm)
                self.assertRegex(source, r"enum class (?:QueryObjective|Objective)")
                self.assertRegex(source, r"(?:QueryObjective::QPS|Objective::Qps)")
                self.assertRegex(source, r"(?:QueryObjective::Latency|Objective::Latency)")

    def test_hnsw_ef_search_can_start_below_topk(self) -> None:
        source = _source_text("hnsw")
        self.assertRegex(
            source,
            r"(?:search_lower_bound\([^)]*\)\s*\{\s*return\s+1\s*;"
            r"|(?:int|uint32_t)\s+ef\s*=\s*1\s*;)",
        )

    def test_all_backends_use_explicit_result_and_gt_scope(self) -> None:
        for algorithm in BACKEND_ROOTS:
            with self.subTest(algorithm=algorithm):
                source = _source_text(algorithm)
                self.assertIn("uint32_t result_k", source)
                self.assertIn("uint32_t gt_scope", source)
                self.assertRegex(source, r"\*\s*result_k")
                self.assertNotIn("legacy_recall", source)

    def test_nsg_and_vamana_search_l_never_starts_below_result_k(self) -> None:
        for algorithm in ("nsg", "vamana"):
            with self.subTest(algorithm=algorithm):
                source = _source_text(algorithm)
                self.assertRegex(
                    source,
                    r"(?:return\s+static_cast<int>\(\s*target\.result_k\s*\)"
                    r"|(?:search_L|sL)\s*=\s*(?:std::max<[^>]+>\(\s*1\s*,\s*)?"
                    r"target\.result_k)",
                )


if __name__ == "__main__":
    unittest.main()
