from __future__ import annotations

import unittest
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class BackendTargetTests(unittest.TestCase):
    def test_faiss_algorithms_expose_only_serial_and_parallel_targets(self) -> None:
        for algorithm in ("hnsw", "nsg"):
            directory = REPO_ROOT / "algorithms/faiss-garena/garena" / algorithm
            cmake = (directory / "CMakeLists.txt").read_text(encoding="utf-8")
            for mode in ("serial", "parallel"):
                target = f"garena_{mode}_{algorithm}"
                match = re.search(
                    rf"add_executable\(\s*{target}\s+([^)]+)\)",
                    cmake,
                    flags=re.DOTALL,
                )
                self.assertIsNotNone(match, f"missing CMake target {target}")
                sources = [
                    token
                    for token in match.group(1).split()
                    if not token.startswith(("$", "#"))
                ]
                self.assertTrue(sources, f"{target} has no adapter source")
                self.assertTrue(
                    any((directory / source).is_file() for source in sources),
                    f"{target} does not reference an existing adapter source",
                )
            self.assertNotIn("EXCLUDE_FROM_ALL", cmake)
            self.assertNotIn(f"garena_baseline_{algorithm}", cmake)
            self.assertNotIn(f"garena_eval_{algorithm}", cmake)
            self.assertNotIn(f"garena_subset_{algorithm}", cmake)

    def test_vamana_exposes_only_serial_and_parallel_garena_targets(self) -> None:
        directory = REPO_ROOT / "algorithms/diskann-garena/apps"
        cmake = (directory / "CMakeLists.txt").read_text(encoding="utf-8")
        for mode in ("serial", "parallel"):
            self.assertRegex(
                cmake,
                rf"add_executable\(\s*garena_{mode}_vamana(?:\s|\))",
            )
        self.assertNotIn("add_executable(build_parallel_disk_graph", cmake)
        self.assertNotIn("add_executable(build_memory_index_parallel ", cmake)
        self.assertNotIn("garena_eval_vamana", cmake)


if __name__ == "__main__":
    unittest.main()
