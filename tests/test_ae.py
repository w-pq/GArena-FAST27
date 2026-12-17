from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from garena.config import load_backend_preset
from garena.datasets import load_dataset, load_subset_cache_dir
from garena.runner import BackendRunner, DatasetArgs, RunOptions


class DatasetRegistryTests(unittest.TestCase):
    def test_absolute_paths_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / "datasets.toml"
            registry.write_text(
                textwrap.dedent(
                    f"""
                    [tiny]
                    data_path = "{root / 'data/base.bin'}"
                    query_path = "{root / 'data/query.bin'}"
                    gt_path = "{root / 'data/gt.bin'}"
                    data_type = "uint8"
                    subset_data_path = "{root / 'subset/base.bin'}"
                    subset_query_path = "{root / 'subset/query.bin'}"
                    subset_gt_path = "{root / 'subset/gt.bin'}"
                    sensitivity_subset_root = "{root / 'sensitivity-subsets'}"
                    """
                ),
                encoding="utf-8",
            )
            record = load_dataset(registry, "tiny", require_queries=True)
            self.assertEqual(record.data_path, root / "data" / "base.bin")
            self.assertEqual(record.query_path, root / "data" / "query.bin")
            self.assertEqual(record.gt_path, root / "data" / "gt.bin")
            self.assertEqual(record.data_type, "uint8")
            self.assertEqual(record.subset_data_path, root / "subset" / "base.bin")
            self.assertEqual(record.subset_query_path, root / "subset" / "query.bin")
            self.assertEqual(record.subset_gt_path, root / "subset" / "gt.bin")
            self.assertEqual(
                record.sensitivity_subset_root, root / "sensitivity-subsets"
            )

    def test_relative_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = Path(directory) / "datasets.toml"
            registry.write_text('[tiny]\ndata_path = "data/base.bin"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absolute path"):
                load_dataset(registry, "tiny")

    def test_subset_cache_path_must_be_external_and_absolute(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry = Path(directory) / "datasets.toml"
            registry.write_text(
                'subset_cache_dir = "/tmp/garena-subsets"\n', encoding="utf-8"
            )
            self.assertEqual(load_subset_cache_dir(registry), Path("/tmp/garena-subsets"))
            registry.write_text('subset_cache_dir = "relative"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absolute path"):
                load_subset_cache_dir(registry)


class TechnicalCommandTests(unittest.TestCase):
    def test_hnsw_analysis_options_reach_precompiled_backend(self) -> None:
        runner = BackendRunner(Path("."), load_backend_preset("faiss_hnsw"))
        options = RunOptions(
            0.9,
            100,
            8,
            None,
            20000,
            dry_run=True,
            evaluate=False,
            method="shared_cache",
            analysis_mode=True,
            hit_ratio_log_path=Path("hits.csv"),
            hit_ratio_interval=1.0,
        )
        _, rows = runner.run_parallel(
            [{"M": 16, "efConstruction": 16}],
            DatasetArgs(Path("base.bin"), data_type="uint8"),
            options,
        )
        command = rows[0]["dry_run_command"]
        self.assertEqual(command[command.index("--method") + 1], "shared_cache")
        self.assertIn("--analysis_mode", command)
        self.assertEqual(
            command[command.index("--hit_ratio_log_path") + 1], "hits.csv"
        )

    def test_non_hnsw_rejects_hnsw_only_method(self) -> None:
        runner = BackendRunner(Path("."), load_backend_preset("faiss_nsg"))
        options = RunOptions(
            0.9, 100, 8, None, 20000, dry_run=True, evaluate=False,
            method="shared_cache",
        )
        with self.assertRaisesRegex(ValueError, "supported by HNSW only"):
            runner.run_parallel(
                [{"R": 16, "L": 16}],
                DatasetArgs(Path("base.bin"), data_type="uint8"),
                options,
            )


if __name__ == "__main__":
    unittest.main()
