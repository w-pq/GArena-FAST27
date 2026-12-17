from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from garena.config import load_backend_preset
from garena.runner import BackendRunner, DatasetArgs, RunOptions
from garena.results import parse_tsv
from tools.tuning.sensitivity.analyze import validate
from tools.tuning.sensitivity.config import (
    CONFIGS,
    DEFAULT_T,
    DEFAULT_W,
    T_VALUES,
    W_VALUES,
)


class HnswSensitivityTests(unittest.TestCase):
    def test_fixed_matrix(self) -> None:
        self.assertEqual(len(CONFIGS), 20)
        self.assertEqual(
            {(config["M"], config["efConstruction"]) for config in CONFIGS},
            {
                (m, efc)
                for m in (24, 28, 32, 36)
                for efc in (24, 28, 32, 36, 40)
            },
        )
        self.assertEqual(T_VALUES, (1, 2, 4, 10, 16))

    def test_runner_forwards_scheduler_window(self) -> None:
        runner = BackendRunner(Path("."), load_backend_preset("faiss_hnsw"))
        _, rows = runner.run_parallel(
            CONFIGS[:2],
            DatasetArgs(Path("base.fbin")),
            RunOptions(
                target_recall=0.9,
                recall_at=100,
                build_threads=2,
                query_threads=2,
                cache_capacity=20000,
                scheduler_window=37,
                dry_run=True,
                evaluate=False,
            ),
        )
        command = rows[0]["dry_run_command"]
        self.assertEqual(command[command.index("--scheduler_window") + 1], "37")

    def test_extended_batch_summary_protocol(self) -> None:
        rows = parse_tsv(
            "batch_summary\t2.5\t0.25\t10\t40\t7\t20\t20\t3\t4"
            "\t1.5\t2.5\t6\t100\t11.5\t12.5\t13.5\n",
            ["M", "efConstruction"],
        )
        self.assertEqual(rows[0]["peak_scheduler_backlog"], 7)
        self.assertEqual(rows[0]["produced_tasks"], 20)
        self.assertEqual(rows[0]["consumed_tasks"], 20)
        self.assertEqual(rows[0]["peak_cache_entries"], 100)
        self.assertEqual(rows[0]["distance_compute_time_ms"], 11.5)
        self.assertEqual(rows[0]["cache_read_time_ms"], 12.5)
        self.assertEqual(rows[0]["cache_write_time_ms"], 13.5)

    def test_analysis_validates_complete_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            expected = {
                "resource_budget.csv": 11,
                "sensitivity_runtime.csv": 6,
                "sensitivity_memory.csv": 6,
                "sensitivity_quality.csv": 1,
            }
            for name, rows in expected.items():
                (output_dir / name).write_text(
                    "header\n" + "row\n" * (rows - 1), encoding="utf-8"
                )
            validate(output_dir)


if __name__ == "__main__":
    unittest.main()
