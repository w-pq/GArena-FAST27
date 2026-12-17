from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from garena.formats import SerialTable, TargetSpec
from tools.tuning.analyze_tuning_results import (
    MethodResult,
    ParallelBatch,
    _loss_pct,
    garena_time_to_best,
    read_parallel_batches,
    synthesize_parallel_batches,
    vdtuner_at_budget,
    write_table_csv,
)
from tools.tuning.run_e2e import TerminalLog


class TuningAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.qps = TargetSpec("qps", 10, 100, 0.9)
        self.latency = TargetSpec("latency", 10, 100, 0.9)
        self.configs = [{"M": value} for value in (1, 2, 3, 4)]
        self.serial = SerialTable(
            ["M"],
            [self.qps, self.latency],
            {
                f"M={index}": {
                    "config": config,
                    "build_s": 2.0,
                    "targets": {
                        self.qps.column: qps,
                        self.latency.column: latency,
                    },
                }
                for index, config, qps, latency in zip(
                    (1, 2, 3, 4),
                    self.configs,
                    (10.0, 20.0, 40.0, 30.0),
                    (8.0, 4.0, 5.0, 6.0),
                )
            },
        )

    def test_garena_uses_cumulative_parallel_time_to_best(self) -> None:
        batches = [
            ParallelBatch(self.configs[:2], 3.0),
            ParallelBatch(self.configs[2:], 4.0),
        ]
        qps = garena_time_to_best(
            self.serial, self.qps, self.configs, batches
        )
        latency = garena_time_to_best(
            self.serial, self.latency, self.configs, batches
        )
        self.assertEqual(qps, MethodResult(40.0, 7.0, self.configs[2], 4))
        self.assertEqual(latency, MethodResult(4.0, 3.0, self.configs[1], 2))

    def test_vdtuner_only_uses_configs_completed_within_budget(self) -> None:
        before_first = vdtuner_at_budget(
            self.serial, self.qps, self.configs, 1.9
        )
        first = vdtuner_at_budget(
            self.serial, self.qps, self.configs, 4.0
        )
        self.assertIsNone(before_first.performance)
        self.assertEqual(before_first.configs_seen, 0)
        self.assertEqual(first.performance, 20.0)
        self.assertEqual(first.configs_seen, 2)
        self.assertEqual(first.time_s, 4.0)

    def test_partial_parallel_csv_accepts_a_complete_order_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parallel.csv"
            path.write_text(
                "batch_configs[M],parallel_build_time_s\n"
                "1|2,3.0\n",
                encoding="utf-8",
            )
            batches = read_parallel_batches(path, ["M"], self.configs)
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0].configs, self.configs[:2])

    def test_synthetic_parallel_batches_use_fixed_speedup(self) -> None:
        batches = synthesize_parallel_batches(
            self.serial, self.configs, fixed_speedup=4.0
        )
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].configs, self.configs)
        self.assertEqual(batches[0].build_s, 2.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            synthesize_parallel_batches(
                self.serial, self.configs, fixed_speedup=0.0
            )

    def test_loss_is_positive_for_worse_qps_and_latency(self) -> None:
        self.assertAlmostEqual(_loss_pct(40.0, 30.0, self.qps), 25.0)
        self.assertAlmostEqual(_loss_pct(4.0, 5.0, self.latency), 25.0)
        self.assertEqual(_loss_pct(40.0, 40.0, self.qps), 0.0)
        self.assertIsNone(_loss_pct(40.0, None, self.qps))

    def test_writes_one_wide_csv_row_per_target(self) -> None:
        row = {
            "dataset": "sift50k",
            "metric": "QPS",
            "top_k": 10,
            "recall": 0.9,
            "grid_search_perf": 40.0,
            "grid_search_time_s": 8.0,
        }
        for method in (
            "garena_without_pruning",
            "garena_with_pruning",
            "vdtuner_budget_1",
            "vdtuner_budget_2",
        ):
            row[f"{method}_perf"] = 30.0
            row[f"{method}_loss_pct"] = 25.0
            row[f"{method}_time_s"] = 4.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.csv"
            write_table_csv(path, [row])
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["dataset"], "sift50k")
            self.assertEqual(rows[0]["garena_with_pruning_loss_pct"], "25")


class SubsetLogTests(unittest.TestCase):
    def test_command_output_can_be_log_only(self) -> None:
        class CapturedStdout:
            def __init__(self) -> None:
                self.buffer = io.BytesIO()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            captured = CapturedStdout()
            with patch.object(sys, "stdout", captured):
                log = TerminalLog(path)
                try:
                    log.run(
                        "subset",
                        [sys.executable, "-c", "print('hidden-detail')"],
                        dry_run=False,
                        mirror_output=False,
                    )
                finally:
                    log.close()
            self.assertNotIn(b"hidden-detail\r\n", captured.buffer.getvalue())
            self.assertIn(b"hidden-detail\r\n", path.read_bytes())
            self.assertIn(b"--show-subset-output", captured.buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
