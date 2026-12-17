from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from garena.formats import DEFAULT_ORDER_TARGET, write_order, write_serial_csv
from tools.tuning import run_parallel


class ParallelResumeTests(unittest.TestCase):
    def _files(self, root: Path, preset: str, configs: list[dict]):
        param_names = ["R", "L"] if preset == "diskann_vamana" else ["M", "efConstruction"]
        data = root / "base.fbin"
        data.write_bytes(b"fingerprinted-data")
        order = root / "order.txt"
        write_order(order, configs, param_names)
        serial = root / "serial.csv"
        with serial.open("w", newline="", encoding="utf-8") as stream:
            write_serial_csv(
                stream,
                param_names=param_names,
                targets=[DEFAULT_ORDER_TARGET],
                rows=[
                    {
                        "config": config,
                        "build_s": float(index),
                        "targets": {DEFAULT_ORDER_TARGET.column: index * 1000.0},
                    }
                    for index, config in enumerate(configs, 1)
                ],
            )
        return data, order, serial

    def _argv(
        self,
        preset: str,
        data: Path,
        order: Path,
        serial: Path,
        output: Path,
        cache: Path,
        *,
        batch_size: int = 2,
        resume: bool = False,
    ) -> list[str]:
        argv = [
            "run_parallel.py",
            "--preset",
            preset,
            "--data-path",
            str(data),
            "--data-type",
            "float",
            "--order-file",
            str(order),
            "--batch-size",
            str(batch_size),
            "--serial-results",
            str(serial),
            "--output",
            str(output),
            "--batch-cache",
            str(cache),
        ]
        if resume:
            argv.append("--resume")
        return argv

    def test_same_order_hits_cache_without_backend_call(self) -> None:
        configs = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, order, serial = self._files(root, "faiss_hnsw", configs)
            cache = root / "batches.json"
            summary = [{"type": "batch_summary", "mode": "parallel", "build_s": 4.0}]
            with (
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(sys, "argv", self._argv(
                    "faiss_hnsw", data, order, serial, root / "a.csv", cache
                )),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    return_value=(4.0, summary),
                ) as backend,
            ):
                self.assertEqual(run_parallel.main(), 0)
            with (
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(sys, "argv", self._argv(
                    "faiss_hnsw", data, order, serial, root / "b.csv", cache
                )),
                patch.object(run_parallel.BackendRunner, "run_parallel") as backend2,
            ):
                self.assertEqual(run_parallel.main(), 0)
            backend.assert_called_once()
            backend2.assert_not_called()

    def test_different_order_does_not_hit_cache(self) -> None:
        configs = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, order, serial = self._files(root, "faiss_hnsw", configs)
            reversed_order = root / "reversed.txt"
            write_order(reversed_order, reversed(configs), ["M", "efConstruction"])
            cache = root / "batches.json"
            summary = [{"type": "batch_summary", "mode": "parallel", "build_s": 4.0}]
            with (
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    return_value=(4.0, summary),
                ) as backend,
            ):
                with patch.object(sys, "argv", self._argv(
                    "faiss_hnsw", data, order, serial, root / "a.csv", cache
                )):
                    self.assertEqual(run_parallel.main(), 0)
                with patch.object(sys, "argv", self._argv(
                    "faiss_hnsw", data, reversed_order, serial, root / "b.csv", cache
                )):
                    self.assertEqual(run_parallel.main(), 0)
            self.assertEqual(backend.call_count, 2)

    def test_vamana_counts_pq_only_for_first_batch(self) -> None:
        configs = [
            {"R": 32, "L": 100},
            {"R": 48, "L": 100},
            {"R": 64, "L": 100},
            {"R": 96, "L": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, order, serial = self._files(root, "diskann_vamana", configs)
            output = root / "parallel.csv"
            summaries = [
                (
                    7.0,
                    [{
                        "type": "batch_summary",
                        "mode": "parallel",
                        "build_s": 7.0,
                        "pq_prepare_s": 5.0,
                        "graph_build_s": 2.0,
                        "split_build_timing": True,
                    }],
                ),
                (
                    8.0,
                    [{
                        "type": "batch_summary",
                        "mode": "parallel",
                        "build_s": 8.0,
                        "pq_prepare_s": 5.0,
                        "graph_build_s": 3.0,
                        "split_build_timing": True,
                    }],
                ),
            ]
            with (
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(sys, "argv", self._argv(
                    "diskann_vamana",
                    data,
                    order,
                    serial,
                    output,
                    root / "batches.json",
                )),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    side_effect=summaries,
                ),
            ):
                self.assertEqual(run_parallel.main(), 0)
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual([float(row[1]) for row in rows[1:]], [7.0, 3.0])

    def test_resume_continues_from_strict_partial_prefix(self) -> None:
        configs = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, order, serial = self._files(root, "faiss_hnsw", configs)
            output = root / "parallel.csv"
            cache = root / "batches.json"
            argv = self._argv(
                "faiss_hnsw",
                data,
                order,
                serial,
                output,
                cache,
                batch_size=1,
            )
            first = (
                1.0,
                [{"type": "batch_summary", "mode": "parallel", "build_s": 1.0}],
            )
            with (
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(sys, "argv", argv),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    side_effect=[first, RuntimeError("interrupted")],
                ),
                self.assertRaises(SystemExit),
            ):
                run_parallel.main()
            self.assertTrue(Path(f"{output}.tmp").exists())
            second = (
                2.0,
                [{"type": "batch_summary", "mode": "parallel", "build_s": 2.0}],
            )
            with (
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(sys, "argv", [*argv, "--resume"]),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    return_value=second,
                ) as backend,
            ):
                self.assertEqual(run_parallel.main(), 0)
            backend.assert_called_once_with(
                [configs[1]],
                unittest.mock.ANY,
                unittest.mock.ANY,
            )
            self.assertTrue(output.exists())
            self.assertFalse(Path(f"{output}.tmp").exists())
            with output.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.reader(stream))), 3)


if __name__ == "__main__":
    unittest.main()
