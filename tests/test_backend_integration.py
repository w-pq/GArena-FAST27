from __future__ import annotations

import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from garena.config import load_backend_preset
from garena.formats import read_order, read_serial_csv, write_order
from garena.results import parse_tsv
from garena.runner import BackendRunner, DatasetArgs, RunOptions
from tools.tuning import benchmark_subset


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = REPO_ROOT / "algorithms/faiss-garena/build/garena"
DISKANN_BUILD_ROOT = REPO_ROOT / "algorithms/diskann-garena/build/apps"
if not DISKANN_BUILD_ROOT.exists():
    DISKANN_BUILD_ROOT = REPO_ROOT / "algorithms/diskann-garena/build-garena/apps"
BACKENDS = {
    "hnsw": {
        "serial": BUILD_ROOT / "hnsw/garena_serial_hnsw",
        "parallel": BUILD_ROOT / "hnsw/garena_parallel_hnsw",
        "params": ["M", "efConstruction"],
        "single_config": "4:12",
        "multi_config": "4:12,6:16",
    },
    "nsg": {
        "serial": BUILD_ROOT / "nsg/garena_serial_nsg",
        "parallel": BUILD_ROOT / "nsg/garena_parallel_nsg",
        "params": ["R", "L"],
        "single_config": "6:12",
        "multi_config": "6:12,8:16",
    },
    "vamana": {
        "serial": DISKANN_BUILD_ROOT / "garena_serial_vamana",
        "parallel": DISKANN_BUILD_ROOT / "garena_parallel_vamana",
        "params": ["R", "L"],
        "single_config": "6:12",
        "multi_config": "6:12,8:16",
    },
}
DUAL_TARGETS = "throughput:qps:2:4:0.5,latency:latency:1:2:0.5"


class BackendProtocolIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Figure 13 uses Linux CPU affinity")
    def test_fig13_scheduler_is_local_to_figure_methods(self) -> None:
        binary = BACKENDS["hnsw"]["parallel"]
        if not binary.exists():
            self.skipTest("GArena HNSW parallel backend has not been built")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base.bin"
            base.write_bytes(struct.pack("<II", 2048, 128) + random.Random(7).randbytes(2048 * 128))
            for method in ("fig13_queue", "fig13_shared_cache", "queue"):
                result = subprocess.run(
                    [str(binary), "--data_path", str(base), "--data_type", "uint8",
                     "--configs", "32:48,32:40,32:32", "--build_threads", "4",
                     "--method", method, "--cache_capacity", "20000", "--tsv"],
                    check=True, text=True, capture_output=True)
                self.assertEqual("[Fig13] socket" in result.stderr, method.startswith("fig13_"))
                summary, = parse_tsv(result.stdout, ["M", "efConstruction"])
                self.assertGreater(summary["cache_hits"], 0)
                if method.endswith("queue"):
                    self.assertEqual(summary["produced_tasks"], 2048)
                    self.assertEqual(summary["consumed_tasks"], 2048)
                    self.assertEqual(summary["peak_scheduler_backlog"] > 0, method == "queue")
                    if method == "fig13_queue":
                        self.assertEqual(summary["window_throttles"], 0)

    def test_sampled_and_packed_cache_preserve_counters(self) -> None:
        binary = BACKENDS["hnsw"]["parallel"]
        if not binary.exists():
            self.skipTest("GArena HNSW parallel backend has not been built")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base.bin"
            base.write_bytes(struct.pack("<II", 2048, 128) + random.Random(7).randbytes(2048 * 128))
            for method in ("shared_cache", "queue"):
                counters = []
                for packed, profile in ((False, False), (True, False), (True, True)):
                    path = Path(directory) / f"{method}.json"
                    env = dict(os.environ, GARENA_PACKED_SHARED_CACHE=str(int(packed)))
                    env.pop("GARENA_FIG13_PROFILE", None)
                    if profile:
                        env["GARENA_FIG13_PROFILE"] = str(path)
                    result = subprocess.run(
                        [str(binary), "--data_path", str(base), "--data_type", "uint8",
                         "--configs", "32:48,32:40,32:32", "--build_threads", "1",
                         "--method", method, "--cache_capacity", "20000", "--tsv"],
                        check=True, text=True, capture_output=True, env=env)
                    fields = result.stdout.strip().split("\t")
                    self.assertEqual(fields[0], "batch_summary")
                    counters.append((fields[3], fields[4], fields[13]))
                    self.assertEqual(path.exists(), profile)
                    if method == "shared_cache":
                        self.assertEqual("Packed storage" in result.stderr, packed)
                self.assertEqual(len(set(counters)), 1)
                sample = json.loads(path.read_text())
                self.assertEqual(sample["tasks"], 51)
                times = [sample[k] for k in ("distance_ns", "read_ns", "write_ns")]
                self.assertGreater(min(times), 0)
                self.assertLess(sum(times), sample["total_ns"])

    def test_global_cache_preserves_consumer_writeback_when_packed(self) -> None:
        binary = BACKENDS["hnsw"]["parallel"]
        if not binary.exists():
            self.skipTest("GArena HNSW parallel backend has not been built")

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base.bin"
            base.write_bytes(struct.pack("<II", 2048, 128) + random.Random(7).randbytes(2048 * 128))

            def counters(configs: str, packed: bool) -> tuple[list[tuple[int, int]], int]:
                result = subprocess.run(
                    [str(binary), "--data_path", str(base), "--data_type", "uint8",
                     "--configs", configs, "--build_threads", "1", "--method", "global_cache",
                     "--cache_capacity", "20000", "--tsv"],
                    check=True, text=True, capture_output=True,
                    env=dict(os.environ, GARENA_PACKED_GLOBAL_CACHE=str(int(packed))),
                )
                self.assertEqual("Packed storage" in result.stderr, packed)
                counts = re.findall(r"Config \d+: hits=(\d+), total=(\d+)", result.stderr)
                entries = re.search(r"Global cache entries: (\d+)", result.stderr)
                self.assertIsNotNone(entries)
                return [(int(h), int(q)) for h, q in counts], int(entries[1])

            order = "32:48,32:40,32:32"
            full = counters(order, False)
            self.assertEqual(counters(order, True), full)
            stats, entries = full
            self.assertEqual(len(stats), 3)
            self.assertEqual(entries, sum(q - h for h, q in stats))
            # Without EFC=40, the last consumer cannot reuse its misses.
            shorter, _ = counters("32:48,32:32", True)
            self.assertEqual(stats[2][1], shorter[1][1])
            self.assertGreater(stats[2][0], shorter[1][0])

    def test_vamana_parallel_build_only_python_flow(self) -> None:
        binary = BACKENDS["vamana"]["parallel"]
        if not binary.exists():
            self.skipTest("GArena Vamana parallel backend has not been built")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, _, _ = _write_l2_fixture(root, "uint8")
            runner = BackendRunner(REPO_ROOT, load_backend_preset("diskann_vamana"))
            with patch.dict(os.environ, {"TMPDIR": str(root)}):
                _, rows = runner.run_parallel(
                    [{"R": 4, "L": 8}, {"R": 6, "L": 10}],
                    DatasetArgs(base, data_type="uint8"),
                    RunOptions(
                        target_recall=0.5,
                        recall_at=2,
                        build_threads=2,
                        query_threads=None,
                        cache_capacity=32,
                        evaluate=False,
                    ),
                )
            self.assertEqual(list(root.glob("garena-vamana-*")), [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["type"], "batch_summary")
        self.assertEqual(rows[0]["mode"], "parallel")
        self.assertGreater(rows[0]["build_s"], 0.0)
        self.assertGreater(rows[0]["pq_prepare_s"], 0.0)
        self.assertGreater(rows[0]["graph_build_s"], 0.0)
        self.assertAlmostEqual(
            rows[0]["build_s"],
            rows[0]["pq_prepare_s"] + rows[0]["graph_build_s"],
            places=5,
        )

    def test_vamana_producer_uses_effective_complexity(self) -> None:
        backend = BACKENDS["vamana"]
        if not backend["parallel"].exists():
            self.skipTest("GArena Vamana parallel backend has not been built")
        with tempfile.TemporaryDirectory() as directory:
            paths = _write_l2_fixture(Path(directory), "float")
            completed = _run_backend(
                backend["parallel"],
                paths,
                "float",
                "14:2,2:14",
                parallel=True,
            )
        self.assertIn(
            "[PRODUCER] R=2 L=14",
            completed.stderr,
        )

    def test_all_serial_backends_emit_curve_points(self) -> None:
        for algorithm, backend in BACKENDS.items():
            serial_binary = backend["serial"]
            if not serial_binary.exists():
                continue
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as directory:
                paths = _write_l2_fixture(Path(directory), "float")
                rows = parse_tsv(
                    _run_backend(
                        serial_binary,
                        paths,
                        "float",
                        backend["single_config"],
                        curve_probe=True,
                    ).stdout,
                    backend["params"],
                )
                results = [row for row in rows if row["type"] == "result"]
                points = [row for row in rows if row["type"] == "curve_point"]
                self.assertEqual(len(results), 2)
                self.assertGreaterEqual(len(points), 4)
                self.assertLessEqual(len(points), 8)
                self.assertEqual(sum(row["is_anchor"] for row in points), 2)
                self.assertEqual(
                    {row["target_name"] for row in points},
                    {"throughput", "latency"},
                )
                self.assertTrue(
                    all(row["search_param"] > 0 and row["recall"] is not None for row in points)
                )

    def test_all_backends_support_bin_l2_types_and_dual_target_tsv(self) -> None:
        for algorithm, backend in BACKENDS.items():
            serial_binary = backend["serial"]
            if not serial_binary.exists():
                continue
            for data_type in ("float", "uint8", "int8"):
                with self.subTest(algorithm=algorithm, data_type=data_type):
                    with tempfile.TemporaryDirectory() as directory:
                        paths = _write_l2_fixture(Path(directory), data_type)
                        completed = _run_backend(
                            serial_binary,
                            paths,
                            data_type,
                            backend["single_config"],
                        )
                        rows = parse_tsv(completed.stdout, backend["params"])
                        self.assertEqual(len(rows), 2)
                        self.assertEqual(
                            {row["target_name"] for row in rows},
                            {"throughput", "latency"},
                        )
                        self.assertTrue(all(row["mode"] == "serial" for row in rows))
                        self.assertTrue(all(row["recall"] is not None for row in rows))
                        self.assertTrue(
                            next(
                                row for row in rows if row["target_name"] == "throughput"
                            )["qps"]
                            is not None
                        )
                        self.assertTrue(
                            next(
                                row for row in rows if row["target_name"] == "latency"
                            )["query_batch_latency_ms"]
                            is not None
                        )
                        search_params = [
                            (row["recall_at"], row["search_param"]) for row in rows
                        ]
                        if algorithm == "hnsw":
                            self.assertTrue(
                                any(
                                    search_param is not None
                                    and search_param < result_k
                                    for result_k, search_param in search_params
                                ),
                                "HNSW should be able to select efSearch below result_k",
                            )
                        else:
                            self.assertTrue(
                                all(
                                    search_param is not None
                                    and search_param >= result_k
                                    for result_k, search_param in search_params
                                )
                            )

        missing = [
            algorithm
            for algorithm, backend in BACKENDS.items()
            if not backend["serial"].exists()
        ]
        if len(missing) == len(BACKENDS):
            self.skipTest("GArena backends have not been built")

    def test_all_parallel_backends_emit_dual_target_tsv(self) -> None:
        for algorithm, backend in BACKENDS.items():
            parallel_binary = backend["parallel"]
            if not parallel_binary.exists():
                continue
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as directory:
                paths = _write_l2_fixture(Path(directory), "float")
                completed = _run_backend(
                    parallel_binary,
                    paths,
                    "float",
                    backend["multi_config"],
                    parallel=True,
                )
                rows = parse_tsv(completed.stdout, backend["params"])
                results = [row for row in rows if row["type"] == "result"]
                self.assertEqual(rows[0]["type"], "batch_summary")
                self.assertEqual(len(results), 4)
                self.assertEqual(
                    {row["target_name"] for row in results},
                    {"throughput", "latency"},
                )
                if algorithm in {"nsg", "vamana"}:
                    self.assertTrue(
                        all(
                            row["search_param"] is not None
                            and row["search_param"] >= row["recall_at"]
                            for row in results
                        )
                    )

        if not any(backend["parallel"].exists() for backend in BACKENDS.values()):
            self.skipTest("GArena parallel backends have not been built")

    def test_vamana_serial_parallel_recall_consistency(self) -> None:
        backend = BACKENDS["vamana"]
        if not backend["serial"].exists() or not backend["parallel"].exists():
            self.skipTest("GArena Vamana backends have not been built")

        with tempfile.TemporaryDirectory() as directory:
            paths = _write_l2_fixture(Path(directory), "float", count=64)
            for configs in (backend["single_config"], backend["multi_config"]):
                with self.subTest(configs=configs):
                    serial = parse_tsv(
                        _run_backend(
                            backend["serial"], paths, "float", configs
                        ).stdout,
                        backend["params"],
                    )
                    parallel = parse_tsv(
                        _run_backend(
                            backend["parallel"],
                            paths,
                            "float",
                            configs,
                            parallel=True,
                        ).stdout,
                        backend["params"],
                    )
                    serial_recall = {
                        (tuple(row["config"].values()), row["target_name"]): row["recall"]
                        for row in serial
                        if row["type"] == "result"
                    }
                    parallel_recall = {
                        (tuple(row["config"].values()), row["target_name"]): row["recall"]
                        for row in parallel
                        if row["type"] == "result"
                    }
                    self.assertEqual(serial_recall.keys(), parallel_recall.keys())
                    for key in serial_recall:
                        self.assertAlmostEqual(
                            serial_recall[key],
                            parallel_recall[key],
                            delta=0.25,
                            msg=f"recall mismatch for {key}",
                        )

    def test_vamana_tsv_protocol(self) -> None:
        serial_binary = DISKANN_BUILD_ROOT / "garena_serial_vamana"
        parallel_binary = DISKANN_BUILD_ROOT / "garena_parallel_vamana"
        if not serial_binary.exists() or not parallel_binary.exists():
            self.skipTest("GArena DiskANN backend has not been built")

        for data_type in ("float", "uint8", "int8"):
            with self.subTest(data_type=data_type), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                base = root / "base.bin"
                query = root / "query.bin"
                gt = root / "gt.ibin"
                offset = -32 if data_type == "int8" else 0
                rows = [(i + offset, i % 3 + (offset // 32)) for i in range(64)]
                _write_vectors(base, rows, data_type)
                _write_vectors(query, [rows[0], rows[20]], data_type)
                _write_gt(gt, [[0, 1], [20, 19]])
                common = [
                    "--data_path", str(base),
                    "--query_path", str(query),
                    "--gt_path", str(gt),
                    "--data_type", data_type,
                    "--build_threads", "2",
                    "--query_threads", "2",
                    "--configs", "4:8,6:10",
                    "--targets",
                    "qps_target:qps:1:2:0.5,latency_target:latency:1:1:0.5",
                    "--tsv",
                ]

                serial = subprocess.run(
                    [str(serial_binary), *common],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                serial_rows = parse_tsv(serial.stdout, ["R", "L"])
                self.assertEqual(len(serial_rows), 4)
                self.assertEqual(
                    {tuple(row["config"].values()) for row in serial_rows},
                    {(4, 8), (6, 10)},
                )
                self.assertTrue(all(row["mode"] == "serial" for row in serial_rows))
                self.assertTrue(all(row["build_s"] is not None for row in serial_rows))
                serial_prepare = re.search(
                    r"stage=shared_pq_prepare\b.*\bseconds=([0-9.eE+-]+)",
                    serial.stderr,
                )
                self.assertIsNotNone(serial_prepare)
                serial_prepare_s = float(serial_prepare.group(1))
                self.assertTrue(
                    all(float(row["build_s"]) > serial_prepare_s for row in serial_rows)
                )
                qps_rows = [row for row in serial_rows if row["target_name"] == "qps_target"]
                latency_rows = [
                    row for row in serial_rows if row["target_name"] == "latency_target"
                ]
                self.assertTrue(all(row["qps"] is not None for row in qps_rows))
                self.assertTrue(
                    all(row["query_batch_latency_ms"] is not None for row in latency_rows)
                )

                parallel = subprocess.run(
                    [str(parallel_binary), *common, "--cache_capacity", "16"],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                parallel_rows = parse_tsv(parallel.stdout, ["R", "L"])
                self.assertEqual(len(parallel_rows), 5)
                self.assertEqual(parallel_rows[0]["type"], "batch_summary")
                parallel_prepare = re.search(
                    r"stage=shared_pq_prepare\b.*\bseconds=([0-9.eE+-]+)",
                    parallel.stderr,
                )
                self.assertIsNotNone(parallel_prepare)
                self.assertGreater(
                    float(parallel_rows[0]["build_s"]),
                    float(parallel_prepare.group(1)),
                )
                self.assertAlmostEqual(
                    float(parallel_rows[0]["build_s"]),
                    float(parallel_rows[0]["pq_prepare_s"])
                    + float(parallel_rows[0]["graph_build_s"]),
                    places=5,
                )
                self.assertEqual(
                    {
                        tuple(row["config"].values())
                        for row in parallel_rows
                        if row["type"] == "result"
                    },
                    {(4, 8), (6, 10)},
                )

    def test_vamana_subset_csv_two_stage_flow(self) -> None:
        serial_binary = DISKANN_BUILD_ROOT / "garena_serial_vamana"
        if not serial_binary.exists():
            self.skipTest("GArena DiskANN backend has not been built")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "subset-base.bin"
            query = root / "subset-query.bin"
            gt = root / "subset-gt.ibin"
            subset_csv = root / "subset.csv"
            base_order = root / "base-order.txt"
            selected_order = root / "selected-order.txt"
            rows = [(float(i), float(i % 5)) for i in range(128)]
            _write_vectors(base, rows)
            _write_vectors(query, [rows[0]])
            _write_gt(gt, [list(range(128)) + [127] * (1000 - 128)])
            configs = [
                {"R": 4, "L": 8},
                {"R": 4, "L": 10},
                {"R": 6, "L": 8},
                {"R": 6, "L": 10},
            ]
            write_order(base_order, configs, ["R", "L"])

            build_dir = DISKANN_BUILD_ROOT.parent.relative_to(
                REPO_ROOT / "algorithms/diskann-garena"
            )
            subset_argv = [
                "benchmark_subset.py",
                "--preset", "diskann_vamana",
                "--params", "R=4,6;L=8,10",
                "--subset-data-path", str(base),
                "--subset-query-path", str(query),
                "--subset-gt-path", str(gt),
                "--data-type", "float",
                "--build-threads", "2",
                "--query-threads", "2",
                "--output", str(subset_csv),
            ]
            with (
                patch.object(sys, "argv", subset_argv),
                patch.object(
                    benchmark_subset,
                    "load_backend_preset",
                    side_effect=lambda name: replace(
                        load_backend_preset(name), build_dir=build_dir
                    ),
                ),
            ):
                self.assertEqual(benchmark_subset.main(), 0)
            table = read_serial_csv(subset_csv)
            self.assertEqual(len(table.rows), 4)
            csv_before = subset_csv.read_bytes()

            subprocess.run(
                [
                    sys.executable,
                    "tools/tuning/filter_order_by_subset.py",
                    "--subset-results", str(subset_csv),
                    "--base-order", str(base_order),
                    "--keep", "0.5",
                    "--output", str(selected_order),
                ],
                cwd=REPO_ROOT,
                check=True,
                text=True,
                capture_output=True,
            )
            self.assertEqual(len(read_order(selected_order, ["R", "L"])), 2)
            self.assertEqual(subset_csv.read_bytes(), csv_before)

    def test_hnsw_and_nsg_tsv_protocols(self) -> None:
        cases = [
            (
                BUILD_ROOT / "hnsw/garena_serial_hnsw",
                BUILD_ROOT / "hnsw/garena_parallel_hnsw",
                ["M", "efConstruction"],
                "2:4,4:2",
                "[PRODUCER] M=4 EFC=2",
            ),
            (
                BUILD_ROOT / "nsg/garena_serial_nsg",
                BUILD_ROOT / "nsg/garena_parallel_nsg",
                ["R", "L"],
                "8:20,10:20",
                "[PRODUCER] R=10 L=20",
            ),
        ]
        for serial_binary, parallel_binary, param_names, config, producer_log in cases:
            with self.subTest(backend=param_names[0]), tempfile.TemporaryDirectory() as directory:
                if not serial_binary.exists() or not parallel_binary.exists():
                    self.skipTest("GArena C++ backends have not been built")
                root = Path(directory)
                base = root / "base.fbin"
                query = root / "query.fbin"
                gt = root / "gt.ibin"
                _write_vectors(base, [(float(i), float(i % 3)) for i in range(256)])
                _write_vectors(query, [(0.0, 0.0), (20.0, 2.0)])
                _write_gt(gt, [[0, 1], [20, 19]])

                serial = subprocess.run(
                    [
                        str(serial_binary),
                        "--data_path",
                        str(base),
                        "--query_path",
                        str(query),
                        "--gt_path",
                        str(gt),
                        "--data_type",
                        "float",
                        "--configs",
                        config,
                        "--targets",
                        "qps_target:qps:1:2:0.5,latency_target:latency:1:1:0.5",
                        "--build_threads",
                        "1",
                        "--query_threads",
                        "4",
                        "--tsv",
                    ],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                serial_rows = parse_tsv(serial.stdout, param_names)
                self.assertEqual(len(serial_rows), 4)
                self.assertEqual(serial_rows[0]["type"], "result")
                qps_row = next(row for row in serial_rows if row["target_name"] == "qps_target")
                latency_row = next(
                    row for row in serial_rows if row["target_name"] == "latency_target"
                )
                self.assertIsNotNone(qps_row["qps"])
                self.assertIsNone(qps_row["query_batch_latency_ms"])
                self.assertIsNone(latency_row["qps"])
                self.assertIsNotNone(latency_row["query_batch_latency_ms"])
                self.assertIn("latency_ms=", serial.stderr)

                legacy = subprocess.run(
                    [
                        str(serial_binary),
                        "--data_path",
                        str(base),
                        "--query_path",
                        str(query),
                        "--gt_path",
                        str(gt),
                        "--data_type",
                        "float",
                        "--configs",
                        config,
                        "--targets",
                        "legacy:1:0.5",
                        "--build_threads",
                        "1",
                        "--query_threads",
                        "1",
                    ],
                    check=False,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(legacy.returncode, 0)
                self.assertIn(
                    "expected name:objective:result_k:gt_k:target_recall",
                    legacy.stderr,
                )

                gt_scope_too_large = subprocess.run(
                    [
                        str(serial_binary),
                        "--data_path", str(base),
                        "--query_path", str(query),
                        "--gt_path", str(gt),
                        "--data_type", "float",
                        "--configs", config,
                        "--targets", "too_large:qps:1:3:0.5",
                        "--build_threads", "1",
                        "--query_threads", "1",
                    ],
                    check=False,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(gt_scope_too_large.returncode, 0)
                self.assertIn("GT k", gt_scope_too_large.stderr)
                self.assertIn("smaller", gt_scope_too_large.stderr)

                unknown_objective = subprocess.run(
                    [
                        str(serial_binary),
                        "--data_path",
                        str(base),
                        "--query_path",
                        str(query),
                        "--gt_path",
                        str(gt),
                        "--data_type",
                        "float",
                        "--configs",
                        config,
                        "--targets",
                        "unknown:throughput:1:1:0.5",
                        "--build_threads",
                        "1",
                        "--query_threads",
                        "1",
                    ],
                    check=False,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(unknown_objective.returncode, 0)

                for invalid_target in (
                    "trailing_colon:qps:1:1:0.5:",
                    "trailing_comma:qps:1:1:0.5,",
                    "empty_item:qps:1:1:0.5,,other:qps:1:1:0.5",
                    ":qps:1:1:0.5",
                    "empty_objective::1:1:0.5",
                    "empty_result_k:qps::1:0.5",
                    "empty_gt_k:qps:1::0.5",
                    "result_exceeds_gt:qps:2:1:0.5",
                    "empty_recall:qps:1:1:",
                    "",
                ):
                    invalid_serial = subprocess.run(
                        [
                            str(serial_binary),
                            "--data_path",
                            str(base),
                            "--query_path",
                            str(query),
                            "--gt_path",
                            str(gt),
                            "--data_type",
                            "float",
                            "--configs",
                            config,
                            "--targets",
                            invalid_target,
                            "--build_threads",
                            "1",
                            "--query_threads",
                            "1",
                        ],
                        check=False,
                        text=True,
                        capture_output=True,
                    )
                    self.assertNotEqual(
                        invalid_serial.returncode,
                        0,
                        msg=f"serial accepted invalid target {invalid_target!r}",
                    )

                parallel_args = [
                    str(parallel_binary),
                    "--data_path",
                    str(base),
                    "--data_type",
                    "float",
                    "--configs",
                    config,
                    "--cache_capacity",
                    "16",
                    "--scheduler_window",
                    "1",
                    "--build_threads",
                    "1",
                    "--tsv",
                ]
                parallel_args.extend(
                    [
                        "--query_path",
                        str(query),
                        "--gt_path",
                        str(gt),
                        "--targets",
                        "qps_target:qps:1:2:0.5,latency_target:latency:1:1:0.5",
                        "--query_threads",
                        "4",
                    ]
                )
                parallel = subprocess.run(
                    parallel_args,
                    check=True,
                    text=True,
                    capture_output=True,
                )
                parallel_rows = parse_tsv(parallel.stdout, param_names)
                self.assertEqual(parallel_rows[0]["type"], "batch_summary")
                self.assertIn(producer_log, parallel.stderr)
                self.assertEqual(len(parallel_rows), 5)
                if param_names[0] == "M":
                    self.assertEqual(
                        parallel_rows[0]["produced_tasks"],
                        parallel_rows[0]["consumed_tasks"],
                    )
                    self.assertEqual(parallel_rows[0]["produced_tasks"], 256)
                    self.assertLessEqual(
                        parallel_rows[0]["peak_scheduler_backlog"], 1
                    )
                parallel_qps_row = next(
                    row
                    for row in parallel_rows
                    if row.get("target_name") == "qps_target"
                )
                parallel_latency_row = next(
                    row
                    for row in parallel_rows
                    if row.get("target_name") == "latency_target"
                )
                self.assertIsNotNone(parallel_qps_row["qps"])
                self.assertIsNone(parallel_qps_row["query_batch_latency_ms"])
                self.assertIsNone(parallel_latency_row["qps"])
                self.assertIsNotNone(
                    parallel_latency_row["query_batch_latency_ms"]
                )
                self.assertIn("qps=", parallel.stderr)
                self.assertIn("latency_ms=", parallel.stderr)

                for invalid_target in (
                    "legacy:1:0.5",
                    "unknown:throughput:1:1:0.5",
                    "trailing_colon:qps:1:1:0.5:",
                    "trailing_comma:qps:1:1:0.5,",
                    "empty_item:qps:1:1:0.5,,other:qps:1:1:0.5",
                    ":qps:1:1:0.5",
                    "empty_objective::1:1:0.5",
                    "empty_result_k:qps::1:0.5",
                    "empty_gt_k:qps:1::0.5",
                    "result_exceeds_gt:qps:2:1:0.5",
                    "empty_recall:qps:1:1:",
                    "",
                ):
                    invalid_parallel = subprocess.run(
                        [
                            str(parallel_binary),
                            "--data_path",
                            str(base),
                            "--data_type",
                            "float",
                            "--configs",
                            config,
                            "--targets",
                            invalid_target,
                            "--build_threads",
                            "1",
                        ],
                        check=False,
                        text=True,
                        capture_output=True,
                    )
                    self.assertNotEqual(
                        invalid_parallel.returncode,
                        0,
                        msg=f"parallel accepted invalid target {invalid_target!r}",
                    )


def _write_vectors(
    path: Path,
    rows: list[tuple[float, ...] | tuple[int, ...]],
    data_type: str = "float",
) -> None:
    format_code = {"float": "f", "uint8": "B", "int8": "b"}[data_type]
    with path.open("wb") as stream:
        stream.write(struct.pack("<II", len(rows), len(rows[0])))
        for row in rows:
            stream.write(struct.pack(f"<{len(row)}{format_code}", *row))


def _write_gt(path: Path, rows: list[list[int]]) -> None:
    with path.open("wb") as stream:
        gt_k = len(rows[0])
        flat = [item for row in rows for item in row]
        stream.write(struct.pack("<II", len(rows), gt_k))
        stream.write(struct.pack(f"<{len(flat)}I", *flat))


def _write_l2_fixture(
    root: Path,
    data_type: str,
    *,
    count: int = 128,
) -> tuple[Path, Path, Path]:
    offset = -32 if data_type == "int8" else 0
    base_rows = [
        (
            i + offset,
            (i * 3) % 17 + offset,
            (i * 5) % 19 + offset,
            (i * 7) % 23 + offset,
        )
        for i in range(count)
    ]
    query_rows = [base_rows[index] for index in (0, 9, 21)]
    gt_rows = [
        sorted(
            range(len(base_rows)),
            key=lambda index: sum(
                (float(value) - float(base_rows[index][dimension])) ** 2
                for dimension, value in enumerate(query)
            ),
        )[:4]
        for query in query_rows
    ]
    base = root / "base.bin"
    query = root / "query.bin"
    gt = root / "gt.ibin"
    _write_vectors(base, base_rows, data_type)
    _write_vectors(query, query_rows, data_type)
    _write_gt(gt, gt_rows)
    return base, query, gt


def _run_backend(
    binary: Path,
    paths: tuple[Path, Path, Path],
    data_type: str,
    configs: str,
    *,
    parallel: bool = False,
    curve_probe: bool = False,
) -> subprocess.CompletedProcess[str]:
    base, query, gt = paths
    command = [
        str(binary),
        "--data_path",
        str(base),
        "--query_path",
        str(query),
        "--gt_path",
        str(gt),
        "--data_type",
        data_type,
        "--configs",
        configs,
        "--targets",
        DUAL_TARGETS,
        "--build_threads",
        "2",
        "--query_threads",
        "2",
        "--tsv",
    ]
    if parallel:
        command.extend(["--cache_capacity", "32"])
    if curve_probe:
        if "vamana" in binary.name:
            command.extend(
                [
                    "--curve_probe_ratios",
                    "0.1,0.2,0.4",
                    "--query_repeats",
                    "3",
                ]
            )
        else:
            command.extend(["--curve_probe_ratio", "0.1"])
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    )


if __name__ == "__main__":
    unittest.main()
