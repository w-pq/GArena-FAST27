from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from garena.formats import (
    SerialTable,
    TargetSpec,
    read_order,
    write_curve_csv,
    write_serial_csv,
)
from tools.tuning.filter_order_by_subset import filter_by_ranked_order
from tools.tuning import run_full_e2e
from tools.tuning.run_e2e import (
    FIXED_BATCH_SIZE,
    FIXED_CURVE_PROBE_RATIOS,
    FIXED_SUBSET_QUERY_REPEATS,
    _performance_line,
    _prepare_stage_outputs,
    _required_batch_count,
    _validate_stage_inputs,
    build_commands,
    finalize_subset,
    load_experiment,
    read_order_manifest,
    restore_subset_attempt,
    snapshot_subset_attempt,
    write_order_manifest,
)
from tools.tuning.run_full_e2e import build_parser as build_full_e2e_parser


class E2EConfigTests(unittest.TestCase):
    def _write_config(self, directory: str, extra: str = "") -> Path:
        path = Path(directory) / "experiment.toml"
        path.write_text(
            textwrap.dedent(
                f"""
                algorithm = "hnsw"
                params = "M=16,32;efConstruction=100,200"
                targets = ["qps:10:100:0.9", "latency:10:100:0.9"]
                orders = ["grid", "random", "bo"]
                bo_target = "qps:10:100:0.9"
                subset = true
                data_path = "{Path(directory) / 'dataset/sift1m/base.fbin'}"
                query_path = "{Path(directory) / 'dataset/sift1m/query.fbin'}"
                gt_path = "{Path(directory) / 'dataset/sift1m/gt.ibin'}"
                output_dir = "{directory}/output"
                {extra}
                """
            ),
            encoding="utf-8",
        )
        return path

    def test_loads_and_unifies_measurement_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            self.assertEqual(experiment.preset, "faiss_hnsw")
            self.assertEqual(len(experiment.configs), 4)
            self.assertEqual(experiment.targets, experiment.all_targets)
            self.assertEqual(experiment.orders, ["grid", "random", "bo"])
            self.assertEqual(experiment.log_path, experiment.output_dir / "run.ansi.log")
            self.assertEqual(experiment.subset_performance_weight, 0.5)

    def test_subset_performance_weight_is_configurable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(
                self._write_config(directory, "subset_performance_weight = 0.7")
            )
            self.assertEqual(experiment.subset_performance_weight, 0.7)
            with self.assertRaisesRegex(ValueError, "subset_performance_weight"):
                load_experiment(
                    self._write_config(directory, "subset_performance_weight = 1.1")
                )

    def test_commands_are_split_into_four_stages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            self.assertEqual(
                [label for label, _ in build_commands(experiment, "serial")],
                ["Build backends", "Measure the full grid serially"],
            )
            self.assertEqual(
                [label for label, _ in build_commands(experiment, "subset")],
                ["Prepare subset data", "Measure subset configurations"],
            )
            order_commands = dict(build_commands(experiment, "order"))
            self.assertEqual(
                list(order_commands),
                [
                    "Generate grid-full order",
                    "Generate grid-subset-qps_10_100_0.9 order",
                    "Generate grid-subset-latency_10_100_0.9 order",
                    "Generate random-full order",
                    "Generate random-subset-qps_10_100_0.9 order",
                    "Generate random-subset-latency_10_100_0.9 order",
                    "Generate bo-full order",
                    "Generate bo-subset-qps_10_100_0.9 order",
                    "Generate bo-subset-latency_10_100_0.9 order",
                ],
            )
            bo = order_commands["Generate bo-full order"]
            self.assertIn("--bo-initial-samples", bo)
            subset = dict(build_commands(experiment, "subset"))["Prepare subset data"]
            self.assertIn("--subset-ratio", subset)
            with mock.patch.dict(
                "os.environ", {"GARENA_SUBSET_CACHE_DIR": str(Path(directory) / "cache")}
            ):
                cached = dict(build_commands(experiment, "subset"))["Prepare subset data"]
            self.assertEqual(
                cached[cached.index("--cache-dir") + 1], str(Path(directory) / "cache")
            )
            benchmark = dict(build_commands(experiment, "subset"))["Measure subset configurations"]
            self.assertIn("--subset-data-path", benchmark)
            self.assertEqual(
                Path(benchmark[benchmark.index("--curves-output") + 1]),
                experiment.subset_curves_path,
            )
            self.assertEqual(
                benchmark[benchmark.index("--targets") + 1],
                "qps:10:100:0.9,latency:10:100:0.9",
            )
            self.assertEqual(
                benchmark[benchmark.index("--curve-probe-ratios") + 1],
                ",".join(f"{ratio:g}" for ratio in FIXED_CURVE_PROBE_RATIOS),
            )
            self.assertEqual(
                benchmark[benchmark.index("--query-repeats") + 1],
                str(FIXED_SUBSET_QUERY_REPEATS),
            )
            experiment.orders_dir.mkdir(parents=True)
            write_order_manifest(experiment)
            parallel_commands = build_commands(experiment, "parallel")
            self.assertEqual(len(parallel_commands), 9)
            for _, parallel in parallel_commands:
                self.assertNotIn("--evaluate", parallel)
                self.assertNotIn("--batch-cache", parallel)
                self.assertEqual(
                    parallel[parallel.index("--batch-size") + 1],
                    str(FIXED_BATCH_SIZE),
                )
                self.assertEqual(
                    parallel[parallel.index("--targets") + 1],
                    "qps:10:100:0.9,latency:10:100:0.9",
                )
            resumed = build_commands(experiment, "parallel", resume=True)
            self.assertTrue(all("--resume" in command for _, command in resumed))

    def test_uses_flat_order_and_parallel_file_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            self.assertEqual(
                [variant.order_path.name for variant in experiment.order_variants()],
                [
                    "grid-full.txt",
                    "grid-subset-qps_10_100_0.9.txt",
                    "grid-subset-latency_10_100_0.9.txt",
                    "random-full.txt",
                    "random-subset-qps_10_100_0.9.txt",
                    "random-subset-latency_10_100_0.9.txt",
                    "bo-full.txt",
                    "bo-subset-qps_10_100_0.9.txt",
                    "bo-subset-latency_10_100_0.9.txt",
                ],
            )
            experiment.orders_dir.mkdir(parents=True)
            write_order_manifest(experiment)
            commands = build_commands(experiment, "parallel")
            outputs = [
                Path(command[command.index("--output") + 1]).name
                for _, command in commands
            ]
            self.assertEqual(
                outputs,
                [
                    "grid-full.csv",
                    "grid-subset-qps_10_100_0.9.csv",
                    "grid-subset-latency_10_100_0.9.csv",
                    "random-full.csv",
                    "random-subset-qps_10_100_0.9.csv",
                    "random-subset-latency_10_100_0.9.csv",
                    "bo-full.csv",
                    "bo-subset-qps_10_100_0.9.csv",
                    "bo-subset-latency_10_100_0.9.csv",
                ],
            )
            self.assertEqual(len(read_order_manifest(experiment)), 9)
            manifest = experiment.order_manifest_path.read_text(encoding="utf-8")
            experiment.order_manifest_path.write_text(
                manifest.replace("grid-full", "stale-full", 1),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_order_manifest(experiment)

    def test_rejects_old_order_key_and_incomplete_bo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unknown experiment keys"):
                load_experiment(self._write_config(directory, 'typo = "x"'))

            path = self._write_config(directory)
            text = path.read_text(encoding="utf-8").replace(
                'bo_target = "qps:10:100:0.9"\n', ""
            )
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bo_target is required"):
                load_experiment(path)

            path = self._write_config(directory)
            text = path.read_text(encoding="utf-8").replace(
                'orders = ["grid", "random", "bo"]', 'order = "bo"'
            )
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown experiment keys"):
                load_experiment(path)

            path = self._write_config(directory, 'subset_target = "qps:10:100:0.9"')
            with self.assertRaisesRegex(ValueError, "unknown experiment keys"):
                load_experiment(path)

    def test_subset_and_order_stages_replace_owned_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            experiment.output_dir.mkdir()
            experiment.serial_path.write_text("keep", encoding="utf-8")
            experiment.subset_dir.mkdir()
            (experiment.subset_dir / "old.bin").write_text("old", encoding="utf-8")
            _prepare_stage_outputs(
                experiment, "subset", force=False, dry_run=False
            )
            self.assertFalse((experiment.subset_dir / "old.bin").exists())
            self.assertEqual(
                experiment.serial_path.read_text(encoding="utf-8"), "keep"
            )

            experiment.orders_dir.mkdir()
            (experiment.orders_dir / "old.txt").write_text("old", encoding="utf-8")
            experiment.order_manifest_path.write_text("old", encoding="utf-8")
            experiment.order_summary_path.write_text("old", encoding="utf-8")
            _prepare_stage_outputs(
                experiment, "order", force=False, dry_run=False
            )
            self.assertFalse((experiment.orders_dir / "old.txt").exists())
            self.assertFalse(experiment.order_manifest_path.exists())
            self.assertFalse(experiment.order_summary_path.exists())

    def test_subset_retry_reuses_data_and_snapshots_each_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            experiment.subset_dir.mkdir(parents=True)
            for name in ("base.bin", "query.bin", "gt.bin"):
                (experiment.subset_dir / name).write_text(name, encoding="utf-8")
            for path in (
                experiment.subset_results_path,
                experiment.subset_curves_path,
                experiment.subset_dir / "summary.txt",
                *(
                    experiment.subset_order_path(target)
                    for target in experiment.targets
                ),
            ):
                path.write_text(path.name, encoding="utf-8")
            snapshot = snapshot_subset_attempt(experiment, 1)
            self.assertTrue((snapshot / "serial.csv").is_file())

            _prepare_stage_outputs(
                experiment,
                "subset",
                force=False,
                dry_run=False,
                reuse_subset_data=True,
            )
            self.assertTrue((experiment.subset_dir / "base.bin").is_file())
            self.assertTrue((experiment.subset_dir / "gt.bin").is_file())
            self.assertTrue((snapshot / "serial.csv").is_file())
            self.assertFalse(experiment.subset_results_path.exists())
            self.assertEqual(
                [label for label, _ in build_commands(
                    experiment, "subset", reuse_subset_data=True
                )],
                ["Measure subset configurations"],
            )

    def test_restores_complete_subset_attempt_without_touching_fixed_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            experiment.subset_dir.mkdir(parents=True)
            fixed = {}
            for name in ("base.bin", "query.bin", "gt.bin"):
                path = experiment.subset_dir / name
                path.write_text(f"fixed-{name}", encoding="utf-8")
                fixed[path] = path.read_text(encoding="utf-8")
            active = [
                experiment.subset_results_path,
                experiment.subset_curves_path,
                experiment.subset_dir / "summary.txt",
                *(experiment.subset_order_path(target) for target in experiment.targets),
            ]
            for path in active:
                path.write_text(f"attempt-{path.name}", encoding="utf-8")
            snapshot = snapshot_subset_attempt(experiment, 2)
            for path in active:
                path.write_text(f"stale-{path.name}", encoding="utf-8")

            restore_subset_attempt(experiment, 2)

            for path in active:
                self.assertEqual(
                    path.read_text(encoding="utf-8"), f"attempt-{path.name}"
                )
            for path, contents in fixed.items():
                self.assertEqual(path.read_text(encoding="utf-8"), contents)
            self.assertTrue(snapshot.is_dir())
            self.assertEqual(list(experiment.subset_dir.glob(".*.restore-*")), [])

    def test_restore_validates_all_artifacts_before_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            experiment.subset_dir.mkdir(parents=True)
            active = [
                experiment.subset_results_path,
                experiment.subset_curves_path,
                experiment.subset_dir / "summary.txt",
                *(experiment.subset_order_path(target) for target in experiment.targets),
            ]
            for path in active:
                path.write_text(f"snapshot-{path.name}", encoding="utf-8")
            snapshot = snapshot_subset_attempt(experiment, 1)
            (snapshot / active[-1].name).unlink()
            for path in active:
                path.write_text(f"active-{path.name}", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "missing artifacts"):
                restore_subset_attempt(experiment, 1)

            for path in active:
                self.assertEqual(
                    path.read_text(encoding="utf-8"), f"active-{path.name}"
                )

    def test_parallel_resume_preserves_existing_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            experiment.parallel_dir.mkdir(parents=True)
            result = experiment.parallel_dir / "existing.csv"
            result.write_text("keep", encoding="utf-8")
            _prepare_stage_outputs(
                experiment,
                "parallel",
                force=False,
                dry_run=False,
                resume=True,
            )
            self.assertEqual(result.read_text(encoding="utf-8"), "keep")
            _prepare_stage_outputs(
                experiment,
                "parallel",
                force=False,
                dry_run=False,
            )
            self.assertFalse(result.exists())

    def test_order_gate_uses_configured_missed_target_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            with (
                mock.patch("tools.tuning.run_e2e._validate_serial"),
                mock.patch("tools.tuning.run_e2e._validate_subset_results"),
                mock.patch("tools.tuning.run_e2e.read_order"),
                mock.patch(
                    "tools.tuning.run_e2e.missed_global_best_targets",
                    return_value=experiment.targets,
                ),
            ):
                _validate_stage_inputs(experiment, "order", max_missed_targets=2)
                with self.assertRaisesRegex(ValueError, "pruning gate failed"):
                    _validate_stage_inputs(
                        experiment, "order", max_missed_targets=1
                    )
            with self.assertRaisesRegex(ValueError, "non-negative"):
                _validate_stage_inputs(
                    experiment, "serial", max_missed_targets=-1
                )

    def test_full_e2e_parser_accepts_late_stage_controls(self) -> None:
        args = build_full_e2e_parser().parse_args(
            [
                "experiment.toml",
                "--start-stage",
                "order",
                "--subset-attempt",
                "3",
                "--max-missed-targets",
                "0",
                "--resume",
            ]
        )
        self.assertEqual(args.subset_attempt, 3)
        self.assertEqual(args.max_missed_targets, 0)
        self.assertTrue(args.resume)

    def test_full_e2e_parser_accepts_subset_attempt_analysis_controls(self) -> None:
        args = build_full_e2e_parser().parse_args(
            [
                "experiment.toml",
                "--start-stage",
                "subset",
                "--subset-only",
                "--force-subset-attempts",
                "--subset-attempts",
                "10",
                "--reuse-subset-data",
                "--subset-fixed-speedup",
                "7",
            ]
        )
        self.assertTrue(args.subset_only)
        self.assertTrue(args.force_subset_attempts)
        self.assertEqual(args.subset_attempts, 10)
        self.assertTrue(args.reuse_subset_data)
        self.assertEqual(args.subset_fixed_speedup, 7.0)

    def test_full_e2e_restores_attempt_and_forwards_controls(self) -> None:
        experiment = object()
        commands = []
        with (
            mock.patch.object(
                run_full_e2e.sys,
                "argv",
                [
                    "run_full_e2e.py",
                    "experiment.toml",
                    "--start-stage",
                    "order",
                    "--subset-attempt",
                    "2",
                    "--max-missed-targets",
                    "0",
                    "--resume",
                ],
            ),
            mock.patch.object(
                run_full_e2e, "load_experiment", return_value=experiment
            ),
            mock.patch.object(run_full_e2e, "restore_subset_attempt") as restore,
            mock.patch.object(
                run_full_e2e,
                "_run",
                side_effect=lambda label, command: commands.append((label, command)),
            ),
        ):
            self.assertEqual(run_full_e2e.main(), 0)

        restore.assert_called_once_with(experiment, 2)
        by_label = dict(commands)
        self.assertEqual(
            by_label["order"][-2:], ["--max-missed-targets", "0"]
        )
        self.assertIn("--resume", by_label["parallel"])

    def test_required_batches_stop_after_all_target_bests_are_seen(self) -> None:
        qps = TargetSpec("qps", 10, 100, 0.9)
        latency = TargetSpec("latency", 10, 100, 0.9)
        configs = [{"M": value} for value in range(12)]
        rows = {}
        for index, config in enumerate(configs):
            rows[f"M={index}"] = {
                "config": config,
                "build_s": 1.0,
                "targets": {
                    qps.column: 100.0 if index == 10 else float(index),
                    latency.column: 1.0 if index == 4 else float(index + 2),
                },
            }
        serial = SerialTable(["M"], [qps, latency], rows)
        self.assertEqual(
            _required_batch_count(serial, configs, [qps]),
            2,
        )
        self.assertEqual(
            _required_batch_count(serial, configs, [qps, latency]),
            2,
        )

    def test_fixed_selection_is_reordered_but_not_reselected(self) -> None:
        grid = [
            {"M": 16, "efConstruction": 100},
            {"M": 16, "efConstruction": 200},
            {"M": 32, "efConstruction": 100},
            {"M": 32, "efConstruction": 200},
        ]
        ranked = [grid[2], grid[0], grid[3], grid[1]]
        base = [grid[1], grid[2], grid[3], grid[0]]
        self.assertEqual(
            filter_by_ranked_order(base, ranked, 0.5),
            [grid[2], grid[0]],
        )

    def test_subset_targets_produce_independent_rankings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            experiment = load_experiment(self._write_config(directory))
            experiment.subset_dir.mkdir(parents=True)
            qps, latency = experiment.targets
            rows = []
            for index, config in enumerate(experiment.configs):
                rows.append(
                    {
                        "config": config,
                        "build_s": 1.0,
                        "targets": {
                            qps.column: [4000.0, 3000.0, 2000.0, 1000.0][index],
                            latency.column: [40.0, 30.0, 10.0, 20.0][index],
                        },
                    }
                )
            for path in (experiment.serial_path, experiment.subset_results_path):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    write_serial_csv(
                        stream,
                        param_names=["M", "efConstruction"],
                        targets=experiment.targets,
                        rows=rows,
                    )
            curve_rows = []
            for index, config in enumerate(experiment.configs):
                for target in experiment.targets:
                    anchor_performance = (
                        [4000.0, 3000.0, 2000.0, 1000.0][index]
                        if target.objective == "qps"
                        else [40.0, 30.0, 10.0, 20.0][index]
                    )
                    for search, factor, is_anchor in [
                        (90, 1.1, False),
                        (100, 1.0, True),
                        (110, 0.9, False),
                    ]:
                        curve_rows.append(
                            {
                                "config": config,
                                "target_name": target.name,
                                "search_param": search,
                                "recall": 0.9,
                                "qps": (
                                    anchor_performance * factor
                                    if target.objective == "qps"
                                    else None
                                ),
                                "query_batch_latency_ms": (
                                    anchor_performance / factor
                                    if target.objective == "latency"
                                    else None
                                ),
                                "is_anchor": is_anchor,
                            }
                        )
            with experiment.subset_curves_path.open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                write_curve_csv(
                    stream,
                    param_names=["M", "efConstruction"],
                    rows=curve_rows,
                )
            summary = finalize_subset(experiment)
            self.assertNotIn("[SUBSET SCORE]", summary)
            self.assertNotIn("reachable=", summary)
            self.assertNotIn("unreachable=", summary)
            qps_order = read_order(
                experiment.subset_order_path(qps), ["M", "efConstruction"]
            )
            latency_order = read_order(
                experiment.subset_order_path(latency), ["M", "efConstruction"]
            )
            self.assertEqual(qps_order[:2], experiment.configs[:2])
            self.assertEqual(latency_order[:2], experiment.configs[2:])

    def test_performance_loss_supports_qps_and_latency(self) -> None:
        configs = [{"M": 16}, {"M": 32}]
        qps = TargetSpec("qps", 10, 100, 0.9)
        latency = TargetSpec("latency", 10, 100, 0.9)
        table = SerialTable(
            ["M"],
            [qps, latency],
            {
                "M=16": {
                    "config": configs[0],
                    "build_s": 1.0,
                    "targets": {qps.column: 100.0, latency.column: 10.0},
                },
                "M=32": {
                    "config": configs[1],
                    "build_s": 1.0,
                    "targets": {qps.column: 80.0, latency.column: 12.0},
                },
            },
        )
        self.assertIn("loss=20.00%", _performance_line("qps", [configs[1]], table, qps))
        self.assertIn(
            "loss=20.00%",
            _performance_line("latency", [configs[1]], table, latency),
        )

if __name__ == "__main__":
    unittest.main()
