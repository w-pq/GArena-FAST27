"""Regression checks for the paper-order runner and its measurement contracts."""

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from AE.experiments.fig11.run import breakdown
from AE.experiments.fig15.run import ALPHAS, SCENARIO, quality
from AE.shared.plotting.render import AE, PLOTS, render
from AE.shared.runner.inputs import DATASETS, FRACTIONS, GRID, SCENARIOS, Inputs, read
from AE.shared.runner.measure import SEARCH_TIMES, Run, read_trace, search_times, serial_times
from AE.shared.runner.suite import run_suite


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = Inputs()

    def test_scope_and_order(self):
        self.assertEqual(
            list(PLOTS),
            ["table01", "fig10", "fig11", "fig12", "fig13", "table03", "fig14", "fig15"],
        )
        self.assertEqual(
            {p.stem for p in (AE / "scripts").glob("*.sh")},
            {*PLOTS, "run_all", "build", "hello_world"},
        )
        for name in PLOTS:
            self.assertTrue((AE / "experiments" / name / "run.py").is_file())
            self.assertTrue((AE / "experiments" / name / "plot.py").is_file())

    def test_batch_completeness(self):
        for ds in DATASETS:
            for t in SCENARIOS:
                for pruned, size in [(False, 225), (True, 112)]:
                    groups = self.inputs.batches(ds, t, pruned)
                    self.assertEqual(len(groups), (size + 9) // 10)
                    self.assertEqual(len(set(sum(groups, []))), size)
                    if pruned:
                        self.assertEqual(set(sum(groups, [])), set(self.inputs.retained(ds, t)))
            self.assertEqual(len(self.inputs.main[ds, SCENARIOS[0]]), 225)

    def test_fraction_missing_but_not_zero(self):
        for ds in DATASETS:
            for pct in FRACTIONS:
                rows = self.inputs.fractions[ds, pct]
                scores = self.inputs.scores(ds, SCENARIO, pct=pct)
                if ds == "deep10m" and pct != 5:
                    self.assertEqual(rows[4, 4]["status"], "not_collected")
                    self.assertEqual(rows[4, 4]["performance"], "")
                    self.assertEqual(len(scores), 224)
                    self.assertNotIn(dict(M=4, efConstruction=4), [s.config for s in scores])
                else:
                    self.assertEqual(len(scores), 225)

    def test_fig15_shares_table01_and_table03_rankings(self):
        from AE.shared.runner.inputs import performance

        for ds in DATASETS:
            self.assertIs(self.inputs.fractions[ds, 5], self.inputs.main[ds, SCENARIO])
            full = self.inputs.full[ds, SCENARIO]
            points = {
                (row["parameter"], row["value"]): row["selected_performance"]
                for row in quality(self.inputs, ds)
            }
            self.assertEqual(len(points), 14)
            def best(selected):
                return max(performance(full[k]) for k in selected)

            kept = self.inputs.retained(ds, SCENARIO)
            self.assertEqual(points["subset_fraction", "5pct"], best(kept))
            self.assertEqual(points["retention_ratio", 0.5], best(kept))
            for ratio in (0.25, 0.5, 0.75, 1):
                selected = self.inputs.select(ds, SCENARIO, keep=ratio)
                self.assertEqual(len(selected), int(len(GRID) * ratio))
                self.assertEqual(points["retention_ratio", ratio], best(selected))
            for alpha in ALPHAS:
                selected = self.inputs.select(ds, SCENARIO, alpha=alpha)
                self.assertEqual(points["alpha", alpha], best(selected))
            for alpha, method in [(0, "PP"), (0.5, "SP+PP"), (1, "SP")]:
                self.assertEqual(points["alpha", alpha], best(self.inputs.retained(ds, SCENARIO, method)))

    def test_subset_replay_requires_matching_main_data(self):
        from AE.shared.runner.backend import sha256
        from AE.shared.runner.suite import matching_inputs

        data = AE / "shared/data"
        current = {path.name: sha256(path) for path in data.glob("*.csv")}
        old = current.copy()
        self.assertTrue(matching_inputs(old, current))
        old.pop("search_times.csv")
        self.assertTrue(matching_inputs(old, current))
        for name in ("subset_metrics.csv", "search_orders.csv", "query_metrics.csv"):
            self.assertFalse(matching_inputs(old, {**current, name: "changed"}))
            self.assertFalse(matching_inputs({**old, name: "changed"}, current))

    def test_breakdown_conserves_seconds(self):
        times = dict(
            gridsearch_time=120,
            grid_pruning_time=100,
            cache_time=90,
            cache_pruning_time=80,
            pre_screening_s=5,
        )
        rows = breakdown(times, self.inputs.ratios)
        for row in rows:
            self.assertAlmostEqual(row["total_time"], sum(list(row.values())[2:]))
        self.assertAlmostEqual(rows[1]["distance_calculation"], 95 * 0.91)
        self.assertAlmostEqual(rows[3]["distance_calculation"], 80 * 0.65)

    def test_search_times_require_matching_complete_measurements(self):
        from AE.shared.runner.inputs import write

        rows = read(SEARCH_TIMES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "times.csv"
            for invalid in (
                rows[:-1],
                rows + [rows[0]],
                [{**rows[0], "build_threads": 384}, *rows[1:]],
                [{**rows[0], "cache_time_s": "nan"}, *rows[1:]],
                [{**rows[0], "cache_pruning_time_s": 0}, *rows[1:]],
                [{**rows[0], "cache_time_s": 1}, *rows[1:]],
            ):
                write(path, invalid)
                with self.assertRaises(ValueError):
                    search_times(path)

    def test_fig10_never_moves_an_optimum_to_fit_an_endpoint(self):
        from AE.experiments.fig10.run import parallel_curve

        ds, scenario = "sift10m", (100, 0.9, "QPS")
        totals = search_times()
        with tempfile.TemporaryDirectory() as directory:
            run = Run(Path(directory) / "fig10", self.inputs, AE / "datasets.example.toml", {}, dry=True)
            run.search_times = totals
            points = parallel_curve(run, ds, scenario, False)
            totals[ds, scenario][False] = points[-2][0]
            self.assertEqual(parallel_curve(run, ds, scenario, False), points[:-1])
            totals[ds, scenario][False] -= 1
            with self.assertRaisesRegex(ValueError, "exceeds"):
                parallel_curve(run, ds, scenario, False)

    def test_all_dry_plan_and_override(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            src = base / "serial.csv"
            src.write_text(
                "dataset,M,efConstruction,build_threads,build_s\n"
                + "".join(f"{ds},{m},{e},384,1\n" for ds in DATASETS for m, e in GRID)
            )
            args = SimpleNamespace(
                asset="all", datasets=AE / "datasets.example.toml", table01_threads=384,
                serial_times=src, dry_run=True
            )
            with patch("subprocess.run") as dry:
                self.assertEqual(run_suite(args, self.inputs, serial_times(src, 384), base), 0)
                self.assertEqual(dry.call_count, 4)
                self.assertTrue(all(c.args[0][-1] == "--dry-run" for c in dry.call_args_list))
            folder = base / "experiments"
            self.assertEqual(len((folder / "fig10/commands.txt").read_text().splitlines()), 26)
            self.assertEqual(len((folder / "table01/commands.txt").read_text().splitlines()), 85)
            self.assertEqual(len((folder / "fig11/commands.txt").read_text().splitlines()), 8)
            self.assertIn("--build-threads 128", (folder / "fig12/commands.txt").read_text())
            self.assertEqual((folder / "fig13/commands.txt").read_text().count("--build-threads 128"), 3)
            self.assertEqual(len(read(folder / "table01/data/table01.csv")), 14)
            commands = (folder / "fig14/commands.txt").read_text().splitlines()
            self.assertEqual(sum("garena_serial_hnsw" in c for c in commands), 2)
            self.assertTrue(all("--build_threads 128" in c for c in commands))
            self.assertEqual(len(commands), 90)
            self.assertEqual(len((folder / "fig15/commands.txt").read_text().splitlines()), 20)
            src.write_text(src.read_text().replace("384,1", "128,1", 1))
            with self.assertRaises(ValueError):
                serial_times(src, 384)
            with self.assertRaises(ValueError):
                serial_times(src)
            src.write_text(src.read_text().replace("384,1", "128,1"))
            self.assertEqual(len(serial_times(src)["deep10m"]), 225)

    def test_table01_128_threads_and_figure_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            args = SimpleNamespace(
                asset="table01", datasets=AE / "datasets.example.toml",
                serial_times=None, dry_run=True,
            )
            self.assertEqual(run_suite(args, self.inputs, None, base), 0)
            table = base / "experiments/table01"
            commands = (table / "commands.txt").read_text().splitlines()
            self.assertEqual(len(commands), 87)
            self.assertEqual(sum("garena_serial_hnsw" in c for c in commands), 2)
            self.assertTrue(all("--build_threads 128" in c for c in commands))
            trace = read_trace(table, 128)
            self.assertEqual(len(trace), 38)
            with self.assertRaisesRegex(ValueError, "Inconsistent Table 1 trace"):
                read_trace(table, 384)

            args.asset = "all"
            with patch("subprocess.run"):
                self.assertEqual(run_suite(args, self.inputs, None, base / "suite"), 0)
            suite = base / "suite/experiments"
            self.assertEqual((suite / "table01/commands.txt").read_text().splitlines(), commands)
            self.assertEqual(read_trace(suite / "table01"), trace)
            with patch("subprocess.run"):
                for name, expected in (("fig10", 17), ("fig11", 1)):
                    solo = SimpleNamespace(asset=name, datasets=args.datasets, dry_run=True)
                    self.assertEqual(run_suite(solo, self.inputs, None, base / name), 0)
                    path = base / name / "experiments" / name / "commands.txt"
                    self.assertEqual(len(path.read_text().splitlines()), expected)
            for fig in ("fig10", "fig11"):
                self.assertEqual((suite / fig / "commands.txt").read_text(), "")
            for fig in ("fig12", "fig13"):
                self.assertTrue(all("--build-threads 128" in c for c in
                                    (suite / fig / "commands.txt").read_text().splitlines()))
            batches = (suite / "fig14/commands.txt").read_text().splitlines()
            self.assertEqual(len(batches), 88)
            self.assertTrue(all("garena_parallel_hnsw" in c for c in batches))
            args.measure_missing_batches = True
            with patch("subprocess.run"):
                self.assertEqual(run_suite(args, self.inputs, None, base / "full"), 0)
            full = base / "full/experiments"
            for name, expected in (("table01", 87), ("fig10", 26), ("fig11", 8)):
                self.assertEqual(len((full / name / "commands.txt").read_text().splitlines()), expected)

    def test_fig14_uses_table01_serial_subset_and_recorded_sweeps(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            args = SimpleNamespace(
                asset="table01", datasets=AE / "datasets.example.toml",
                table01_threads=128, serial_times=None, dry_run=True,
            )
            source = base / "source"
            with patch("AE.shared.runner.suite.render"), patch("AE.shared.runner.suite.publish_report"):
                self.assertEqual(run_suite(args, self.inputs, None, base / "stage", source), 0)
            log = source / "experiments/table01/raw/measurements.jsonl"
            records = [json.loads(line) for line in log.read_text().splitlines()]
            expected = {}
            for r in records:
                if r["window"] is not None:
                    continue
                ds = r["dataset"]
                offset = DATASETS.index(ds) * len(GRID)
                r["seconds"] = [offset + i for i in range(1, len(GRID) + 1)]
                expected[ds] = sum(offset + GRID.index(k) + 1 for k in self.inputs.orders[ds, 0.85])
            log.write_text("".join(json.dumps(row) + "\n" for row in records))
            args.asset = "fig14"
            args.table01_run = source
            self.assertEqual(run_suite(args, self.inputs, None, base / "fresh"), 0)
            fig = base / "fresh/experiments/fig14"
            self.assertEqual(len((fig / "commands.txt").read_text().splitlines()), 88)
            args.fig14_sweeps = fig / "raw/sweeps.jsonl"
            self.assertEqual(run_suite(args, self.inputs, None, base / "reuse"), 0)
            replay = base / "reuse/experiments/fig14"
            self.assertEqual((replay / "commands.txt").read_text(), "")
            data = read(replay / "data/build_time.csv")
            self.assertEqual(data, read(fig / "data/build_time.csv"))
            self.assertEqual(len(data), 24)
            for row in data:
                if row["T"] == "1":
                    self.assertEqual(float(row["build_time_s"]), expected[row["dataset"]])
            lines = args.fig14_sweeps.read_text().splitlines()
            args.fig14_sweeps.write_text("\n".join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, "Missing Figure 14 sweep"):
                run_suite(args, self.inputs, None, base / "missing")
            with self.assertRaisesRegex(ValueError, "Inconsistent Table 1 trace"):
                read_trace(source / "experiments/table01", 384, serial_only=True)

    def test_fig10_and_fig11_only_measure_missing_batches_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            args = SimpleNamespace(
                asset="table01", datasets=AE / "datasets.example.toml",
                table01_threads=128, serial_times=None, dry_run=True,
            )
            source = base / "source"
            with patch("AE.shared.runner.suite.render"), patch("AE.shared.runner.suite.publish_report"):
                self.assertEqual(run_suite(args, self.inputs, None, base / "stage", source), 0)
            table = source / "experiments/table01"
            trace = read_trace(table, 128)
            index = source / "index.json"
            metadata = json.loads(index.read_text())
            metadata["data_sha256"].pop("search_times.csv", None)
            index.write_text(json.dumps(metadata))
            args.asset = "fig10"
            args.table01_run = source
            self.assertEqual(run_suite(args, self.inputs, None, base / "replay"), 0)
            replay = base / "replay/experiments/fig10"
            self.assertEqual((replay / "commands.txt").read_text(), "")
            curves = read(replay / "data/performance_buildtime.csv")
            totals = search_times()
            for recall, lengths in [(0.90, (8, 5)), (0.95, (6, 3))]:
                matching = [r for r in curves if float(r["recall_threshold"]) == recall]
                for pruned, label in ((False, "GArena w/o Pruning"), (True, "GArena w/ Pruning")):
                    points = [r for r in matching if r["strategy"] == label]
                    self.assertEqual(len(points), lengths[pruned] + 2)
                    self.assertEqual(points[-1]["best_performance"], points[-2]["best_performance"])
                    self.assertGreater(float(points[-1]["cumulative_time"]), float(points[-2]["cumulative_time"]))
                    self.assertEqual(float(points[-1]["cumulative_time"]),
                                     totals["sift10m", (100, recall, "QPS")][pruned])
            args.measure_missing_batches = True
            with patch("AE.shared.runner.suite.render"), patch("AE.shared.runner.suite.publish_report"):
                self.assertEqual(run_suite(args, self.inputs, None, base / "fill-stage", base / "fill"), 0)
            figure = base / "fill/experiments/fig10"
            measured = set(read_trace(figure, 128, origin="fig10"))
            required = {
                ("sift10m", 128, 100, tuple(group))
                for recall in (0.90, 0.95)
                for pruned in (False, True)
                for group in self.inputs.batches("sift10m", (100, recall, "QPS"), pruned)
            }
            self.assertEqual(measured, required - trace.keys())
            self.assertEqual(len(measured), 26)
            self.assertEqual(read_trace(table, 128), trace)
            args.asset = "fig11"
            args.measure_missing_batches = False
            self.assertEqual(run_suite(args, self.inputs, None, base / "replay11"), 0)
            replay = base / "replay11/experiments/fig11"
            self.assertEqual((replay / "commands.txt").read_text(), "")
            for r in read(replay / "data/total_build_times.csv"):
                times = totals["sift10m", (100, float(r["recall_threshold"]), "QPS")]
                self.assertEqual(float(r["cache_time"]), times[False])
                self.assertEqual(float(r["cache_pruning_time"]), times[True])
                self.assertEqual(float(r["gridsearch_time"]), 22500)
                self.assertAlmostEqual(float(r["grid_pruning_time"]), 11200 + float(r["pre_screening_s"]))
            args.fig10_run = base / "fill"
            args.measure_missing_batches = True
            with patch("AE.shared.runner.suite.render"), patch("AE.shared.runner.suite.publish_report"):
                self.assertEqual(run_suite(args, self.inputs, None, base / "stage11", base / "out"), 0)
            ablation = base / "out/experiments/fig11"
            manifest = json.loads((ablation / "manifest.json").read_text())
            self.assertNotIn("sources", manifest)
            self.assertEqual(manifest["commands"], 8)
            batches = self.inputs.batches("sift10m", (100, 0.85, "QPS"), True)
            records = (ablation / "raw/measurements.jsonl").read_text().splitlines()
            groups = [list(map(tuple, json.loads(r)["configs"])) for r in records]
            self.assertEqual(groups, batches[4:])
            self.assertEqual(len(read(ablation / "data/total_build_times.csv")), 3)
            self.assertEqual(len(read(ablation / "data/breakdown_data.csv")), 4)

    def test_128_thread_batch_time_depends_on_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = [{"type": "batch_summary", "build_s": 10.0}]
            for asset, expected in (("table01", 10), ("fig10", 10), ("fig11", 10),
                                    ("fig14", 12), ("fig15", 12)):
                run = Run(Path(directory) / asset, self.inputs, AE / "datasets.example.toml", {},
                          dry=True, table01_threads=128)
                run.dataset("sift10m")
                run.dry = False
                with patch.object(run, "execute", return_value=(summary, 12.0)):
                    self.assertEqual(run.batch("sift10m", [(4, 4)], 128), expected)

    def test_incomplete_plot_inputs_fail_in_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            for asset in PLOTS:
                with self.assertRaises(FileNotFoundError):
                    render(asset, Path(folder), Path(folder) / "out")

    def test_perf_preflight_failure_preserves_run_id(self):
        from AE.shared.runner.suite import main

        for asset in ("all", "fig13"):
            with self.subTest(asset=asset), tempfile.TemporaryDirectory() as folder:
                args = ["suite", asset, "--results-root", folder, "--run-id", "preflight"]
                with (
                    patch("sys.argv", args),
                    patch("AE.experiments.fig13.cpu_profile.check_support",
                          side_effect=ValueError("cycles unavailable")),
                    patch("AE.shared.runner.suite.run_suite") as run,
                    patch("sys.stderr") as stderr,
                    self.assertRaises(SystemExit) as exit_info,
                ):
                    main()
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn("cycles unavailable", str(stderr.write.call_args_list))
                run.assert_not_called()
                for parent in ("runs", ".staging"):
                    self.assertFalse((Path(folder) / parent / "preflight").exists())

    def test_fig13_interruption_leaves_no_published_results(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            args = SimpleNamespace(
                asset="fig13", datasets=AE / "datasets.example.toml", dry_run=False
            )
            with (
                patch("AE.experiments.fig13.cpu_profile.check_support"),
                patch.object(Run, "cache_modes", side_effect=KeyboardInterrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_suite(args, self.inputs, None, base / "stage", base / "published")
            self.assertFalse((base / "published/experiments/fig13").exists())
            self.assertTrue((base / "stage/experiments/fig13/raw").is_dir())

    def test_cache_methods(self):
        def commands(name, *extra):
            text = subprocess.check_output(
                [
                    str(AE / "scripts" / f"{name}.sh"),
                    "--dry-run",
                    "--datasets",
                    str(AE / "datasets.example.toml"),
                    *extra,
                ],
                text=True,
            )
            return [s for s in text.splitlines() if "--configs" in s]

        fig12, fig13 = commands("fig12"), commands("fig13")
        self.assertEqual(len(fig12), 2)
        self.assertEqual(len(fig13), 6)
        override = commands("fig12", "--fig12-threads", "384")
        self.assertEqual(len(override), 2)
        self.assertTrue(all("--build_threads 384" in line for line in override))
        profile = commands("fig13", "--fig13-threads", "384")
        self.assertEqual(len(profile), 6)
        self.assertTrue(all("--build_threads 384" in line for line in profile))
        self.assertIn("--method global_cache", fig12[0])
        self.assertIn("--method queue", fig12[1])
        self.assertIn("--scheduler_window 100", fig12[1])
        for line in fig12 + fig13:
            self.assertIn("--configs 32:48,32:40,32:32", line)
            self.assertNotIn("--analysis_mode", line)
            self.assertNotIn("--query_path", line)
        for line in fig12:
            self.assertIn("--build_threads 128", line)
            self.assertIn("--hit_ratio_interval 1.0", line)
        for line in fig13:
            self.assertIn("--build_threads 128", line)
            self.assertIn("build-fig13", line)
            self.assertRegex(line, r"--method fig13_(shared_cache|queue)")
            self.assertNotIn("--scheduler_window", line)

    def test_fig12_rejects_missing_mode_and_inconsistent_final_sample(self) -> None:
        from AE.experiments.fig12 import run as normalize

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw/sift10m/faiss_hnsw"
            raw.mkdir(parents=True)
            source = raw / "cache-modes.csv"
            header = "method,build_s,cache_hit_ratio,cache_hits,cache_queries\n"
            source.write_text(header + "queue,5,0.7,7,10\n")
            with self.assertRaisesRegex(ValueError, "requires one"):
                normalize.normalize_fig12(root)
            source.write_text(source.read_text() + "global_cache,6,0.8,8,10\n")
            for mode in ("queue", "global_cache"):
                (raw / f"hit-ratio-{mode}.csv").write_text("hits,total,hit_ratio\n7,10,0.7\n")
            with self.assertRaisesRegex(ValueError, "final sample"):
                normalize.normalize_fig12(root)
            self.assertFalse((root / "data/cache-modes.csv").exists())
            (raw / "hit-ratio-global_cache.csv").write_text("hits,total,hit_ratio\n8,10,0.8\n")
            normalize.normalize_fig12(root)
            self.assertEqual(source.read_bytes(), (root / "data/cache-modes.csv").read_bytes())

    def test_fig13_estimates_from_consumer_counts_and_self_samples(self) -> None:
        from AE.experiments.fig13.fig13_breakdown import estimate_breakdown

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            times = {"queue": 100, "shared_cache": 140}
            counts = {"queue": (1000, 600), "shared_cache": (1100, 900)}
            (base / "producer-distances.txt").write_text("1000")
            symbols = [
                "faiss::search_neighbors_to_add",
                "pthread_rwlock_rdlock",
                "pthread_rwlock_wrlock",
                "pthread_rwlock_unlock",
                "heap",
            ]
            for method, values in (
                ("queue", [50, 10, 20, 15, 5]),
                ("shared_cache", [70, 5, 10, 9, 6]),
            ):
                path = base / f"self-{method}.csv"
                with path.open("w", newline="") as stream:
                    w = csv.writer(stream)
                    w.writerow(("symbol", "samples"))
                    w.writerows(zip(symbols, values))
            parts, stats = estimate_breakdown(base, times, counts)
            self.assertEqual(stats["consumer_distances_saved_with_locks"], 200)
            self.assertAlmostEqual(stats["estimated_lock_to_queue_distance_ratio"], 0.8)
            self.assertEqual(
                stats["before_equal_other_s"]["shared_cache"]["distance_calculation"], 40
            )
            self.assertEqual(
                parts["queue"],
                dict(distance_calculation=50, read_cache=15, write_cache=30, other=5),
            )
            self.assertEqual(
                parts["shared_cache"],
                dict(distance_calculation=45, read_cache=30, write_cache=60, other=5),
            )
            (base / "producer-distances.txt").write_text("0")
            with self.assertRaisesRegex(ValueError, "invalid distance estimate"):
                estimate_breakdown(base, times, counts)

    def test_fig13_perf_uses_self_percentages(self) -> None:
        from AE.experiments.fig13.fig13_breakdown import estimate_breakdown

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "producer-distances.txt").write_text("1000")
            for mode in ("queue", "shared_cache"):
                (root / f"perf-{mode}.txt").write_text(
                    "# Children Self Samples Command Shared Object Symbol\n"
                    "   97.00% 50.00% 930 app app [.] faiss::fvec_L2sqr\n"
                    "   80.00%  0.00%   0 app app [.] try_emplace (inlined)\n"
                    "   10.00% 10.00% 120 app app [.] CachedDistanceComputer\n"
                    "   20.00% 20.00% 320 app app [.] raw_hash::try_emplace_impl\n"
                    "   14.50% 14.50% 206 app [kernel.kallsyms] [k] osq_lock\n"
                    "    4.50%  4.50%  59 app app [.] heap\n"
                    "    1.00%  1.00%  19 app app [.] perf_event\n"
                )
            _, info = estimate_breakdown(
                root,
                {"queue": 100, "shared_cache": 140},
                {"queue": (1000, 600), "shared_cache": (1100, 900)},
                use_perf=True,
            )
            self.assertEqual(info["self_percent_points"]["queue"]["write_cache"], 20)
            self.assertEqual(info["self_percent_points"]["shared_cache"]["contention"], 14.5)
            self.assertAlmostEqual(info["contention_read_fraction"], 1 / 3)
            self.assertAlmostEqual(info["normalized_fractions"]["queue"]["other"], 4.5 / 99)

    def test_fig13_validates_profile_and_uses_unprofiled_totals(self) -> None:
        from AE.experiments.fig13 import run as normalize

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for phase, seconds in (("timing", 120), ("profile", 999)):
                base = root / "raw" / phase / "sift10m/faiss_hnsw"
                base.mkdir(parents=True)
                metadata = dict(
                    dataset="sift10m",
                    preset="faiss_hnsw",
                    build_threads=128,
                    data_path="/tmp/data",
                    binary_sha256="abc",
                    cache_capacity=20000,
                    scheduler_window=100,
                    configs=[dict(M=32, efConstruction=e) for e in (48, 40, 32)],
                    packed_shared_cache=True,
                    sample_insertions=phase == "profile",
                )
                (base / "manifest.json").write_text(json.dumps(metadata))
                (base / "cache-modes.csv").write_text(
                    "method,build_s,cache_hit_ratio,cache_hits,cache_queries\n"
                    f"queue,{seconds},0.7,7,10\nshared_cache,{seconds},0.8,8,10\n"
                )
            stats = dict(
                sample_modulus=128,
                tasks=234375,
                total_ns=100,
                distance_ns=40,
                read_ns=20,
                write_ns=30,
            )
            (base / "insertions-queue.json").write_text(json.dumps(stats))
            with self.assertRaises(FileNotFoundError):
                normalize.normalize_fig13(root)
            shared = base / "insertions-shared_cache.json"
            for override in (dict(tasks=0), dict(tasks=234372), dict(read_ns=80)):
                shared.write_text(json.dumps({**stats, **override}))
                with self.assertRaisesRegex(ValueError, "invalid profile"):
                    normalize.normalize_fig13(root)
            self.assertFalse((root / "data/contention_free.csv").exists())
            shared.write_text(json.dumps(stats))
            normalize.normalize_fig13(root)
            with (root / "data/contention_free.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual([float(r["hit_ratio"]) for r in rows], [80, 70])
            for r in rows:
                self.assertEqual(r["dataset"], "SIFT-10M")
                self.assertEqual(float(r["tuning_time"]), 120)
                self.assertEqual(float(r["other"]), 12)
                self.assertAlmostEqual(
                    sum(
                        float(r[k])
                        for k in ("distance_calculation", "read_cache", "write_cache", "other")
                    ),
                    120,
                )

            timing_path = root / "raw/timing/sift10m/faiss_hnsw/manifest.json"
            timing = json.loads(timing_path.read_text())
            timing_path.write_text(json.dumps({**timing, "build_threads": 384}))
            with self.assertRaisesRegex(ValueError, "unexpected profile settings"):
                normalize.normalize_fig13(root, 384)
            (base / "manifest.json").write_text(json.dumps({**metadata, "build_threads": 384}))
            normalize.normalize_fig13(root, 384)
            timing_path.write_text(json.dumps(timing))

            # A valid consumer-first profile cannot be combined with older
            # measurements taken with the producer window.
            metadata.update(
                queue_scheduler="consumer_first",
                scheduler_window=None,
                worker_placement="even_by_socket",
            )
            (base / "manifest.json").write_text(json.dumps(metadata))
            csv_path = base / "cache-modes.csv"
            csv_path.write_text(
                "method,build_s,cache_hit_ratio,cache_hits,cache_queries,produced_tasks,"
                "consumed_tasks,peak_scheduler_backlog,window_throttles\n"
                "queue,999,0.7,7,10,10000000,10000000,0,0\n"
                "shared_cache,999,0.8,8,10,0,0,0,0\n"
            )
            with self.assertRaisesRegex(ValueError, "scheduling"):
                normalize.normalize_fig13(root)
            csv_path.write_text(csv_path.read_text().replace("10000000,0,0", "9999999,0,0"))
            with self.assertRaisesRegex(ValueError, "incomplete or windowed"):
                normalize.normalize_fig13(root)

    def test_resource_records_and_replay_only(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Run(Path(directory) / "table01", self.inputs, AE / "datasets.example.toml", {})
            result, _ = run.execute(["/usr/bin/printf", "build_result\t4\t8\t1.25\n"], "fixture", 1)
            self.assertEqual(result[0]["build_s"], 1.25)
            with self.assertRaises(subprocess.CalledProcessError):
                run.execute(["/usr/bin/false"], "failure", 1)
            first, second = read(run.root / "resources.csv")
            self.assertEqual(first["build_s"], "1.25")
            self.assertEqual(second["exit_code"], "1")
            run.replay_only = True
            with self.assertRaisesRegex(ValueError, "Missing Table 1 measurement"):
                run.batch("sift10m", [(4, 4)], 384)
            self.assertEqual(run.count, 2)

    def test_deep_has_only_uninstrumented_timing(self):
        from AE.experiments.fig13.run import append_deep
        from AE.shared.runner.inputs import write

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "raw/timing"
            data = root / "data/contention_free.csv"
            write(
                data,
                [dict(dataset="SIFT-10M", strategy="With R/W locks", tuning_time=10, hit_ratio=50)],
            )
            for ds in DATASETS:
                folder = base / ds / "faiss_hnsw"
                folder.mkdir(parents=True)
                meta = dict(
                    dataset=ds,
                    preset="faiss_hnsw",
                    binary_sha256="x",
                    build_threads=384,
                    cache_capacity=20000,
                    packed_shared_cache=True,
                    configs=[],
                    scheduler_window=None,
                    queue_scheduler="consumer_first",
                    worker_placement="even_by_socket",
                )
                (folder / "manifest.json").write_text(json.dumps(meta))
            deep = base / "deep10m/faiss_hnsw"
            write(
                deep / "cache-modes.csv",
                [
                    dict(
                        method=mode,
                        cache_hits=9,
                        cache_queries=10,
                        cache_hit_ratio=0.9,
                        build_s=11,
                        produced_tasks=10000000,
                        consumed_tasks=10000000,
                        peak_scheduler_backlog=0,
                        window_throttles=0,
                    )
                    for mode in ["queue", "shared_cache"]
                ],
            )
            meta["cpu_profile"] = True
            (deep / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                append_deep(root)
            meta["cpu_profile"] = False
            (deep / "manifest.json").write_text(json.dumps(meta))
            append_deep(root)
            rows = read(data)
            self.assertEqual([r["dataset"] for r in rows], ["SIFT-10M", "DEEP-10M", "DEEP-10M"])
            for r in rows[1:]:
                self.assertEqual(r["hit_ratio"], "")
