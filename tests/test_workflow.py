from __future__ import annotations

import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from garena.config import backend_preset_names, load_backend_preset
from garena.formats import (
    DEFAULT_ORDER_TARGET,
    TargetSpec,
    format_config,
    parse_config,
    parse_params,
    parse_single_target,
    parse_targets,
    read_order,
    read_serial_csv,
    write_order,
    write_parallel_csv,
    write_serial_csv,
)
from garena.order import (
    OrderNotGenerated,
    make_bo_order_from_measurements,
    make_grid_order,
    make_random_order,
)
from garena.results import parse_tsv
from garena.runner import BackendRunner, DatasetArgs, FaissRunner, RunOptions, TargetArgs
from tools.tuning import create_subset_dataset, make_bo_order_isolated
from tools.tuning import filter_order_by_subset as filter_order_by_subset_script
from tools.tuning import make_order as make_order_script
from tools.tuning import benchmark_subset, run_parallel, run_serial


class FormatTests(unittest.TestCase):
    def test_default_and_multiple_targets(self) -> None:
        self.assertEqual(parse_targets(None), [DEFAULT_ORDER_TARGET])
        self.assertEqual(
            DEFAULT_ORDER_TARGET,
            TargetSpec("qps", 100, 1000, 0.9),
        )
        self.assertEqual(
            parse_targets("qps:10:0.9,latency:100:1000:0.95"),
            [
                TargetSpec("qps", 10, 10, 0.9),
                TargetSpec("latency", 100, 1000, 0.95),
            ],
        )
        self.assertEqual(parse_targets("qps:10:0.9")[0].gt_k, 10)
        self.assertEqual(
            parse_single_target("latency:10:100:0.95"),
            TargetSpec("latency", 10, 100, 0.95),
        )
        with self.assertRaisesRegex(ValueError, "exactly one target"):
            parse_single_target("qps:10:0.9,latency:10:0.9")
        with self.assertRaisesRegex(ValueError, "result_k <= gt_k"):
            parse_targets("qps:100:10:0.9")
        with self.assertRaisesRegex(ValueError, "duplicate target"):
            parse_targets("qps:10:0.9,qps:10:0.90")

    def test_params_require_backend_order(self) -> None:
        self.assertEqual(
            parse_params("M=32,16;efConstruction=200,100", ["M", "efConstruction"]),
            {"M": [32, 16], "efConstruction": [200, 100]},
        )
        self.assertEqual(
            parse_params("M=4:64:4;efConstruction=100:300:100", ["M", "efConstruction"]),
            {
                "M": list(range(4, 65, 4)),
                "efConstruction": [100, 200, 300],
            },
        )
        self.assertEqual(
            parse_params("M=64:4:4;efConstruction=64:4:4", ["M", "efConstruction"]),
            {
                "M": list(range(64, 3, -4)),
                "efConstruction": list(range(64, 3, -4)),
            },
        )
        self.assertEqual(
            parse_params("M=16:16:4;efConstruction=100", ["M", "efConstruction"]),
            {"M": [16], "efConstruction": [100]},
        )
        with self.assertRaisesRegex(ValueError, "provided in order"):
            parse_params("efConstruction=100;M=16", ["M", "efConstruction"])
        with self.assertRaisesRegex(ValueError, "reachable"):
            parse_params("M=4:63:4;efConstruction=100", ["M", "efConstruction"])
        with self.assertRaisesRegex(ValueError, "reachable"):
            parse_params("M=64:5:4;efConstruction=100", ["M", "efConstruction"])
        for token in ("8:4:0", "8:4:-1"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "positive integers"):
                parse_params(f"M={token};efConstruction=100", ["M", "efConstruction"])
        with self.assertRaisesRegex(ValueError, "non-integer"):
            parse_params("M=8:4:x;efConstruction=100", ["M", "efConstruction"])

    def test_parameter_range_help_describes_descending(self) -> None:
        for parser in (run_serial.build_parser(), make_order_script.build_parser()):
            help_text = " ".join(parser.format_help().split())
            self.assertIn("positive step magnitude", help_text)
            self.assertIn("64:4:4", help_text)

    def test_config_and_order_round_trip(self) -> None:
        names = ["M", "efConstruction"]
        config = {"M": 16, "efConstruction": 100}
        self.assertEqual(format_config(config, names), "M=16,efConstruction=100")
        self.assertEqual(parse_config("M=16,efConstruction=100", names), config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "order.txt"
            write_order(path, [config], names)
            self.assertEqual(read_order(path, names), [config])

    def test_serial_csv_round_trip_and_units(self) -> None:
        targets = [
            TargetSpec("qps", 10, 100, 0.9),
            TargetSpec("latency", 100, 1000, 0.95),
        ]
        row = {
            "config": {"M": 16, "efConstruction": 100},
            "build_s": 1.25,
            "targets": {
                targets[0].column: 25000.0,
                targets[1].column: 12.5,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "serial.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=["M", "efConstruction"],
                    targets=targets,
                    rows=[row],
                )
            table = read_serial_csv(path)
            self.assertIn('"16,100"', path.read_text(encoding="utf-8"))
            self.assertIn("qps@10@100@0.9[kqps]", path.read_text(encoding="utf-8"))
            loaded = next(iter(table.rows.values()))
            self.assertEqual(loaded["targets"][targets[0].column], 25.0)
            self.assertEqual(loaded["targets"][targets[1].column], 12.5)

    def test_parallel_csv_batch_aggregation_shape(self) -> None:
        target = DEFAULT_ORDER_TARGET
        output = io.StringIO()
        write_parallel_csv(
            output,
            param_names=["M", "efConstruction"],
            targets=[target],
            rows=[
                {
                    "configs": [
                        {"M": 16, "efConstruction": 100},
                        {"M": 32, "efConstruction": 200},
                    ],
                    "build_s": 4.5,
                    "targets": {target.column: 22.0},
                }
            ],
        )
        lines = output.getvalue().splitlines()
        self.assertIn("batch_configs[M,efConstruction]", lines[0])
        self.assertIn("16,100|32,200", lines[1])

    def test_old_csv_target_column_is_read_as_k_at_k(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.csv"
            path.write_text(
                '"config[M,efConstruction]",build_time_s,qps@10@0.9[kqps]\n'
                '"16,100",1,20\n',
                encoding="utf-8",
            )
            target = read_serial_csv(path).targets[0]
            self.assertEqual((target.result_k, target.gt_k), (10, 10))
            self.assertEqual(target.column, "qps@10@10@0.9[kqps]")

    def test_csv_keeps_different_gt_scopes_separate(self) -> None:
        targets = [
            TargetSpec("qps", 10, 10, 0.9),
            TargetSpec("qps", 10, 100, 0.9),
        ]
        output = io.StringIO()
        write_serial_csv(
            output,
            param_names=["M", "efConstruction"],
            targets=targets,
            rows=[
                {
                    "config": {"M": 16, "efConstruction": 100},
                    "build_s": 1.0,
                    "targets": {
                        targets[0].column: 1000.0,
                        targets[1].column: 2000.0,
                    },
                }
            ],
        )
        header = output.getvalue().splitlines()[0]
        self.assertIn("qps@10@10@0.9[kqps]", header)
        self.assertIn("qps@10@100@0.9[kqps]", header)


class ProtocolAndOrderTests(unittest.TestCase):
    def test_faiss_runner_is_backend_runner_compatibility_alias(self) -> None:
        self.assertIs(FaissRunner, BackendRunner)

    def test_presets_use_serial_backend_commands(self) -> None:
        self.assertEqual(
            {
                preset: load_backend_preset(preset).serial_command
                for preset in backend_preset_names()
            },
            {
                "diskann_vamana": "garena_serial_vamana",
                "faiss_hnsw": "garena_serial_hnsw",
                "faiss_nsg": "garena_serial_nsg",
            },
        )

    def test_parallel_runner_dry_run_supports_both_modes(self) -> None:
        runner = BackendRunner(Path("."), load_backend_preset("faiss_hnsw"))
        configs = [{"M": 16, "efConstruction": 100}]
        options = RunOptions(0.9, 100, 2, None, 20, dry_run=True, evaluate=False)
        _, build_rows = runner.run_parallel(
            configs, DatasetArgs(Path("base.bin")), options
        )
        self.assertEqual([row["type"] for row in build_rows], ["batch_summary"])
        self.assertNotIn("--query_path", build_rows[0]["dry_run_command"])

        options.query_threads = 4
        options.evaluate = True
        target = TargetArgs("qps_target", "qps", 0.9, 100, 1000)
        _, evaluated_rows = runner.run_parallel_multi_target(
            configs,
            DatasetArgs(Path("base.bin"), Path("query.bin"), Path("gt.bin")),
            options,
            [target],
        )
        self.assertEqual(
            [row["type"] for row in evaluated_rows],
            ["batch_summary", "result"],
        )
        command = evaluated_rows[0]["dry_run_command"]
        self.assertIn("--query_path", command)
        self.assertEqual(command[command.index("--query_threads") + 1], "4")

    def test_scheduler_window_is_only_forwarded_to_hnsw(self) -> None:
        options = RunOptions(0.9, 100, 2, None, 20, dry_run=True, evaluate=False)
        cases = [
            ("faiss_hnsw", {"M": 16, "efConstruction": 100}, True),
            ("diskann_vamana", {"R": 32, "L": 100}, False),
        ]
        for preset, config, expected in cases:
            with self.subTest(preset=preset):
                runner = BackendRunner(Path("."), load_backend_preset(preset))
                _, rows = runner.run_parallel(
                    [config], DatasetArgs(Path("base.bin")), options
                )
                command = rows[0]["dry_run_command"]
                self.assertEqual("--scheduler_window" in command, expected)

    def test_parallel_runner_adds_context_to_real_batch_summary(self) -> None:
        runner = BackendRunner(Path("."), load_backend_preset("faiss_hnsw"))
        options = RunOptions(0.9, 100, 2, None, 20, evaluate=False)
        with patch("garena.runner.subprocess.run") as run:
            run.return_value.stdout = "batch_summary\t2.5\t0.25\t10\t40\n"
            _, rows = runner.run_parallel(
                [{"M": 16, "efConstruction": 100}],
                DatasetArgs(Path("base.bin")),
                options,
            )

        self.assertEqual(rows[0]["mode"], "parallel")
        self.assertEqual(rows[0]["backend"], "faiss")
        self.assertEqual(rows[0]["algorithm"], "hnsw")

    def test_backend_runner_serializes_explicit_target_objective(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        runner = BackendRunner(Path("."), backend)
        target = TargetArgs(
            name="latency_100_1000_0.9",
            objective="latency",
            target_recall=0.9,
            result_k=100,
            gt_k=1000,
        )
        _, rows = runner.run_serial_multi_target(
            [{"M": 16, "efConstruction": 100}],
            DatasetArgs(Path("base.bin"), Path("query.bin"), Path("gt.bin")),
            RunOptions(
                target_recall=0.9,
                recall_at=100,
                build_threads=None,
                query_threads=None,
                cache_capacity=0,
                dry_run=True,
            ),
            [target],
        )
        command = rows[0]["dry_run_command"]
        self.assertNotIn("--legacy_recall", command)
        target_index = command.index("--targets") + 1
        self.assertEqual(
            command[target_index],
            "latency_100_1000_0.9:latency:100:1000:0.9",
        )

    def test_backend_runner_dry_run_metrics_match_target_objective(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        runner = BackendRunner(Path("."), backend)
        targets = [
            TargetArgs("qps_target", "qps", 0.9, 100, 1000),
            TargetArgs("latency_target", "latency", 0.9, 100, 100),
        ]
        _, rows = runner.run_serial_multi_target(
            [{"M": 16, "efConstruction": 100}],
            DatasetArgs(Path("base.bin"), Path("query.bin"), Path("gt.bin")),
            RunOptions(
                target_recall=0.9,
                recall_at=100,
                build_threads=None,
                query_threads=None,
                cache_capacity=0,
                dry_run=True,
            ),
            targets,
        )

        qps_row, latency_row = rows
        self.assertEqual(qps_row["qps"], 0.0)
        self.assertIsNone(qps_row["query_batch_latency_ms"])
        self.assertIsNone(latency_row["qps"])
        self.assertEqual(latency_row["query_batch_latency_ms"], 0.0)

    def test_curve_probe_option_is_supported_by_all_presets(self) -> None:
        cases = [
            ("faiss_hnsw", {"M": 16, "efConstruction": 100}),
            ("faiss_nsg", {"R": 32, "L": 100}),
            ("diskann_vamana", {"R": 32, "L": 100}),
        ]
        for preset, config in cases:
            with self.subTest(preset=preset):
                runner = BackendRunner(Path("."), load_backend_preset(preset))
                _, rows = runner.run_serial_multi_target(
                    [config],
                    DatasetArgs(Path("base.bin"), Path("query.bin"), Path("gt.bin")),
                    RunOptions(
                        target_recall=0.9,
                        recall_at=10,
                        build_threads=2,
                        query_threads=2,
                        cache_capacity=0,
                        dry_run=True,
                        curve_probe_ratios=(0.1, 0.2, 0.4),
                        query_repeats=3,
                    ),
                    [TargetArgs("qps_target", "qps", 0.9, 10, 100)],
                )
                self.assertEqual(
                    [row["type"] for row in rows], ["result", "curve_point"]
                )
                command = rows[0]["dry_run_command"]
                if preset == "diskann_vamana":
                    self.assertEqual(
                        command[command.index("--curve_probe_ratios") + 1],
                        "0.1,0.2,0.4",
                    )
                    self.assertEqual(
                        command[command.index("--query_repeats") + 1], "3"
                    )
                else:
                    self.assertEqual(
                        command[command.index("--curve_probe_ratio") + 1], "0.1"
                    )
                    self.assertNotIn("--query_repeats", command)

    def test_diskann_serial_grid_uses_one_backend_process(self) -> None:
        backend = load_backend_preset("diskann_vamana")
        runner = BackendRunner(Path("."), backend)
        configs = [{"R": 32, "L": 100}, {"R": 64, "L": 200}]
        _, rows = runner.run_serial_multi_target(
            configs,
            DatasetArgs(Path("base.bin"), Path("query.bin"), Path("gt.bin")),
            RunOptions(
                target_recall=0.9,
                recall_at=100,
                build_threads=2,
                query_threads=2,
                cache_capacity=0,
                dry_run=True,
            ),
            [TargetArgs("qps_target", "qps", 0.9, 100, 1000)],
        )

        self.assertEqual(len(rows), 2)
        commands = {tuple(row["dry_run_command"]) for row in rows}
        self.assertEqual(len(commands), 1)
        command = list(commands.pop())
        self.assertEqual(command[command.index("--configs") + 1], "32:100,64:200")

    def test_tsv_protocol(self) -> None:
        text = (
            "result\tserial\tqps_100_0.9\t100\t0.9\t16\t100\t1.5\t"
            "\t0.2\t0.91\t25000\t40\t120\n"
            "curve_point\tserial\tqps_100_0.9\t100\t0.9\t16\t100\t"
            "120\t0.91\t25000\t\t1\n"
            "batch_summary\t2.5\t0.25\t10\t40\n"
        )
        rows = parse_tsv(text, ["M", "efConstruction"])
        self.assertEqual(rows[0]["config"], {"M": 16, "efConstruction": 100})
        self.assertIsNone(rows[0]["batch_build_s"])
        self.assertTrue(rows[1]["is_anchor"])
        self.assertEqual(rows[1]["search_param"], 120)
        self.assertEqual(rows[2]["build_s"], 2.5)
        self.assertFalse(rows[2]["split_build_timing"])

        split = parse_tsv(
            "batch_summary\t7.5\t5.0\t2.5\t0.25\t10\t40\n",
            ["R", "L"],
        )[0]
        self.assertTrue(split["split_build_timing"])
        self.assertEqual(split["pq_prepare_s"], 5.0)
        self.assertEqual(split["graph_build_s"], 2.5)

    def test_grid_order_is_numeric_and_deterministic(self) -> None:
        grid = [
            {"M": 32, "efConstruction": 100},
            {"M": 16, "efConstruction": 200},
            {"M": 16, "efConstruction": 100},
        ]
        self.assertEqual(
            make_grid_order(grid, ["M", "efConstruction"]),
            [grid[2], grid[1], grid[0]],
        )

    def test_random_order_is_seeded_complete_permutation(self) -> None:
        grid = [{"M": value, "efConstruction": 100} for value in range(8)]
        first = make_random_order(grid, 1206)
        self.assertEqual(first, make_random_order(grid, 1206))
        self.assertNotEqual(first, make_random_order(grid, 1207))
        self.assertCountEqual(first, grid)
        self.assertIsNot(first, grid)

    def test_bo_requires_fixed_target_column(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        grid = [{"M": 16, "efConstruction": 100}]
        other = TargetSpec("qps", 10, 10, 0.9)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "serial.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[other],
                    rows=[
                        {
                            "config": grid[0],
                            "build_s": 1.0,
                            "targets": {other.column: 1000.0},
                        }
                    ],
                )
            with self.assertRaisesRegex(OrderNotGenerated, "fixed target"):
                make_bo_order_from_measurements(
                    grid,
                    csv_path,
                    backend,
                    Path("unused.py"),
                    "python",
                    1,
                    1,
                )

    def test_bo_supports_latency_target_by_maximizing_negative_latency(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        target = TargetSpec("latency", 10, 100, 0.9)
        grid = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "serial.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[target],
                    rows=[
                        {
                            "config": config,
                            "build_s": 1.0,
                            "targets": {target.column: latency},
                        }
                        for config, latency in zip(grid, [20.0, 10.0])
                    ],
                )
            with patch("garena.order.subprocess.run") as run:
                run.return_value.stdout = "1 16 100\n2 32 100\n"
                run.return_value.stderr = ""
                make_bo_order_from_measurements(
                    grid,
                    csv_path,
                    backend,
                    Path("bo.py"),
                    "python",
                    1,
                    1,
                    target=target,
                )
        command = run.call_args.args[0]
        self.assertIn("--performances=-20,-10", command)
        self.assertIn("--init-strategy", command)
        self.assertIn("product", command)


    def test_bo_random_init_is_seeded_and_not_product(self) -> None:
        from garena.bo import initial_indices

        configs = [(m, e) for m in (8, 16, 32, 48, 64) for e in (8, 16, 32, 48, 64)]
        product = initial_indices(configs, 5, 1234, strategy="product")
        random_a = initial_indices(configs, 5, 1234, strategy="random")
        random_b = initial_indices(configs, 5, 1235, strategy="random")
        self.assertEqual(product, initial_indices(configs, 5, 999, strategy="product"))
        self.assertEqual(random_a, initial_indices(configs, 5, 1234, strategy="random"))
        self.assertNotEqual(random_a, random_b)
        self.assertNotEqual(random_a, product)
        self.assertEqual(len(set(random_a)), 5)


class PreparedSubsetCacheTests(unittest.TestCase):
    def test_valid_cache_is_hard_linked_into_each_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            expected = {"data_type": "uint8", "subset_size": 5, "seed": 42, "gt_k": 2}
            for name in ("base.bin", "query.bin", "gt.bin"):
                (cache / name).write_bytes(b"0123456789")
            (cache / "metadata.json").write_text(
                json.dumps({"schema": 1, "inputs": expected}), encoding="utf-8"
            )
            self.assertTrue(create_subset_dataset.valid_cache(cache, expected))
            for name in ("base.bin", "query.bin", "gt.bin"):
                destination = root / "run" / name
                create_subset_dataset.materialize(cache / name, destination)
                self.assertEqual(destination.read_bytes(), b"0123456789")
                self.assertEqual(destination.stat().st_ino, (cache / name).stat().st_ino)


class CliWorkflowTests(unittest.TestCase):
    @staticmethod
    def cli_modules():
        scripts_dir = Path(__file__).resolve().parents[1] / "tools/tuning"
        workflow_names = {
            "analyze_tuning_results.py",
            "benchmark_subset.py",
            "create_subset_dataset.py",
            "filter_order_by_subset.py",
            "make_bo_order_isolated.py",
            "make_order.py",
            "run_e2e.py",
            "run_full_e2e.py",
            "run_parallel.py",
            "run_serial.py",
        }
        modules = []
        for path in sorted(scripts_dir.glob("*.py")):
            if path.name not in workflow_names:
                continue
            module = importlib.import_module(f"tools.tuning.{path.stem}")
            if callable(getattr(module, "main", None)):
                modules.append((path.name, module))
        return modules

    def test_cli_inventory_and_complete_parameter_help(self) -> None:
        cases = self.cli_modules()
        self.assertEqual(
            [script_name for script_name, _ in cases],
            [
                "analyze_tuning_results.py",
                "benchmark_subset.py",
                "create_subset_dataset.py",
                "filter_order_by_subset.py",
                "make_bo_order_isolated.py",
                "make_order.py",
                "run_e2e.py",
                "run_full_e2e.py",
                "run_parallel.py",
                "run_serial.py",
            ],
        )
        for script_name, module in cases:
            with self.subTest(script=script_name):
                parser = module.build_parser()
                self.assertIsNone(parser.description)
                self.assertTrue(parser.epilog.startswith("Examples:\n"))
                help_text = parser.format_help()
                self.assertIn(f"python tools/tuning/{script_name}", help_text)
                for action in parser._actions:
                    if action.option_strings == ["-h", "--help"]:
                        continue
                    self.assertIsNotNone(action.help)
                    self.assertNotEqual(action.help, "")
                    for option in action.option_strings:
                        self.assertIn(option, help_text)

    def test_all_preset_parsers_list_exact_dynamic_presets(self) -> None:
        preset_parsers = []
        for script_name, module in self.cli_modules():
            parser = module.build_parser()
            preset_actions = [
                action for action in parser._actions if "--preset" in action.option_strings
            ]
            if not preset_actions:
                continue
            preset_parsers.append(script_name)
            action = preset_actions[0]
            self.assertEqual(list(action.choices), backend_preset_names())
            help_text = parser.format_help()
            for preset in backend_preset_names():
                self.assertIn(preset, help_text)
            self.assertIn("diskann_vamana", help_text)
        self.assertEqual(
            preset_parsers,
            ["benchmark_subset.py", "make_order.py", "run_parallel.py", "run_serial.py"],
        )
        wrapper_help = make_bo_order_isolated.build_parser().format_help()
        for preset in backend_preset_names():
            self.assertIn(preset, wrapper_help)

    def test_all_workflow_parsers_list_dynamic_presets(self) -> None:
        for module in (make_order_script, run_serial, run_parallel, benchmark_subset):
            with self.subTest(module=module.__name__):
                help_text = module.build_parser().format_help()
                for preset in backend_preset_names():
                    self.assertIn(preset, help_text)

    def test_all_scripts_default_and_explicit_help_with_examples(self) -> None:
        for script_name, module in self.cli_modules():
            for argv in ([script_name], [script_name, "--help"]):
                with self.subTest(script=script_name, argv=argv):
                    stdout = io.StringIO()
                    with (
                        patch.object(sys, "argv", argv),
                        redirect_stdout(stdout),
                        self.assertRaises(SystemExit) as raised,
                    ):
                        module.main()
                    self.assertEqual(raised.exception.code, 0)
                    help_text = stdout.getvalue()
                    self.assertIn("usage:", help_text)
                    self.assertIn("Examples:", help_text)
                    self.assertIn(f"python tools/tuning/{script_name}", help_text)

    def test_existing_output_skips_serial_parallel_and_subset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.csv"
            output.write_text("keep\n", encoding="utf-8")
            cases = [
                (
                    run_serial,
                    [
                        "run_serial.py",
                        "--preset",
                        "faiss_hnsw",
                        "--data-path",
                        "missing-base.bin",
                        "--query-path",
                        "missing-query.bin",
                        "--gt-path",
                        "missing-gt.bin",
                        "--data-type",
                        "float",
                        "--output",
                        str(output),
                    ],
                ),
                (
                    run_parallel,
                    [
                        "run_parallel.py",
                        "--preset",
                        "faiss_hnsw",
                        "--data-path",
                        "missing-base.bin",
                        "--data-type",
                        "float",
                        "--order-file",
                        "missing-order.txt",
                        "--batch-size",
                        "10",
                        "--serial-results",
                        "missing-serial.csv",
                        "--output",
                        str(output),
                    ],
                ),
                (
                    benchmark_subset,
                    [
                        "benchmark_subset.py",
                        "--preset",
                        "faiss_hnsw",
                        "--subset-data-path",
                        "missing-base.bin",
                        "--subset-query-path",
                        "missing-query.bin",
                        "--subset-gt-path",
                        "missing-gt.bin",
                        "--data-type",
                        "float",
                        "--output",
                        str(output),
                    ],
                ),
            ]
            for module, argv in cases:
                with self.subTest(module=module.__name__):
                    stderr = io.StringIO()
                    with patch.object(sys, "argv", argv), redirect_stderr(stderr):
                        self.assertEqual(module.main(), 0)
                    self.assertIn("Output already exists", stderr.getvalue())
                    self.assertEqual(output.read_text(encoding="utf-8"), "keep\n")

    def test_serial_cli_for_all_presets(self) -> None:
        cases = [
            ("faiss_hnsw", "M=16;efConstruction=100", {"M": 16, "efConstruction": 100}),
            ("faiss_nsg", "R=32;L=100", {"R": 32, "L": 100}),
            ("diskann_vamana", "R=32;L=100", {"R": 32, "L": 100}),
        ]
        for preset, params, config in cases:
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "serial.csv"

                def fake_run(_runner, configs, _dataset, _options, targets):
                    rows = []
                    for target in targets:
                        rows.append(
                            {
                                "type": "result",
                                "target_name": target.name,
                                "config": configs[0],
                                "build_s": 1.0,
                                "qps": 20000.0,
                                "query_batch_latency_ms": 50.0,
                            }
                        )
                    return 1.0, rows

                argv = [
                    "run_serial.py",
                    "--preset",
                    preset,
                    "--data-path",
                    "base.bin",
                    "--query-path",
                    "query.bin",
                    "--gt-path",
                    "gt.bin",
                    "--data-type",
                    "float",
                    "--params",
                    params,
                    "--targets",
                    "qps:100:0.9,latency:10:0.9",
                    "--output",
                    str(output),
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(run_serial, "validate_dataset_files"),
                    patch.object(
                        run_serial.BackendRunner,
                        "run_serial_multi_target",
                        autospec=True,
                        side_effect=fake_run,
                    ),
                ):
                    self.assertEqual(run_serial.main(), 0)
                table = read_serial_csv(output)
                loaded = table.rows[next(iter(table.rows))]
                self.assertEqual(loaded["config"], config)
                self.assertEqual(loaded["targets"]["qps@100@100@0.9[kqps]"], 20.0)

    def test_order_cli_for_diskann(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "diskann-grid.txt"
            argv = [
                "make_order.py",
                "--order",
                "grid",
                "--preset",
                "diskann_vamana",
                "--params",
                "R=64,32;L=200,100",
                "--output",
                str(output),
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(make_order_script.main(), 0)
            self.assertEqual(
                read_order(output, ["R", "L"]),
                [
                    {"R": 32, "L": 100},
                    {"R": 32, "L": 200},
                    {"R": 64, "L": 100},
                    {"R": 64, "L": 200},
                ],
            )

    def test_default_bo_script_is_backend_neutral(self) -> None:
        bo_script = make_order_script.DEFAULT_BO_SCRIPT
        self.assertEqual(bo_script, make_order_script.REPO_ROOT / "garena/bo.py")
        self.assertTrue(bo_script.is_file())
        self.assertNotIn(
            "algorithms",
            bo_script.relative_to(make_order_script.REPO_ROOT).parts,
        )
        self.assertNotIn("faiss", bo_script.read_text(encoding="utf-8").lower())

    def test_bo_order_cli_for_diskann_uses_default_script(self) -> None:
        backend = load_backend_preset("diskann_vamana")
        target = TargetSpec("qps", 10, 100, 0.9)
        configs = [{"R": 32, "L": 100}, {"R": 64, "L": 100}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            serial_path = root / "serial.csv"
            output_path = root / "bo.txt"
            with serial_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[target],
                    rows=[
                        {
                            "config": config,
                            "build_s": 1.0,
                            "targets": {target.column: score},
                        }
                        for config, score in zip(configs, [10_000.0, 20_000.0])
                    ],
                )
            argv = [
                "make_order.py",
                "--order",
                "bo",
                "--preset",
                "diskann_vamana",
                "--params",
                "R=32,64;L=100",
                "--serial-results",
                str(serial_path),
                "--target",
                "qps:10:100:0.9",
                "--bo-initial-samples",
                "2",
                "--output",
                str(output_path),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    make_order_script,
                    "ensure_bo_env",
                    return_value=Path("/fake/bo-python"),
                ) as ensure_bo_env,
                patch.object(
                    make_order_script,
                    "make_bo_order_from_measurements",
                    return_value=list(reversed(configs)),
                ) as make_bo_order,
            ):
                self.assertEqual(make_order_script.main(), 0)
            ensure_bo_env.assert_called_once()
            self.assertEqual(
                make_bo_order.call_args.args[3],
                make_order_script.DEFAULT_BO_SCRIPT,
            )
            self.assertEqual(make_bo_order.call_args.args[4], "/fake/bo-python")
            self.assertEqual(
                read_order(output_path, backend.param_names),
                list(reversed(configs)),
            )

    def test_parallel_cli_aggregates_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path = root / "order.txt"
            serial_path = root / "serial.csv"
            output_path = root / "parallel.csv"
            configs = [
                {"M": 16, "efConstruction": 100},
                {"M": 32, "efConstruction": 100},
            ]
            targets = [DEFAULT_ORDER_TARGET, TargetSpec("latency", 10, 10, 0.9)]
            write_order(order_path, configs, ["M", "efConstruction"])
            with serial_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=["M", "efConstruction"],
                    targets=targets,
                    rows=[
                        {
                            "config": configs[0],
                            "build_s": 1.0,
                            "targets": {
                                targets[0].column: 10000.0,
                                targets[1].column: 40.0,
                            },
                        },
                        {
                            "config": configs[1],
                            "build_s": 2.0,
                            "targets": {
                                targets[0].column: 20000.0,
                                targets[1].column: 30.0,
                            },
                        },
                    ],
                )
            argv = [
                "run_parallel.py",
                "--preset",
                "faiss_hnsw",
                "--data-path",
                "base.bin",
                "--data-type",
                "float",
                "--order-file",
                str(order_path),
                "--batch-size",
                "2",
                "--targets",
                "qps:100:1000:0.9,latency:10:0.9",
                "--serial-results",
                str(serial_path),
                "--output",
                str(output_path),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    return_value=(
                        3.0,
                        [{"type": "batch_summary", "mode": "parallel", "build_s": 3.0}],
                    ),
                ),
            ):
                self.assertEqual(run_parallel.main(), 0)
            output = output_path.read_text(encoding="utf-8")
            self.assertIn(",3,20,30\n", output)

    def test_parallel_cli_evaluates_and_aggregates_measured_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path = root / "order.txt"
            serial_path = root / "serial.csv"
            output_path = root / "parallel.csv"
            configs = [
                {"M": 16, "efConstruction": 100},
                {"M": 32, "efConstruction": 100},
            ]
            targets = [DEFAULT_ORDER_TARGET, TargetSpec("latency", 10, 10, 0.9)]
            write_order(order_path, configs, ["M", "efConstruction"])
            serial_path.write_text(
                '"config[M,efConstruction]",build_time_s\n'
                '"16,100",1\n'
                '"32,100",2\n',
                encoding="utf-8",
            )
            backend_rows = [
                {"type": "batch_summary", "mode": "parallel", "build_s": 3.0},
            ]
            for config, qps, latency in zip(
                configs, [10000.0, 20000.0], [40.0, 30.0]
            ):
                backend_rows.extend(
                    [
                        {
                            "type": "result",
                            "mode": "parallel",
                            "config": config,
                            "target_name": targets[0].name,
                            "qps": qps,
                        },
                        {
                            "type": "result",
                            "mode": "parallel",
                            "config": config,
                            "target_name": targets[1].name,
                            "query_batch_latency_ms": latency,
                        },
                    ]
                )
            argv = [
                "run_parallel.py",
                "--preset",
                "faiss_hnsw",
                "--data-path",
                "base.bin",
                "--query-path",
                "query.bin",
                "--gt-path",
                "gt.bin",
                "--data-type",
                "float",
                "--evaluate",
                "--query-threads",
                "4",
                "--order-file",
                str(order_path),
                "--batch-size",
                "2",
                "--targets",
                "qps:100:1000:0.9,latency:10:0.9",
                "--serial-results",
                str(serial_path),
                "--output",
                str(output_path),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_parallel, "validate_dataset_files") as validate_mock,
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel_multi_target",
                    return_value=(3.0, backend_rows),
                ) as run_mock,
            ):
                self.assertEqual(run_parallel.main(), 0)

            validate_mock.assert_called_once()
            _, dataset, options, runner_targets = run_mock.call_args.args
            self.assertEqual(dataset.query_path, Path("query.bin"))
            self.assertEqual(dataset.gt_path, Path("gt.bin"))
            self.assertTrue(options.evaluate)
            self.assertEqual(options.query_threads, 4)
            self.assertEqual(
                [(target.objective, target.result_k, target.gt_k) for target in runner_targets],
                [("qps", 100, 1000), ("latency", 10, 10)],
            )
            self.assertIn(",3,20,30\n", output_path.read_text(encoding="utf-8"))

    def test_parallel_evaluate_requires_query_and_gt(self) -> None:
        parser = run_parallel.build_parser()
        args = parser.parse_args(
            [
                "--preset",
                "faiss_hnsw",
                "--data-path",
                "base.bin",
                "--data-type",
                "float",
                "--evaluate",
                "--order-file",
                "order.txt",
                "--batch-size",
                "2",
                "--serial-results",
                "serial.csv",
            ]
        )
        with self.assertRaisesRegex(ValueError, "--query-path and --gt-path"):
            run_parallel._validate_evaluation_args(args, [DEFAULT_ORDER_TARGET])

        args.evaluate = False
        args.query_threads = 2
        with self.assertRaisesRegex(ValueError, "require --evaluate"):
            run_parallel._validate_evaluation_args(args, [DEFAULT_ORDER_TARGET])

    def test_parallel_evaluated_results_require_exact_parallel_coverage(self) -> None:
        config = {"M": 16, "efConstruction": 100}
        target = DEFAULT_ORDER_TARGET
        with self.assertRaisesRegex(RuntimeError, "complete evaluated results"):
            run_parallel._aggregate_measured_targets([config], [target], [])
        with self.assertRaisesRegex(RuntimeError, "invalid mode"):
            run_parallel._aggregate_measured_targets(
                [config],
                [target],
                [
                    {
                        "type": "result",
                        "mode": "serial",
                        "config": config,
                        "target_name": target.name,
                        "qps": 1.0,
                    }
                ],
            )

    def test_parallel_cli_for_diskann(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path = root / "order.txt"
            serial_path = root / "serial.csv"
            output_path = root / "parallel.csv"
            configs = [{"R": 32, "L": 100}, {"R": 64, "L": 200}]
            write_order(order_path, configs, ["R", "L"])
            with serial_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=["R", "L"],
                    targets=[DEFAULT_ORDER_TARGET],
                    rows=[
                        {
                            "config": config,
                            "build_s": build_s,
                            "targets": {DEFAULT_ORDER_TARGET.column: qps},
                        }
                        for config, build_s, qps in zip(
                            configs, [1.0, 2.0], [10000.0, 20000.0]
                        )
                    ],
                )
            argv = [
                "run_parallel.py",
                "--preset",
                "diskann_vamana",
                "--data-path",
                "base.bin",
                "--data-type",
                "float",
                "--order-file",
                str(order_path),
                "--batch-size",
                "2",
                "--serial-results",
                str(serial_path),
                "--output",
                str(output_path),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_parallel, "inspect_vector_file"),
                patch.object(
                    run_parallel.BackendRunner,
                    "run_parallel",
                    return_value=(
                        3.0,
                        [
                            {
                                "type": "batch_summary",
                                "mode": "parallel",
                                "build_s": 3.0,
                                "pq_prepare_s": 1.0,
                                "graph_build_s": 2.0,
                                "split_build_timing": True,
                            }
                        ],
                    ),
                ) as run_mock,
            ):
                self.assertEqual(run_parallel.main(), 0)
            self.assertEqual(run_mock.call_args.args[0], configs)
            self.assertIn(",3,20\n", output_path.read_text(encoding="utf-8"))

    def test_parallel_validation_lists_missing_targets_and_configs(self) -> None:
        target = DEFAULT_ORDER_TARGET
        other = TargetSpec("latency", 10, 10, 0.9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "serial.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=["M", "efConstruction"],
                    targets=[target],
                    rows=[
                        {
                            "config": {"M": 16, "efConstruction": 100},
                            "build_s": 1.0,
                            "targets": {target.column: 10000.0},
                        }
                    ],
                )
            table = read_serial_csv(path)
            with self.assertRaisesRegex(
                run_parallel.ParallelNotRun, "missing configurations=.*missing targets"
            ):
                run_parallel._validate_inputs(
                    ["M", "efConstruction"],
                    [{"M": 32, "efConstruction": 100}],
                    [other],
                    table,
                    path,
                )

    def test_subset_runner_writes_reusable_csv(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        targets = [
            TargetSpec("qps", 10, 100, 0.9),
            TargetSpec("latency", 10, 100, 0.9),
        ]
        grid = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "subset.csv"
            argv = [
                "benchmark_subset.py",
                "--preset",
                "faiss_hnsw",
                "--params",
                "M=16,32;efConstruction=100",
                "--targets",
                "qps:10:100:0.9,latency:10:100:0.9",
                "--subset-data-path",
                "sub_base.bin",
                "--subset-query-path",
                "sub_query.bin",
                "--subset-gt-path",
                "sub_gt.bin",
                "--data-type",
                "float",
                "--output",
                str(output),
            ]
            csv_rows = [
                {
                    "config": config,
                    "build_s": 1.0,
                    "targets": {
                        targets[0].column: score,
                        targets[1].column: latency,
                    },
                }
                for config, score, latency in zip(
                    grid, [1000.0, 2000.0], [10.0, 20.0]
                )
            ]
            curve_rows = [
                {
                    "type": "curve_point",
                    "target_name": target.name,
                    "config": config,
                    "search_param": 100,
                    "recall": target.recall,
                    "qps": score if target.objective == "qps" else None,
                    "query_batch_latency_ms": (
                        latency if target.objective == "latency" else None
                    ),
                    "is_anchor": True,
                }
                for config, score, latency in zip(
                    grid, [1000.0, 2000.0], [10.0, 20.0]
                )
                for target in targets
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(benchmark_subset, "validate_dataset_files"),
                patch.object(
                    benchmark_subset,
                    "run_serial_measurements",
                    return_value=(csv_rows, curve_rows),
                ) as run_mock,
            ):
                self.assertEqual(benchmark_subset.main(), 0)

            table = read_serial_csv(output)
            self.assertEqual(table.param_names, backend.param_names)
            self.assertEqual(
                [
                    table.rows[config_key]["targets"][targets[0].column]
                    for config_key in table.rows
                ],
                [1.0, 2.0],
            )
            self.assertEqual(
                [
                    table.rows[config_key]["targets"][targets[1].column]
                    for config_key in table.rows
                ],
                [10.0, 20.0],
            )
            self.assertEqual(run_mock.call_args.args[1], grid)
            self.assertEqual(run_mock.call_args.args[4], targets)

    def test_subset_runner_for_diskann(self) -> None:
        backend = load_backend_preset("diskann_vamana")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "diskann-subset.csv"
            argv = [
                "benchmark_subset.py",
                "--preset",
                "diskann_vamana",
                "--params",
                "R=32,64;L=100,200",
                "--subset-data-path",
                "sub_base.bin",
                "--subset-query-path",
                "sub_query.bin",
                "--subset-gt-path",
                "sub_gt.bin",
                "--data-type",
                "float",
                "--output",
                str(output),
            ]
            csv_rows = [
                {
                    "config": config,
                    "build_s": 1.0,
                    "targets": {DEFAULT_ORDER_TARGET.column: score},
                }
                for config, score in zip(
                    [
                        {"R": 32, "L": 100},
                        {"R": 32, "L": 200},
                        {"R": 64, "L": 100},
                        {"R": 64, "L": 200},
                    ],
                    [1000.0, 2000.0, 3000.0, 4000.0],
                )
            ]
            curve_rows = [
                {
                    "type": "curve_point",
                    "target_name": DEFAULT_ORDER_TARGET.name,
                    "config": row["config"],
                    "search_param": 100,
                    "recall": DEFAULT_ORDER_TARGET.recall,
                    "qps": row["targets"][DEFAULT_ORDER_TARGET.column],
                    "query_batch_latency_ms": None,
                    "is_anchor": True,
                }
                for row in csv_rows
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(benchmark_subset, "validate_dataset_files"),
                patch.object(
                    benchmark_subset,
                    "run_serial_measurements",
                    return_value=(csv_rows, curve_rows),
                ) as run_mock,
            ):
                self.assertEqual(benchmark_subset.main(), 0)

            table = read_serial_csv(output)
            self.assertEqual(table.param_names, backend.param_names)
            self.assertEqual(run_mock.call_args.args[0].backend, "diskann")
            self.assertEqual(
                run_mock.call_args.args[1],
                [
                    {"R": 32, "L": 100},
                    {"R": 32, "L": 200},
                    {"R": 64, "L": 100},
                    {"R": 64, "L": 200},
                ],
            )

    def test_subset_order_reuses_csv_and_preserves_base_order(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        grid = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
            {"M": 48, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            subset_path = Path(directory) / "subset.csv"
            scores = [10.0, 30.0, 20.0]
            with subset_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[DEFAULT_ORDER_TARGET],
                    rows=[
                        {
                            "config": config,
                            "build_s": 1.0,
                            "targets": {DEFAULT_ORDER_TARGET.column: score},
                        }
                        for config, score in zip(grid, scores)
                    ],
                )

            order_path = Path(directory) / "base.txt"
            write_order(order_path, grid, backend.param_names)
            output_path = Path(directory) / "selected.txt"
            argv = [
                "filter_order_by_subset.py",
                "--subset-results",
                str(subset_path),
                "--base-order",
                str(order_path),
                "--keep",
                "0.75",
                "--output",
                str(output_path),
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(filter_order_by_subset_script.main(), 0)
            selected = read_order(output_path, backend.param_names)
            self.assertEqual(selected, [grid[1], grid[2]])

            reversed_order = list(reversed(grid))
            selected_reversed = filter_order_by_subset_script.make_subset_order(
                reversed_order,
                read_serial_csv(subset_path),
                0.75,
            )
            self.assertEqual(selected_reversed, [grid[2], grid[1]])

            serial_path = Path(directory) / "serial.csv"
            with serial_path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[DEFAULT_ORDER_TARGET],
                    rows=[
                        {
                            "config": config,
                            "build_s": 1.0,
                            "targets": {DEFAULT_ORDER_TARGET.column: score},
                        }
                        for config, score in zip(grid, [100.0, 90.0, 80.0])
                    ],
                )
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                filter_order_by_subset_script.report_pruning_effect(
                    serial_path,
                    backend.param_names,
                    grid,
                    selected,
                )
            report = stderr.getvalue()
            self.assertIn("full optimum pruned=yes", report)
            self.assertIn("performance loss=0.01 kqps (10.00%)", report)

    def test_subset_order_supports_latency_target(self) -> None:
        target = TargetSpec("latency", 10, 100, 0.9)
        configs = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
            {"M": 48, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subset.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=["M", "efConstruction"],
                    targets=[target],
                    rows=[
                        {
                            "config": config,
                            "build_s": 1.0,
                            "targets": {target.column: score},
                        }
                        for config, score in zip(configs, [30.0, 10.0, 20.0])
                    ],
                )
            selected = filter_order_by_subset_script.make_subset_order(
                configs,
                read_serial_csv(path),
                2,
                target=target,
            )
        self.assertEqual(selected, [configs[1], configs[2]])

    def test_subset_order_rejects_missing_target_or_config(self) -> None:
        backend = load_backend_preset("faiss_hnsw")
        configs = [
            {"M": 16, "efConstruction": 100},
            {"M": 32, "efConstruction": 100},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subset.csv"
            other_target = TargetSpec("qps", 10, 10, 0.9)
            with path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[other_target],
                    rows=[
                        {
                            "config": configs[0],
                            "build_s": 1.0,
                            "targets": {other_target.column: 10.0},
                        }
                    ],
                )
            table = read_serial_csv(path)
            with self.assertRaisesRegex(ValueError, "subset pruning requires"):
                filter_order_by_subset_script.make_subset_order(configs, table, 1)

            with path.open("w", newline="", encoding="utf-8") as stream:
                write_serial_csv(
                    stream,
                    param_names=backend.param_names,
                    targets=[DEFAULT_ORDER_TARGET],
                    rows=[
                        {
                            "config": configs[0],
                            "build_s": 1.0,
                            "targets": {DEFAULT_ORDER_TARGET.column: 10.0},
                        }
                    ],
                )
            table = read_serial_csv(path)
            with self.assertRaisesRegex(ValueError, "does not cover the base order"):
                filter_order_by_subset_script.make_subset_order(configs, table, 1)

    def test_subset_keep_accepts_count_or_ratio(self) -> None:
        resolve = filter_order_by_subset_script.resolve_keep_count
        self.assertEqual(resolve(2, 10), 2)
        self.assertEqual(resolve(0.25, 10), 2)
        self.assertEqual(resolve(0.5, 225), 112)
        self.assertEqual(resolve(0.01, 10), 1)
        with self.assertRaisesRegex(ValueError, "positive integer count or a ratio"):
            resolve(1.5, 10)


if __name__ == "__main__":
    unittest.main()
