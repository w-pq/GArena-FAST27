import shlex
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from AE.experiments.fig15.placement import physical_cores, select_cpus, window_placement
from AE.shared.plotting.render import AE
from AE.shared.runner.inputs import Inputs
from AE.shared.runner.suite import run_suite


class Figure15PlacementTests(unittest.TestCase):
    def test_physical_cores_respect_affinity_and_smt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cpu in range(8):
                core = cpu % 4
                path = root / f"cpu{cpu}"
                (path / f"node{core // 2}").mkdir(parents=True)
                (path / "topology").mkdir()
                (path / "topology/thread_siblings_list").write_text(f"{core},{core + 4}\n")
            with patch("os.sched_getaffinity", return_value={1, 2, 4, 5, 6}):
                self.assertEqual(physical_cores(root), {0: [1, 4], 1: [2]})

    def test_balanced_cores_and_interleaved_nodes(self):
        nodes = {0: list(range(96)), 1: list(range(96, 192))}
        with patch("shutil.which", return_value="/usr/bin/numactl"), patch(
            "AE.experiments.fig15.placement.physical_cores", return_value=nodes
        ):
            cpus = ",".join(str(i) for i in range(192) if i % 3)
            self.assertEqual(window_placement(128), [
                "/usr/bin/numactl", f"--physcpubind={cpus}", "--interleave=0,1",
            ])
        self.assertEqual(select_cpus({1: [4], 3: [6, 7, 8]}, 4), {1: [4], 3: [6, 7, 8]})

    def test_unavailable_placement_warns(self):
        with patch("shutil.which", return_value=None), self.assertWarnsRegex(UserWarning, "numactl"):
            self.assertEqual(window_placement(128), [])
        with patch("shutil.which", return_value="/usr/bin/numactl"), patch(
            "AE.experiments.fig15.placement.physical_cores", return_value={0: [0, 1]}
        ), self.assertWarnsRegex(UserWarning, "128 physical cores"):
            self.assertEqual(window_placement(128), [])

    def test_only_window_sweeps_use_placement(self):
        prefix = ["/usr/bin/numactl", "--physcpubind=0-127", "--interleave=0,1"]
        with tempfile.TemporaryDirectory() as directory, patch(
            "AE.experiments.fig15.run.window_placement", return_value=prefix
        ) as placement, patch("subprocess.run"):
            root = Path(directory)
            args = SimpleNamespace(asset="all", datasets=AE / "datasets.example.toml", dry_run=True)
            inputs = Inputs()
            self.assertEqual(run_suite(args, inputs, None, root / "all"), 0)
            placement.assert_called_once_with(128)
            folder = root / "all/experiments"
            for path in folder.glob("*/commands.txt"):
                if path.parent.name != "fig15":
                    self.assertNotIn("numactl", path.read_text())
            plan = (folder / "fig15/commands.txt").read_text()
            args.asset = "fig15"
            self.assertEqual(run_suite(args, inputs, None, root / "solo"), 0)
            self.assertEqual(plan, (root / "solo/experiments/fig15/commands.txt").read_text())
            commands = [shlex.split(line) for line in plan.splitlines()]
            expected = [str(w) for w in (25, 50, 100, 200, 400) for _ in range(2)] * 2
            self.assertEqual([c[c.index("--scheduler_window") + 1] for c in commands], expected)
            for cmd in commands:
                self.assertEqual(cmd[:3], prefix)
                self.assertEqual(cmd[cmd.index("--build_threads") + 1], "128")
                self.assertEqual(len(cmd[cmd.index("--configs") + 1].split(",")), 10)
