import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from AE.shared.runner import hello_world


class HelloWorldTests(unittest.TestCase):
    def test_nsg_pair_uses_full_dataset_and_live_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "base.bin"
            registry = root / "datasets.toml"
            registry.write_text(f'[sift10m]\ndata_path = "{data}"\ndata_type = "uint8"\n')
            with data.open("wb") as stream:
                stream.write(struct.pack("<II", 10_000_000, 128))
                stream.truncate(8 + 10_000_000 * 128)
            output = io.StringIO()
            with patch.object(hello_world, "BINARY", root / "test-nsg"), patch(
                "subprocess.run"
            ) as backend, redirect_stdout(output):
                hello_world.BINARY.touch()
                backend.return_value.stdout = "batch_summary\t5\t0.875\t7000\t8000\n"
                hello_world.run(registry)
                cmd = backend.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--data_path") + 1], str(data))
                self.assertEqual(cmd[cmd.index("--configs") + 1], "32:40,32:48")
                self.assertEqual(cmd[cmd.index("--build_threads") + 1], "128")
                self.assertNotIn("--query_path", cmd)
                self.assertIn("Cache hits       7,000 / 8,000\nHit rate         87.50%", output.getvalue())
                data.write_bytes(struct.pack("<II", 1, 128) + bytes(128))
                with self.assertRaisesRegex(ValueError, "SIFT-10M"):
                    hello_world.run(registry)
                backend.assert_called_once()

    def test_missing_or_inconsistent_measurement_fails(self):
        for line in ("", "batch_summary\t4\t0\t0\t0", "batch_summary\t4\t0.8\t7\t10"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                hello_world.cache_result(line)
