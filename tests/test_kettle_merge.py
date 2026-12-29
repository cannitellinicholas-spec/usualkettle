import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kettle_sidecar as store
import semantic_watchdog as watchdog
from twobrain_safe import SafeSpeculator


class MergeTests(unittest.TestCase):
    def test_corruption(self):
        spec = watchdog.TaskSpec(task_id="control")
        self.assertFalse(watchdog.validate_text_corruption("café", "content", spec))
        self.assertTrue(watchdog.validate_text_corruption("ò" * 401, "content", spec))

    def test_sidecar(self):
        with TemporaryDirectory() as wd:
            a, b = Path(wd)/"src", Path(wd)/"cache"
            a.write_bytes(b"hello")
            with self.assertRaises(ValueError):
                store.write_sidecar(a, a)
            store.write_sidecar(a, b)
            with store.map_sidecar(a, b) as data:
                self.assertEqual(data[:], a.read_bytes())
            a.write_bytes(b"other")
            with self.assertRaises(ValueError), store.map_sidecar(a, b):
                pass
            a.write_bytes(b"hello")
            with b.open("r+b") as f:
                f.seek(store.ALIGN)
                f.write(b"!")
            with self.assertRaises(ValueError), store.map_sidecar(a, b):
                pass
            b.write_bytes(b"tiny")
            with self.assertRaises(ValueError), store.map_sidecar(a, b):
                pass

    def test_speculation(self):
        version = [1]
        read = lambda a: a["path"][:a.get("limit", 3)]
        tool = (read, ["path"], lambda a: version[0])
        spec = SafeSpeculator({"read_file": tool, "write": tool})
        self.addCleanup(spec.close)
        args = dict(path="abc")
        spec.maybe_complete("read_file", args, False)
        spec.maybe_complete("write", args, True)
        spec.maybe_complete("read_file", {}, True)
        self.assertFalse(spec.hot)
        spec.maybe_complete("read_file", args, True)
        self.assertEqual(spec.resolve("read_file", dict(args, limit=1)), ("a", False))
        self.assertEqual(spec.resolve("read_file", args), ("abc", True))
        spec.maybe_complete("read_file", args, True)
        version[0] += 1
        self.assertEqual(spec.resolve("read_file", args), ("abc", False))
