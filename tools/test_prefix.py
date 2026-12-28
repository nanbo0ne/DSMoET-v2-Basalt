"""CPU-only regressions for the prefix branch, resource guard and group planner."""
import ctypes as ct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "WebUI"))
from prefix_cache import PrefixCache, Pressure, group_size, headroom


class TestPrefix(unittest.TestCase):
    def setUp(self):
        self.engine = NS(lib=NS(rolling_state=Mock(side_effect=self.move)), check=self.check)
        self.value = 0
        self.ids = list(range(2048))
        self.cache = PrefixCache(self.engine)
        virtual = patch("prefix_cache.psutil.virtual_memory", return_value=NS(available=8 << 30))
        self.ram = virtual.start()
        self.addCleanup(virtual.stop)

    def check(self, code):
        self.assertEqual(code, 0)

    def move(self, buf, restore, size):
        if buf is None:
            size._obj.value = 8
        elif restore:
            self.value = int.from_bytes(buf.raw, "little")
        else:
            buf.raw = self.value.to_bytes(8, "little")
        return 0

    def checkpoint(self, at):
        self.value = at
        self.cache.save(self.ids, at)

    def test_append_then_rewind(self):
        self.checkpoint(512)
        self.checkpoint(1024)
        self.cache.commit(self.ids)
        self.assertEqual(self.cache.begin(self.ids + [4], True), 2048)
        self.cache.commit(self.ids + [4])
        self.assertEqual(self.cache.begin(self.ids[:900] + [0], True), 512)
        self.assertEqual(self.value, 512)
        self.assertNotIn(1024, self.cache.points)
        self.assertEqual(self.cache.begin([100] + self.ids, True), 0)
        self.assertFalse(self.cache.points)

    def test_retry_without_live_suffix_and_opt_out(self):
        for i in range(256, 2049, 64):
            self.checkpoint(i)
        self.assertEqual(len(self.cache.points), 8)
        self.assertEqual(self.cache.begin(self.ids, True), 1984)
        self.assertEqual(self.value, 1984)
        self.assertEqual(self.cache.begin(self.ids, False), 0)
        self.assertFalse(self.cache.points)
        self.assertFalse(self.cache.tokens)

    def test_resource_guard(self):
        self.ram.return_value = NS(available=4500 << 20)
        self.checkpoint(1024)
        self.assertFalse(self.cache.points)
        with patch("prefix_cache.time.sleep"):
            self.engine.sensor = Mock(side_effect=[(2429, 59), (2880, 60)])
            self.assertEqual(headroom(self.engine, lambda: None), 2880 / 1024)
            for readings in ((2429, 59), (4400, 85)):
                self.engine.sensor = lambda: readings
                with self.assertRaises(Pressure):
                    headroom(self.engine, lambda: None)
            self.engine.sensor = lambda: (4000, 60)
            self.assertEqual(headroom(self.engine, lambda: None), 4000 / 1024)

    def test_group_budget(self):
        def estimate(n, size):
            size._obj.value = n * 73760 + (8 << 20)
            return 0
        self.engine.lib.batch_bytes = estimate
        self.assertEqual(group_size(self.engine, 6200, 4), 3088)
        self.assertEqual(group_size(self.engine, 15725, 2.75), 0)
        self.assertEqual(group_size(self.engine, 15725, 4), 6144)
        self.assertEqual(group_size(self.engine, 15725, 3), 3072)
        self.assertEqual(group_size(self.engine, 255, 4), 0)


if __name__ == "__main__":
    unittest.main()
