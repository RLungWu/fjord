import unittest
from fjord.host import load_guard


class Guard(unittest.TestCase):
    def test_load(self):
        before = dict(pressure="normal", swap_mib=4800)
        for pressure, swap, reason in [
            ("normal", 5312, None), ("normal", 5313, "swap"),
            ("critical", 4800, "critical"), (None, 4800, "monitor unavailable"),
            ("normal", None, "monitor unavailable")
        ]:
            after = dict(pressure=pressure, swap_mib=swap)
            self.assertEqual(load_guard(before, after)["halt_reason"], reason)

    def test_watcher_latches(self):
        from fjord.host import Watch
        base = dict(pressure="normal", swap_mib=3300)
        watch = Watch(base)
        warning = dict(pressure="warning", swap_mib=3301)
        watch.observe(warning, 0)
        watch.observe(base, 1)
        watch.observe(warning, 2)
        self.assertIsNone(watch.reason)
        watch.observe(warning, 4)
        watch.observe(base, 5)
        self.assertEqual(watch.reason, "sustained warning")
        with self.assertRaises(RuntimeError):
            watch.check()
