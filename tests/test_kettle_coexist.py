import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import kettle_coexist as k

GOOD = "344, 341, 350, 350, 75, Not Active, Not Active, Not Active, 0, 0, 0, Active, 1740, 60"
ROW = dict(k.board(GOOD), cpu_c=60, component_w=440, mem_mib=7000, swap_mib=0)


class TestCoexist(unittest.TestCase):
    def test_readings(self):
        self.assertEqual(k.board(GOOD)['gpu_w'], 344)
        for bad in ('', GOOD + '\n' + GOOD, GOOD.replace('344', 'NaN'),
                    GOOD.replace('75', 'N/A'), GOOD.replace('Not Active', 'Unknown')):
            with self.assertRaises(ValueError):
                k.board(bad)

    def test_delta(self):
        self.assertEqual(k.package((1, 95000000), (1.5, 45000000), 100000000), 100)
        for t, e in [(1, 9), (5, 9), (2, 100), (2, -10)]:
            with self.assertRaises(ValueError):
                k.package((1, 100), (t, e), 100000000)

    def test_levels(self):
        for limit in (80, 85):
            for c, expected in [(limit-4,0), (limit-3,1), (limit-1,2), (limit,3)]:
                self.assertEqual(k.demand(dict(ROW, cpu_c=c), limit)[0], expected)
        for field in ('brake', 'thermal', 'counter_alarm'):
            self.assertEqual(k.demand(dict(ROW, **{field:True}), 85)[0], 3)
        for w, level in [(710,0), (750,1), (775,2), (800,3)]:
            self.assertEqual(k.demand(dict(ROW, component_w=w), 85)[0], level)

    def test_recovery(self):
        g = k.Guard(80)
        for t, row, expected in [(0,None,3), (1,ROW,3), (8,ROW,3),
                                 (9,dict(ROW,cpu_c=75),3), (10,ROW,3), (18,ROW,2),
                                 (19,ROW,2), (27,ROW,1), (28,ROW,1), (36,ROW,0)]:
            g.update(row, t)
            self.assertEqual(g.level, expected)

    def test_cgroup(self):
        with TemporaryDirectory() as d, patch.object(k,'CGROUP',Path(d)):
            self.assertIsNone(k.applied())
            for v, n in [('max 100000',0), ('80000 20000',1), ('30000 20000',2),
                         ('3000 20000',3), ('2500 20000',-1)]:
                (Path(d)/'cpu.max').write_text(v)
                self.assertEqual(k.applied(), n)

    def test_only_kettle(self):
        with patch.object(k.subprocess,'run') as proc:
            k.set_level(1)
            k.set_level(0)
            for call in proc.call_args_list:
                self.assertEqual(call.args[0][:4], ['/usr/bin/systemctl',
                                 'set-property','--runtime','usualkettle.service'])
            self.assertEqual(proc.call_args.args[0][4:], ['CPUQuota=', 'CPUQuotaPeriodSec='])

    def test_transition_is_narrow_and_keeps_evidence(self):
        low = dict(ROW, gpu_c=54, gpu_w=124, gpu_avg_w=241, thermal=True, sw_thermal=True)
        for changes in (dict(hw_thermal=True), dict(brake=True), dict(gpu_c=70),
                        dict(gpu_w=200), dict(gpu_avg_w=120)):
            alarm = dict(low, **changes)
            with patch.object(k, "query_gpu") as ask:
                k.confirm_transition(alarm)
                ask.assert_not_called()
            self.assertEqual(k.demand(alarm, 80)[0], 3)
        clear = dict(ROW, gpu_c=54, gpu_w=108)
        for response, expected in [(clear,0), (dict(clear, sw_thermal_us=1),3),
                                   (dict(clear, brake=True),3), (low,3)]:
            check = dict(low)
            with patch.object(k, "query_gpu", return_value=response), patch.object(k.time,"sleep"):
                k.confirm_transition(check)
            self.assertTrue(check["sw_thermal"])
            self.assertEqual(k.demand(check,80)[0], expected)
            self.assertEqual(k.demand(dict(check, counter_alarm=True),80)[0], 3)

    def test_health(self):
        sample = dict(ROW,swap_total_mib=0)
        self.assertTrue(k.healthy(sample,0))
        for fields in [dict(swap_total_mib=8),dict(mem_mib=3100),dict(gpu_limit_w=375)]:
            self.assertFalse(k.healthy(dict(sample,**fields),0))
