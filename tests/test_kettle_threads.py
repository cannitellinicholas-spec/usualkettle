import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluation.choose_threads import recommend


class ThreadTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in range(6):
            for n in ((4, 6) if i%2==0 else (6, 4)):
                dt = 100000000 if n==6 else 110000000
                rows.append(dict(pair=i, threads=n, pp=128e9/dt, tg=32e9/dt,
                                 pp_ns=[dt]*3, tg_ns=[dt]*3))
        self.data = dict(rows=rows, model="fixture", cores=list(range(6)))

    def test_clean(self):
        self.assertEqual(recommend(self.data)["suggested_threads"], 6)

    def test_bad_sample(self):
        self.data["rows"][0]["pp_ns"][0] = 2
        with self.assertRaises(ValueError):
            recommend(self.data)

    def test_incomplete(self):
        self.data["rows"].pop()
        with self.assertRaises(ValueError):
            recommend(self.data)

    def test_one_loss(self):
        self.data["rows"][1].update(tg_ns=[120000000]*3, tg=32e9/120000000)
        self.assertEqual(recommend(self.data)["suggested_threads"], 4)
