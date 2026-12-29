"""M41：稀有事件口径——零事件要给上界，差值不能塌成 [0,0]。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import rare as rr

ROOT = Path(__file__).resolve().parent


class BoundTest(unittest.TestCase):
    def test_upper_zero_monotone(self):
        vals = [rr.upper_zero(n) for n in (300, 1000, 3000, 6000, 12000)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))

    def test_upper_zero_known(self):
        self.assertAlmostEqual(rr.upper_zero(300), 0.00995, places=4)
        self.assertAlmostEqual(rr.upper_zero(6000), 0.000499, places=5)

    def test_n_for_upper_known(self):
        self.assertEqual(rr.n_for_upper(0.005), 598)
        self.assertEqual(rr.n_for_upper(0.002), 1497)
        self.assertEqual(rr.n_for_upper(0.001), 2995)

    def test_n_roundtrip(self):
        n = rr.n_for_upper(0.002)
        self.assertLessEqual(rr.upper_zero(n), 0.002)
        self.assertGreater(rr.upper_zero(n - 1), 0.002)

    def test_claim_upper_zero_equals_upper_zero(self):
        # cp() 内部按 6 位小数取整，这里只要求 5 位一致
        self.assertAlmostEqual(rr.claim_upper(0, 4800), rr.upper_zero(4800), places=5)

    def test_per_mille(self):
        self.assertEqual(rr.per_mille(29, 4800), 6.042)


class DiffTest(unittest.TestCase):
    def test_zero_events_do_not_collapse(self):
        d = rr.diff_bounds(0, 4800, 0, 1200)
        self.assertEqual(d["delta"], 0.0)
        self.assertLess(d["lo"], 0)
        self.assertGreater(d["hi"], 0)

    def test_equivalent(self):
        e = rr.equivalence(0, 6000, 0, 1200, 0.005)
        self.assertEqual(e["verdict"], "equivalent")

    def test_diff_undetermined(self):
        e = rr.equivalence(29, 4800, 0, 4800, 0.005)
        self.assertEqual(e["verdict"], "diff_undetermined")
        self.assertLess(e["hi"], 0)

    def test_beyond_theta(self):
        e = rr.equivalence(6, 1200, 41, 1200, 0.005)
        self.assertEqual(e["verdict"], "beyond_theta")

    def test_inconclusive_when_interval_contains_zero(self):
        e = rr.equivalence(1, 200, 3, 200, 0.002)
        self.assertEqual(e["verdict"], "inconclusive")


class BuildTest(unittest.TestCase):
    def test_small_build(self):
        arms = [{"name": "老师", "teacher": True,
                 "best": {"margin": 0.10, "stage": 1.1, "topup": 1.0}}]
        with tempfile.TemporaryDirectory() as td:
            r = rr.build(td, n=3, arms=arms, grids=(("小", [1.0, 2.0], None),))
            self.assertEqual(r["n_per_point"], 3)
            self.assertEqual(len(r["grids"]), 1)
            row = r["grids"][0]["rows"][0]
            self.assertEqual(row["n"], 6)
            self.assertLessEqual(row["collide"], row["n"])
            self.assertTrue((Path(td) / "rare.html").exists())
            self.assertTrue((Path(td) / "rare.json").exists())
            html = (Path(td) / "rare.html").read_text(encoding="utf-8")
            self.assertIn("上界", html)
            self.assertIn("等效", html)

    def test_plan_present(self):
        arms = [{"name": "老师", "teacher": True, "best": {}}]
        with tempfile.TemporaryDirectory() as td:
            r = rr.build(td, n=2, arms=arms, grids=(("小", [1.0], None),))
            targets = [p["target"] for p in r["plan"]]
            self.assertEqual(targets, [0.01, 0.005, 0.002, 0.001])


class DeliveredRareTest(unittest.TestCase):
    def test_report_exists(self):
        p = ROOT / "output" / "rare" / "rare.json"
        if not p.exists():
            self.skipTest("尚未生成")
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(r["grids"]), 2)
        for g in r["grids"]:
            for row in g["rows"]:
                self.assertGreater(row["n"], 0)
                self.assertLessEqual(row["collide"], row["n"])


if __name__ == "__main__":
    unittest.main()
