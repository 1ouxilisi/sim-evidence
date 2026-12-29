"""M37：连续速度覆盖（离散六档 → 每局随机）与"指标打架"。"""
import json
import unittest
from pathlib import Path

from sim_evidence import structure as st
from sim_evidence import vla

ROOT = Path(__file__).resolve().parent
BEST = {"margin": 0.10, "stage": 1.1, "topup": 1.0}


class SpeedRangeTest(unittest.TestCase):
    def test_train_records_speed_range(self):
        vla._AGG.clear()
        m = vla.train(n_ep=4, margin=0.10, rule="two_stage", stage=1.1, topup=1.0,
                      dagger_rounds=1, speed_gain=2.0, speed_range=(0.7, 3.0))
        self.assertEqual(m["speed_range"], [0.7, 3.0])
        self.assertEqual(m["Ws"][0].shape[0], vla.FEATURES)

    def test_discrete_and_continuous_differ(self):
        vla._AGG.clear()
        a = vla.collect_expert(n_ep=4, margin=0.10, rule="two_stage", stage=1.1,
                               topup=1.0, hand_speeds=(1.0,))
        speeds_a = {r["hand_speed"] for r in a["episodes"]}
        vla._AGG.clear()
        b = vla.collect_expert(n_ep=6, margin=0.10, rule="two_stage", stage=1.1,
                               topup=1.0, speed_range=(0.7, 3.0))
        speeds_b = {r["hand_speed"] for r in b["episodes"]}
        self.assertEqual(speeds_a, {1.0})
        self.assertGreater(len(speeds_b), 3)

    def test_continuous_speeds_within_range(self):
        vla._AGG.clear()
        d = vla.collect_expert(n_ep=6, margin=0.10, rule="two_stage", stage=1.1,
                               topup=1.0, speed_range=(0.7, 3.0))
        for r in d["episodes"]:
            self.assertGreaterEqual(r["hand_speed"], 0.7)
            self.assertLessEqual(r["hand_speed"], 3.0)


class ContinuousSweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sw = st.continuous_sweep(BEST, cells=(("六档", 4), ("连续 0.7~3.0", 4)),
                                     speeds=(1.0, 3.0), n=2)

    def test_cells_and_rows(self):
        self.assertEqual(len(self.sw["cells"]), 2)
        for c in self.sw["cells"]:
            self.assertEqual(len(c["rows"]), 2)
            self.assertIn("mse", c)
            self.assertIn("graze_sum", c)

    def test_pick_is_safest(self):
        p = self.sw["pick"]
        self.assertEqual(p["collide_sum"], min(c["collide_sum"] for c in self.sw["cells"]))


class DeliveredContinuousReportTest(unittest.TestCase):
    def test_report(self):
        p = ROOT / "output" / "continuous" / "continuous.json"
        if not p.exists():
            self.skipTest("尚未生成报告")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(d["cells"]), 4)
        self.assertEqual(d["pick"]["name"], "连续 0.7~3.0 · 48 局")
        self.assertEqual(d["pick"]["rows"][0]["success"], 30)
        self.assertTrue(Path(d["pick"]["policy"]).exists())


if __name__ == "__main__":
    unittest.main()
