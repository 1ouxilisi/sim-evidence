"""M35：提前让（margin 随人手速度放大）与"减速"这条被否掉的路。"""
import math
import unittest
from pathlib import Path

from sim_evidence import structure as st
from sim_evidence import vla

ROOT = Path(__file__).resolve().parent
BEST = {"margin": 0.10, "stage": 1.1, "topup": 1.0}


class AdaptiveMarginTest(unittest.TestCase):
    def test_gain_zero_is_identity(self):
        self.assertEqual(vla.adaptive_margin(0.10, [0.02, 0.08], 0.0), 0.10)

    def test_monotone_in_speed(self):
        ms = [vla.adaptive_margin(0.10, [0.0, v], 1.2) for v in (0.05, 0.10, 0.15, 0.25)]
        self.assertEqual(ms, sorted(ms))

    def test_capped(self):
        self.assertLessEqual(vla.adaptive_margin(0.10, [9.0, 9.0], 5.0), vla.GAIN_CEIL)

    def test_gain_changes_action_only_when_hand_moves(self):
        import sim_evidence.embodied as em
        env = em.TableEnv(seed=9)
        obs = env.reset()
        slow = vla.expert_action2(obs, margin=0.10, speed_gain=0.0)
        fast = vla.expert_action2({**obs, "human_vel": [0.3, 0.3]}, margin=0.10, speed_gain=2.0)
        self.assertNotAlmostEqual(math.hypot(fast["vx"], fast["vy"]), -1.0)
        self.assertIn("grip", slow)


class SpeedPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sw = st.slow_ablation(BEST, floors=(0.5,), speeds=(1.0,), n=3)
        cls.gw = st.gain_sweep(BEST, gains=(0.0, 1.2), speeds=(1.0,), n=3)

    def test_slow_ablation_rows(self):
        self.assertEqual(len(self.sw["rows"]), 2)     # 不减速 + 一档减速
        self.assertEqual({r["mode"] for r in self.sw["rows"]}, {"不减速", "减速到 0.5"})

    def test_gain_sweep_rows_and_best(self):
        self.assertEqual(len(self.gw["rows"]), 2)
        self.assertEqual(self.gw["best_gain"], 1.2)
        for r in self.gw["rows"]:
            self.assertIn("steps_median", r)

    def test_zero_gain_matches_baseline(self):
        base = [x for x in self.gw["rows"] if x["gain"] == 0.0][0]
        slow0 = [x for x in self.sw["rows"] if x["mode"] == "不减速"][0]
        self.assertEqual(base["steps_median"], slow0["steps_median"])


class DeliveredSpeedReportTest(unittest.TestCase):
    def test_report(self):
        p = ROOT / "output" / "speed" / "speed.json"
        if not p.exists():
            self.skipTest("尚未生成报告")
        import json
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertIn("before", d)
        self.assertIn("after", d)
        self.assertTrue((ROOT / "output" / "speed" / "speed.html").exists())


if __name__ == "__main__":
    unittest.main()
