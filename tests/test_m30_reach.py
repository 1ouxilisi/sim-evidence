"""M30：目标可达性。

这一层的验收标准只有一条：**不能把"调不出来"说成"调调参就好"**。
所以测试卡的是：
    1. margin 真的被传给老师（否则扫描是假的）
    2. 扫描可复现
    3. 不可达时给出最近点与差距，而不是含糊其辞
    4. 可达时能正确报出落在目标区内的点
"""
from __future__ import annotations

import unittest

from sim_evidence import vla


class MarginWiringTest(unittest.TestCase):
    def test_margin_changes_teacher_behavior(self):
        # 同一观测，margin 0.12 与 0.30 的动作必须不同（在贴近人手时）
        obs = {"ee": [0.70, 0.50], "obj": [0.40, 0.50], "goal": [0.86, 0.5],
               "human": [0.74, 0.50], "grip": 0.0, "attached": False, "t": 0.0}
        a1 = vla.expert_action(obs, margin=0.12)
        a2 = vla.expert_action(obs, margin=0.30)
        self.assertNotAlmostEqual(a1["vx"], a2["vx"], places=3)

    def test_train_records_margin(self):
        m = vla.train(n_ep=8, margin=0.15, dagger_rounds=0)
        self.assertEqual(0.15, m["teacher_margin"])
        self.assertGreater(m["train_r2"], 0.85)


class SweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sw = vla.sweep_margin(margins=(0.12, 0.20), n=4, n_ep=8)

    def test_rows_complete(self):
        for r in self.sw["rows"]:
            for k in ("teacher_margin", "success", "collisions", "unsafe_success",
                      "p_graze", "steps_median", "timeouts"):
                self.assertIn(k, r)

    def test_deterministic(self):
        again = vla.sweep_margin(margins=(0.20,), n=4, n_ep=8)
        a = [r for r in self.sw["rows"] if r["teacher_margin"] == 0.2][0]
        self.assertEqual(a["unsafe_success"], again["rows"][0]["unsafe_success"])
        self.assertEqual(a["steps_median"], again["rows"][0]["steps_median"])

    def test_more_margin_does_not_increase_grazing(self):
        lo = [r for r in self.sw["rows"] if r["teacher_margin"] == 0.12][0]
        hi = [r for r in self.sw["rows"] if r["teacher_margin"] == 0.2][0]
        self.assertLessEqual(hi["p_graze"], lo["p_graze"])


class ReachabilityTest(unittest.TestCase):
    def _fake(self, rows):
        return {"rows": rows}

    def test_reachable_when_point_inside(self):
        sw = self._fake([{"teacher_margin": 0.2, "p_graze": 0.02, "steps_median": 80,
                          "collisions": 0, "timeouts": 0, "n": 20}])
        r = vla.reachability(sw, 0.033, 86)
        self.assertTrue(r["reachable"])
        self.assertEqual(0.0, r["gap_steps"])

    def test_unreachable_reports_gap(self):
        sw = self._fake([{"teacher_margin": 0.18, "p_graze": 0.0, "steps_median": 105,
                          "collisions": 0, "timeouts": 1, "n": 20}])
        r = vla.reachability(sw, 0.033, 86)
        self.assertFalse(r["reachable"])
        self.assertAlmostEqual(19.0, r["gap_steps"], places=1)
        self.assertEqual(0.0, r["gap_graze"])

    def test_picks_closest_not_first(self):
        sw = self._fake([
            {"teacher_margin": 0.1, "p_graze": 0.6, "steps_median": 86, "collisions": 0,
             "timeouts": 0, "n": 20},
            {"teacher_margin": 0.18, "p_graze": 0.0, "steps_median": 105, "collisions": 0,
             "timeouts": 1, "n": 20}])
        r = vla.reachability(sw, 0.033, 86)
        self.assertEqual(0.18, r["point"]["teacher_margin"])


if __name__ == "__main__":
    unittest.main()
