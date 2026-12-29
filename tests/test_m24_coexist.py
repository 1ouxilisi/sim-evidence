"""M24：冲突判据。

这一层的验收标准不是"能一起跑"，是**能不能证明某条设计无解**。
所以测试重点是：冲突定义（各自可满足、不能同时满足）、
以及不能把"都不行"误判成"冲突"。
"""
from __future__ import annotations

import unittest

from sim_evidence import coexist as co


def row(cap, P, E, R=True):
    return {"cap": cap, "P": P, "E": E, "R": R,
            "metrics": {"ped_min_gap": 1.0, "max_decel": cap, "max_jerk": 10.0,
                        "ee_drift_max": 0.1, "ee_clear_min": 0.1}}


class SimTest(unittest.TestCase):
    def test_braking_reduces_pedestrian_risk(self):
        low = co.simulate(brake_cap=2.0)["metrics"]
        high = co.simulate(brake_cap=6.5)["metrics"]
        self.assertGreater(high["ped_min_gap"], low["ped_min_gap"])

    def test_braking_increases_ee_drift(self):
        low = co.simulate(brake_cap=2.0)["metrics"]
        high = co.simulate(brake_cap=6.5)["metrics"]
        self.assertGreater(high["ee_drift_max"], low["ee_drift_max"])

    def test_decel_respects_cap(self):
        for cap in (2.0, 4.0, 6.5):
            self.assertLessEqual(co.simulate(brake_cap=cap)["metrics"]["max_decel"], cap + 1e-6)

    def test_jerk_grows_with_cap(self):
        self.assertLess(co.simulate(brake_cap=2.0)["metrics"]["max_jerk"],
                        co.simulate(brake_cap=6.5)["metrics"]["max_jerk"])

    def test_deterministic(self):
        self.assertEqual(co.simulate(4.0)["frames"], co.simulate(4.0)["frames"])


class JudgeTest(unittest.TestCase):
    def test_judge_shape(self):
        v = co.judge(co.simulate(4.0)["metrics"])
        for k in ("P1_pedestrian", "R3_decel", "R4_jerk", "E1_ee_drift", "E2_clearance", "E3_delivery"):
            self.assertIn(k, v)
            self.assertIn("passed", v[k])

    def test_high_cap_passes_pedestrian(self):
        self.assertTrue(co.judge(co.simulate(6.5)["metrics"])["P1_pedestrian"]["passed"])

    def test_low_cap_fails_pedestrian(self):
        self.assertFalse(co.judge(co.simulate(2.0)["metrics"])["P1_pedestrian"]["passed"])

    def test_high_cap_fails_ee_drift(self):
        self.assertFalse(co.judge(co.simulate(6.5)["metrics"])["E1_ee_drift"]["passed"])


class ConflictTest(unittest.TestCase):
    def test_true_conflict_detected(self):
        rows = [row(2, False, True), row(4, False, True), row(6, True, False), row(6.5, True, False)]
        c = co.conflicts(rows)
        self.assertTrue(c["is_conflict"])
        self.assertFalse(c["jointly_satisfiable"])
        self.assertEqual([2, 4], c["embodied_only_caps"])
        self.assertEqual([6, 6.5], c["pedestrian_only_caps"])

    def test_both_bad_is_not_conflict(self):
        rows = [row(2, False, False), row(4, False, False)]
        c = co.conflicts(rows)
        self.assertFalse(c["is_conflict"])   # 都不行 ≠ 冲突

    def test_tunable_is_not_conflict(self):
        rows = [row(2, False, False), row(4, True, True), row(6, True, False)]
        c = co.conflicts(rows)
        self.assertFalse(c["is_conflict"])   # 存在同时满足的点，只是标定问题
        self.assertEqual([4], c["feasible_caps"])

    def test_real_sweep_is_conflict(self):
        rows = co.sweep((2.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.5))
        c = co.conflicts(rows)
        self.assertTrue(c["is_conflict"])
        self.assertIn(6.5, c["pedestrian_only_caps"])
        self.assertIn(2.0, c["embodied_only_caps"])

    def test_html_states_no_solution(self):
        rows = co.sweep((2.0, 4.0, 6.5))
        html = co.render_html({"rows": rows, "conflict": co.conflicts(rows)}, {"version": "t"})
        for token in ("判为真冲突", "两者同时过的", "不验证任何整车或机械臂性能"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
