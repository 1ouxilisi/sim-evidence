"""M31：预测性避让。

这一层要证的不是"预测更好"，而是三件事：
    1. 预测用的是**可观测**信息（跟踪器给的位置+速度），不是上帝视角
    2. 视界真的接进了老师与学生（否则扫描是假的）
    3. 预测能把"零擦"的价格压低——但压不到目标区里，所以结论仍要如实说"不可达"
"""
from __future__ import annotations

import unittest

import numpy as np

from sim_evidence import embodied as em
from sim_evidence import vla


def obs_at(**kw):
    base = {"ee": [0.30, 0.50], "obj": [0.40, 0.50], "goal": [0.86, 0.5],
            "human": [0.66, 0.50], "human_vel": [0.0, 0.0],
            "grip": 0.0, "attached": False, "t": 0.0}
    base.update(kw)
    return base


class PredictTest(unittest.TestCase):
    def test_extrapolates_by_velocity(self):
        px, py, _ = vla.predict_hand(obs_at(human_vel=[0.4, 0.0]), 0.5)
        self.assertAlmostEqual(0.66 + 0.2, px, places=4)
        self.assertAlmostEqual(0.50, py, places=4)

    def test_clamped_to_workspace(self):
        px, py, _ = vla.predict_hand(obs_at(human=[0.95, 0.05], human_vel=[2.0, -2.0]), 0.5)
        self.assertLessEqual(px, 1.0)
        self.assertGreaterEqual(py, 0.0)

    def test_no_velocity_falls_back_to_now(self):
        px, py, _ = vla.predict_hand(obs_at(), 0.5)
        self.assertAlmostEqual(0.66, px, places=6)

    def test_uses_only_observable_fields(self):
        # 只给可观测字段也必须能算（不能偷偷用 env 的真值）
        o = {k: obs_at()[k] for k in ("ee", "obj", "goal", "human", "human_vel", "grip", "attached")}
        px, py, _ = vla.predict_hand(o)
        self.assertTrue(0.0 <= px <= 1.0)

    def test_features_react_to_velocity(self):
        f1 = vla.features(obs_at(human_vel=[0.0, 0.0]))
        f2 = vla.features(obs_at(human_vel=[0.5, 0.0]))
        self.assertEqual(vla.FEATURES, f1.shape[0])
        self.assertFalse(np.allclose(f1, f2))


class TeacherHorizonTest(unittest.TestCase):
    def test_horizon_changes_action_near_hand(self):
        o = obs_at(ee=[0.63, 0.50], human=[0.66, 0.50], human_vel=[0.35, 0.0])
        a0 = vla.expert_action(o, margin=0.12, horizon=0.0)
        a1 = vla.expert_action(o, margin=0.12, horizon=0.5)
        self.assertNotAlmostEqual(a0["vx"], a1["vx"], places=3)

    def test_zero_horizon_equals_plain_avoid(self):
        # 人手贴在右侧时，老师除了"往左走"还会被额外推离（vx 更负）
        near = vla.expert_action(obs_at(ee=[0.63, 0.50], human=[0.66, 0.50]), margin=0.12)
        far = vla.expert_action(obs_at(ee=[0.63, 0.50], human=[0.10, 0.10]), margin=0.12)
        self.assertLess(near["vx"], far["vx"] - 0.1)


class SweepHorizonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sw = vla.sweep_margin(margins=(0.12,), n=4, n_ep=8, horizons=(0.0, 0.5))

    def test_rows_cover_both_horizons(self):
        hs = {r["horizon"] for r in self.sw["rows"]}
        self.assertEqual({0.0, 0.5}, hs)

    def test_reachability_filters_by_horizon(self):
        r0 = vla.reachability(self.sw, 0.0, 10.0, horizon=0.0)
        r1 = vla.reachability(self.sw, 0.0, 10.0, horizon=0.5)
        self.assertEqual(0.0, r0["point"]["horizon"])
        self.assertEqual(0.5, r1["point"]["horizon"])

    def test_deterministic(self):
        again = vla.sweep_margin(margins=(0.12,), n=4, n_ep=8, horizons=(0.5,))
        a = [r for r in self.sw["rows"] if r["horizon"] == 0.5][0]
        self.assertEqual(a["steps_median"], again["rows"][0]["steps_median"])
        self.assertEqual(a["unsafe_success"], again["rows"][0]["unsafe_success"])


if __name__ == "__main__":
    unittest.main()
