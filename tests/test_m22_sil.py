"""M22：软件在环（SIL）。

这一层要证明的不是"我们的 AEB 很牛"，而是**开环结论偏乐观，偏在哪、偏多少**。
所以测试重点是：传感器真的会失败、延迟真的影响结果、jerk 真的需要限、
以及闭环与开环的差异是可归因的。
"""
from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from sim_evidence import scenario as scen, sil
from sim_evidence.adapters import registry
from sim_evidence.models import Case

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return scen.load_scenario(ROOT / "scenarios" / f"{name}.json")


def case(sc, seed=1, **params):
    return Case(case_id="t-000", scenario_id=sc.id, params=params, seed=seed)


class LidarTest(unittest.TestCase):
    def test_hits_front_face_distance(self):
        hits = sil.lidar_scan({"x": 0, "y": 0, "yaw": 0},
                              {"x": 62, "y": 0, "yaw": 0, "length": 4.8, "width": 1.85},
                              noise_std=0.0, drop_p=0.0)
        self.assertTrue(hits)
        # 前保险杠在 62 - 2.4 = 59.6 m
        self.assertAlmostEqual(59.6, min(h["r"] for h in hits), delta=0.6)

    def test_target_behind_not_seen(self):
        hits = sil.lidar_scan({"x": 0, "y": 0, "yaw": 0},
                              {"x": -30, "y": 0, "yaw": 0, "length": 4.8, "width": 1.85})
        self.assertEqual([], hits)

    def test_target_out_of_corridor(self):
        hits = sil.lidar_scan({"x": 0, "y": 0, "yaw": 0},
                              {"x": 40, "y": 8.0, "yaw": 0, "length": 4.8, "width": 1.85})
        self.assertIsNone(sil.estimate_lead_from_scan(hits))

    def test_drop_removes_points(self):
        box = {"x": 40, "y": 0, "yaw": 0, "length": 4.8, "width": 1.85}
        many = sil.lidar_scan({"x": 0, "y": 0, "yaw": 0}, box, drop_p=0.0)
        few = sil.lidar_scan({"x": 0, "y": 0, "yaw": 0}, box, drop_p=0.9,
                             rng=random.Random(7))
        self.assertGreater(len(many), len(few))

    def test_estimate_needs_min_points(self):
        self.assertIsNone(sil.estimate_lead_from_scan([]))
        self.assertIsNone(sil.estimate_lead_from_scan([{"x": 10, "y": 0, "r": 10}], min_pts=2))


class ControllerTest(unittest.TestCase):
    def test_brakes_when_close_and_closing(self):
        # 12 m、8 m/s 接近 → TTC 1.5 s，进 AEB 预警区。
        # 必须逐拍观测再决策：真实控制器每一拍都在收新数据，
        # 先灌完历史再连算 8 拍，会读到过期测量、相对速度算成 0（踩过）。
        c = sil.AebAccController(v_set=33.0)
        a, mode = 0.0, "acc"
        for k in range(30):
            t = k * 0.05
            c.observe(t, {"range": 12.0 - k * 0.4, "x": 12, "y": 0, "n": 5})
            a = c.step(t, 33.0, 0.05)
            mode = c.mode
        self.assertLess(a, -2.5)
        self.assertIn(mode, ("aeb_warn", "aeb_full"))

    def test_no_aeb_without_target(self):
        c = sil.AebAccController(v_set=20.0)
        c.observe(0.0, None)
        a = c.step(0.0, 20.0, 0.05)
        self.assertGreaterEqual(a, -0.1)

    def test_sensor_delay_returns_old_measurement(self):
        c = sil.AebAccController(v_set=20.0, sensor_delay=0.2)
        c.observe(0.0, {"range": 50.0})
        c.observe(0.3, {"range": 10.0})
        self.assertAlmostEqual(50.0, c._delayed(0.3))   # 200 ms 前的测量

    def test_jerk_limit_caps_accel_change(self):
        c = sil.AebAccController(v_set=33.0, jerk_limit=15.0)
        c.observe(0.0, {"range": 15.0, "x": 15, "y": 0, "n": 5})
        c.observe(0.05, {"range": 14.0, "x": 14, "y": 0, "n": 5})
        a1 = c.step(0.05, 33.0, 0.05)
        self.assertLessEqual(abs(a1), 15.0 * 0.05 + 1e-9)

    def test_set_speed_is_hard_limit(self):
        c = sil.AebAccController(v_set=20.0)
        for i in range(10):
            c.observe(i * 0.05, {"range": 90.0, "x": 90, "y": 0, "n": 5})
        a = c.step(0.5, 30.0, 0.05)
        self.assertLess(a, 0.0)   # 超速必须减速，不管前车多远


class RunTest(unittest.TestCase):
    def test_deterministic_same_seed(self):
        sc = load("highway_lead_brake")
        a = sil.run(sc, case(sc, seed=3))["frames"]
        b = sil.run(sc, case(sc, seed=3))["frames"]
        self.assertEqual(a, b)

    def test_collision_stops_integration(self):
        sc = load("highway_lead_brake")
        m = sil.run(sc, case(sc))["metrics"]
        self.assertTrue(m["collision"])
        self.assertLess(m["steps"], int(sc.duration / sc.dt) + 1)

    def test_metrics_cover_judge_keys(self):
        sc = load("urban_cutin_dry")
        m = sil.run(sc, case(sc))["metrics"]
        for k in ("min_gap", "ttc_min", "max_decel", "max_jerk", "collision",
                  "settled_speed", "stopped"):
            self.assertIn(k, m)

    def test_low_visibility_shortens_range(self):
        sc = load("mountain_fog_stop")
        m = sil.run(sc, case(sc))["metrics"]
        self.assertLess(m["detect_rate"], 1.0)   # 雾里确实看不全

    def test_adapter_registered(self):
        ad = registry.create("sil")
        self.assertEqual("sil", ad.name)
        out = ad.run(load("urban_follow_autopilot"), case(load("urban_follow_autopilot")))
        self.assertIn("frames", out)


class CompareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = {n: load(n) for n in ("highway_lead_brake", "urban_cutin_dry")}
        cls.res = sil.compare(cls.lib, n=2, thresholds={
            "min_gap_m": 0.2, "ttc_min_s": 1.5, "max_decel_ms2": 6.5,
            "max_jerk_ms3": 20.0, "mrm_stop_s": 0.1})

    def test_rates_in_range(self):
        self.assertTrue(0.0 <= self.res["open_rate"] <= 1.0)
        self.assertTrue(0.0 <= self.res["closed_rate"] <= 1.0)

    def test_highway_flips_down(self):
        # 高速场景开环全过、闭环全撞——这是本层最重要的发现，不能退化
        d = self.res["by_scenario"]["highway_lead_brake"]
        self.assertEqual(d["n"], d["open"])
        self.assertEqual(0, d["closed"])

    def test_html_has_boundary(self):
        html = sil.render_html(self.res, {"version": "t"})
        for token in ("开环 vs 闭环", "只换被测系统", "不模拟强度"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
