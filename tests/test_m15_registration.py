"""M15：轨迹配准。

这一步存在的唯一理由：同一条场景，两个引擎的出生点不会分毫不差。
横向半米、航向一度，都能被读成“模型差半米”。但如果配准本身不设限，
它会把真实的模型偏差也一起吸收掉——那比不做更糟。

所以测试的重心不在“能不能对齐”，而在**哪些差异应该被当作位姿、哪些必须留给人看**。
"""
from __future__ import annotations

import unittest
from pathlib import Path

from sim_evidence import registration as reg
from sim_evidence.adapters import registry
from sim_evidence.generator import generate_cases
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")


def frames_of(scenario_id, **opts):
    sc = LIB[scenario_id]
    case = generate_cases(sc, n=1, seed=20261204)[0]
    return registry.create("mock", opts).run(sc, case)["frames"]


class AvailabilityTest(unittest.TestCase):
    def test_missing_world_coords_is_reported_not_guessed(self):
        fr = [{"t": i * 0.1, "ego_s": i, "ego_v": 10.0} for i in range(10)]
        self.assertFalse(reg.available(fr))
        out = reg.register_pair(fr, fr)
        self.assertFalse(out["available"])
        self.assertIn("世界坐标", out["reason"])


class EstimateTest(unittest.TestCase):
    def test_rigid_pose_is_recovered_exactly(self):
        for sid in ("highway_lead_brake", "mountain_curve_slow"):
            a = frames_of(sid)
            b = frames_of(sid, pose_yaw=1.0, pose_dx=0.5, pose_dy=-0.3)
            tr = reg.estimate(a, b)
            self.assertAlmostEqual(1.0, tr["yaw_deg"], places=2, msg=sid)
            self.assertAlmostEqual(0.583, tr["shift_m"], places=2, msg=sid)

    def test_after_alignment_residual_vanishes(self):
        a = frames_of("mountain_curve_slow")
        b = frames_of("mountain_curve_slow", pose_yaw=0.8, pose_dx=-0.4, pose_dy=0.2)
        tr = reg.estimate(a, b)
        r = reg.residual(a, reg.apply(b, tr))
        self.assertLess(r["rmse"], 0.01)

    def test_pure_lateral_shift_lands_in_lateral_column(self):
        a = frames_of("urban_follow_autopilot")
        # 沿 A 的法向平移 0.5 m：用 90° 旋转 + 平移构造，等于横向偏 0.5 m
        b = [dict(f) for f in a]
        import math
        for f in b:
            if f.get("ego_yaw") is None:
                continue
            yaw = math.radians(f["ego_yaw"])
            f["ego_x"] = round(f["ego_x"] - math.sin(yaw) * 0.5, 4)
            f["ego_y"] = round(f["ego_y"] + math.cos(yaw) * 0.5, 4)
        r = reg.residual(a, b)
        self.assertAlmostEqual(0.5, abs(r["lateral"]["mean"]), places=2)
        self.assertLess(abs(r["longitudinal"]["mean"]), 0.02)


class GridTest(unittest.TestCase):
    def test_different_step_sizes_are_put_on_one_grid(self):
        a = frames_of("urban_cutin_dry")
        b = frames_of("urban_cutin_dry", dt=0.025)
        ga, gb, dt = reg.on_common_grid(a, b)
        self.assertEqual(len(ga), len(gb))
        self.assertAlmostEqual(0.05, dt)

    def test_index_pairing_would_have_invented_metres(self):
        """回归：按帧序号硬配 dt 0.025 的轨迹，会得出几十米假偏差（实测 27 m）。"""
        sc = LIB["urban_cutin_dry"]
        case = generate_cases(sc, n=1, seed=20261204)[0]
        a = registry.create("mock", {}).run(sc, case)["frames"]
        b = registry.create("mock", {"dt": 0.025}).run(sc, case)["frames"]
        naive = reg.residual(a, b)
        self.assertGreater(naive["rmse"], 5.0)          # 假偏差
        rep = reg.register_pair(a, b)
        self.assertLess(rep["resid_anchor"]["rmse"], 0.5)  # 时间先对齐后是真实差异


class DisciplineTest(unittest.TestCase):
    def test_fit_mode_absorbs_real_divergence(self):
        """fit 一定比 anchor 好看——所以它只能当诊断，不能当判据。"""
        a = frames_of("mountain_curve_slow")
        b = frames_of("mountain_curve_slow", dt=0.025, pose_yaw=1.0, pose_dx=0.5, pose_dy=-0.3)
        rep = reg.register_pair(a, b)
        self.assertLessEqual(rep["resid_fit"]["rmse"], rep["resid_anchor"]["rmse"])
        self.assertIsNotNone(rep["pose_share"])

    def test_big_spawn_error_is_flagged_not_silently_fixed(self):
        a = frames_of("urban_cutin_dry")
        b = frames_of("urban_cutin_dry", pose_yaw=12.0, pose_dx=4.0)
        rep = reg.register_pair(a, b)
        self.assertTrue(any("起点位姿差过大" in n for n in rep["notes"]))

    def test_straight_road_gets_identifiability_caveat(self):
        a = frames_of("urban_cutin_dry")
        b = frames_of("urban_cutin_dry", pose_yaw=1.0)
        rep = reg.register_pair(a, b)
        self.assertTrue(any("不可辨识" in c for c in rep["caveats"]))

    def test_curve_road_has_no_straight_caveat(self):
        a = frames_of("mountain_curve_slow")
        b = frames_of("mountain_curve_slow", pose_yaw=1.0)
        rep = reg.register_pair(a, b)
        self.assertFalse(any("不可辨识" in c for c in rep["caveats"]))

    def test_late_growth_is_flagged(self):
        a = frames_of("highway_lead_brake")
        b = frames_of("highway_lead_brake", dt=0.025)
        rep = reg.register_pair(a, b)
        self.assertIn("early", rep["resid_anchor"]["by_third"])


class ReportTest(unittest.TestCase):
    def test_summary_and_html(self):
        reps = []
        for sid in ("urban_cutin_dry", "mountain_curve_slow"):
            r = reg.register_pair(frames_of(sid), frames_of(sid, pose_yaw=1.0, pose_dx=0.4))
            r["scenario_id"] = sid
            reps.append(r)
        s = reg.summarize(reps)
        self.assertEqual(2, s["count"])
        self.assertLess(s["rmse_median"], 0.05)
        html = reg.render_html(reps, {"version": "test", "anchor_frames": 3, "a": "mock", "b": "mock"})
        for token in ("轨迹配准", "起点对齐后残差中位", "位姿解释力"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
