"""M3 后端测试：反应式 NPC（Traffic Manager）与 mock 的曲率几何。

    python -m unittest tests.test_m3_npc -v
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

from sim_evidence.adapters import mock_sim, registry
from sim_evidence.generator import generate_cases
from sim_evidence.scenario import load_scenario

ROOT = Path(__file__).resolve().parent.parent


class StubCarlaMixin:
    @classmethod
    def setUpClass(cls):
        import tests.stub_carla as stub

        cls._orig = sys.modules.get("carla")
        sys.modules["carla"] = stub
        cls.stub = stub

    @classmethod
    def tearDownClass(cls):
        if cls._orig is None:
            sys.modules.pop("carla", None)
        else:
            sys.modules["carla"] = cls._orig


class TestTrafficManager(StubCarlaMixin, unittest.TestCase):
    def test_autopilot_by_default(self):
        adapter = registry.create("carla", {"host": "stub"})
        sc = load_scenario(ROOT / "scenarios" / "urban_follow_autopilot.json")
        case = generate_cases(sc, n=1, seed=2)[0]
        out = adapter.run(sc, case)
        self.assertEqual(adapter.last_npc_mode, "autopilot")
        tm = adapter._client.get_trafficmanager()
        # 跑的时候必须同步；收尾时必须关掉（否则真机上销毁被接管的 actor 会 abort）
        syncs = [v for k, v in tm.calls if k == "sync"]
        self.assertTrue(syncs and syncs[0] is True, "TM 必须切到同步模式，否则与 world.tick 不同步")
        self.assertFalse(tm.sync, "收尾要把 TM 的同步关掉，见 docs/62")
        kinds = [c[0] for c in tm.calls]
        self.assertIn("speed_diff", kinds, "必须按场景车速配置 TM，否则 NPC 会按限速跑飞")
        self.assertIn("auto_lane_change", kinds)
        self.assertIsNotNone(out["metrics"]["min_gap"])

    def test_scripted_mode_skips_tm(self):
        adapter = registry.create("carla", {"host": "stub", "use_tm": False})
        sc = load_scenario(ROOT / "scenarios" / "highway_lead_brake.json")
        case = generate_cases(sc, n=1, seed=2)[0]
        adapter.run(sc, case)
        self.assertEqual(adapter.last_npc_mode, "scripted")
        self.assertEqual(adapter._client.get_trafficmanager().calls, [], "脚本化模式不应碰 TM")

    def test_undeclared_scenario_defaults_to_tm(self):
        adapter = registry.create("carla", {"host": "stub"})
        sc = load_scenario(ROOT / "scenarios" / "mountain_curve_slow.json")
        self.assertNotEqual(sc.road.get("npc_mode"), "autopilot")
        case = generate_cases(sc, n=1, seed=2)[0]
        adapter.run(sc, case)
        # 该场景未声明 autopilot，但默认 use_tm=True，应走 TM
        self.assertEqual(adapter.last_npc_mode, "autopilot")

    def test_tm_failure_falls_back(self):
        adapter = registry.create("carla", {"host": "stub"})
        adapter._client.get_trafficmanager = lambda port=8000: (_ for _ in ()).throw(RuntimeError("no tm"))
        sc = load_scenario(ROOT / "scenarios" / "urban_follow_autopilot.json")
        case = generate_cases(sc, n=1, seed=2)[0]
        adapter.run(sc, case)
        self.assertEqual(adapter.last_npc_mode, "scripted", "TM 不可用时必须诚实回退，不能静默失败")


class TestMockCurvature(unittest.TestCase):
    def setUp(self):
        self.sc = load_scenario(ROOT / "scenarios" / "mountain_curve_slow.json")
        self.case = generate_cases(self.sc, n=1, seed=1)[0]

    def test_frames_carry_pose(self):
        out = mock_sim.run(self.sc, self.case)
        f = out["frames"][0]
        for key in ("ego_x", "ego_y", "ego_yaw"):
            self.assertIn(key, f)

    def test_path_is_arc(self):
        """曲率 0.0083 对应半径约 120 m，路径点到圆心的距离应稳定在这个半径上。"""
        out = mock_sim.run(self.sc, self.case)
        k = self.sc.road["curvature"]
        radius = 1.0 / k
        frames = out["frames"]
        # 起点在原点、初始航向 0，圆心在 (0, R)
        checks = 0
        for f in frames[::20]:
            d = math.hypot(f["ego_x"] - 0.0, f["ego_y"] - radius)
            self.assertAlmostEqual(d, radius, delta=2.0)
            checks += 1
        self.assertGreater(checks, 3)

    def test_yaw_matches_distance(self):
        out = mock_sim.run(self.sc, self.case)
        k = self.sc.road["curvature"]
        f = out["frames"][-1]
        self.assertAlmostEqual(f["ego_yaw"], math.degrees(k * out["metrics"]["distance"]), delta=0.5)

    def test_deterministic_with_curvature(self):
        a = mock_sim.run(self.sc, self.case)["frames"]
        b = mock_sim.run(self.sc, self.case)["frames"]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
