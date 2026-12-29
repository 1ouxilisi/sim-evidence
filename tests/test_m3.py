"""M3 专项测试：弯道上的路线投影。

这一组测试的价值在于"能不能抓住回退"：
如果把摆位改回直线偏移，`test_pose_follows_arc` 与 `test_relative_uses_route_distance`
会立刻失败，而不是等到实车联调时才发现指标全错。
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

from sim_evidence.adapters import road
from sim_evidence.generator import generate_cases
from sim_evidence.scenario import load_scenario

ROOT = Path(__file__).resolve().parent.parent
R = 120.0  # stub 圆弧半径，与 tests/stub_carla.py 保持一致


class TestRoadProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tests.stub_carla as stub

        cls._orig = sys.modules.get("carla")
        sys.modules["carla"] = stub
        cls.stub = stub
        cls.map = stub.Map()

    @classmethod
    def tearDownClass(cls):
        if cls._orig is None:
            sys.modules.pop("carla", None)
        else:
            sys.modules["carla"] = cls._orig

    def base(self):
        return road.project(self.map, self.map.get_spawn_points()[0].location)

    def test_pose_follows_arc(self):
        """沿路 60 米后，位置必须仍在半径 120 米的弧上——直线偏移会跑到 180 米外。"""
        tf = road.pose(self.map, self.base(), 60.0, 0)
        r = math.hypot(tf.location.x, tf.location.y)
        self.assertAlmostEqual(r, R, delta=1.0)

    def test_pose_heading_turns(self):
        """yaw 必须跟着弯道转，转过的角度约等于 s / R。"""
        tf0 = self.base().transform
        tf1 = road.pose(self.map, self.base(), 60.0, 0)
        dyaw = (tf1.rotation.yaw - tf0.rotation.yaw) % 360
        self.assertAlmostEqual(dyaw, math.degrees(60.0 / R), delta=1.0)

    def test_small_steps_stay_on_arc(self):
        """分段前进（chunk=25）与一次前进结果一致，不能因分段产生累积误差。"""
        a = road.advance(self.base(), 120.0, chunk=25.0)
        b = road.advance(self.base(), 120.0, chunk=120.0)
        self.assertAlmostEqual(a.s, b.s, delta=0.5)

    def test_shift_lane_is_lateral(self):
        """切到左车道后，横向偏移应约为 3.5 米，纵向里程不变。"""
        wp = road.shift_lane(self.base(), 1)
        self.assertAlmostEqual(wp.s, self.base().s, delta=0.5)
        p0 = road.pose(self.map, self.base(), 30.0, 0)
        p1 = road.pose(self.map, self.base(), 30.0, 1)
        lon, lat = road.relative(self.map, p0.location, p1.location)
        self.assertAlmostEqual(lon, 0.0, delta=1.0)
        self.assertAlmostEqual(lat, 3.5, delta=1.0)

    def test_relative_uses_route_distance(self):
        """弯道上 60 米外的车，纵向距离必须是 60 而不是直线弦长。"""
        ego = road.pose(self.map, self.base(), 0.0, 0)
        lead = road.pose(self.map, self.base(), 60.0, 0)
        lon, lat = road.relative(self.map, ego.location, lead.location)
        self.assertAlmostEqual(lon, 60.0, delta=1.0, msg="纵向距离必须按路线 s 计算")
        self.assertAlmostEqual(lat, 0.0, delta=1.0)


class TestCurveScenario(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tests.stub_carla as stub

        cls._orig = sys.modules.get("carla")
        sys.modules["carla"] = stub

    @classmethod
    def tearDownClass(cls):
        if cls._orig is None:
            sys.modules.pop("carla", None)
        else:
            sys.modules["carla"] = cls._orig

    def test_adapter_places_and_runs_on_curve(self):
        from sim_evidence.adapters import registry

        adapter = registry.create("carla", {"host": "stub"})
        sc = load_scenario(ROOT / "scenarios" / "mountain_curve_slow.json")
        case = generate_cases(sc, n=1, seed=11)[0]
        out = adapter.run(sc, case)
        m = out["metrics"]
        self.assertEqual(m["engine"], "carla")
        self.assertIsNotNone(m["min_gap"], "弯道场景必须能算出车距，说明前车被判在本车道")
        self.assertLess(m["min_gap"], 60.0, "自车应逐渐接近慢车，而不是始终把前车当作 60 米外")
        self.assertFalse(m["collision"], "默认参数下不应发生碰撞")

    def test_lead_is_recognized_in_lane(self):
        """反证：若用直线投影，60 米外的弯道前车会落到本车道判定之外。"""
        import tests.stub_carla as stub

        map_ = stub.Map()
        ego = road.pose(map_, road.project(map_, map_.get_spawn_points()[0].location), 0.0, 0)
        lead = road.pose(map_, road.project(map_, map_.get_spawn_points()[0].location), 60.0, 0)
        # 直线投影（旧实现）：沿自车朝向做点积
        fwd = ego.get_forward_vector()
        right = ego.get_right_vector()
        d = lead.location - ego.location
        lon_flat = d.x * fwd.x + d.y * fwd.y
        lat_flat = -(d.x * right.x + d.y * right.y)
        self.assertGreater(abs(lat_flat), 1.8, "直线投影在弯道上横向偏移超过车道宽，必然误判")
        lon_route, lat_route = road.relative(map_, ego.location, lead.location)
        self.assertAlmostEqual(lon_route, 60.0, delta=1.0)
        self.assertAlmostEqual(lat_route, 0.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
