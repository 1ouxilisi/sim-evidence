"""M12：CARLA 适配层的故障路径。

这一层不是在验证"CARLA 能不能跑"——没有真机，谁都不能声称验证过。
它验证的是**出问题时会不会留烂摊子**：actor 有没有销毁、世界设置有没有还原、
地图加载失败有没有退路、连不上时给的错误够不够清楚。

客户现场最贵的不是"跑不起来"，是"跑一半崩了，场景里留着 8 辆车，下一次跑全乱"。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sim_evidence.adapters import registry
from sim_evidence.adapters.carla_adapter import CarlaUnavailable
from sim_evidence.generator import generate_cases
from sim_evidence.scenario import load_scenario

ROOT = Path(__file__).resolve().parent.parent


class StubMixin:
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

    def make(self, **opts):
        return registry.create("carla", {"host": "stub", **opts})

    def scenario(self, name="urban_follow_autopilot"):
        return load_scenario(ROOT / "scenarios" / f"{name}.json")


class CleanupTest(StubMixin, unittest.TestCase):
    def test_actors_destroyed_on_success(self):
        sc = self.scenario()
        case = generate_cases(sc, n=1, seed=2)[0]
        a = self.make()
        a.run(sc, case)
        world = a._world
        self.assertEqual([], [x for x in world.get_actors() if not getattr(x, "destroyed", False)],
                         "跑完必须把自车与 NPC 都销毁，否则下一次跑会撞上残留 actor")

    def test_actors_destroyed_when_tick_raises(self):
        sc = self.scenario()
        case = generate_cases(sc, n=1, seed=2)[0]
        a = self.make()
        world = a._ensure_world("Town05")
        calls = {"n": 0}
        orig_tick = world.tick

        def boom(seconds=None):
            calls["n"] += 1
            if calls["n"] >= 3:
                raise RuntimeError("simulated tick timeout")
            return orig_tick(seconds)

        world.tick = boom
        with self.assertRaises(RuntimeError):
            a.run(sc, case)
        self.assertEqual([], [x for x in world.get_actors() if not getattr(x, "destroyed", False)])

    def test_settings_restored_when_tick_raises(self):
        sc = self.scenario()
        case = generate_cases(sc, n=1, seed=2)[0]
        a = self.make()
        world = a._ensure_world("Town05")
        before = (world.get_settings().synchronous_mode, world.get_settings().fixed_delta_seconds)
        calls = {"n": 0}
        orig_tick = world.tick

        def boom(seconds=None):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise RuntimeError("simulated tick timeout")
            return orig_tick(seconds)

        world.tick = boom
        with self.assertRaises(RuntimeError):
            a.run(sc, case)
        after = (world.get_settings().synchronous_mode, world.get_settings().fixed_delta_seconds)
        self.assertEqual(before, after, "异常退出后必须还原同步模式与步长，否则污染后续用例")


class MapFallbackTest(StubMixin, unittest.TestCase):
    def test_load_world_failure_falls_back_to_current_world(self):
        sc = self.scenario()
        case = generate_cases(sc, n=1, seed=2)[0]
        a = self.make()
        client = a._client
        orig = client.load_world

        def boom(name):
            raise RuntimeError("map not installed on this build")

        client.load_world = boom
        try:
            out = a.run(sc, case)
        finally:
            client.load_world = orig
        self.assertIn("metrics", out)
        self.assertFalse(out["metrics"]["collision"], "回退到当前世界后仍应跑完，不该直接失败")

    def test_no_spawn_point_is_a_clear_error(self):
        sc = self.scenario()
        case = generate_cases(sc, n=1, seed=2)[0]
        a = self.make()
        world = a._ensure_world("Town05")
        world.get_map().get_spawn_points = lambda: []

        with self.assertRaises(RuntimeError) as ctx:
            a.run(sc, case)
        self.assertIn("出生点", str(ctx.exception))


class ConnectionTest(unittest.TestCase):
    def test_missing_carla_package_says_what_to_do(self):
        """没装 carla 模块时，报错必须告诉人装什么，而不是 ModuleNotFoundError 抛到脸上。"""
        saved = sys.modules.pop("carla", None)
        try:
            with self.assertRaises(CarlaUnavailable) as ctx:
                registry.create("carla", {})
            msg = str(ctx.exception)
            self.assertIn("carla", msg.lower())
            self.assertTrue(any(k in msg for k in ("pip", "安装", "install")), msg)
        finally:
            if saved is not None:
                sys.modules["carla"] = saved


if __name__ == "__main__":
    unittest.main()
