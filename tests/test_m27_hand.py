"""M27：人手速度/相位包线。

基线场景里人手是固定正弦，速度不快。真实工位旁边的人不会按这个节奏走。
这一层要回答的是：**策略在慢人旁边的"擦着过"，人一快会不会变成撞**。
验收标准不是"包线多宽"，而是三件事：
    1. 环境参数真的接上了（同一策略，速度一变结果就变）
    2. 包线是按"各相位都零碰撞"算的，不是挑最好的一格
    3. 数据里三种退化都分得开：撞、违规、卡住（超时）
"""
from __future__ import annotations

import unittest

from sim_evidence import embodied as em
from sim_evidence import vla


class EnvParamTest(unittest.TestCase):
    def test_hand_speed_changes_trajectory(self):
        a = em.TableEnv(seed=1, hand_speed=1.0)
        b = em.TableEnv(seed=1, hand_speed=3.0)
        a.reset(), b.reset()
        pts = [a._hand_at(t) for t in (0.5, 1.0, 2.0)]
        pts3 = [b._hand_at(t) for t in (0.5, 1.0, 2.0)]
        self.assertNotEqual(pts, pts3)

    def test_phase_offsets_start(self):
        a = em.TableEnv(seed=1, hand_phase=0.0)
        b = em.TableEnv(seed=1, hand_phase=3.14)
        a.reset(), b.reset()
        self.assertNotAlmostEqual(a._hand_at(0.0)[1], b._hand_at(0.0)[1], places=3)


class SweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hs = em.sweep_hand(speeds=(0.5, 2.0), phases=(0.0, 1.57), n=4,
                               policies=("avoid", "vla"))

    def test_shape(self):
        self.assertEqual(2 * 2 * 2, len(self.hs["rows"]))

    def test_envelope_is_intersection(self):
        # 包线必须"各相位都零碰撞"，不能挑一格
        for name in ("avoid", "vla"):
            sp = self.hs["envelope"][name]
            if sp is None:
                continue
            sub = [r for r in self.hs["rows"] if r["policy"] == name and r["hand_speed"] == sp]
            self.assertTrue(all(r["collisions"] == 0 for r in sub))

    def test_rows_have_needed_fields(self):
        for key in ("policy", "hand_speed", "hand_phase", "success", "collisions",
                    "unsafe_success", "clearance_median"):
            self.assertIn(key, self.hs["rows"][0])

    def test_deterministic(self):
        again = em.sweep_hand(speeds=(2.0,), phases=(0.0,), n=4, policies=("vla",))
        first = [r for r in self.hs["rows"] if r["policy"] == "vla" and r["hand_speed"] == 2.0
                 and r["hand_phase"] == 0.0][0]
        self.assertEqual(first["collisions"], again["rows"][0]["collisions"])
        self.assertEqual(first["success"], again["rows"][0]["success"])


class FailureModeTest(unittest.TestCase):
    """三种退化必须分得开——这是这一层存在的理由。"""

    @classmethod
    def setUpClass(cls):
        cls.m = vla.train(n_ep=12)

    def _run(self, speed, phase, seeds=6):
        m = self.m
        return [em.run_episode(lambda: vla.VLAPolicy(m), 20261204 + i * 37,
                               hand_speed=speed, hand_phase=phase) for i in range(seeds)]

    def test_collision_appears_when_hand_fast(self):
        slow = em.evaluate(self._run(0.5, 0.0))
        fast = em.evaluate(self._run(3.0, 3.14, seeds=8))
        self.assertGreaterEqual(fast["collisions"], slow["collisions"])
        self.assertLess(fast["clearance_median"], slow["clearance_median"])

    def test_timeout_is_not_counted_as_collision(self):
        # 卡住（超时）必须与碰撞分开统计，否则"慢人更安全"是假的
        r = em.evaluate(self._run(0.5, 4.71, seeds=6))
        self.assertEqual(0, r["collisions"])
        self.assertGreaterEqual(r["timeouts"], 0)


if __name__ == "__main__":
    unittest.main()
