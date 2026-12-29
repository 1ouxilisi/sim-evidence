"""参数有效性：登记表、失效检测、报告节。

守的是什么：`friction` 曾经"场景里有、mock 里有效、CARLA 里只算了个数"。
这类错误不会被任何单元测试抓住，因为它不抛异常、结果也"看起来合理"。
所以这里守两件事：
  1. 每个参数都必须登记（漏登记 = 测试失败）
  2. 本适配器下不生效的参数，必须在报告里被点出来
"""
from __future__ import annotations

import unittest

from sim_evidence import param_audit as pa


class RegistryTest(unittest.TestCase):
    def test_all_known_params_registered_in_both_adapters(self):
        # 新增参数忘了登记，敏感性分析就会对着空气做回归
        known = {"friction", "sensor_delay", "ego_speed_ratio", "cutin_time", "cutin_duration"}
        self.assertEqual(known, set(pa.PARAMS))
        for name, spec in pa.PARAMS.items():
            for ad in ("mock", "carla"):
                self.assertIn(ad, spec, f"{name} 缺 {ad} 的登记")
                state, note = spec[ad]
                self.assertIn(state, {pa.EFFECTIVE, pa.PARTIAL, pa.IGNORED})
                self.assertTrue(note.strip(), f"{name}/{ad} 没写它怎么生效")

    def test_unknown_param_is_ignored(self):
        # 未登记一律按不生效处理：宁可少说，不能默认它有用
        self.assertEqual(pa.IGNORED, pa.state_of("nonsense", "carla"))

    def test_rows_follow_adapter(self):
        carla = {r["param"]: r["state"] for r in pa.rows("carla")}
        mock = {r["param"]: r["state"] for r in pa.rows("mock")}
        self.assertEqual(pa.EFFECTIVE, carla["friction"])
        self.assertEqual(pa.EFFECTIVE, carla["sensor_delay"])
        self.assertEqual(pa.EFFECTIVE, mock["friction"])

    def test_ignored_params_only_counts_present_and_ignored(self):
        params = {"friction": 0.85, "sensor_delay": 0.0, "unknown_one": 1.0}
        got = pa.ignored_params(params, "carla")
        self.assertIn("unknown_one", got)
        self.assertNotIn("friction", got)

    def test_ignored_params_handles_none(self):
        self.assertEqual([], pa.ignored_params(None, "carla"))
        self.assertEqual([], pa.ignored_params({}, "mock"))


class CutinDurationTest(unittest.TestCase):
    def test_no_param_is_left_partial(self):
        # "部分生效"是个过渡状态：要么修到真生效，要么承认不生效。
        # 留着一个 partial 参数，等于留着一个没人敢扫的参数。
        for r in pa.rows("carla") + pa.rows("mock"):
            self.assertNotEqual(pa.PARTIAL, r["state"], f"{r['param']} 仍是部分生效")

    def test_known_limit_is_stated_with_table(self):
        # 参数表不能只报喜：横移不经转向这一条必须跟着表一起出现
        h = pa.html("carla")
        self.assertIn("生效 ≠ 物理路径对", h)
        self.assertIn("轮胎侧偏", h)


class HtmlTest(unittest.TestCase):
    def test_table_lists_every_param(self):
        h = pa.html("carla")
        for name in pa.PARAMS:
            self.assertIn(name, h)
        self.assertIn("参数有效性", h)

    def test_warns_when_param_ignored(self):
        h = pa.html("carla", {"totally_new_param": 1.0})
        self.assertIn("不生效", h)

    def test_no_warning_when_all_effective(self):
        h = pa.html("carla", {"friction": 0.85, "sensor_delay": 0.05})
        self.assertNotIn("本次跑批里有", h)


class FrictionMappingTest(unittest.TestCase):
    def test_scale_keeps_direction(self):
        from sim_evidence.adapters.carla_adapter import TIRE_FRICTION_SCALE
        # 0.85 应落在 CARLA 默认 3.5 附近；低附着必须显著更低
        self.assertAlmostEqual(0.85 * TIRE_FRICTION_SCALE, 3.4, places=2)
        self.assertLess(0.55 * TIRE_FRICTION_SCALE, 0.85 * TIRE_FRICTION_SCALE)


class DelayBufferTest(unittest.TestCase):
    def test_delay_frames_defaults_to_zero(self):
        from sim_evidence.adapters.ads_link import AdsLink
        link = AdsLink("127.0.0.1", 1)
        self.assertEqual(0, link.delay_frames)
        self.assertEqual(0, link.stats["delay_frames"])

    def test_negative_delay_clamped(self):
        from sim_evidence.adapters.ads_link import AdsLink
        self.assertEqual(0, AdsLink("127.0.0.1", 1, delay_frames=-5).delay_frames)

    def test_buffer_queue_holds_n_frames(self):
        # 只测缓冲的位移逻辑，不碰 socket
        from sim_evidence.adapters.ads_link import AdsLink
        link = AdsLink("127.0.0.1", 1, delay_frames=2)
        sent = []
        link._send = lambda obj: sent.append(obj)        # type: ignore[assignment]
        link._read_msg = lambda deadline=None: {"accel": 0.0}  # type: ignore[assignment]
        for i in range(5):
            link.ask({"seq": i, "ego": {"v": float(i)}, "targets": []})
        # seq 始终是当前帧（链路不能倒退），只有观测内容滞后：
        # 帧 0 还没有历史，用最早那帧顶着；从帧 1 起固定滞后 2 帧
        self.assertEqual([0, 1, 2, 3, 4], [p["seq"] for p in sent])
        self.assertEqual([0.0, 0.0, 0.0, 1.0, 2.0], [p["ego"]["v"] for p in sent])
        self.assertEqual(4, link.stats["delayed_obs_frames"])


if __name__ == "__main__":
    unittest.main()
