"""M13：现场预检。

预检的唯一职责是"开跑前把能查的查掉"，所以测试也围绕这个：
查得出问题、查得出结论、文案不能张冠李戴。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sim_evidence import preflight

ROOT = Path(__file__).resolve().parent.parent


class CapacityTest(unittest.TestCase):
    def test_serial_and_wall(self):
        c = preflight.capacity(0.5, 100, hours=8, workers=4)
        self.assertAlmostEqual(50.0, c["serial_s"])
        self.assertAlmostEqual(12.5, c["wall_s"])

    def test_required_workers_for_window(self):
        # 100 条 × 1 s = 100 s 串行；要在 0.005 h（18 s）内跑完 → 至少 6 个 worker
        c = preflight.capacity(1.0, 100, hours=0.005, workers=1)
        self.assertEqual(6, c["required_workers"])

    def test_fits_flag(self):
        self.assertFalse(preflight.capacity(10.0, 1000, hours=1, workers=2)["fits"])
        self.assertTrue(preflight.capacity(0.01, 10, hours=1, workers=2)["fits"])


class MockPreflightTest(unittest.TestCase):
    def setUp(self):
        self.rep = preflight.run_preflight("mock", {}, scenario_root=str(ROOT / "scenarios"),
                                           cases=160, hours=8, workers=4)

    def test_six_checks_and_no_failure(self):
        self.assertEqual(6, len(self.rep["checks"]))
        self.assertEqual(0, self.rep["fails"])
        self.assertIn("可以开跑", self.rep["verdict"])

    def test_smoke_reports_per_case_cost(self):
        cap = self.rep["capacity"]
        self.assertIsNotNone(cap)
        self.assertGreater(cap["per_case_s"], 0)

    def test_scenario_split_is_reported(self):
        detail = next(c for c in self.rep["checks"] if c["id"] == "scenarios")["detail"]
        self.assertIn("标准", detail)
        self.assertIn("泛化", detail)

    def test_scope_warning_present(self):
        scope = next(c for c in self.rep["checks"] if c["id"] == "scope")
        self.assertEqual(preflight.WARN, scope["status"])
        self.assertIn("运动学", scope["detail"])


class SlowMockLabellingTest(unittest.TestCase):
    def test_slowmock_is_still_kinematic(self):
        """回归：slowmock 曾落进 carla 分支，把"真值感知"写成它的能力边界。"""
        rep = preflight.run_preflight("slowmock", {"delay": 0.01}, scenario_root=str(ROOT / "scenarios"),
                                      cases=10, workers=2)
        scope = next(c for c in rep["checks"] if c["id"] == "scope")
        self.assertIn("运动学", scope["detail"])
        self.assertNotIn("真值感知", scope["detail"])


class MissingEngineTest(unittest.TestCase):
    def test_carla_without_package_fails_engine_check(self):
        saved = sys.modules.pop("carla", None)
        try:
            rep = preflight.run_preflight("carla", {}, scenario_root=str(ROOT / "scenarios"))
        finally:
            if saved is not None:
                sys.modules["carla"] = saved
        engine = next(c for c in rep["checks"] if c["id"] == "engine")
        self.assertEqual(preflight.FAIL, engine["status"])
        self.assertGreaterEqual(rep["fails"], 1)
        self.assertIn("先解决不通过项", rep["verdict"])


class RenderTest(unittest.TestCase):
    def test_html_refuses_to_imply_certification(self):
        rep = preflight.run_preflight("mock", {}, scenario_root=str(ROOT / "scenarios"))
        html = preflight.render_html(rep)
        self.assertIn("预检通过不代表结果可信", html)
        self.assertNotIn("{{", html)

    def test_text_is_readable(self):
        rep = preflight.run_preflight("mock", {}, scenario_root=str(ROOT / "scenarios"))
        txt = preflight.render_text(rep)
        self.assertIn("结论：", txt)
        self.assertIn("[通过]", txt)


if __name__ == "__main__":
    unittest.main()
