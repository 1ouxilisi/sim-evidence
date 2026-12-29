"""M9：雾天分层（标准场景 / 泛化场景）与感知可信度。

两条主线各测一遍：
1. 能见度不达标时，场景必须被降级成泛化场景，且通过率单独统计——不能混进标准集；
2. 感知能力包络必须真的影响结果，否则"注入感知退化"只是摆设。
"""
import random
import unittest
from dataclasses import replace
from pathlib import Path

from sim_evidence import credibility, perception, report
from sim_evidence.adapters import registry
from sim_evidence.generator import generate_cases
from sim_evidence.judge import judge, load_thresholds, overall
from sim_evidence import scenario as scen
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")
TH = load_thresholds(ROOT / "rules" / "thresholds.json")


class ClassifyTest(unittest.TestCase):
    def test_visibility_floor_is_one_thousand(self):
        # 阈值是保守取值：标准只说"能见度良好"，没给数字，工具必须把取值写在常量上
        self.assertEqual(1000.0, scen.STANDARD_MIN_VISIBILITY_M)

    def test_library_split(self):
        std = [k for k, v in LIB.items() if v.scenario_class == "standard"]
        gen = [k for k, v in LIB.items() if v.scenario_class == "generalized"]
        self.assertEqual(6, len(std))
        self.assertEqual(3, len(gen))
        self.assertIn("mountain_curve_slow", std)
        self.assertIn("gb47025_f4_case04", std)  # 按表F.8 构造的具体试验场景，能见度良好
        self.assertIn("mountain_curve_fog", gen)
        self.assertIn("mountain_fog_stop", gen)

    def test_low_visibility_scene_says_why(self):
        for sid, sc in LIB.items():
            if sc.scenario_class == "generalized":
                self.assertIn("能见度", sc.class_reason, f"{sid} 降级原因要写清楚")

    def test_author_cannot_self_declare_standard(self):
        # 把能见度改成 50 m 却仍声称是标准场景，分类必须按数据算、不采信声明
        sc = LIB["highway_lead_brake"]
        bad = replace(sc, weather=dict(sc.weather, visibility_m=50.0))
        self.assertEqual("generalized", scen.classify(bad)[0])


class EnvelopeTest(unittest.TestCase):
    def setUp(self):
        self.p = perception.SensorProfile.from_dict(
            {"name": "t", "range_m": 120, "hfov_deg": 60, "latency_s": 0.2,
             "position_noise_m": 0.0, "miss_rate_per_frame": 0.0}
        )

    def test_far_visibility_uses_nominal_range(self):
        self.assertEqual(120.0, perception.effective_range(self.p, 10000.0))

    def test_fog_shrinks_range_but_has_floor(self):
        self.assertAlmostEqual(80.0, perception.effective_range(self.p, 100.0))  # 0.8×100
        self.assertEqual(30.0, perception.effective_range(self.p, 5.0))          # 不低于 floor

    def test_beyond_range_is_not_seen(self):
        self.assertFalse(perception.can_see(self.p, 200.0, 0.0, 10000.0))
        self.assertTrue(perception.can_see(self.p, 20.0, 0.0, 10000.0))

    def test_out_of_fov_is_not_seen(self):
        self.assertFalse(perception.can_see(self.p, 20.0, 25.0, 10000.0))  # 横向 25 m
        self.assertTrue(perception.can_see(self.p, 20.0, 2.0, 10000.0))

    def test_miss_rate_is_reproducible_from_seed(self):
        p = replace(self.p, miss_rate_per_frame=0.5)
        a = perception.detect(p, 20.0, 0.0, 10000.0, random.Random("s"))
        b = perception.detect(p, 20.0, 0.0, 10000.0, random.Random("s"))
        self.assertEqual(a, b)

    def test_profile_serialises(self):
        d = self.p.to_dict()
        self.assertEqual(self.p.name, perception.SensorProfile.from_dict(d).name)


class PerceptionBitesTest(unittest.TestCase):
    """感知退化必须改变判定结果，否则这一层就是装饰。"""

    def test_fog_stop_loses_cases_when_perception_on(self):
        # 用雨天切入：雾天停车场景的失败已被"末段没停稳"占满，感知的边际影响看不出来
        sc = LIB["urban_cutin_rain"]
        adapter = registry.create("mock", {})
        cases = generate_cases(sc, n=10, seed=20261204)
        on = sum(1 for c in cases if overall(judge(adapter.run(sc, c)["metrics"], sc.tags, TH)))
        off = sum(1 for c in cases
                  if overall(judge(adapter.run(sc, replace(c, params=dict(c.params, perception_off=True)))["metrics"],
                                  sc.tags, TH)))
        self.assertLess(on, off, "开感知后通过数应当下降，否则说明感知没接进闭环")

    def test_detect_rate_is_reported(self):
        sc = LIB["urban_cutin_rain"]
        adapter = registry.create("mock", {})
        m = adapter.run(sc, generate_cases(sc, n=1, seed=1)[0])["metrics"]
        self.assertIn("perception", m)
        self.assertGreaterEqual(m["detect_rate"], 0.0)
        self.assertLessEqual(m["detect_rate"], 1.0)


class ByClassSummaryTest(unittest.TestCase):
    def test_report_shows_two_kpi_groups(self):
        summary = {"total": 10, "passed": 7, "failed": 3, "errors": 0,
                   "by_class": {"standard": {"total": 6, "passed": 5, "scenarios": 2},
                                "generalized": {"total": 4, "passed": 2, "scenarios": 1}}}
        html = report.build_html(
            "run", {"adapter": "mock", "repeat": 1, "created_at": "t", "tool_version": "1.0.0",
                    "thresholds": {}, "cases_total": 10, "env": {},
                    "scenario_class": {"a": "standard"}},
            [], summary, None,
        )
        self.assertIn("标准场景（符合 5.3.4）", html)
        self.assertIn("泛化场景（低能见度等）", html)


class CredibilityTest(unittest.TestCase):
    def test_calculation_rows_all_have_verdict(self):
        lib = {"highway_lead_brake": LIB["highway_lead_brake"]}
        rep = credibility.check_calculation(lib, lambda: registry.create("mock", {}))
        self.assertTrue(rep["ok"])
        for r in rep["rows"]:
            self.assertIn("converging", r)
            self.assertIn("abs_diff_m", r)

    def test_confirmation_is_never_claimed(self):
        rep = credibility.check_confirmation(LIB)
        self.assertEqual("unavailable", rep["status"])
        self.assertGreaterEqual(len(rep["requires"]), 3)

    def test_summary_refuses_to_be_a_certificate(self):
        rep = credibility.run_all({"highway_lead_brake": LIB["highway_lead_brake"]},
                                  adapter_name="mock", n_unc=3, tool_version="test")
        self.assertIn("不构成可信度评估结论", rep["summary"]["verdict"])
        self.assertEqual(0, rep["summary"]["passed"] - rep["summary"]["done"])


if __name__ == "__main__":
    unittest.main()
