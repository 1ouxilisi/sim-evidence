"""M17：可靠性样本量。

“跑了 160 条”不是结论，“160 条能支撑多强的结论”才是。
这一层的测试要钉死三件事：区间算得对、所需条数算得对、证不到的时候敢说证不到。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import reliability as rl


class IntervalTest(unittest.TestCase):
    def test_known_value(self):
        lo, hi = rl.clopper_pearson(100, 160, 0.95)
        self.assertAlmostEqual(0.5451, lo, places=3)
        self.assertAlmostEqual(0.7002, hi, places=3)

    def test_all_pass_has_zero_bias_upper(self):
        lo, hi = rl.clopper_pearson(20, 20, 0.95)
        self.assertAlmostEqual(0.8316, lo, places=3)
        self.assertEqual(1.0, hi)

    def test_all_fail_has_zero_bias_lower(self):
        lo, hi = rl.clopper_pearson(0, 20, 0.95)
        self.assertEqual(0.0, lo)
        self.assertAlmostEqual(0.1684, hi, places=3)

    def test_single_sided_is_lower(self):
        two = rl.clopper_pearson(20, 20, 0.95, 2)[0]
        one = rl.clopper_pearson(20, 20, 0.95, 1)[0]
        self.assertGreater(one, two)

    def test_wilson_agrees_with_exact(self):
        lo1, hi1 = rl.clopper_pearson(100, 160, 0.95)
        lo2, hi2 = rl.wilson(100, 160, 0.95)
        self.assertLess(abs(lo1 - lo2), 0.01)
        self.assertLess(abs(hi1 - hi2), 0.01)

    def test_wilson_never_exceeds_range(self):
        for k, n in ((0, 5), (5, 5), (1, 3)):
            lo, hi = rl.wilson(k, n, 0.95)
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)


class RequiredNTest(unittest.TestCase):
    def test_zero_failure_target_99_two_sided(self):
        self.assertEqual(368, rl.required_n(0.99, 0.95)["n"])

    def test_zero_failure_target_99_one_sided(self):
        self.assertEqual(299, rl.required_n(0.99, 0.95, sided=1)["n"])

    def test_zero_failure_target_95(self):
        self.assertEqual(72, rl.required_n(0.95, 0.95)["n"])

    def test_smaller_target_needs_fewer(self):
        self.assertLess(rl.required_n(0.90, 0.95)["n"], rl.required_n(0.99, 0.95)["n"])

    def test_impossible_case_is_stated(self):
        r = rl.required_n(0.99, 0.95, failure_rate=0.375)
        self.assertFalse(r["possible"])
        self.assertIsNone(r["n"])

    def test_observed_rate_scales_up(self):
        r = rl.required_n(0.99, 0.95, failure_rate=0.01)
        self.assertTrue(r["possible"])
        self.assertGreater(r["n"], 368)


class CompareTest(unittest.TestCase):
    def test_clear_difference_is_significant(self):
        c = rl.compare_two(70, 100, 30, 60)
        self.assertTrue(c["significant"])
        self.assertAlmostEqual(0.2, c["diff"], places=3)

    def test_small_difference_is_not(self):
        c = rl.compare_two(10, 20, 9, 20)
        self.assertFalse(c["significant"])


class AssessTest(unittest.TestCase):
    def _run(self, rows):
        d = Path(tempfile.mkdtemp())
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        return d

    def test_assess_reports_shortfall(self):
        # 全过才谈得上“还差多少条”；有一条失败、失败率就已超过 1%
        rows = [{"case_id": f"a{i}", "scenario_id": "s1", "passed": True} for i in range(20)]
        rep = rl.assess(self._run(rows), target=0.99)
        self.assertEqual(20, rep["overall"]["n"])
        self.assertTrue(rep["overall"]["possible"])
        self.assertGreater(rep["overall"]["shortfall"], 0)

    def test_high_failure_rate_marks_impossible(self):
        rows = [{"case_id": f"a{i}", "scenario_id": "s1", "passed": i == 0} for i in range(20)]
        rep = rl.assess(self._run(rows), target=0.99)
        self.assertFalse(rep["overall"]["possible"])
        self.assertIn("再多跑也证不到", rep["verdict"])

    def test_compare_split_by_class(self):
        rows = ([{"case_id": f"s{i}", "scenario_id": "std", "passed": True} for i in range(30)] +
                [{"case_id": f"g{i}", "scenario_id": "gen", "passed": i < 10} for i in range(30)])
        rep = rl.assess(self._run(rows), class_of={"std": "standard", "gen": "generalized"})
        self.assertTrue(rep["compare"]["available"])
        self.assertEqual(30, rep["compare"]["n1"])

    def test_larger_sample_narrows_interval(self):
        cur = rl.curve_width(0.625, 0.95)
        widths = [c["width"] for c in cur]
        self.assertEqual(sorted(widths, reverse=True), widths)

    def test_html_renders(self):
        rows = [{"case_id": f"a{i}", "scenario_id": "s1", "passed": i < 15} for i in range(20)]
        rep = rl.assess(self._run(rows))
        html = rl.render_html(rep)
        for token in ("跑够了吗", "95% 置信下界", "逐场景"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
