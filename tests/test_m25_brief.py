"""M25：客户版一页纸。

验收标准：**每个数字都能追回 run 目录**，缺的写"未评估"。
一页纸最容易出的问题不是排版，是为了好看而估计——那会把责任带到自己身上。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import brief as bf


def mk(summary):
    d = Path(tempfile.mkdtemp())
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    return d


class ComplianceTest(unittest.TestCase):
    def setUp(self):
        self.sum = {"total": 160, "passed": 100, "failed": 60, "scenarios": 8,
                    "by_scenario": {"a": {"total": 20, "passed": 20}, "b": {"total": 20, "passed": 4}},
                    "by_class": {"standard": {"total": 100, "passed": 70},
                                 "generalized": {"total": 60, "passed": 30}}}
        self.b = bf.build(mk(self.sum), client="X 机构")

    def test_headline_numbers(self):
        self.assertIn("160", self.b["headline"])
        self.assertIn("62.5%", self.b["headline"])

    def test_three_kpis(self):
        self.assertEqual(3, len(self.b["kpis"]))

    def test_worst_scenario_reported(self):
        self.assertTrue(any("b 4/20" in f for f in self.b["findings"]))

    def test_grade_a_with_class(self):
        self.assertEqual("A", self.b["grade"])

    def test_empty_summary_no_crash(self):
        b = bf.build(mk({"total": 0, "passed": 0}))
        self.assertIn("未评估", bf.render_text(b))


class EmbodiedTest(unittest.TestCase):
    def setUp(self):
        self.sum = {"kind": "embodied", "n": 30, "latency_sweep": [{"unsafe_success": 15}],
                    "policies": {
                        "good": {"n": 30, "success": 29, "success_rate": 0.967,
                                 "unsafe_success": 0, "clearance_median": 0.19},
                        "risky": {"n": 30, "success": 26, "success_rate": 0.867,
                                  "unsafe_success": 23, "clearance_median": 0.02}}}
        self.b = bf.build(mk(self.sum))

    def test_headline_picks_biggest_hidden_risk(self):
        # risky 的成功率不低，但安全成功率只有 3/30 —— 头条必须是它
        self.assertIn("risky", self.b["headline"])
        self.assertIn("10.0%", self.b["headline"])

    def test_both_rankings_listed(self):
        txt = " ".join(self.b["findings"])
        self.assertIn("按成功率排", txt)
        self.assertIn("按“成功且全程安全”排", txt)

    def test_safe_rate_uses_subtraction(self):
        # 29/30 与 3/30 必须同时出现，不能只报成功率
        txt = bf.render_text(self.b)
        self.assertIn("29/30", txt)
        self.assertIn("3/30", txt)


class CoexistTest(unittest.TestCase):
    def test_conflict_reports_no_feasible(self):
        d = mk({"kind": "coexist", "rows": [{"cap": 2, "P": False, "E": True, "ped_min_gap": -2.0,
                                             "ee_drift_max": 0.09},
                                            {"cap": 6.5, "P": True, "E": False, "ped_min_gap": 2.2,
                                             "ee_drift_max": 0.31}],
                "conflict": {"is_conflict": True, "feasible_caps": [],
                             "pedestrian_only_caps": [6.5], "embodied_only_caps": [2.0]}})
        b = bf.build(d)
        self.assertIn("真冲突", b["headline"])
        self.assertEqual("无", b["kpis"][0][1])


class RenderTest(unittest.TestCase):
    def test_html_has_boundary_and_single_page(self):
        b = bf.build(mk({"total": 10, "passed": 7}), client="X")
        html = bf.render_html(b, "2026-12-04 17:00")
        for token in ("不构成合规结论", "未评估", "Clopper-Pearson", "@page"):
            self.assertIn(token, html)

    def test_missing_summary_raises(self):
        with self.assertRaises(FileNotFoundError):
            bf.build(Path(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
