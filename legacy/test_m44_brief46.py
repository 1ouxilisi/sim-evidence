"""M44：分区一页纸——能签到哪里、哪里已经超、超多少。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import zone as zn

ROOT = Path(__file__).resolve().parent


def make_zone(theta=0.005):
    return {"theta": theta, "arm": "p", "knee": 2.1, "n_per_point": 300,
            "zones": [
                {"lo": 0.7, "hi": 2.1, "label": "a", "k": 1, "n": 4200, "pm": 0.238,
                 "ci_lo": 0.00001, "ci_hi": 0.00113, "status": "certified",
                 "need_n": None, "gap": None},
                {"lo": 2.1, "hi": 3.0, "label": "b", "k": 42, "n": 2700, "pm": 15.56,
                 "ci_lo": 0.01185, "ci_hi": 0.02007, "status": "failed",
                 "need_n": None, "gap": None},
                {"lo": 3.0, "hi": 3.6, "label": "c", "k": 77, "n": 2100, "pm": 36.67,
                 "ci_lo": 0.03017, "ci_hi": 0.04415, "status": "failed",
                 "need_n": None, "gap": None}],
            "theta_sens": [
                {"theta": 0.005, "zones": [{"lo": 0.7, "hi": 2.1, "status": "certified", "need": None},
                                           {"lo": 2.1, "hi": 3.0, "status": "failed", "need": None},
                                           {"lo": 3.0, "hi": 3.6, "status": "failed", "need": None}]},
                {"theta": 0.05, "zones": [{"lo": 0.7, "hi": 2.1, "status": "certified", "need": None},
                                          {"lo": 2.1, "hi": 3.0, "status": "certified", "need": None},
                                          {"lo": 3.0, "hi": 3.6, "status": "certified", "need": None}]}],
            "verdict": {"state": "fail", "why": "x"}}


class BriefTest(unittest.TestCase):
    def setUp(self):
        self.b = zn.brief_v46(make_zone(), client="测试方")

    def test_three_kpis(self):
        self.assertEqual(len(self.b["kpis"]), 3)
        self.assertEqual(self.b["kpis"][0][0], "2.1 m/s")

    def test_headline_both_sides(self):
        h = self.b["headline"]
        self.assertIn("0.7~2.1", h)
        self.assertIn("已超阈值", h)

    def test_findings_cover_bad_zone(self):
        txt = " ".join(self.b["findings"])
        self.assertIn("不合格", txt)
        self.assertIn("加样本", txt)

    def test_theta_sensitivity_mentioned(self):
        txt = " ".join(self.b["findings"])
        self.assertIn("θ", txt)

    def test_html_structure(self):
        h = zn.render_brief_v46_html(self.b, "2026-12-04 20:00")
        for key in ("口径声明", "按速度分区", "建议下一步", "sim-evidence", "4.6.0"):
            self.assertIn(key, h)
        self.assertNotIn("None", h)
        self.assertNotIn("nan", h.lower())

    def test_html_has_theta_rows(self):
        h = zn.render_brief_v46_html(self.b, "x")
        self.assertIn("5.0%", h)
        self.assertIn("0.5%", h)


class DeliveredTest(unittest.TestCase):
    def test_pdf_and_png(self):
        d = ROOT / "output" / "brief46"
        if not (d / "brief-zone-v46.pdf").exists():
            self.skipTest("尚未生成")
        self.assertGreater((d / "brief-zone-v46.pdf").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
