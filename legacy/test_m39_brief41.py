"""M39：具身验收的客户一页纸（三列指标 + 双口径 + 口径声明）。"""
import json
import unittest
from pathlib import Path

from sim_evidence import structure as st

ROOT = Path(__file__).resolve().parent
ACC = ROOT / "output" / "acceptance" / "acceptance.json"


class BriefBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ACC.exists():
            raise unittest.SkipTest("没有验收结果")
        cls.acc = json.loads(ACC.read_text(encoding="utf-8"))
        cls.b = st.brief_v41(cls.acc, client="测试委托方")

    def test_kpis_three(self):
        self.assertEqual(len(self.b["kpis"]), 3)
        for v, l, s in self.b["kpis"]:
            self.assertTrue(v)
            self.assertTrue(l)

    def test_bands_cover_three(self):
        self.assertEqual(len(self.b["bands"]), 3)
        for lo, hi, w, pts, succ, coll, gr in self.b["bands"]:
            self.assertLess(lo, hi)
            self.assertGreater(pts, 0)

    def test_headline_has_numbers(self):
        import re
        self.assertRegex(self.b["headline"], r"\d+ 局")

    def test_diff_is_reported(self):
        self.assertIn("own_diff", self.b)
        self.assertIn("max_diff", self.b)
        self.assertGreaterEqual(self.b["max_diff"], self.b["own_diff"] - 1e-9)

    def test_html_has_disclaimer_and_bands(self):
        h = st.render_brief_html(self.b, "2026-12-04 19:00")
        self.assertIn("口径声明", h)
        self.assertIn("范围与免责", h)
        self.assertIn("速度带", h)
        self.assertIn("sim-evidence", h)

    def test_no_missing_number_placeholders(self):
        h = st.render_brief_html(self.b, "x")
        self.assertNotIn("None", h)
        self.assertNotIn("nan", h.lower())


class DeliveredBriefTest(unittest.TestCase):
    def test_pdf_and_html(self):
        d = ROOT / "output" / "brief41"
        if not (d / "brief-embodied-v41.pdf").exists():
            self.skipTest("尚未生成")
        self.assertGreater((d / "brief-embodied-v41.pdf").stat().st_size, 10_000)
        self.assertTrue((d / "brief-embodied-v41.html").exists())


if __name__ == "__main__":
    unittest.main()
