"""M51：口径沿革——按月回放、未生效版本预告。"""
import tempfile
import unittest
from pathlib import Path

from sim_evidence import evidence
from sim_evidence import policy as pol

Z = [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
      "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
     {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
      "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
     {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
      "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]

OLD = {"name": "旧口径", "revision": "0.9", "segments": [{"lo": 0.7, "hi": 3.6, "theta": 0.005}]}
NEW = {"name": "新口径", "revision": "1.0", "segments":
       [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
        {"lo": 2.1, "hi": 3.0, "theta": 0.02},
        {"lo": 3.0, "hi": 3.6, "theta": 0.05}]}


class MonthTest(unittest.TestCase):
    def test_ends(self):
        self.assertEqual(pol.month_ends("2026-06", "2026-08"),
                         ["2026-06-30", "2026-07-31", "2026-08-31"])

    def test_clamp_today(self):
        self.assertEqual(pol.month_ends("2026-06", "2026-06", today="2026-06-10"),
                         ["2026-06-10"])

    def test_cross_year(self):
        self.assertEqual(pol.month_ends("2025-12", "2026-01"),
                         ["2025-12-31", "2026-01-31"])


class TimelineTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        pol.register(pol.validate(OLD), reg_dir=self.d, effective="2026-06-01")
        pol.register(pol.validate(NEW), reg_dir=self.d, effective="2026-12-05")

    def test_rows(self):
        rows = pol.timeline(Z, "2026-11", "2026-12", reg_dir=self.d, today="2026-12-10")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["revision"], "0.9")
        self.assertEqual(rows[1]["revision"], "1.0")

    def test_switch_flips(self):
        rows = pol.timeline(Z, "2026-11", "2026-12", reg_dir=self.d, today="2026-12-10")
        self.assertEqual(rows[0]["failed"], 2)
        self.assertEqual(rows[1]["failed"], 0)
        self.assertEqual(rows[1]["pending"], 2)
        self.assertEqual(rows[1]["cap"], 3.6)

    def test_before_any_effective(self):
        rows = pol.timeline(Z, "2026-01", "2026-01", reg_dir=self.d, today="2026-06-30")
        self.assertFalse(rows[0]["known"])

    def test_upcoming(self):
        up = pol.upcoming(Z, reg_dir=self.d, today="2026-12-04")
        self.assertEqual(len(up), 1)
        self.assertEqual(up[0]["revision"], "1.0")
        self.assertEqual(up[0]["cap"], 3.6)

    def test_upcoming_empty_after_effective(self):
        self.assertEqual(pol.upcoming(Z, reg_dir=self.d, today="2026-12-10"), [])


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        pol.register(pol.validate(OLD), reg_dir=self.d, effective="2026-06-01")
        pol.register(pol.validate(NEW), reg_dir=self.d, effective="2026-12-05")
        self.rows = pol.timeline(Z, "2026-11", "2026-12", reg_dir=self.d,
                                 today="2026-12-10")
        self.up = pol.upcoming(Z, reg_dir=self.d, today="2026-12-04")

    def test_html(self):
        h = pol.render_timeline(self.rows, "t", "x", self.up)
        self.assertIn("口径沿革", h)
        self.assertIn("待生效", h)
        self.assertIn("3.6", h)
        self.assertIn(evidence.VERSION, h)
        self.assertNotIn("None", h)

    def test_html_without_upcoming(self):
        h = pol.render_timeline(self.rows, "t", "x", [])
        self.assertNotIn("待生效", h)

    def test_unknown_month_rendered(self):
        rows = pol.timeline(Z, "2026-01", "2026-01", reg_dir=self.d, today="2026-06-30")
        h = pol.render_timeline(rows, "t", "x", [])
        self.assertIn("未登记口径", h)


if __name__ == "__main__":
    unittest.main()
