"""M52：今日口径对照组——这份报告能不能重签。"""
import tempfile
import unittest

from sim_evidence import evidence
from sim_evidence import policy as pol

Z = [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
      "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
     {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
      "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
     {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
      "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]

OLD = {"name": "旧", "revision": "0.9", "segments": [{"lo": 0.7, "hi": 3.6, "theta": 0.005}]}
NEW = {"name": "新", "revision": "1.0", "segments":
       [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
        {"lo": 2.1, "hi": 3.0, "theta": 0.02},
        {"lo": 3.0, "hi": 3.6, "theta": 0.05}]}


class ShadowTest(unittest.TestCase):
    def test_counts(self):
        s = pol.shadow(Z, pol.validate(NEW))
        self.assertEqual((s["ok"], s["pending"], s["failed"]), (1, 2, 0))
        self.assertEqual(s["cap"], 3.6)

    def test_old_spec(self):
        s = pol.shadow(Z, pol.validate(OLD))
        self.assertEqual((s["ok"], s["pending"], s["failed"]), (1, 0, 2))


class TimelineShadowTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        pol.register(pol.validate(OLD), reg_dir=self.d, effective="2026-06-01")
        pol.register(pol.validate(NEW), reg_dir=self.d, effective="2026-12-05")
        self.new = pol.load_registered(pol.fingerprint(pol.validate(NEW)), self.d)

    def test_now_attached(self):
        rows = pol.timeline(Z, "2026-11", "2026-11", reg_dir=self.d,
                            today="2026-11-30", shadow_spec=self.new)
        self.assertIn("now", rows[0])
        self.assertEqual(rows[0]["now"]["failed"], 0)

    def test_no_shadow(self):
        rows = pol.timeline(Z, "2026-11", "2026-11", reg_dir=self.d, today="2026-11-30")
        self.assertNotIn("now", rows[0])

    def test_latest(self):
        self.assertEqual(pol.latest(self.d)["revision"], "1.0")

    def test_render_reclaim(self):
        rows = pol.timeline(Z, "2026-11", "2026-11", reg_dir=self.d,
                            today="2026-11-30", shadow_spec=self.new)
        h = pol.render_timeline(rows, "t", "x", [])
        self.assertIn("按今日口径", h)
        self.assertIn("转待定", h)
        self.assertIn("不是自动通过", h)
        self.assertIn(evidence.VERSION, h)

    def test_render_tighten(self):
        """反过来：今日口径更严，应提示会收紧。"""
        rows = pol.timeline(Z, "2026-12", "2026-12", reg_dir=self.d,
                            today="2026-12-10", shadow_spec=pol.validate(OLD))
        h = pol.render_timeline(rows, "t", "x", [])
        self.assertIn("收紧", h)


if __name__ == "__main__":
    unittest.main()
