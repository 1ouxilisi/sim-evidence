"""M48：实测单局耗时 + 口径包版本化。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import policy as pol
from sim_evidence import zone as zn

SPEC = {"name": "T", "client": "C", "revision": "1.0", "margin": "0.05 m",
        "segments": [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
                     {"lo": 2.1, "hi": 3.0, "theta": 0.02},
                     {"lo": 3.0, "hi": 3.6, "theta": 0.05}],
        "forbidden": [], "source": ""}

Z = {"theta": 0.005, "arm": "x", "knee": 2.1, "n_per_point": 300,
     "perf": {"runs": 18000, "elapsed_s": 16.0, "sec_per_run": 0.000889},
     "zones": [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
                "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
               {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
                "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
               {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
                "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]}


class DurationTest(unittest.TestCase):
    def test_ms(self):
        self.assertEqual(pol.human_duration(0.639), "639 毫秒")

    def test_seconds(self):
        self.assertEqual(pol.human_duration(12.34), "12.3 秒")

    def test_minutes(self):
        self.assertEqual(pol.human_duration(120), "2.0 分钟")

    def test_hours(self):
        self.assertIn("机时", pol.human_duration(7200))

    def test_days(self):
        self.assertIn("天", pol.human_duration(86400 * 3))

    def test_zero(self):
        self.assertEqual(pol.human_duration(0), "0 毫秒")


class MeasuredTest(unittest.TestCase):
    def test_reads_perf(self):
        self.assertAlmostEqual(pol.measured_sec_per_run(Z), 0.000889)

    def test_missing(self):
        self.assertIsNone(pol.measured_sec_per_run({"theta": 0.005}))

    def test_empty_perf(self):
        self.assertIsNone(pol.measured_sec_per_run({"perf": {}}))


class BriefMeasuredTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)

    def test_uses_measured(self):
        b = zn.brief_v49(Z, self.s, sec_per_run=30)
        self.assertTrue(b["rate_measured"])
        self.assertEqual(b["kpis"][3][0], "639 毫秒")
        self.assertIn("0.89 ms", b["kpis"][3][1])

    def test_falls_back_to_param(self):
        z = {k: v for k, v in Z.items() if k != "perf"}
        b = zn.brief_v49(z, self.s, sec_per_run=30)
        self.assertFalse(b["rate_measured"])
        self.assertEqual(b["kpis"][3][0], "6.0 机时")

    def test_headline_uses_duration(self):
        b = zn.brief_v49(Z, self.s)
        self.assertIn("毫秒", b["headline"])

    def test_page_shows_measured(self):
        b = zn.brief_v49(Z, self.s)
        b["_spec_segments"] = self.s["segments"]
        h = zn.render_brief_v49_html(b, "x")
        self.assertIn("实测", h)
        self.assertIn("r1.0", h)


class RegisterTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.s = pol.validate(SPEC)

    def test_first_register(self):
        r = pol.register(self.s, reg_dir=self.d, effective="2026-12-05")
        self.assertTrue(r["ok"])
        self.assertEqual(len(pol.history(self.d)), 1)
        self.assertTrue((Path(self.d) / r["file"]).exists())

    def test_idempotent(self):
        pol.register(self.s, reg_dir=self.d)
        r2 = pol.register(self.s, reg_dir=self.d)
        self.assertTrue(r2.get("unchanged"))
        self.assertEqual(len(pol.history(self.d)), 1)

    def test_conflict_on_same_revision(self):
        pol.register(self.s, reg_dir=self.d)
        s2 = pol.validate(dict(SPEC, segments=[
            {"lo": 0.7, "hi": 2.1, "theta": 0.002},
            {"lo": 2.1, "hi": 3.0, "theta": 0.02},
            {"lo": 3.0, "hi": 3.6, "theta": 0.05}]))
        r = pol.register(s2, reg_dir=self.d)
        self.assertTrue(r["conflict"])
        self.assertIn("升 revision", r["why"])
        self.assertEqual(len(pol.history(self.d)), 1)

    def test_new_revision_ok(self):
        pol.register(self.s, reg_dir=self.d)
        s2 = pol.validate(dict(SPEC, revision="1.1", segments=[
            {"lo": 0.7, "hi": 2.1, "theta": 0.002},
            {"lo": 2.1, "hi": 3.0, "theta": 0.02},
            {"lo": 3.0, "hi": 3.6, "theta": 0.05}]))
        r = pol.register(s2, reg_dir=self.d)
        self.assertTrue(r["ok"])
        self.assertEqual(len(pol.history(self.d)), 2)

    def test_revision_validated(self):
        with self.assertRaises(pol.SpecError):
            pol.validate(dict(SPEC, revision="1 0"))

    def test_default_revision(self):
        s = pol.validate({k: v for k, v in SPEC.items() if k != "revision"})
        self.assertEqual(s["revision"], "1")


if __name__ == "__main__":
    unittest.main()
