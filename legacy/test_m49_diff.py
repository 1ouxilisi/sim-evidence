"""M49：一页纸的上一版对比 + 按日期查当时生效的口径。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import policy as pol
from sim_evidence import zone as zn

SPEC = {"name": "T", "client": "C", "revision": "1.0", "margin": "0.05 m",
        "segments": [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
                     {"lo": 2.1, "hi": 3.0, "theta": 0.02},
                     {"lo": 3.0, "hi": 3.6, "theta": 0.05}], "forbidden": []}

Z = {"theta": 0.005, "arm": "x", "knee": 2.1, "n_per_point": 300,
     "perf": {"sec_per_run": 0.000889},
     "zones": [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
                "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
               {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
                "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
               {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
                "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]}


class DiffTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)
        self.cur = pol.rejudge(Z["zones"], self.s)
        self.prev = [dict(x, theta=0.005) for x in Z["zones"]]

    def test_moves(self):
        d = zn.diff_brief(self.cur, self.prev)
        self.assertEqual([x["from"] for x in d], ["certified", "failed", "failed"])
        self.assertEqual([x["to"] for x in d], ["pending", "pending", "certified"])
        self.assertTrue(all(x["moved"] for x in d))

    def test_theta_pair(self):
        d = zn.diff_brief(self.cur, self.prev)
        self.assertAlmostEqual(d[0]["theta_from"], 0.005)
        self.assertAlmostEqual(d[0]["theta_to"], 0.001)

    def test_unmatched(self):
        prev = [dict(self.prev[0], hi=2.2)]
        d = zn.diff_brief(self.cur, prev)
        self.assertTrue(d[0]["unmatched"])
        self.assertIsNone(d[0]["from"])

    def test_no_prev(self):
        b = zn.brief_v49(Z, self.s)
        self.assertEqual(b["diff"], [])

    def test_brief_with_prev(self):
        b = zn.brief_v49(Z, self.s, prev={"zones": self.prev},
                         prev_label="供方默认 θ=0.5%")
        self.assertEqual(len(b["diff"]), 3)
        self.assertIn("0.5%", b["prev_label"])

    def test_render_has_diff_table(self):
        b = zn.brief_v49(Z, self.s, prev={"zones": self.prev}, prev_label="上一版")
        b["_spec_segments"] = self.s["segments"]
        h = zn.render_brief_v49_html(b, "x")
        self.assertIn("与上一版对比", h)
        self.assertIn("阈值 θ", h)
        self.assertNotIn("None", h)
        self.assertIn("0.50% → 0.10%", h)

    def test_render_without_diff(self):
        b = zn.brief_v49(Z, self.s)
        b["_spec_segments"] = self.s["segments"]
        h = zn.render_brief_v49_html(b, "x")
        self.assertNotIn("与上一版对比", h)


class EffectiveOnTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def test_pick_latest_before_date(self):
        s1 = pol.validate(dict(SPEC, revision="1.0"))
        pol.register(s1, reg_dir=self.d, effective="2026-06-01")
        s2 = pol.validate(dict(SPEC, revision="1.1", segments=[
            {"lo": 0.7, "hi": 2.1, "theta": 0.002},
            {"lo": 2.1, "hi": 3.0, "theta": 0.02},
            {"lo": 3.0, "hi": 3.6, "theta": 0.05}]))
        pol.register(s2, reg_dir=self.d, effective="2026-11-01")
        self.assertEqual(pol.effective_on("2026-07-01", self.d)["revision"], "1.0")
        self.assertEqual(pol.effective_on("2026-12-04", self.d)["revision"], "1.1")

    def test_too_early(self):
        pol.register(pol.validate(SPEC), reg_dir=self.d, effective="2026-06-01")
        self.assertIsNone(pol.effective_on("2026-01-01", self.d))

    def test_load_registered_roundtrip(self):
        s = pol.validate(SPEC)
        r = pol.register(s, reg_dir=self.d)
        back = pol.load_registered(r["fingerprint"], self.d)
        self.assertEqual(pol.fingerprint(back), r["fingerprint"])

    def test_missing_fingerprint(self):
        with self.assertRaises(pol.SpecError):
            pol.load_registered("deadbeef0000", self.d)


if __name__ == "__main__":
    unittest.main()
