"""M47：口径版一页纸 + 口径指纹 + 补样本机时。"""
import unittest

from sim_evidence import policy as pol
from sim_evidence import zone as zn

SPEC = {"name": "T 口径", "client": "C", "margin": "0.05 m",
        "segments": [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
                     {"lo": 2.1, "hi": 3.0, "theta": 0.02},
                     {"lo": 3.0, "hi": 3.6, "theta": 0.05}]}

Z = {"theta": 0.005, "arm": "学生", "knee": 2.1, "n_per_point": 300,
     "zones": [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
                "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
               {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
                "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
               {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
                "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]}


class FingerTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)

    def test_stable(self):
        self.assertEqual(pol.fingerprint(self.s), pol.fingerprint(pol.validate(SPEC)))

    def test_changes_with_theta(self):
        s2 = pol.validate({"name": "T 口径", "margin": "0.05 m",
                           "segments": [{"lo": 0.7, "hi": 2.1, "theta": 0.002},
                                        {"lo": 2.1, "hi": 3.0, "theta": 0.02},
                                        {"lo": 3.0, "hi": 3.6, "theta": 0.05}]})
        self.assertNotEqual(pol.fingerprint(self.s), pol.fingerprint(s2))

    def test_name_not_hashed(self):
        s2 = pol.validate(dict(SPEC, name="别的名字"))
        self.assertEqual(pol.fingerprint(self.s), pol.fingerprint(s2))

    def test_len(self):
        self.assertEqual(len(pol.fingerprint(self.s)), 12)


class HoursTest(unittest.TestCase):
    def test_basic(self):
        h = pol.machine_hours(719, 30)
        self.assertAlmostEqual(h["hours"], 5.99, places=2)

    def test_parallel(self):
        self.assertAlmostEqual(pol.machine_hours(7200, 30, 8)["hours"], 7.5, places=2)

    def test_zero(self):
        self.assertEqual(pol.machine_hours(0, 30)["hours"], 0)


class BriefTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)
        self.b = zn.brief_v49(Z, self.s, client="C", sec_per_run=30)

    def test_four_kpis(self):
        self.assertEqual(len(self.b["kpis"]), 4)
        self.assertEqual(self.b["kpis"][0][0], "1 / 3")

    def test_need_is_incremental(self):
        expect = (4740 - 4200) + (2879 - 2700)
        self.assertEqual(self.b["need"], expect)

    def test_headline(self):
        self.assertIn("可证", self.b["headline"])
        self.assertIn("待定", self.b["headline"])

    def test_moved_reported(self):
        txt = " ".join(self.b["findings"])
        self.assertIn("换口径后", txt)
        self.assertIn("指纹", txt)

    def test_todo_has_fingerprint(self):
        self.assertIn(self.b["fingerprint"], " ".join(self.b["todo"]))

    def test_html(self):
        self.b["_spec_segments"] = self.s["segments"]
        h = zn.render_brief_v49_html(self.b, "2026-12-04 21:00")
        from sim_evidence import evidence
        for k in ("口径声明", "指纹", evidence.VERSION, "机时"):
            self.assertIn(k, h)
        self.assertNotIn("None", h)

    def test_all_certified_headline(self):
        z = {"theta": 0.005, "arm": "x", "knee": 2.1, "n_per_point": 300,
             "zones": [dict(Z["zones"][2], status="certified", need_n=None)]}
        b = zn.brief_v49(z, self.s, sec_per_run=30)
        self.assertIn("可证", b["headline"])
        self.assertEqual(b["need"], 0)

    def test_all_pending_headline(self):
        spec = pol.validate({"name": "严", "segments": [{"lo": 0.7, "hi": 3.6, "theta": 0.00001}]})
        b = zn.brief_v49(Z, spec, sec_per_run=30)
        self.assertIn("待定", b["headline"])

    def test_workers_change_hours(self):
        b8 = zn.brief_v49(Z, self.s, sec_per_run=30, workers=8)
        self.assertAlmostEqual(b8["est"]["hours"], self.b["est"]["hours"] / 8, places=2)


if __name__ == "__main__":
    unittest.main()
