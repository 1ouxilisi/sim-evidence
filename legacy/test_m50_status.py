"""M50：口径状态（已登记/未生效/未登记）+ 对比总计。"""
import tempfile
import unittest

from sim_evidence import evidence
from sim_evidence import policy as pol
from sim_evidence import zone as zn

SPEC = {"name": "T", "client": "C", "revision": "1.0", "segments":
        [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
         {"lo": 2.1, "hi": 3.0, "theta": 0.02},
         {"lo": 3.0, "hi": 3.6, "theta": 0.05}]}

Z = {"theta": 0.005, "arm": "x", "knee": 2.1, "n_per_point": 300,
     "perf": {"sec_per_run": 0.000889},
     "zones": [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
                "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
               {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
                "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
               {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
                "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]}


class StatusTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.s = pol.validate(SPEC)

    def test_unregistered(self):
        st = pol.spec_status(self.s, "2026-12-04", self.d)
        self.assertEqual(st["state"], "unregistered")
        self.assertIn("注册表为空", st["why"])

    def test_registered(self):
        pol.register(self.s, reg_dir=self.d, effective="2026-12-01")
        st = pol.spec_status(self.s, "2026-12-04", self.d)
        self.assertEqual(st["state"], "registered")
        self.assertIn("一致", st["why"])

    def test_superseded(self):
        pol.register(self.s, reg_dir=self.d, effective="2026-06-01")
        s2 = pol.validate(dict(SPEC, revision="1.1", segments=[
            {"lo": 0.7, "hi": 2.1, "theta": 0.002},
            {"lo": 2.1, "hi": 3.0, "theta": 0.02},
            {"lo": 3.0, "hi": 3.6, "theta": 0.05}]))
        pol.register(s2, reg_dir=self.d, effective="2026-11-01")
        st = pol.spec_status(self.s, "2026-12-04", self.d)
        self.assertEqual(st["state"], "superseded")
        self.assertIn("1.1", st["why"])


class TotalTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)
        self.cur = pol.rejudge(Z["zones"], self.s)
        self.prev = [dict(x, theta=0.005) for x in Z["zones"]]
        self.d = zn.diff_brief(self.cur, self.prev)
        self.t = pol.diff_total(self.d)

    def test_counts(self):
        self.assertEqual((self.t["ok_from"], self.t["ok_to"]), (1, 1))

    def test_cap_moves(self):
        self.assertEqual(self.t["cap_from"], 2.1)
        self.assertEqual(self.t["cap_to"], 3.6)

    def test_need_is_incremental(self):
        self.assertEqual(self.t["need_to"], (4740 - 4200) + (2879 - 2700))

    def test_empty(self):
        self.assertEqual(pol.diff_total([])["need_to"], 0)


class PageTest(unittest.TestCase):
    def test_total_row_and_status(self):
        s = pol.validate(SPEC)
        prev = [dict(x, theta=0.005) for x in Z["zones"]]
        b = zn.brief_v49(Z, s, prev={"zones": prev}, prev_label="上一版",
                         spec_status={"state": "registered", "why": "与当日生效版本一致"})
        b["_spec_segments"] = s["segments"]
        h = zn.render_brief_v49_html(b, "x")
        self.assertIn("总计", h)
        self.assertIn("上限 3.6 m/s", h)
        self.assertIn("已登记", h)
        self.assertIn(evidence.VERSION, h)

    def test_unregistered_warning(self):
        s = pol.validate(SPEC)
        b = zn.brief_v49(Z, s, spec_status={"state": "unregistered", "why": "注册表为空"})
        b["_spec_segments"] = s["segments"]
        h = zn.render_brief_v49_html(b, "x")
        self.assertIn("未登记", h)


if __name__ == "__main__":
    unittest.main()
