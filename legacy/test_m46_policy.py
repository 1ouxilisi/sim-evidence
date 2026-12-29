"""M46：客户口径包——θ 分段、校验、按段重判。"""
import unittest

from sim_evidence import policy as pol
from sim_evidence import wording as wd
from sim_evidence import zone as zn

SPEC = {"name": "T", "client": "C", "margin": "0.05 m",
        "segments": [{"lo": 0.7, "hi": 2.1, "theta": 0.001},
                     {"lo": 2.1, "hi": 3.0, "theta": 0.02},
                     {"lo": 3.0, "hi": 3.6, "theta": 0.05}]}

ZS = [{"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
       "ci_lo": 1.2e-05, "ci_hi": 0.001129, "status": "certified", "need_n": None},
      {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
       "ci_lo": 0.011854, "ci_hi": 0.020065, "status": "failed", "need_n": None},
      {"lo": 3.0, "hi": 3.6, "k": 77, "n": 2100, "pm": 36.67,
       "ci_lo": 0.030169, "ci_hi": 0.044152, "status": "failed", "need_n": None}]


class ValidateTest(unittest.TestCase):
    def test_ok(self):
        s = pol.validate(SPEC)
        self.assertEqual(len(s["segments"]), 3)
        self.assertEqual(s["client"], "C")

    def test_theta_as_percent_rejected(self):
        """0.5 当 0.5% 写是本项目最容易犯的错，必须挡在加载阶段。"""
        bad = dict(SPEC, segments=[{"lo": 0.7, "hi": 3.6, "theta": 0.5}])
        with self.assertRaises(pol.SpecError):
            pol.validate(bad)

    def test_gap_rejected(self):
        bad = dict(SPEC, segments=[{"lo": 0.7, "hi": 2.0, "theta": 0.01},
                                   {"lo": 2.1, "hi": 3.6, "theta": 0.02}])
        with self.assertRaises(pol.SpecError):
            pol.validate(bad)

    def test_overlap_rejected(self):
        bad = dict(SPEC, segments=[{"lo": 0.7, "hi": 2.2, "theta": 0.01},
                                   {"lo": 2.1, "hi": 3.6, "theta": 0.02}])
        with self.assertRaises(pol.SpecError):
            pol.validate(bad)

    def test_empty_rejected(self):
        with self.assertRaises(pol.SpecError):
            pol.validate(dict(SPEC, segments=[]))

    def test_bad_forbidden_rejected(self):
        with self.assertRaises(pol.SpecError):
            pol.validate(dict(SPEC, forbidden=[{"term": "x"}]))

    def test_unsorted_accepted(self):
        rev = dict(SPEC, segments=list(reversed(SPEC["segments"])))
        s = pol.validate(rev)
        self.assertEqual(s["segments"][0]["lo"], 0.7)


class ThetaTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)

    def test_boundary_belongs_to_next(self):
        # 回归：闭区间会让 2.1 落进上一段的 0.1%，把整段拉严
        self.assertEqual(pol.theta_of(2.1, self.s), 0.02)
        self.assertEqual(pol.theta_of(3.0, self.s), 0.05)

    def test_interior(self):
        self.assertEqual(pol.theta_of(1.5, self.s), 0.001)

    def test_last_segment_closed(self):
        self.assertEqual(pol.theta_of(3.6, self.s), 0.05)

    def test_outside(self):
        self.assertIsNone(pol.theta_of(5.0, self.s))

    def test_zone_spanning_takes_strictest(self):
        self.assertAlmostEqual(pol.theta_for_zone({"lo": 0.7, "hi": 3.6}, self.s), 0.001)

    def test_zone_raises_on_hole(self):
        s = pol.validate(dict(SPEC, segments=[{"lo": 0.7, "hi": 2.1, "theta": 0.01}]))
        with self.assertRaises(pol.SpecError):
            pol.theta_for_zone({"lo": 2.5, "hi": 3.0}, s)


class RejudgeTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)
        self.zs = pol.rejudge(ZS, self.s)

    def test_statuses_flip(self):
        self.assertEqual([z["status"] for z in self.zs],
                         ["pending", "pending", "certified"])

    def test_before_kept(self):
        self.assertEqual([z["before"] for z in self.zs],
                         ["certified", "failed", "failed"])

    def test_need_n_present(self):
        self.assertTrue(self.zs[0]["need_n"] > 4200)
        self.assertTrue(self.zs[1]["need_n"] > 2700)

    def test_k_n_untouched(self):
        self.assertEqual([(z["k"], z["n"]) for z in self.zs],
                         [(1, 4200), (42, 2700), (77, 2100)])

    def test_summary(self):
        s = pol.summarize(self.zs)
        self.assertEqual((s["certified"], s["failed"], s["pending"], s["changed"]),
                         (1, 0, 2, 3))

    def test_judge_consistent(self):
        for z in self.zs:
            j = zn.judge(z["k"], z["n"], z["theta"])
            self.assertEqual(j["status"], z["status"])


class WordingSpecTest(unittest.TestCase):
    def setUp(self):
        self.s = pol.validate(SPEC)
        self.r = wd.build({"theta": 0.005, "arm": "x", "n_per_point": 300, "zones": ZS},
                          spec=self.s)

    def test_prose_uses_zone_theta(self):
        self.assertIn("5.00%", self.r["prose"])
        self.assertIn("不足以判定", self.r["prose"])

    def test_table_has_theta_column(self):
        md = wd.render_markdown(self.r)
        self.assertIn("| θ |", md)
        self.assertIn("0.10%", md)

    def test_lint_clean(self):
        self.assertEqual(self.r["lint"], [])

    def test_extra_forbidden_applied(self):
        spec = pol.validate(dict(SPEC, forbidden=[
            {"term": "零失效", "why": "w", "replace": "r"}]))
        self.assertTrue(wd.lint("本方案零失效", spec["forbidden"]))

    def test_no_spec_unchanged(self):
        r = wd.build({"theta": 0.005, "arm": "x", "n_per_point": 300, "zones": ZS})
        self.assertNotIn("| θ |", wd.render_markdown(r))


if __name__ == "__main__":
    unittest.main()
