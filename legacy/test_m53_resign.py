"""M53：重签成本——补多少局、花多少机时、能不能指定历史版本对照。"""
import tempfile
import unittest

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


class ResignCostTest(unittest.TestCase):
    def test_gap_not_need_n(self):
        """成本必须用 gap 累加；need_n 是累计总量，直接加会翻十倍。"""
        c = pol.resign_cost(Z, pol.validate(NEW))
        self.assertGreater(c["runs"], 0)
        self.assertLess(c["runs"], 5000)      # 若误用 need_n 会是 7619
        self.assertEqual(c["runs"], sum(z["gap"] for z in c["zones"]))

    def test_no_pending_no_cost(self):
        c = pol.resign_cost(Z, pol.validate(OLD))
        self.assertEqual(c["runs"], 0)

    def test_seconds_from_measured(self):
        c = pol.resign_cost(Z, pol.validate(NEW), sec_per_run=0.000889)
        self.assertAlmostEqual(c["seconds"], c["runs"] * 0.000889, places=6)
        self.assertTrue(c["human"].endswith("毫秒"))

    def test_workers(self):
        a = pol.resign_cost(Z, pol.validate(NEW), sec_per_run=0.001)
        b = pol.resign_cost(Z, pol.validate(NEW), sec_per_run=0.001, workers=4)
        self.assertAlmostEqual(a["seconds"] / b["seconds"], 4, places=6)

    def test_shadow_carries_cost(self):
        s = pol.shadow(Z, pol.validate(NEW), sec_per_run=0.000889)
        self.assertIn("runs", s)
        self.assertEqual(s["runs"], pol.resign_cost(Z, pol.validate(NEW))["runs"])
        self.assertNotIn("zones", s)


class PickTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        pol.register(pol.validate(OLD), reg_dir=self.d, effective="2026-06-01")
        pol.register(pol.validate(NEW), reg_dir=self.d, effective="2026-12-05")

    def test_latest(self):
        rec, spec = pol.pick("latest", self.d)
        self.assertEqual(rec["revision"], "1.0")
        self.assertEqual(pol.fingerprint(spec), rec["fingerprint"])

    def test_by_revision(self):
        rec, _ = pol.pick("r0.9", self.d)
        self.assertEqual(rec["revision"], "0.9")

    def test_by_fingerprint(self):
        fp = pol.fingerprint(pol.validate(OLD))
        rec, _ = pol.pick(fp, self.d)
        self.assertEqual(rec["fingerprint"], fp)

    def test_by_name(self):
        rec, _ = pol.pick("旧", self.d)
        self.assertEqual(rec["revision"], "0.9")

    def test_unknown_raises(self):
        with self.assertRaises(pol.SpecError):
            pol.pick("r9.9", self.d)


class TimelineCostTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        pol.register(pol.validate(OLD), reg_dir=self.d, effective="2026-06-01")
        pol.register(pol.validate(NEW), reg_dir=self.d, effective="2026-12-05")

    def test_row_cost(self):
        rows = pol.timeline(Z, "2026-11", "2026-11", reg_dir=self.d, today="2026-11-30",
                            shadow_spec=pol.validate(NEW), shadow_label=" r1.0 ",
                            sec_per_run=0.000889)
        self.assertGreater(rows[0]["now"]["runs"], 0)
        self.assertEqual(rows[0]["now_label"], " r1.0 ")

    def test_tfoot_single_report(self):
        rows = pol.timeline(Z, "2026-06", "2026-11", reg_dir=self.d, today="2026-11-30",
                            shadow_spec=pol.validate(NEW), shadow_label=" r1.0 ",
                            sec_per_run=0.000889)
        h = pol.render_timeline(rows, "t", "x", [], shadow_label=" r1.0 ")
        self.assertIn("不是按月累加", h)
        self.assertIn("重签成本", h)
        self.assertIn("按 r1.0 口径", h)
        # 6 个月每行都挂着同一笔成本，表尾不能把它乘 6
        one = rows[0]["now"]["runs"]
        self.assertIn(f"补 <b>{one:,} 局</b>", h)

    def test_no_shadow_no_cost_col(self):
        rows = pol.timeline(Z, "2026-11", "2026-11", reg_dir=self.d, today="2026-11-30")
        h = pol.render_timeline(rows)
        self.assertIn("重签成本", h)          # 列在，值为空
        self.assertNotIn("不是按月累加", h)


if __name__ == "__main__":
    unittest.main()
