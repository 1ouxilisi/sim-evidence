"""M32：预算化调参。允许擦几次的前提下求最快，并给出这一族的耗时下界。"""
import json
import unittest
from pathlib import Path

from sim_evidence import vla

ROOT = Path(__file__).resolve().parent


class TuneBudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = vla.tune_budget(margins=[0.10, 0.13], horizon=0.5, n=6,
                                seed=7, n_ep=8, budget=1 / 30)

    def test_shape(self):
        t = self.t
        for k in ("n", "allowed_graze", "rows", "steps_floor", "steps_floor_margin", "best"):
            self.assertIn(k, t)
        self.assertEqual(len(t["rows"]), 2)
        for r in t["rows"]:
            for k in ("teacher_margin", "graze", "p_graze", "steps_median",
                      "collisions", "timeouts", "clearance_median"):
                self.assertIn(k, r)

    def test_budget_scales_with_n(self):
        # n=6、预算 1/30 → 允许 0 次
        self.assertEqual(self.t["allowed_graze"], 0)

    def test_floor_is_minimum_steps(self):
        steps = [r["steps_median"] for r in self.t["rows"]]
        self.assertEqual(self.t["steps_floor"], min(steps))

    def test_best_within_budget_only(self):
        ok = [r for r in self.t["rows"] if r["graze"] <= self.t["allowed_graze"]]
        if ok:
            self.assertEqual(self.t["best"]["steps_median"], min(r["steps_median"] for r in ok))
        else:
            self.assertIsNone(self.t["best"])

    def test_text_renders(self):
        s = vla.render_text_tune(self.t)
        self.assertIn("预算", s)
        self.assertIn("步", s)

    def test_html_renders(self):
        h = vla.render_html_tune(self.t, {"teacher_margin": 0.13, "horizon": 0.5, "n": 6,
                                          "success": 6, "success_ci": (0.6, 1.0),
                                          "collisions": 0, "graze": 0, "steps_median": 96,
                                          "clearance_median": 0.07, "timeouts": 0},
                                 {"version": "3.4.0", "created_at": "x"})
        self.assertIn("预算化调参", h)
        self.assertIn("耗时下界", h)

    def test_verify_point_keys(self):
        v = vla.verify_point(0.12, horizon=0.5, n=4, seed=7, n_ep=8)
        for k in ("n", "success", "success_ci", "collisions", "graze",
                  "steps_median", "clearance_median", "timeouts"):
            self.assertIn(k, v)
        self.assertLessEqual(v["graze"], v["n"])

    def test_reproducible(self):
        a = vla.tune_budget(margins=[0.13], horizon=0.5, n=4, seed=7, n_ep=8)
        b = vla.tune_budget(margins=[0.13], horizon=0.5, n=4, seed=7, n_ep=8)
        self.assertEqual(a["rows"], b["rows"])


class DeliveredArtifactTest(unittest.TestCase):
    def test_report_exists(self):
        d = ROOT / "output" / "vla_tune"
        if not (d / "tune.json").exists():
            self.skipTest("尚未生成报告")
        d0 = json.loads((d / "tune.json").read_text(encoding="utf-8"))
        self.assertIn("tune", d0)
        self.assertGreaterEqual(len(d0["tune"]["rows"]), 5)
        self.assertIn("steps_floor", d0["tune"])


if __name__ == "__main__":
    unittest.main()
