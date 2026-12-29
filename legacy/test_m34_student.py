"""M34：学生调优（DAgger 轮次 × chunk 长度）与视界消融的负结果。"""
import json
import unittest
from pathlib import Path

from sim_evidence import structure as st

ROOT = Path(__file__).resolve().parent
BEST = {"margin": 0.10, "stage": 1.1, "topup": 1.0}


class StudentTuningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = st.student_tuning(BEST, rounds_list=(2,), chunks=(1, 8), n=4, n_ep=6)

    def test_rows_cover_grid(self):
        self.assertEqual(len(self.t["rows"]), 2)
        self.assertEqual({r["chunk"] for r in self.t["rows"]}, {1, 8})
        for r in self.t["rows"]:
            for k in ("rounds", "chunk", "samples", "mse", "success", "n",
                      "graze", "collide", "incomplete", "steps_median"):
                self.assertIn(k, r)

    def test_models_kept_for_pricing(self):
        self.assertIn(2, self.t["models"])
        self.assertIn("Ws", self.t["models"][2])

    def test_best_is_clean_and_fastest(self):
        if self.t["best"]:
            ok = [r for r in self.t["rows"]
                  if not (r["graze"] or r["collide"] or r["incomplete"])]
            self.assertEqual(self.t["best"]["steps_median"],
                             min(r["steps_median"] for r in ok))

    def test_chunk_matters_more_than_rounds(self):
        # 同一训练档里 chunk 变短不应更慢（允许 1 步噪声）
        by_chunk = {}
        for r in self.t["rows"]:
            by_chunk.setdefault(r["chunk"], []).append(r["steps_median"])
        if 1 in by_chunk and 8 in by_chunk:
            self.assertLessEqual(sum(by_chunk[1]) / len(by_chunk[1]),
                                 sum(by_chunk[8]) / len(by_chunk[8]) + 1.0)


class HorizonAblationTest(unittest.TestCase):
    def test_shape_and_no_crash(self):
        ab = st.horizon_ablation(BEST, dmaxs=(0.0, 0.045), speeds=(1.0, 2.0), n=3)
        self.assertEqual(len(ab["rows"]), 4)
        for r in ab["rows"]:
            self.assertIn("dmax", r)
            self.assertGreaterEqual(r["graze"], 0)
        self.assertIn(ab["best_dmax"], (0.0, 0.045))


class DeliveredStudentReportTest(unittest.TestCase):
    def test_report(self):
        p = ROOT / "output" / "student" / "student.json"
        if not p.exists():
            self.skipTest("尚未生成报告")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertIn("tuning", d)
        self.assertIn("ablation", d)
        self.assertLessEqual(d["tuning"]["best"]["steps_median"], 55)
        self.assertTrue((ROOT / "output" / "student" / "student.html").exists())


if __name__ == "__main__":
    unittest.main()
