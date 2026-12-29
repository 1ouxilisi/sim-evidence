"""M42：速度–撞率曲线与拐点——撞率是速度的函数，不是常数。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import knee as kn

ROOT = Path(__file__).resolve().parent


def curve_from(kmap, n=300, speeds=None):
    speeds = speeds or [round(0.7 + 0.1 * i, 2) for i in range(30)]
    out = []
    for v in speeds:
        k = kmap.get(round(v, 1), 0)
        out.append({"speed": v, "n": n, "collide": k, "graze": 0,
                    "pm": 1000.0 * k / n, "hi": 1.0 - 0.05 ** (1 / n),
                    "rate": k / n})
    return out


class KneedTest(unittest.TestCase):
    def test_clear_jump(self):
        c = curve_from({2.1: 15, 2.2: 20, 2.5: 18, 3.0: 30, 3.3: 25})
        r = kn.find_knee(c, base_upto=2.0)
        self.assertEqual(r["knee"]["speed"], 2.1)
        self.assertGreater(r["knee"]["margin"], 1)

    def test_all_zero_has_no_knee(self):
        r = kn.find_knee(curve_from({}), base_upto=2.0)
        self.assertIsNone(r["knee"])
        self.assertIsNone(r["first_nonzero"])

    def test_stray_single_event_is_not_knee(self):
        # 单个孤立事件（0.8 m/s 一次）不该把拐点拉到低速
        r = kn.find_knee(curve_from({0.8: 1, 3.2: 20, 3.3: 18}), base_upto=2.0)
        self.assertEqual(r["knee"]["speed"], 3.2)

    def test_baseline_reported(self):
        r = kn.find_knee(curve_from({2.4: 10}), base_upto=2.0)
        self.assertEqual(r["base"]["n"], 14 * 300)
        self.assertEqual(r["base"]["collide"], 0)


class SamplePlanTest(unittest.TestCase):
    def test_zero_claim_matches_rare(self):
        self.assertEqual(kn.n_zero_claim(0.002), 1497)

    def test_equiv_monotone_in_theta(self):
        a = kn.n_equiv(0.005, 0.03)
        b = kn.n_equiv(0.01, 0.03)
        self.assertGreater(a, b)

    def test_equiv_monotone_in_p(self):
        self.assertGreater(kn.n_equiv(0.005, 0.03), kn.n_equiv(0.005, 0.01))

    def test_equiv_known_value(self):
        self.assertEqual(kn.n_equiv(0.005, 0.03), 14394)

    def test_plan_shape(self):
        p = kn.sample_plan()
        self.assertEqual(len(p["zero"]), 4)
        self.assertEqual(len(p["equiv"]), 4)


class BuildTest(unittest.TestCase):
    def test_small_build(self):
        arms = [{"name": "老师", "teacher": True,
                 "best": {"margin": 0.10, "stage": 1.1, "topup": 1.0}}]
        with tempfile.TemporaryDirectory() as td:
            r = kn.build(td, n=3, arms=arms, speeds=[1.0, 2.0, 3.0], base_upto=1.5)
            self.assertEqual(len(r["arms"]), 1)
            self.assertEqual(len(r["arms"][0]["curve"]), 3)
            self.assertTrue((Path(td) / "knee.html").exists())
            h = (Path(td) / "knee.html").read_text(encoding="utf-8")
            self.assertIn("拐点", h)
            self.assertIn("反推", h)


class DeliveredKneeTest(unittest.TestCase):
    def test_report_exists(self):
        p = ROOT / "output" / "knee" / "knee.json"
        if not p.exists():
            self.skipTest("尚未生成")
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(r["arms"]), 2)
        for a in r["arms"]:
            self.assertEqual(len(a["curve"]), len(r["speeds"]))
            self.assertGreater(len(a["curve"]), 20)


if __name__ == "__main__":
    unittest.main()
