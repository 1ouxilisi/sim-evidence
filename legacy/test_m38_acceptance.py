"""M38：工况加权验收、三列指标，以及加权采样器。"""
import json
import random
import unittest
from pathlib import Path

from sim_evidence import structure as st
from sim_evidence import vla

ROOT = Path(__file__).resolve().parent
BANDS = ((0.7, 1.2, 0.6), (1.2, 2.0, 0.3), (2.0, 3.0, 0.1))


class SamplerTest(unittest.TestCase):
    def test_bands_respect_range_and_weights(self):
        r = random.Random(3)
        xs = [vla._sample_speed(r, None, BANDS, (1.0,), i) for i in range(400)]
        self.assertTrue(all(0.7 <= x <= 3.0 for x in xs))
        slow = sum(1 for x in xs if x < 1.2) / len(xs)
        self.assertGreater(slow, 0.45)          # 权重 0.6，允许抽样波动

    def test_uniform_matches_range(self):
        r = random.Random(4)
        xs = [vla._sample_speed(r, (0.7, 3.0), None, (1.0,), i) for i in range(200)]
        self.assertTrue(all(0.7 <= x <= 3.0 for x in xs))
        self.assertGreater(max(xs), 2.0)


class WeightedMetricsTest(unittest.TestCase):
    def test_weighting_changes_result(self):
        grid = [{"speed": 1.0, "n": 10, "success": 10, "graze": 0, "collide": 0,
                 "incomplete": 0, "steps_median": 50},
                {"speed": 3.0, "n": 10, "success": 5, "graze": 2, "collide": 3,
                 "incomplete": 5, "steps_median": 90}]
        heavy_slow = st.weighted_metrics(grid, ((1.0, 1.0, 0.9), (3.0, 3.0, 0.1)))
        heavy_fast = st.weighted_metrics(grid, ((1.0, 1.0, 0.1), (3.0, 3.0, 0.9)))
        self.assertGreater(heavy_slow["success_rate"], heavy_fast["success_rate"])
        self.assertLess(heavy_slow["collide_rate"], heavy_fast["collide_rate"])

    def test_parallel_grid_and_evals(self):
        vla._AGG.clear()
        m = vla.train(n_ep=4, margin=0.10, rule="two_stage", stage=1.1, topup=1.0,
                      dagger_rounds=1, speed_gain=2.0, speed_range=(0.7, 3.0))
        g = st.eval_grid(m, speeds=(1.0, 3.0), n=2)
        self.assertEqual(len(g), 2)
        w = st.weighted_metrics(g, BANDS)
        for k in ("success_rate", "graze_rate", "collide_rate", "steps_weighted"):
            self.assertIn(k, w)
        self.assertEqual(len(w["per_band"]), 3)


class DeliveredAcceptanceTest(unittest.TestCase):
    def test_report(self):
        p = ROOT / "output" / "acceptance" / "acceptance.json"
        if not p.exists():
            self.skipTest("尚未生成报告")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(d["rows"]), 3)
        best = [x for x in d["rows"] if x["name"] == d["pick"]["name"]][0]
        # v4.3 起样本放大到 4800 局，撞率不再必然为 0：只要求量级很小
        self.assertLessEqual(best["weighted"]["collide_rate"], 0.005)
        self.assertTrue(Path(d["pick"]["policy"]).exists())


if __name__ == "__main__":
    unittest.main()
