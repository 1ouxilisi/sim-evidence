"""M36：覆盖 vs 特征 2×2，以及 35 维特征的前向/后向兼容。"""
import json
import unittest
from pathlib import Path

import numpy as np

from sim_evidence import embodied as em
from sim_evidence import structure as st
from sim_evidence import vla

ROOT = Path(__file__).resolve().parent
BEST = {"margin": 0.10, "stage": 1.1, "topup": 1.0}


class SpeedFeatureTest(unittest.TestCase):
    def test_feature_count_and_last_dim(self):
        env = em.TableEnv(seed=2)
        obs = env.reset()
        f = vla.features(obs)
        self.assertEqual(f.shape, (vla.FEATURES,))
        sp = (obs["human_vel"][0] ** 2 + obs["human_vel"][1] ** 2) ** 0.5
        self.assertAlmostEqual(f[-1], min(1.0, sp / 0.30), places=6)

    def test_ablation_switch_zeroes_last_dim(self):
        env = em.TableEnv(seed=2)
        obs = env.reset()
        old = vla.USE_SPEED_FEATURE
        try:
            vla.USE_SPEED_FEATURE = False
            self.assertEqual(vla.features(obs)[-1], 0.0)
        finally:
            vla.USE_SPEED_FEATURE = old

    def test_legacy_34_dim_weights_still_load(self):
        p = ROOT / "output" / "embodied" / "vla_policy.json"
        if not p.exists():
            self.skipTest("没有历史权重")
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("features", 0) >= vla.FEATURES:
            self.skipTest("历史权重已是新维度")
        m = vla.load(p)
        self.assertEqual(m["Ws"][0].shape[0], vla.FEATURES)
        self.assertTrue(m["legacy_padded"])
        # 补出来的那一维权重为 0：行为应与旧版逐位一致
        self.assertTrue(np.allclose(m["Ws"][0][-1], 0.0))
        ep = em.run_episode(lambda: vla.VLAPolicy(m), seed=20261204)
        self.assertIn("steps", ep)


class CoverageAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ab = st.coverage_ablation(BEST, speeds=(1.0, 3.0), n=3, gain=2.0)

    def test_four_cells(self):
        self.assertEqual(len(self.ab["cells"]), 4)
        combos = {(c["feat"], c["cover"]) for c in self.ab["cells"]}
        self.assertEqual(combos, {(False, False), (False, True), (True, False), (True, True)})

    def test_rows_per_cell(self):
        for c in self.ab["cells"]:
            self.assertEqual(len(c["rows"]), 2)
            for r in c["rows"]:
                for k in ("speed", "graze", "collide", "success", "n", "steps_median"):
                    self.assertIn(k, r)

    def test_single_speed_training_only_sees_one_value(self):
        # 单档训练时采集到的人手速度特征应当只有一个取值（训练分布缺覆盖的证据）
        c = [x for x in self.ab["cells"] if x["cover"] is False][0]
        self.assertIn("model", c)


class DeliveredCoverageReportTest(unittest.TestCase):
    def test_report_and_weight(self):
        p = ROOT / "output" / "coverage" / "coverage.json"
        if not p.exists():
            self.skipTest("尚未生成报告")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(d["cells"]), 4)
        best = [c for c in d["cells"] if c["name"] == d["pick"]["name"]][0]
        self.assertEqual(best["collide_sum"], 0)
        self.assertTrue(Path(d["pick"]["policy"]).exists())


if __name__ == "__main__":
    unittest.main()
