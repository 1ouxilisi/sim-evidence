"""标定算法自证：不依赖 CARLA，先把数学钉死。

真机样本可能只有三组，错了没人能看出来，所以算法必须自己先过一遍：
完美数据要还原出"不用改"，系统性偏差要给出正确的修正倍数。
"""
from __future__ import annotations

import unittest

from sim_evidence import calibrate as c


class EffectiveMuTest(unittest.TestCase):
    def test_one_g_is_one_mu(self):
        self.assertAlmostEqual(1.0, c.effective_mu(c.G), places=6)

    def test_zero_decel_is_zero(self):
        self.assertEqual(0.0, c.effective_mu(0.0))


class FitTest(unittest.TestCase):
    def test_perfect_data_says_no_change(self):
        # μ_eff 正好等于 friction：任何偏离都是在制造问题
        samples = [(0.55, 0.55 * c.G), (0.70, 0.70 * c.G), (0.85, 0.85 * c.G)]
        r = c.fit_scale(samples, base_scale=4.0)
        self.assertAlmostEqual(1.0, r["slope_c"], places=6)
        self.assertAlmostEqual(4.0, r["suggested_scale"], places=3)

    def test_uniform_underdelivery_scales_up(self):
        # 轮胎只给出一半附着 → scale 必须翻倍，不是"差不多就行"
        samples = [(0.55, 0.275 * c.G), (0.85, 0.425 * c.G)]
        r = c.fit_scale(samples, base_scale=4.0)
        self.assertAlmostEqual(0.5, r["slope_c"], places=6)
        self.assertAlmostEqual(8.0, r["suggested_scale"], places=3)
        self.assertIn("偏小", c.verdict(r))

    def test_overdelivery_scales_down(self):
        samples = [(0.55, 0.66 * c.G), (0.85, 1.02 * c.G)]
        r = c.fit_scale(samples, base_scale=4.0)
        self.assertGreater(r["slope_c"], 1.0)
        self.assertLess(r["suggested_scale"], 4.0)
        self.assertIn("偏大", c.verdict(r))

    def test_within_tolerance_says_ok(self):
        samples = [(0.55, 0.58 * c.G), (0.85, 0.89 * c.G)]
        r = c.fit_scale(samples, base_scale=4.0)
        self.assertIn("足够", c.verdict(r))

    def test_single_sample_rejected(self):
        # 单点只能平移不能定斜率，硬拟合出来的 scale 是编的
        with self.assertRaises(ValueError):
            c.fit_scale([(0.85, 8.0)], base_scale=4.0)

    def test_negative_decel_rejected(self):
        # 负减速度意味着"制动时在加速"，一定是采错了量（比如拿到的是反向加速度）
        with self.assertRaises(ValueError):
            c.fit_scale([(0.55, -1.0), (0.85, 3.0)], base_scale=4.0)

    def test_noise_still_near_truth(self):
        samples = [(0.55, 0.55 * c.G * 1.02), (0.70, 0.70 * c.G * 0.97),
                   (0.85, 0.85 * c.G * 1.01)]
        r = c.fit_scale(samples, base_scale=4.0)
        self.assertAlmostEqual(1.0, r["slope_c"], delta=0.03)
        self.assertLess(r["max_residual_mu"], 0.03)


if __name__ == "__main__":
    unittest.main()
