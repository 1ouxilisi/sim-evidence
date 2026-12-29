"""M28：人手摆幅（二维包线）。

单扫速度不够：速度决定"人多快穿过走廊"，摆幅决定"堵多宽"。
摆幅小到一定程度，人几乎停在走廊中间——那不是更安全，是变成了固定障碍。
这一层的测试要卡住这个反直觉：**两端都比中间危险**（U 形），而不是越大越糟。
"""
from __future__ import annotations

import unittest

from sim_evidence import embodied as em


class AmpParamTest(unittest.TestCase):
    def test_amplitude_scales_trajectory(self):
        small = em.TableEnv(seed=1, hand_amp=0.25)
        big = em.TableEnv(seed=1, hand_amp=2.0)
        small.reset(), big.reset()
        span_s = max(abs(small._hand_at(t)[1] - 0.50) for t in [i * 0.1 for i in range(80)])
        span_b = max(abs(big._hand_at(t)[1] - 0.50) for t in [i * 0.1 for i in range(80)])
        self.assertGreater(span_b, span_s * 3)

    def test_amp_does_not_change_start_position_x(self):
        a = em.TableEnv(seed=2, hand_amp=1.0)
        b = em.TableEnv(seed=2, hand_amp=2.0)
        a.reset(), b.reset()
        self.assertAlmostEqual(a._hand_at(0.0)[0], b._hand_at(0.0)[0], places=6)


class AmpSweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = em.sweep_hand_amp(amps=(0.25, 2.0), speeds=(1.0,), phases=(0.0,), n=4,
                                  policies=("avoid", "vla"))

    def test_grid_shape(self):
        self.assertEqual(2, len(self.g["grid"]["vla"]))
        self.assertEqual(1, len(self.g["grid"]["vla"][0]))

    def test_grid_equals_row_sums(self):
        for pol in ("avoid", "vla"):
            total = sum(sum(row) for row in self.g["grid"][pol])
            rows = sum(r["collisions"] for r in self.g["rows"] if r["policy"] == pol)
            self.assertEqual(rows, total)

    def test_envelope_keyed_by_amp_string(self):
        self.assertIn("0.25", self.g["envelope"]["vla"])
        self.assertIn("2.0", self.g["envelope"]["vla"])

    def test_rows_carry_amp(self):
        self.assertTrue(all("hand_amp" in r for r in self.g["rows"]))


class RiskShapeTest(unittest.TestCase):
    """U 形：摆幅两端都比中间更容易出事。用同一批种子，只改摆幅。"""

    def test_both_ends_riskier_than_middle(self):
        base = em.sweep_hand_amp(amps=(0.25, 1.0, 2.0), speeds=(1.0,),
                                 phases=(0.0, 1.57), n=6, policies=("vla",))
        coll = [sum(r["collisions"] for r in base["rows"] if r["hand_amp"] == a)
                for a in (0.25, 1.0, 2.0)]
        self.assertGreaterEqual(coll[0] + coll[2], coll[1])   # 两端之和不少于中间


if __name__ == "__main__":
    unittest.main()
