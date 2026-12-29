"""M11：把"离散判据"导致的假差异消掉。

跨实现交叉验证（docs/15）暴露出两类问题，都不是模型写错，而是**判据写得离散**：
1. 时延先取整成帧数 —— 同一物理时延在两种步长下差半帧；
2. 车道归属用单点阈值 —— 横向位置在阈值附近时逐帧翻转，IDM 跟着 bang-bang。

这一层修的是"两套步长必须给同一个答案"，不修物理。
"""
import unittest
from pathlib import Path

from sim_evidence.adapters import mock_sim, registry
from sim_evidence.generator import generate_cases
from sim_evidence.models import Case
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")


class HysteresisTest(unittest.TestCase):
    def test_enter_threshold(self):
        self.assertFalse(mock_sim.in_lane_band(False, 2.1))
        self.assertTrue(mock_sim.in_lane_band(False, 1.79))

    def test_exit_is_wider_than_enter(self):
        self.assertTrue(mock_sim.in_lane_band(True, 2.1))
        self.assertFalse(mock_sim.in_lane_band(True, 2.21))

    def test_no_toggle_inside_band(self):
        """1.8~2.2 之间来回抖，状态必须保持不动——这就是滞回要解决的问题。"""
        state = True
        for v in (2.05, 1.95, 2.15, 1.85, 2.10):
            state = mock_sim.in_lane_band(state, v)
            self.assertTrue(state)
        state = False
        for v in (1.9, 2.0, 1.85, 2.1):
            state = mock_sim.in_lane_band(state, v)
            self.assertFalse(state)

    def test_single_threshold_would_toggle(self):
        """反证：同一串数值用单点阈值会翻 5 次。"""
        vals = [1.75, 1.85, 1.79, 1.82, 1.78, 1.83]
        flips = sum(1 for a, b in zip(vals, vals[1:]) if (a < 1.8) != (b < 1.8))
        self.assertEqual(5, flips)


class DelayContinuityTest(unittest.TestCase):
    def test_hist_lookup_interpolates(self):
        hist = [{"t": 0.0, "s": 10.0, "v": 1.0, "off": 3.0},
                {"t": 1.0, "s": 20.0, "v": 3.0, "off": 1.0}]
        mid = mock_sim._hist_at(hist, 0.5)
        self.assertAlmostEqual(15.0, mid["s"])
        self.assertAlmostEqual(2.0, mid["v"])
        self.assertAlmostEqual(2.0, mid["off"])

    def test_hist_lookup_clamps(self):
        hist = [{"t": 0.5, "s": 1.0, "v": 1.0, "off": 0.0}]
        self.assertEqual(1.0, mock_sim._hist_at(hist, -5.0)["s"])
        self.assertEqual(1.0, mock_sim._hist_at(hist, 99.0)["s"])

    def test_delay_is_not_quantized_by_step(self):
        """同一个 sensor_delay，两种步长的最小车距必须基本一致。

        取 0.137 s 这种"非整数帧"的值：按帧取整时 0.05/0.025 会分别取到
        3 帧(0.15 s) 和 5 帧(0.125 s)，差 25 ms，车距会差出十厘米级。
        """
        sc = LIB["highway_lead_brake"]
        case = Case("d1", sc.id, {"ego_speed_ratio": 1.0, "sensor_delay": 0.137,
                                  "friction": 0.85, "lead_decel": 5.0})
        a = registry.create("mock", {}).run(sc, case)["metrics"]["min_gap"]
        b = registry.create("mock", {"dt": 0.025}).run(sc, case)["metrics"]["min_gap"]
        self.assertLess(abs(a - b), 0.05, f"时延被步长量化：{a} vs {b}")

    def test_fractional_delay_changes_result_monotonically(self):
        sc = LIB["urban_cutin_dry"]
        base = {"ego_speed_ratio": 1.0, "friction": 0.85, "cutin_time": 0.8}
        gaps = [registry.create("mock", {}).run(sc, Case(f"c{i}", sc.id, dict(base, sensor_delay=d)))
                ["metrics"]["min_gap"] for i, d in enumerate((0.0, 0.1, 0.2, 0.3))]
        for a, b in zip(gaps, gaps[1:]):
            self.assertLessEqual(b, a + 1e-9, f"时延越大车距不该变大：{gaps}")


class StepEquivalenceTest(unittest.TestCase):
    def test_min_gap_is_stable_across_steps(self):
        rep = __import__("sim_evidence.crosscheck", fromlist=["x"]).run_crosscheck(
            {"highway_lead_brake": LIB["highway_lead_brake"],
             "urban_cutin_dry": LIB["urban_cutin_dry"]},
            n_per_scenario=6, seed=20261204, mode="steps")
        self.assertEqual(0, rep["flip_count"])
        # 与 crosscheck 的 KPI 容差一致：5%（跨步长的 min_gap 差异属离散误差，不该超过它）
        self.assertLess(rep["kpi"]["min_gap"]["max_rel"], 0.05)
        self.assertLess(rep["kpi"]["distance"]["max_rel"], 0.02)


if __name__ == "__main__":
    unittest.main()
