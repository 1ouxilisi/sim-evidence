"""M14：时间对齐。

跨实现对比里最容易误判的一类问题：两个引擎的 tick 相位不同，
偏差里混进"时间没对上"，被读成"模型不一致"。

这一层的测试回答三件事：
  1. 时间轴体检能不能认出抖动/丢帧/重复；
  2. 相位差能不能被准确估出来（不能靠数值搜索，会被物理差异带偏）；
  3. 校正之后，偏差是否只剩"该剩的那部分"。
"""
from __future__ import annotations

import unittest
from pathlib import Path

from sim_evidence import crosscheck as cc
from sim_evidence import timesync as ts
from sim_evidence.adapters import registry
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")


def series(dt=0.1, n=50, v=10.0, t0=0.0):
    return [{"t": round(t0 + i * dt, 6), "ego_s": v * i * dt, "ego_v": v, "gap": 20.0, "a": 0.0} for i in range(n)]


class QualityTest(unittest.TestCase):
    def test_clean_series(self):
        q = ts.time_quality(series())
        self.assertAlmostEqual(0.1, q["dt_median"])
        self.assertEqual(0, q["gaps"])
        self.assertEqual(0, q["duplicates"])
        self.assertTrue(q["monotonic"])
        self.assertAlmostEqual(0.0, q["jitter_s"])

    def test_gap_and_duplicate_detected(self):
        fr = series()
        fr[10]["t"] = fr[9]["t"]          # 重复帧
        fr[20]["t"] = fr[19]["t"] + 0.5   # 丢帧/长间隔
        q = ts.time_quality(fr)
        self.assertGreaterEqual(q["duplicates"], 1)
        self.assertGreaterEqual(q["gaps"], 1)

    def test_non_monotonic_flagged(self):
        fr = series()
        fr[5], fr[6] = fr[6], fr[5]
        self.assertFalse(ts.time_quality(fr)["monotonic"])

    def test_describe_reads_like_a_sentence(self):
        txt = ts.describe_quality(ts.time_quality(series()), "A")
        self.assertIn("A：", txt)
        self.assertIn("dt 中位", txt)


class EstimateLagTest(unittest.TestCase):
    def test_identical_series_has_zero_lag(self):
        info = ts.estimate_lag(series(), series())
        self.assertAlmostEqual(0.0, info["lag_s"], places=3)

    def test_injected_shift_is_recovered(self):
        a = series()
        b = [dict(f, t=round(f["t"] + 0.15, 6)) for f in a]
        info = ts.estimate_lag(a, b)
        self.assertAlmostEqual(0.15, info["lag_s"], places=2)

    def test_shift_is_not_biased_by_value_difference(self):
        """B 的值整体偏一点（模拟两套实现差异），相位估计仍必须准。"""
        a = series()
        b = [dict(f, t=round(f["t"] + 0.15, 6), ego_s=f["ego_s"] - 0.6) for f in a]
        info = ts.estimate_lag(a, b)
        self.assertAlmostEqual(0.15, info["lag_s"], places=2)

    def test_huge_offset_is_not_treated_as_phase(self):
        a = series()
        b = [dict(f, t=round(f["t"] + 9.0, 6)) for f in a]
        self.assertEqual(0.0, ts.estimate_lag(a, b)["lag_s"])


class ResampleTest(unittest.TestCase):
    def test_grid_and_values(self):
        out = ts.resample(series(n=21), ["ego_s"], grid_dt=0.1)
        self.assertEqual(21, len(out))
        self.assertAlmostEqual(5.0, out[5]["ego_s"])  # v=10, t=0.5

    def test_lag_shifts_sampling(self):
        # 约定：t 时刻取的是 frames(t - lag)，即把信号整体后移 lag
        fr = series(n=21)
        shifted = ts.resample(fr, ["ego_s"], grid_dt=0.1, lag=0.2)
        self.assertAlmostEqual(fr[0]["t"], shifted[0]["t"])
        self.assertAlmostEqual(0.0, shifted[2]["ego_s"])   # t=0.2 取到原 0.0 的值
        self.assertAlmostEqual(2.0, shifted[4]["ego_s"])   # t=0.4 取到原 0.2 的值（v=10）


class IntegrationTest(unittest.TestCase):
    def test_phase_error_is_removed_not_hidden(self):
        """注入 150 ms 相位差：不校正时位置偏差约 2 m，校正后应落到步长离散误差量级。"""
        rep_off = cc.run_crosscheck({"urban_cutin_dry": LIB["urban_cutin_dry"]}, n_per_scenario=3,
                                    seed=20261204, mode="steps", auto_lag=False,
                                    adapter_a=registry.create("mock", {}),
                                    adapter_b=registry.create("mock", {"t_shift": 0.15}))
        rep_on = cc.run_crosscheck({"urban_cutin_dry": LIB["urban_cutin_dry"]}, n_per_scenario=3,
                                   seed=20261204, mode="steps", auto_lag=True,
                                   adapter_a=registry.create("mock", {}),
                                   adapter_b=registry.create("mock", {"t_shift": 0.15}))
        self.assertGreater(rep_off["traj"]["ego_s"]["rmse_median"], 1.5)
        self.assertLess(rep_on["traj"]["ego_s"]["rmse_median"], 0.2)
        self.assertAlmostEqual(0.15, rep_on["lag_stats"]["median_ms"] / 1000.0, places=2)

    def test_no_lag_no_correction(self):
        rep = cc.run_crosscheck({"urban_cutin_dry": LIB["urban_cutin_dry"]}, n_per_scenario=2,
                                seed=3, mode="steps", auto_lag=False,
                                adapter_a=registry.create("mock", {}),
                                adapter_b=registry.create("mock", {}))
        self.assertEqual(0, rep["lag_stats"]["over_20ms"])
        self.assertFalse(rep["lag_stats"]["applied"])


if __name__ == "__main__":
    unittest.main()
