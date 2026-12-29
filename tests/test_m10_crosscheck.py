"""M10：跨实现交叉验证。

三个必须成立的性质：
1. 同样的实现比同样的实现，偏差必须是 0（否则比的是随机数，不是模型）；
2. 步长减半，结论不能翻转（翻转 = 判定口径依赖步长，不是数值误差）；
3. 感知一开一关，结论必须翻转（否则感知层是装饰）。
"""
import unittest
from pathlib import Path

from sim_evidence import crosscheck as cc
from sim_evidence.adapters import registry
from sim_evidence.generator import generate_cases
from sim_evidence.judge import load_thresholds
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")
TH = load_thresholds(ROOT / "rules" / "thresholds.json")


class AlignTest(unittest.TestCase):
    def test_interp_midpoint(self):
        frames = [{"t": 0.0, "ego_s": 0.0}, {"t": 1.0, "ego_s": 10.0}]
        self.assertAlmostEqual(5.0, cc._interp(frames, 0.5, "ego_s"))

    def test_interp_out_of_range_returns_none(self):
        frames = [{"t": 0.0, "ego_s": 0.0}, {"t": 1.0, "ego_s": 10.0}]
        self.assertIsNone(cc._interp(frames, 2.0, "ego_s"))

    def test_align_uses_common_end(self):
        a = [{"t": i * 0.1, "ego_s": i * 1.0, "ego_v": 1.0, "gap": 10.0, "a": 0.0} for i in range(21)]
        b = [{"t": i * 0.05, "ego_s": i * 0.5, "ego_v": 1.0, "gap": 10.0, "a": 0.0} for i in range(31)]
        rows = cc.align(a, b, 0.1)
        # b 只到 1.5 s，对齐必须截到较短的那条
        self.assertEqual(16, len(rows))
        self.assertAlmostEqual(0.0, rows[-1]["ego_s"])


class SameEngineTest(unittest.TestCase):
    def test_identical_engines_have_zero_deviation(self):
        sc = LIB["urban_cutin_dry"]
        case = generate_cases(sc, n=1, seed=7)[0]
        r = cc.compare_case(sc, case, registry.create("mock", {}), registry.create("mock", {}), TH)
        self.assertFalse(r["flip"])
        for key, v in r["traj"].items():
            self.assertEqual(0.0, v["rmse"], f"{key} 同引擎应当完全一致")

    def test_dt_override_actually_changes_frames(self):
        sc = LIB["urban_cutin_dry"]
        case = generate_cases(sc, n=1, seed=7)[0]
        a = registry.create("mock", {}).run(sc, case)["frames"]
        b = registry.create("mock", {"dt": sc.dt / 2}).run(sc, case)["frames"]
        self.assertEqual(len(a) * 2, len(b))


class StepsModeTest(unittest.TestCase):
    def test_no_verdict_flip_when_step_is_halved(self):
        """这是 R5_mrm_stop 那个 bug 的回归测试。

        原来判定用终点瞬时车速，0.10 m/s 上下的胜负取决于步长，
        雾天停车场景一改步长就翻转 4 条。改成末段 1 s 稳态度后必须为 0。
        """
        rep = cc.run_crosscheck({"mountain_fog_stop": LIB["mountain_fog_stop"]},
                                n_per_scenario=10, seed=20261204, mode="steps")
        self.assertEqual([], [f["case_id"] for f in rep["flips"]])

    def test_kpi_deltas_are_small(self):
        rep = cc.run_crosscheck({"urban_cutin_dry": LIB["urban_cutin_dry"]},
                                n_per_scenario=5, seed=11, mode="steps")
        self.assertLess(rep["kpi"]["distance"]["max_rel"], 0.02)
        self.assertLess(rep["kpi"]["min_gap"]["median_rel"], 0.02)


class PerceptionModeTest(unittest.TestCase):
    def test_perception_changes_verdicts(self):
        rep = cc.run_crosscheck(LIB, n_per_scenario=10, seed=20261204, mode="perception")
        self.assertGreater(rep["flip_count"], 0, "关掉感知后结论必须变，否则感知层没接进闭环")
        # 感知交叉不比"等价"，所以不判一致
        self.assertIn("结论翻转", cc.render_text(rep))

    def test_report_never_claims_a5_confirmation(self):
        rep = cc.run_crosscheck({"highway_lead_brake": LIB["highway_lead_brake"]},
                                n_per_scenario=2, seed=3, mode="steps")
        html = cc.render_html(rep)
        self.assertIn("不是建模与仿真确认", html)
        self.assertIn("A.5", html)


class MockDeterminismTest(unittest.TestCase):
    def test_perception_noise_is_slot_based_not_frame_based(self):
        """步长减半不能换来一组新随机数，否则跨实现比的是采样频率。"""
        sc = LIB["mountain_curve_fog"]
        case = generate_cases(sc, n=1, seed=5)[0]
        a = registry.create("mock", {}).run(sc, case)["metrics"]
        b = registry.create("mock", {"dt": sc.dt / 2}).run(sc, case)["metrics"]
        self.assertIsNotNone(a["detect_rate"])
        # 帧数翻倍，包络内帧的计数口径随之变化，允许 2 个百分点内的差
        self.assertLess(abs(a["detect_rate"] - b["detect_rate"]), 0.02)

    def test_settled_speed_exists_and_is_conservative(self):
        sc = LIB["mountain_fog_stop"]
        case = generate_cases(sc, n=1, seed=2)[0]
        m = registry.create("mock", {}).run(sc, case)["metrics"]
        self.assertIn("settled_speed", m)
        self.assertGreaterEqual(m["settled_speed"], m["final_speed"] - 1e-9)


if __name__ == "__main__":
    unittest.main()
