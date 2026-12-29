"""M4 测试：失败归因 + 参数敏感性自检。

    python -m unittest tests.test_m4 -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sim_evidence import attribution, judge, pipeline, sensitivity
from sim_evidence.adapters import mock_sim, registry
from sim_evidence.generator import generate_cases
from sim_evidence.scenario import load_library, load_scenario

ROOT = Path(__file__).resolve().parent.parent


def _verdicts(passed: bool, rule: str = "R1_no_contact"):
    return [{"rule": rule, "threshold": "x", "actual": "y", "passed": passed, "note": ""}]


class TestAttribution(unittest.TestCase):
    def setUp(self):
        self.sc = load_scenario(ROOT / "scenarios" / "urban_cutin_rain.json")
        # 第 0 条是边界用例（各参数取下界，sensor_delay=0），这里要一条有延迟的
        self.case = generate_cases(self.sc, n=3, seed=5)[2]
        self.th = judge.load_thresholds(ROOT / "rules" / "thresholds.json")

    def _baseline(self, metrics, verdicts):
        return {"metrics": metrics, "verdicts": verdicts}

    def test_perception_identified(self):
        """只有把传感器时延置 0 才通过 → 主因必须是感知。"""

        def runner(sc, case):
            delay = case.params.get("sensor_delay", 1.0)
            ok = delay < 1e-9
            return {"metrics": {"min_gap": 3.0 if ok else 0.05, "collision": False, "ttc_min": 3.0}, "frames": []}

        a = attribution.attribute(
            self.sc,
            self.case,
            self._baseline({"min_gap": 0.05, "collision": False, "ttc_min": 3.0}, _verdicts(False)),
            self.th,
            runner,
        )
        self.assertEqual(a["primary"], "perception")
        self.assertIn("perception", a["flipped_by"])
        self.assertEqual(a["confidence"], "high")

    def test_comfort_boundary_when_only_decel_fails(self):
        """只挂 R3 且没接触：避撞已完成，属阈值口径问题，不能归到场景极限。"""

        def runner(sc, case):
            return {"metrics": {"min_gap": 5.0, "collision": False, "max_decel": 8.4}, "frames": []}

        a = attribution.attribute(
            self.sc,
            self.case,
            self._baseline({"min_gap": 5.0, "collision": False, "max_decel": 8.4}, _verdicts(False, "R3_decel_limit")),
            self.th,
            runner,
        )
        self.assertEqual(a["primary"], "comfort_boundary")
        self.assertIn("R3", a["note"])

    def test_scenario_limit_when_contact(self):
        def runner(sc, case):
            return {"metrics": {"min_gap": -1.0, "collision": True, "ttc_min": 3.0}, "frames": []}

        a = attribution.attribute(
            self.sc,
            self.case,
            self._baseline({"min_gap": -1.0, "collision": True, "ttc_min": 3.0}, _verdicts(False)),
            self.th,
            runner,
        )
        self.assertEqual(a["primary"], "scenario_limit")
        self.assertIn("接触", a["note"])

    def test_runner_error_does_not_crash(self):
        def runner(sc, case):
            raise RuntimeError("boom")

        a = attribution.attribute(
            self.sc,
            self.case,
            self._baseline({"min_gap": 1.0, "collision": False, "ttc_min": 3.0}, _verdicts(False)),
            self.th,
            runner,
        )
        self.assertEqual(a["primary"], "scenario_limit")
        self.assertEqual(a["confidence"], "low")


class TestSensitivity(unittest.TestCase):
    def test_no_dead_params(self):
        """每个场景采样出来的每个参数都必须真的改变轨迹。

        这条断言是 cutin_time 那个 bug 的墓碑：它曾被生成进 16 条用例，
        却从未被引擎读取，覆盖度是假的。
        """
        lib = load_library(ROOT / "scenarios")
        rep = sensitivity.audit(lib)
        self.assertTrue(rep["ok"], f"发现假参数：{rep['dead']}")

    def test_cutin_time_changes_path(self):
        sc = load_scenario(ROOT / "scenarios" / "port_truck_cutin.json")
        case = generate_cases(sc, n=1, seed=3)[0]
        a = mock_sim.run(sc, case)["metrics"]["min_gap"]
        b = mock_sim.run(sc, type(case)(case.case_id, case.scenario_id, dict(case.params, cutin_time=case.params["cutin_time"] + 1.0), case.seed))["metrics"]["min_gap"]
        self.assertNotAlmostEqual(a, b, places=3)


class TestPipelineAttribution(unittest.TestCase):
    def test_every_failure_gets_attribution(self):
        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(
                scenario_root=ROOT / "scenarios",
                n_per_scenario=3,
                out_dir=d,
                thresholds_path=ROOT / "rules" / "thresholds.json",
                workers=1,
                adapter_name="mock",
            )
            import json

            rows = [json.loads(x) for x in (Path(out["run_dir"]) / "results.jsonl").read_text(encoding="utf-8").splitlines()]
            failed = [r for r in rows if r.get("status") == "ok" and not r["passed"]]
            for r in failed:
                self.assertIn("attribution", r, f"{r['case_id']} 缺归因")
                self.assertIn(r["attribution"]["primary"], attribution.FACTOR_LABEL)
            counts = (out["summary"].get("attribution") or {}).get("counts", {})
            self.assertEqual(sum(counts.values()), len(failed))

    def test_attribution_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(
                scenario_root=ROOT / "scenarios",
                n_per_scenario=2,
                out_dir=d,
                thresholds_path=ROOT / "rules" / "thresholds.json",
                workers=1,
                adapter_name="mock",
                attribute_failures=False,
            )
            self.assertNotIn("attribution", out["summary"])


class TestCarlaCutinParam(unittest.TestCase):
    def test_cutin_time_param_reaches_npc_driver(self):
        """CARLA 侧也得认 cutin_time，否则两个引擎对同一批用例跑的不是一件事。"""
        import sys

        import tests.stub_carla as stub

        orig = sys.modules.get("carla")
        sys.modules["carla"] = stub
        try:
            adapter = registry.create("carla", {"host": "stub", "use_tm": False})
            sc = load_scenario(ROOT / "scenarios" / "urban_cutin_rain.json")
            case = generate_cases(sc, n=1, seed=4)[0]
            case = type(case)(case.case_id, case.scenario_id, dict(case.params, cutin_time=9.9), case.seed)
            seen = {}
            real = adapter._drive_npcs

            def spy(pairs, t, params=None):
                seen["params"] = params
                return real(pairs, t, params)

            adapter._drive_npcs = spy
            adapter.run(sc, case)
            self.assertIsNotNone(seen.get("params"))
            self.assertEqual(seen["params"]["cutin_time"], 9.9)
        finally:
            if orig is None:
                sys.modules.pop("carla", None)
            else:
                sys.modules["carla"] = orig


if __name__ == "__main__":
    unittest.main()


class TestFixSuggestions(unittest.TestCase):
    """建议值必须是真话：按建议值跑要过，越过临界点要挂。"""

    def setUp(self):
        self.sc = load_scenario(ROOT / "scenarios" / "urban_cutin_rain.json")
        self.case = generate_cases(self.sc, n=3, seed=5)[2]
        self.th = judge.load_thresholds(ROOT / "rules" / "thresholds.json")

    def test_bisect_finds_true_boundary(self):
        """构造一个解析已知的模型：时延 ≤ 0.1 s 才通过。"""

        def runner(sc, case):
            ok = case.params.get("sensor_delay", 1.0) <= 0.1
            return {"metrics": {"min_gap": 5.0 if ok else 0.05, "collision": False, "ttc_min": 3.0}, "frames": []}

        fix = attribution.suggest_fix(self.sc, self.case, self.th, runner, "perception")
        self.assertIsNotNone(fix)
        self.assertAlmostEqual(fix["value"], 0.1, delta=0.01)
        self.assertEqual(fix["op"], "≤")

    def test_planning_fix_is_actionable(self):
        def runner(sc, case):
            gap = float((sc.ego or {}).get("time_gap", 1.4))
            ok = gap >= 2.1
            return {"metrics": {"min_gap": 5.0 if ok else 0.05, "collision": False, "ttc_min": 3.0}, "frames": []}

        fix = attribution.suggest_fix(self.sc, self.case, self.th, runner, "planning")
        self.assertIsNotNone(fix)
        self.assertAlmostEqual(fix["value"], 2.1, delta=0.06)
        self.assertEqual(fix["op"], "≥")

    def test_combination_detected(self):
        """单因子都不够、两个一起改才过 → 主因必须是耦合。"""

        def runner(sc, case):
            delay = float(case.params.get("sensor_delay", 1.0))
            gap = float((sc.ego or {}).get("time_gap", 1.4))
            ok = delay <= 1e-9 and gap >= 1.9
            return {"metrics": {"min_gap": 5.0 if ok else 0.05, "collision": False, "ttc_min": 3.0}, "frames": []}

        a = attribution.attribute(
            self.sc,
            self.case,
            {"metrics": {"min_gap": 0.05, "collision": False, "ttc_min": 3.0}, "verdicts": _verdicts(False)},
            self.th,
            runner,
        )
        self.assertEqual(a["primary"], "combination")
        self.assertEqual(sorted(a["flipped_by"]), ["perception", "planning"])
        self.assertIsNotNone(a.get("fix"))

    def test_no_fix_when_infeasible(self):
        def runner(sc, case):
            return {"metrics": {"min_gap": -2.0, "collision": True, "ttc_min": 3.0}, "frames": []}

        a = attribution.attribute(
            self.sc,
            self.case,
            {"metrics": {"min_gap": -2.0, "collision": True, "ttc_min": 3.0}, "verdicts": _verdicts(False)},
            self.th,
            runner,
        )
        self.assertEqual(a["primary"], "scenario_limit")
        self.assertIsNone(a["fix"])

    def test_fix_from_real_run_is_truthful(self):
        """真实 mock 跑出来的建议值，按它改要能翻盘。"""
        import json
        import tempfile
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(
                scenario_root=ROOT / "scenarios",
                n_per_scenario=6,
                out_dir=d,
                thresholds_path=ROOT / "rules" / "thresholds.json",
                workers=1,
                adapter_name="mock",
            )
            rows = [json.loads(x) for x in (Path(out["run_dir"]) / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        checked = 0
        for r in rows:
            a = r.get("attribution") or {}
            fix = a.get("fix")
            if not fix or fix["factor"] not in ("perception", "planning", "scenario_severity"):
                continue
            sc = load_scenario(ROOT / "scenarios" / f"{r['scenario_id']}.json")
            params = dict(r["params"])
            sc2 = sc
            if fix["factor"] == "perception":
                params["sensor_delay"] = fix["value"] * 0.95
            elif fix["factor"] == "planning":
                ego = dict(sc.ego or {})
                ego["time_gap"] = fix["value"] * 1.05
                sc2 = replace(sc, ego=ego)
            else:
                params["cutin_time"] = fix["value"] * 0.95
            case = type(self.case)(r["case_id"], r["scenario_id"], params, 0)
            from sim_evidence import judge as j

            m = mock_sim.run(sc2, case)["metrics"]
            self.assertTrue(j.overall(j.judge(m, sc2.tags, self.th)), f"{r['case_id']} 按建议值 {fix['text']} 仍未通过")
            checked += 1
        self.assertGreater(checked, 0, "这次运行没有产生可校验的建议值")
