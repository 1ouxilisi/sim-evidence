"""单元与集成测试。只用标准库 unittest，有 Python 就能跑。

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import evidence, judge, pipeline
from sim_evidence.adapters import mock_sim
from sim_evidence.generator import generate_cases
from sim_evidence.models import Case, Verdict
from sim_evidence.scenario import load_library, load_scenario

ROOT = Path(__file__).resolve().parent.parent


class TestScenario(unittest.TestCase):
    def test_library_loads_and_hashes(self):
        lib = load_library(ROOT / "scenarios")
        self.assertGreaterEqual(len(lib), 4)
        for sc in lib.values():
            self.assertTrue(sc.source.get("sha256"), sc.id)
            self.assertEqual(len(sc.source["sha256"]), 64)

    def test_bad_scenario_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text(json.dumps({"id": "bad", "actors": [], "ego": {}}), encoding="utf-8")
            with self.assertRaises(Exception):
                load_scenario(p)


class TestGenerator(unittest.TestCase):
    def setUp(self):
        self.lib = load_library(ROOT / "scenarios")

    def test_same_seed_same_cases(self):
        sc = self.lib["urban_cutin_rain"]
        a = generate_cases(sc, n=10, seed=7)
        b = generate_cases(sc, n=10, seed=7)
        self.assertEqual([c.params for c in a], [c.params for c in b])

    def test_different_seed_differs(self):
        sc = self.lib["urban_cutin_rain"]
        a = generate_cases(sc, n=10, seed=7)
        b = generate_cases(sc, n=10, seed=8)
        self.assertNotEqual([c.params for c in a], [c.params for c in b])

    def test_bounds_probed(self):
        sc = self.lib["highway_lead_brake"]
        cases = generate_cases(sc, n=5, seed=1)
        decels = [c.params["lead_decel"] for c in cases]
        self.assertAlmostEqual(min(decels), 2.0, places=3)
        self.assertAlmostEqual(max(decels), 6.5, places=3)

    def test_only_relevant_params(self):
        sc = self.lib["mountain_fog_stop"]
        c = generate_cases(sc, n=1, seed=1)[0]
        self.assertNotIn("cutin_time", c.params)
        self.assertNotIn("lead_decel", c.params)


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.lib = load_library(ROOT / "scenarios")

    def test_deterministic(self):
        sc = self.lib["urban_cutin_rain"]
        c = generate_cases(sc, n=3, seed=2)[2]
        d1 = evidence.frames_digest(mock_sim.run(sc, c)["frames"])
        d2 = evidence.frames_digest(mock_sim.run(sc, c)["frames"])
        self.assertEqual(d1, d2)

    def test_lower_friction_extends_braking(self):
        sc = self.lib["highway_lead_brake"]
        dry = Case("c1", sc.id, {"ego_speed_ratio": 1.0, "sensor_delay": 0.0, "friction": 0.9, "lead_decel": 5.0})
        wet = Case("c2", sc.id, {"ego_speed_ratio": 1.0, "sensor_delay": 0.0, "friction": 0.55, "lead_decel": 5.0})
        gap_dry = mock_sim.run(sc, dry)["metrics"]["min_gap"]
        gap_wet = mock_sim.run(sc, wet)["metrics"]["min_gap"]
        self.assertLessEqual(gap_wet, gap_dry)

    def test_sensor_delay_worsens_margin(self):
        # 用晴天切入场景：雾天停车场景自带 0.8 s 感知时延 + 停车判定，
        # 时延的效果会被"有没有探到"和"末段是否停稳"掩盖，测不出单调性
        sc = self.lib["urban_cutin_dry"]
        fast = Case("c1", sc.id, {"ego_speed_ratio": 1.0, "sensor_delay": 0.0, "friction": 0.85,
                                  "cutin_time": 0.8})
        slow = Case("c2", sc.id, {"ego_speed_ratio": 1.0, "sensor_delay": 0.3, "friction": 0.85,
                                  "cutin_time": 0.8})
        self.assertLessEqual(
            mock_sim.run(sc, slow)["metrics"]["min_gap"], mock_sim.run(sc, fast)["metrics"]["min_gap"]
        )


class TestJudge(unittest.TestCase):
    def test_all_pass(self):
        m = {"min_gap": 5.0, "ttc_min": 3.0, "max_decel": 3.0, "max_jerk": 5.0, "collision": False}
        v = judge.judge(m, [], judge.DEFAULT_THRESHOLDS)
        self.assertTrue(judge.overall(v))

    def test_contact_fails(self):
        m = {"min_gap": 0.1, "ttc_min": 3.0, "max_decel": 3.0, "max_jerk": 5.0, "collision": True}
        v = judge.judge(m, [], judge.DEFAULT_THRESHOLDS)
        self.assertFalse(judge.overall(v))
        self.assertFalse([x for x in v if x.rule == "R1_no_contact"][0].passed)

    def test_mrm_rule_only_when_tagged(self):
        m = {"min_gap": 5.0, "ttc_min": 3.0, "max_decel": 3.0, "max_jerk": 5.0, "final_speed": 8.0}
        self.assertFalse(any(x.rule == "R5_mrm_stop" for x in judge.judge(m, ["urban"], judge.DEFAULT_THRESHOLDS)))
        self.assertTrue(any(x.rule == "R5_mrm_stop" for x in judge.judge(m, ["mrm"], judge.DEFAULT_THRESHOLDS)))

    def test_thresholds_override(self):
        cfg = judge.load_thresholds(ROOT / "rules" / "thresholds.json")
        self.assertIn("ttc_min_s", cfg)
        strict = dict(cfg, ttc_min_s=99.0)
        v = judge.judge({"min_gap": 5, "ttc_min": 3.0, "max_decel": 1, "max_jerk": 1}, [], strict)
        self.assertFalse([x for x in v if x.rule == "R2_ttc_margin"][0].passed)


class TestEvidence(unittest.TestCase):
    def test_run_id_ignores_time_and_env(self):
        base = {"a": 1, "created_at": "t1", "env": {"python": "3.10"}}
        other = {"a": 1, "created_at": "t2", "env": {"python": "3.12"}}
        self.assertEqual(evidence.run_id_for(base), evidence.run_id_for(other))

    def test_run_id_changes_with_input(self):
        self.assertNotEqual(evidence.run_id_for({"a": 1}), evidence.run_id_for({"a": 2}))


class TestPipeline(unittest.TestCase):
    def test_end_to_end_and_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(
                ROOT / "scenarios",
                n_per_scenario=3,
                seed=99,
                out_dir=d,
                thresholds_path=ROOT / "rules" / "thresholds.json",
                clauses_path=ROOT / "rules" / "clauses.json",
                suite_name="test",
            )
            n_scenarios = len(load_library(ROOT / "scenarios"))
            self.assertEqual(out["cases"], n_scenarios * 3)
            self.assertTrue(Path(out["report"]).exists())
            res = evidence.verify(out["run_dir"], pipeline.runner_for(ROOT / "scenarios"))
            self.assertTrue(res["reproducible"], res)
            self.assertEqual(res["cases"], n_scenarios * 3)


if __name__ == "__main__":
    unittest.main()
