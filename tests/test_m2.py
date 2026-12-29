"""M2 专项测试：CARLA adapter、并发调度、重试/超时、断点续跑。

    python -m unittest tests.test_m2 -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from sim_evidence import evidence, judge, pipeline, scheduler
from sim_evidence.adapters import registry
from sim_evidence.generator import generate_cases
from sim_evidence.models import Case
from sim_evidence.scenario import load_library, load_scenario

ROOT = Path(__file__).resolve().parent.parent


class TestMetricsClose(unittest.TestCase):
    def test_equal(self):
        a = {"min_gap": 5.0, "ttc_min": 2.0, "max_decel": 3.0, "max_jerk": 4.0, "final_speed": 1.0, "collision": False}
        self.assertTrue(evidence.metrics_close(a, dict(a)))

    def test_within_tolerance(self):
        a = {"min_gap": 5.0, "ttc_min": 2.0, "max_decel": 3.0, "max_jerk": 4.0, "final_speed": 1.0, "collision": False}
        b = dict(a, min_gap=5.2, max_decel=3.1)
        self.assertTrue(evidence.metrics_close(a, b, tol=0.05))

    def test_beyond_tolerance(self):
        a = {"min_gap": 5.0, "ttc_min": 2.0, "max_decel": 3.0, "max_jerk": 4.0, "final_speed": 1.0, "collision": False}
        self.assertFalse(evidence.metrics_close(a, dict(a, min_gap=5.9), tol=0.05))

    def test_collision_mismatch(self):
        a = {"min_gap": 0.0, "collision": True}
        self.assertFalse(evidence.metrics_close(a, {"min_gap": 0.0, "collision": False}))


class TestCarlaAdapter(unittest.TestCase):
    """用 stub 替身验证控制流，不需要 CARLA 服务端。"""

    @classmethod
    def setUpClass(cls):
        import tests.stub_carla as stub

        cls._orig = sys.modules.get("carla")
        sys.modules["carla"] = stub

    @classmethod
    def tearDownClass(cls):
        if cls._orig is None:
            sys.modules.pop("carla", None)
        else:
            sys.modules["carla"] = cls._orig

    def test_runs_scenario_end_to_end(self):
        adapter = registry.create("carla", {"host": "stub", "port": 2000, "map": "Town05"})
        sc = load_scenario(ROOT / "scenarios" / "mountain_fog_stop.json")
        case = generate_cases(sc, n=1, seed=3)[0]
        out = adapter.run(sc, case)
        self.assertEqual(out["metrics"]["steps"], int(round(sc.duration / sc.dt)))
        self.assertEqual(out["metrics"]["engine"], "carla")
        self.assertGreater(len(out["frames"]), 0)
        self.assertIn("min_gap", out["metrics"])

    def test_actors_are_destroyed(self):
        adapter = registry.create("carla", {"host": "stub"})
        sc = load_scenario(ROOT / "scenarios" / "urban_cutin_rain.json")
        case = generate_cases(sc, n=1, seed=4)[0]
        adapter.run(sc, case)
        world = adapter._world
        self.assertTrue(all(a.destroyed for a in world.actors), "跑完必须清理所有 actor，否则下次会撞车")

    def test_adapter_reports_unavailable_without_carla(self):
        saved = sys.modules.pop("carla", None)
        sys.modules["carla"] = None
        # 置为 None 时 import 会失败，应抛出带指引的异常
        from sim_evidence.adapters import carla_adapter

        with self.assertRaises(Exception):
            carla_adapter._import_carla()
        if saved is None:
            sys.modules.pop("carla", None)
        else:
            sys.modules["carla"] = saved


    def test_pipeline_with_carla_uses_metrics_verify(self):
        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(
                ROOT / "scenarios", n_per_scenario=1, seed=9, out_dir=d, adapter_name="carla", workers=1
            )
            self.assertEqual(out["summary"]["errors"], 0)
            self.assertEqual(out["summary"]["total"], len(load_library(ROOT / "scenarios")))
            res = evidence.verify(out["run_dir"], pipeline.runner_for(ROOT / "scenarios", adapter_name="carla"))
            self.assertEqual(res["mode"], "metrics", "CARLA 结果不应写帧级哈希")
            self.assertTrue(res["reproducible"], res)


class TestScheduling(unittest.TestCase):
    def test_run_id_independent_of_workers(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a = pipeline.run_suite(ROOT / "scenarios", n_per_scenario=2, seed=5, out_dir=d1, workers=1)
            b = pipeline.run_suite(ROOT / "scenarios", n_per_scenario=2, seed=5, out_dir=d2, workers=3)
            self.assertEqual(a["run_id"], b["run_id"], "并发度不能改变 run_id")
            ra = (Path(a["run_dir"]) / "results.jsonl").read_bytes()
            rb = (Path(b["run_dir"]) / "results.jsonl").read_bytes()
            self.assertEqual(ra, rb, "1 个与 3 个 worker 的结果文件必须逐字节一致")

    def test_per_case_manifests_written(self):
        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(ROOT / "scenarios", n_per_scenario=1, seed=6, out_dir=d)
            manifests = list((Path(out["run_dir"]) / "manifests").glob("*.json"))
            self.assertEqual(len(manifests), out["cases"])
            m = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertIn("scenario", m)
            self.assertTrue(m["scenario"]["sha256"])


class _FlakyAdapter:
    """前 N 次调用抛异常，用于验证重试。"""

    name = "flaky"

    def __init__(self, fail_times=1):
        self.fail_times = fail_times
        self.calls = 0

    def run(self, scenario, case):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("transient failure")
        from sim_evidence.adapters.mock_sim import run as mock_run

        return mock_run(scenario, case)


class TestRetryAndTimeout(unittest.TestCase):
    def setUp(self):
        self.lib = load_library(ROOT / "scenarios")
        self.sc = self.lib["highway_lead_brake"]
        self.case = generate_cases(self.sc, n=1, seed=1)[0]
        self.payload = {"scenario": self.sc.to_dict(), "case": self.case.to_dict(), "thresholds": judge.DEFAULT_THRESHOLDS}

    def test_retry_recovers(self):
        fake = _FlakyAdapter(fail_times=1)
        orig = registry.create
        registry.create = lambda name, opts=None: fake
        try:
            ok, bad = scheduler.run_batch([self.payload], workers=1, retries=1)
        finally:
            registry.create = orig
        self.assertEqual(len(ok), 1)
        self.assertEqual(len(bad), 0)
        self.assertEqual(ok[0]["attempts"], 2)

    def test_retry_exhausted_reports_error(self):
        fake = _FlakyAdapter(fail_times=99)
        orig = registry.create
        registry.create = lambda name, opts=None: fake
        try:
            ok, bad = scheduler.run_batch([self.payload], workers=1, retries=1)
        finally:
            registry.create = orig
        self.assertEqual(len(ok), 0)
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]["status"], "error")
        self.assertIn("transient failure", bad[0]["error"])

    def test_serial_timeout_marked(self):
        ok, bad = scheduler.run_batch([self.payload], workers=1, retries=0, timeout=0.000001)
        self.assertEqual(len(ok), 0)
        self.assertEqual(bad[0]["status"], "timeout")

    def test_resume_skips_finished_cases(self):
        with tempfile.TemporaryDirectory() as d:
            first = pipeline.run_suite(ROOT / "scenarios", n_per_scenario=2, seed=7, out_dir=d)
            second = pipeline.run_suite(
                ROOT / "scenarios", n_per_scenario=2, seed=7, out_dir=d, resume=first["run_dir"]
            )
            self.assertEqual(first["run_id"], second["run_id"])
            self.assertEqual(first["cases"], second["cases"], "续跑不应重复或丢失用例")


if __name__ == "__main__":
    unittest.main()
