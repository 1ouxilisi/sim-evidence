"""M18：实车数据接口。

这条线最容易变成"看起来很专业但什么都没证明"：读个 CSV、画个对比图、
写一句"相关性良好"。测试要防的正是这个——
  1. 烂数据必须被拒，不能"尽量算一下"；
  2. 对齐方式必须说清，不能偷偷把差异抹平；
  3. 结论必须停在"开环一致"，不能自己升格成"实车验证通过"。
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from sim_evidence import realdata as rd
from sim_evidence.adapters import registry
from sim_evidence.generator import generate_cases
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")
SAMPLE = ROOT / "data" / "samples" / "real_highway_brake.csv"


def write_log(rows, suffix=".csv", meta=None):
    d = Path(tempfile.mkdtemp())
    p = d / f"log{suffix}"
    if suffix == ".jsonl":
        p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    else:
        head = ",".join(rows[0].keys())
        body = "\n".join(",".join(str(r[k]) for k in rows[0]) for r in rows)
        p.write_text(head + "\n" + body, encoding="utf-8")
    if meta is not None:
        (d / "log.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return p


def ramp(n=120, hz=20.0, v0=20.0, decel=0.0, at=1.0):
    rows = []
    for i in range(n):
        t = round(i / hz, 4)
        v = v0 - (decel * max(0.0, t - at) if decel else 0.0)
        rows.append({"t": t, "v": round(max(0.0, v), 3)})
    return rows


class LoadTest(unittest.TestCase):
    def test_csv_with_alias_headers(self):
        p = write_log([{"time": 0.0, "speed": 10.0}, {"time": 0.1, "speed": 9.5}])
        log = rd.load_log(p)
        self.assertTrue(log["available"])
        self.assertEqual(10.0, log["frames"][0]["v"])

    def test_jsonl_supported(self):
        p = write_log([{"t": 0.0, "v": 10.0}, {"t": 0.1, "v": 9.0}], suffix=".jsonl")
        self.assertTrue(rd.load_log(p)["available"])

    def test_meta_sidecar_is_read(self):
        p = write_log(ramp(40), meta={"synthetic": True, "source": "demo"})
        log = rd.load_log(p)
        self.assertTrue(rd.quality(log)["synthetic"])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            rd.load_log("/tmp/nope_does_not_exist.csv")


class QualityGateTest(unittest.TestCase):
    def test_low_sample_rate_is_refused(self):
        log = rd.load_log(write_log(ramp(40, hz=5.0)))
        q = rd.quality(log)
        self.assertFalse(q["ok"])
        self.assertTrue(any("采样率" in x for x in q["issues"]))

    def test_gap_heavy_log_is_refused(self):
        rows = ramp(200)
        for i in range(100, 200, 2):
            rows[i]["t"] = rows[i - 1]["t"]  # 制造大量重复/缺口
        q = rd.quality(rd.load_log(write_log(rows)))
        self.assertFalse(q["ok"])

    def test_missing_speed_is_refused(self):
        rows = [{"t": i / 20.0, "a": -1.0} for i in range(60)]
        q = rd.quality(rd.load_log(write_log(rows)))
        self.assertFalse(q["ok"])
        self.assertTrue(any("车速" in x for x in q["issues"]))

    def test_missing_accel_is_warning_not_blocker(self):
        q = rd.quality(rd.load_log(write_log(ramp(120))))
        self.assertTrue(q["ok"])
        self.assertTrue(any("加速度" in x for x in q["warnings"]))

    def test_accel_from_difference_when_missing(self):
        rows = [{"t": i / 20.0, "v": max(0.0, 20.0 - 3.0 * i / 20.0)} for i in range(120)]
        frames = rd.load_log(write_log(rows))["frames"]
        acc = rd._accel_series(frames)
        self.assertTrue(acc)
        self.assertAlmostEqual(-3.0, acc[5][1], places=1)


class CompareTest(unittest.TestCase):
    def _sim(self):
        sc = LIB["highway_lead_brake"]
        case = generate_cases(sc, n=1, seed=20261204)[0]
        return registry.create("mock", {}).run(sc, case)["frames"]

    def test_identical_curve_is_consistent(self):
        sim = self._sim()
        rows = [{"t": f["t"], "v": f["ego_v"]} for f in sim]  # 20 Hz 全量，避免采样率门槛误伤
        rep = rd.compare(rd.load_log(write_log(rows)), sim)
        self.assertTrue(rep["available"])
        self.assertTrue(rep["consistent"])
        self.assertLess(rep["speed"]["rmse"], 1e-6)

    def test_injected_delay_shows_up_in_trigger_mode(self):
        """样例里制动晚 120 ms：trigger 对齐下不该被抹平，应该表现为车速偏差。"""
        sim = self._sim()
        rep = rd.compare(rd.load_log(SAMPLE), sim)
        self.assertTrue(rep["available"])
        self.assertEqual("trigger", rep["anchor"])
        self.assertEqual(0.0, rep["shift_s"])
        self.assertGreater(rep["speed"]["rmse"], 0.05)

    def test_estimate_mode_recovers_the_delay(self):
        sim = self._sim()
        rep = rd.compare(rd.load_log(SAMPLE), sim, anchor="estimate")
        self.assertAlmostEqual(-0.12, rep["shift_s"], places=2)
        self.assertTrue(rep["ambiguous_shift"])

    def test_bad_data_returns_unavailable_not_a_number(self):
        sim = self._sim()
        rows = [{"t": i / 4.0, "v": 20.0} for i in range(10)]  # 4 Hz
        rep = rd.compare(rd.load_log(write_log(rows)), sim)
        self.assertFalse(rep["available"])
        self.assertIn("质量", rep["reason"])

    def test_short_overlap_is_reported(self):
        sim = self._sim()
        rows = [{"t": i / 20.0, "v": 20.0} for i in range(10)]  # 0.5 s
        rep = rd.compare(rd.load_log(write_log(rows)), sim)
        self.assertFalse(rep["available"])

    def test_report_states_synthetic_loudly(self):
        sim = self._sim()
        rep = rd.compare(rd.load_log(SAMPLE), sim)
        html = rd.render_html(rep)
        self.assertIn("合成的", html)
        self.assertIn("开环一致性", html)
        self.assertIn("6.2.1.9.2", html)


if __name__ == "__main__":
    unittest.main()
