"""M21：OpenSCENARIO 导入。

这一层的验收标准不是"能读 XML"，是**敢把没映射的东西列出来**——
静默忽略一个 Trajectory，报告上一切正常，客户一跑就发现轨迹不对。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import scenario as scen
from sim_evidence import xosc as xo

ROOT = Path(__file__).resolve().parent.parent
X = ROOT / "scenarios" / "xosc"


class ParseTest(unittest.TestCase):
    def test_parse_entities_and_speed(self):
        p = xo.parse_file(X / "acc_lead_brake.xosc")
        self.assertTrue(p["ok"])
        self.assertEqual({"Ego", "Lead"}, set(p["entities"]))
        self.assertAlmostEqual(33.0, p["entities"]["Ego"]["v0"])
        self.assertAlmostEqual(62.0, p["entities"]["Lead"]["x"])

    def test_parse_dynamics_uses_value_attr(self):
        # SpeedActionDynamics 的时长在 value 属性上，不是 duration——踩过
        p = xo.parse_file(X / "acc_lead_brake.xosc")
        sp = [a for a in p["actions"] if a["type"] == "speed"][0]
        self.assertAlmostEqual(6.2, sp["duration"])
        self.assertEqual(0.0, sp["target"])

    def test_action_owner_from_maneuver_group(self):
        # Action 内部没有 EntityRef，归属来自 ManeuverGroup/Actors
        p = xo.parse_file(X / "acc_lead_brake.xosc")
        self.assertEqual("Lead", p["actions"][0]["entity"])

    def test_invalid_xml_reported(self):
        d = Path(tempfile.mkdtemp()) / "bad.xosc"
        d.write_text("<OpenSCENARIO><FileHeader></OpenSCENARIO>", encoding="utf-8")
        p = xo.parse_file(d)
        self.assertFalse(p["ok"])
        self.assertIn("解析失败", p["error"])


class MapTest(unittest.TestCase):
    def test_lead_brake_mapping(self):
        m = xo.to_scenario(xo.parse_file(X / "acc_lead_brake.xosc"))
        self.assertTrue(m["ok"])
        sc = m["scenario"]
        self.assertEqual("full", m["level"])
        self.assertAlmostEqual(33.0, sc["ego"]["v0"])
        lead = sc["actors"][0]
        self.assertEqual("lead", lead["role"])
        self.assertAlmostEqual(62.0, lead["s0"])
        self.assertAlmostEqual(5.0, lead["decel"])     # (31-0)/6.2
        self.assertAlmostEqual(3.0, lead["decel_at"])
        self.assertAlmostEqual(12.0, sc["duration"])   # 取停触发器，不是动作触发时刻

    def test_cutin_mapping(self):
        m = xo.to_scenario(xo.parse_file(X / "urban_cutin.xosc"))
        a = m["scenario"]["actors"][0]
        self.assertEqual("cutin", a["role"])
        self.assertAlmostEqual(2.0, a["lane_change_at"])
        self.assertAlmostEqual(1.3, a["lane_change_duration"])
        self.assertEqual("urban", m["scenario"]["road"]["type"])

    def test_pedestrian_not_reproducible(self):
        m = xo.to_scenario(xo.parse_file(X / "pedestrian_traj.xosc"))
        self.assertEqual("not_reproducible", m["level"])
        self.assertTrue(m["reasons"])

    def test_no_vehicle_entity_fails(self):
        d = Path(tempfile.mkdtemp()) / "empty.xosc"
        d.write_text("<OpenSCENARIO><Entities></Entities></OpenSCENARIO>", encoding="utf-8")
        m = xo.to_scenario(xo.parse_file(d))
        self.assertFalse(m["ok"])

    def test_ego_without_speed_flagged(self):
        d = Path(tempfile.mkdtemp()) / "nospeed.xosc"
        d.write_text("""<OpenSCENARIO><Entities>
          <ScenarioObject name="Ego"><Vehicle><BoundingBox length="4.5"/></Vehicle></ScenarioObject></Entities>
          </OpenSCENARIO>""", encoding="utf-8")
        m = xo.to_scenario(xo.parse_file(d))
        self.assertEqual("not_reproducible", m["level"])
        self.assertTrue(any("初始速度" in r for r in m["reasons"]))


class HonestyTest(unittest.TestCase):
    def test_unknown_element_caught_by_whitelist(self):
        d = Path(tempfile.mkdtemp()) / "new.xosc"
        d.write_text("""<OpenSCENARIO><FileHeader revMajor="1" revMinor="3"/>
          <Entities><ScenarioObject name="Ego"><Vehicle vehicleCategory="car">
            <BoundingBox length="4.5"/><SomeFutureThing a="1"/></Vehicle></ScenarioObject></Entities>
          </OpenSCENARIO>""", encoding="utf-8")
        p = xo.parse_file(d)
        self.assertIn("SomeFutureThing", {u["element"] for u in p["unsupported"]})

    def test_clean_files_have_no_gaps(self):
        for f in ("acc_lead_brake.xosc", "urban_cutin.xosc"):
            p = xo.parse_file(X / f)
            self.assertEqual([], p["unsupported"], f)

    def test_geometric_gap_produces_warning(self):
        m = xo.to_scenario(xo.parse_file(X / "pedestrian_traj.xosc"))
        a = xo.audit(xo.parse_file(X / "pedestrian_traj.xosc"), m)
        self.assertIn("Trajectory", a["unsupported"])
        self.assertTrue(any("轨迹" in n for n in a["notes"]))
        self.assertTrue(any("天气" in n for n in a["notes"]))

    def test_dir_audit_counts(self):
        res = xo.audit_dir(X)
        self.assertEqual(3, res["total"])
        self.assertEqual(2, res["full"])
        self.assertEqual(1, res["not_reproducible"])


class WriteTest(unittest.TestCase):
    def test_written_scenario_passes_validation(self):
        m = xo.to_scenario(xo.parse_file(X / "acc_lead_brake.xosc"))
        d = Path(tempfile.mkdtemp()) / "acc.json"
        d.write_text(json.dumps(m["scenario"], ensure_ascii=False), encoding="utf-8")
        sc = scen.load_scenario(d)
        self.assertEqual(1, len(sc.actors))
        self.assertEqual("imported", sc.source["type"])

    def test_html_states_boundary(self):
        html = xo.render_html(xo.audit_dir(X), {"version": "test"})
        for token in ("OpenSCENARIO 映射体检", "可完整复现", "不判断原场景设计是否合理"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
