"""6.2 c) 导向标线：几何与判据。

这条判据的风险不在算法，在"标注"。所以测试守两件事：
  1. 几何判定本身不能有歧义（边界点算不算压线、车身四角怎么算）
  2. 没标注时必须判"无法判定"，绝不能被当成"通过"
"""
from __future__ import annotations

import unittest

from sim_evidence import clausejudge
from sim_evidence.markings import Markings, check, point_in_polygon, rect_corners

SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (0.0, 4.0)]


class PolygonTest(unittest.TestCase):
    def test_inside(self):
        self.assertTrue(point_in_polygon((5, 2), SQUARE))

    def test_outside(self):
        self.assertFalse(point_in_polygon((15, 2), SQUARE))
        self.assertFalse(point_in_polygon((5, 9), SQUARE))

    def test_on_edge_counts_as_inside(self):
        # 压线就是违规，不能因为"恰好压在边上"就放过
        self.assertTrue(point_in_polygon((0, 2), SQUARE))
        self.assertTrue(point_in_polygon((5, 0), SQUARE))

    def test_degenerate_polygon_is_not_inside(self):
        self.assertFalse(point_in_polygon((0, 0), [(0, 0), (1, 1)]))


class RectTest(unittest.TestCase):
    def test_corners_use_vehicle_size(self):
        cs = rect_corners(10.0, 0.0)
        self.assertEqual(4, len(cs))
        self.assertAlmostEqual(10.0 - 2.3, min(c[0] for c in cs), places=6)
        self.assertAlmostEqual(0.9, max(c[1] for c in cs), places=6)


class CheckTest(unittest.TestCase):
    def test_empty_markings_not_applicable(self):
        r = check([{"t": 0, "ego_s": 0}], Markings())
        self.assertFalse(r["applicable"])

    def test_chevron_covering_lane_triggers(self):
        m = Markings(chevrons=[[(-5, -2), (5, -2), (5, 2), (-5, 2)]])
        frames = [{"t": i * 0.1, "ego_s": 0.0} for i in range(5)]
        r = check(frames, m)
        self.assertGreater(r["chevron_frames"], 0)
        self.assertIsNotNone(r["chevron_first_at"])

    def test_chevron_beside_lane_does_not_trigger(self):
        # 导流区在右侧 1.6 m 以外，车身半宽 0.9 m → 不该碰
        m = Markings(chevrons=[[(-5, 1.6), (5, 1.6), (5, 3.2), (-5, 3.2)]])
        frames = [{"t": i * 0.1, "ego_s": 0.0} for i in range(5)]
        self.assertEqual(0, check(frames, m)["chevron_frames"])

    def test_vehicle_length_matters(self):
        # 车头压进导流区也算：只看质心会晚 2.3 m 才报警
        m = Markings(chevrons=[[(3.0, -2), (10, -2), (10, 2), (3.0, 2)]])
        r = check([{"t": 0, "ego_s": 1.0}], m)
        self.assertEqual(1, r["chevron_frames"])

    def test_arrow_conflict_only_when_turning_against_allowed(self):
        m = Markings(arrows=[{"s": 20.0, "lane": 0, "allowed": ["left"]}])
        # 直行通过：记事件但不判冲突（无法区分"本就要直行"与"临时改道"）
        straight = check([{"t": 0, "ego_s": 19.0}, {"t": 1, "ego_s": 21.0}], m)
        self.assertEqual(0, straight["arrow_conflicts"])
        self.assertEqual("not_judged", straight["arrow_events"][0]["verdict"])
        # 向右打：与"只允许左转"冲突
        right = check([{"t": 0, "ego_s": 19.0, "lat": 0.0},
                       {"t": 1, "ego_s": 21.0, "lat": -1.2}], m,
                      lat_of=lambda f: f.get("lat", 0.0))
        self.assertEqual(1, right["arrow_conflicts"])


class JudgeTest(unittest.TestCase):
    def _row(self, metrics):
        rows = [r for r in clausejudge.check_all(metrics, 60)
                if r["clause"] == "6.2" and r["item"] == "c)"]
        self.assertEqual(1, len(rows))
        return rows[0]

    def test_no_marking_is_not_evaluable_not_pass(self):
        # 没标注 ≠ 没违规。这条如果判 pass，整个条款就恒真了。
        r = self._row({})
        self.assertEqual(clausejudge.NE, r["state"])

    def test_clean_run_passes_with_source(self):
        r = self._row({"marking": {"applicable": True, "source": "manual",
                                   "chevron_frames": 0, "arrow_events": []}})
        self.assertEqual(clausejudge.PASS, r["state"])
        self.assertIn("人工标注", r["evidence"])

    def test_intrusion_fails(self):
        r = self._row({"marking": {"applicable": True, "source": "manual",
                                   "chevron_frames": 43, "chevron_first_at": 2.3,
                                   "chevron_severity": 1.0}})
        self.assertEqual(clausejudge.FAIL, r["state"])
        self.assertIn("43", r["evidence"])

    def test_arrow_conflict_fails(self):
        r = self._row({"marking": {"applicable": True, "source": "manual",
                                   "chevron_frames": 0, "arrow_conflicts": 1,
                                   "arrow_events": [{"s": 20.0, "direction": "right",
                                                     "allowed": ["left"], "verdict": "conflict"}]}})
        self.assertEqual(clausejudge.FAIL, r["state"])


if __name__ == "__main__":
    unittest.main()
