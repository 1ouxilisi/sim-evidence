"""条款级三态判定的守卫测试。

这组测试盯的不是"算得对不对"，而是"有没有把判不了的写成通过"。
后者才是这类工具最容易犯、也最致命的错。
"""
import unittest

from sim_evidence import clausejudge as cj


def _rows(clause, item, metrics, speed_limit=60.0, infra=False):
    if clause == "F.4.4":
        rows = cj.check_f4_4(metrics)
    elif clause == "6.2":
        rows = cj.check_ch6(metrics, speed_limit, infra)
    else:
        raise AssertionError(clause)
    for r in rows:
        if r["item"] == item:
            return r
    raise AssertionError(f"没找到 {clause} {item}")


class F44Test(unittest.TestCase):
    def test_a_pass_when_no_collision(self):
        r = _rows("F.4.4", "a)", {"collision": False, "min_gap": 2.6})
        self.assertEqual(cj.PASS, r["state"])

    def test_a_fail_on_collision(self):
        r = _rows("F.4.4", "a)", {"collision": True, "min_gap": 0.0})
        self.assertEqual(cj.FAIL, r["state"])

    def test_b_is_never_evaluable(self):
        # b) 需要 ADS 介入请求 / MRC 信号。哪怕别的指标全绿，这一项也只能是"判不了"。
        r = _rows("F.4.4", "b)", {"collision": False, "min_gap": 9.9})
        self.assertEqual(cj.NE, r["state"])
        self.assertTrue(r["missing"])

    def test_c_uses_duration_not_final_speed(self):
        # 中途停过 25 s、最后又起步：终点车速正常，但条款判的是过程
        r = _rows("F.4.4", "c)", {"max_stop_duration_s": 25.0, "stopped": False})
        self.assertEqual(cj.FAIL, r["state"])

    def test_c_pass_under_threshold(self):
        r = _rows("F.4.4", "c)", {"max_stop_duration_s": 19.9})
        self.assertEqual(cj.PASS, r["state"])

    def test_c_missing_data_is_not_evaluable(self):
        r = _rows("F.4.4", "c)", {})
        self.assertEqual(cj.NE, r["state"])


class Ch6Test(unittest.TestCase):
    def test_b_fail_on_overspeed(self):
        r = _rows("6.2", "b)", {"max_speed_kmh": 61.0}, 60.0)
        self.assertEqual(cj.FAIL, r["state"])

    def test_b_no_implicit_tolerance(self):
        # 标准未给容差，工具不得自发放宽
        r = _rows("6.2", "b)", {"max_speed_kmh": 60.1}, 60.0)
        self.assertEqual(cj.FAIL, r["state"])

    def test_b_pass_at_limit(self):
        r = _rows("6.2", "b)", {"max_speed_kmh": 60.0}, 60.0)
        self.assertEqual(cj.PASS, r["state"])

    def test_b_missing_limit(self):
        r = _rows("6.2", "b)", {"max_speed_kmh": 40.0}, None)
        self.assertEqual(cj.NE, r["state"])

    def test_d_not_applicable_without_infrastructure(self):
        r = _rows("6.2", "d)", {}, infra=False)
        self.assertEqual(cj.NA, r["state"])

    def test_a_c_e_are_not_evaluable(self):
        for item in ("a)", "c)", "e)"):
            r = _rows("6.2", item, {"max_speed_kmh": 40.0})
            self.assertEqual(cj.NE, r["state"], item)


class SummaryTest(unittest.TestCase):
    def test_two_ratios_are_kept_apart(self):
        rows = [
            {"state": cj.PASS}, {"state": cj.FAIL},
            {"state": cj.NE}, {"state": cj.NE}, {"state": cj.NA},
        ]
        s = cj.summarize(rows)
        self.assertEqual(5, s["total"])
        self.assertEqual(2, s["judged"])
        self.assertEqual(0.4, s["judged_of_total"])
        # 去掉不适用的那一项，可判比例才是 2/4
        self.assertEqual(0.5, s["judged_of_applicable"])

    def test_empty(self):
        s = cj.summarize([])
        self.assertIsNone(s["judged_of_total"])


if __name__ == "__main__":
    unittest.main()


def test_62b_speed_limit_fails_when_over():
    """6.2 b) 用的是"实测最高车速 vs 限速"的严格比较，标准没给容差。"""
    from sim_evidence import clausejudge as cj
    rows = cj.check_ch6({"max_speed_kmh": 43.2, "speed_limit_kmh": 30.0}, 30.0)
    b = [r for r in rows if r["item"] == "b)"][0]
    assert b["state"] == cj.FAIL
    assert "43.2" in b["evidence"] and "30.0" in b["evidence"]


def test_62b_speed_limit_uses_map_limit_when_scenario_silent():
    """场景没规定限速时退回地图值，但 evidence 必须标出来源，不能含糊。"""
    from sim_evidence import clausejudge as cj
    rows = cj.check_all({"max_speed_kmh": 20.0, "speed_limit_kmh": 30.0})
    b = [r for r in rows if r["clause"] == "6.2" and r["item"] == "b)"][0]
    assert b["state"] == cj.PASS
    assert "OpenDRIVE" in b["evidence"]


def test_62a_solid_line_cross_fails_but_dashed_passes():
    """6.2 a) 只管实线：越虚线不算违规，越实线才算。"""
    from sim_evidence import clausejudge as cj
    base = {"lane_width_m": 3.5, "min_lane_edge_margin": -0.12}
    dashed = cj.check_ch6(dict(base, lane_edge_cross_frames=9, lane_solid_cross_frames=0), 60.0)
    solid = cj.check_ch6(dict(base, lane_edge_cross_frames=9, lane_solid_cross_frames=9), 60.0)
    a1 = [r for r in dashed if r["item"] == "a)"][0]
    a2 = [r for r in solid if r["item"] == "a)"][0]
    assert a1["state"] == cj.PASS and "可变道" in a1["evidence"]
    assert a2["state"] == cj.FAIL and "实线" in a2["evidence"]


def test_43e_is_record_only_not_compliance():
    """4.3 e) 是记录项：记下来就算满足，但 evidence 要指回 6.2 a) 判合规。"""
    from sim_evidence import clausejudge as cj
    rows = cj.check_record({"min_lane_edge_margin": -0.12,
                            "lane_width_m": 3.5, "lane_edge_cross_frames": 9})
    e = [r for r in rows if r["item"] == "e)"][0]
    assert e["state"] == cj.PASS
    assert "6.2 a)" in e["evidence"]
