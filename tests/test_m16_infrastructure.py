"""基础设施几何：6.2 d) 与 4.3 f) 的证据来源。

要证明三件事：
1. AABB 间隙算得对（分开、相切、重叠、斜置都要对）；
2. 场景没布置 → 不涉及，不能判通过（"没东西可撞"不等于"没撞"）；
3. 布置了但没生成 / 没采到 → 判不了，缺件时结论要带上"对其他几处不成立"。
"""
from __future__ import annotations

import math

import pytest

from sim_evidence import clausejudge as cj
from sim_evidence import geom


def test_aabb_of_axis_aligned_car():
    # 4.5 m 长、1.8 m 宽、不转向
    b = geom.aabb(10.0, 5.0, 2.25, 0.9, 0.0)
    assert b == pytest.approx((7.75, 4.1, 12.25, 5.9))


def test_aabb_of_rotated_car_is_bigger():
    """斜置 45° 时 AABB 半宽是 (ex+ey)/√2，比正视时大——这是保守的来源。"""
    b = geom.aabb(0.0, 0.0, 2.25, 0.9, 45.0)
    hx = (2.25 + 0.9) / math.sqrt(2)
    assert b[2] == pytest.approx(hx)
    assert b[3] == pytest.approx(hx)


def test_gap_of_separated_boxes():
    a = (0.0, 0.0, 1.0, 1.0)
    b = (4.0, 0.0, 5.0, 1.0)
    assert geom.gap(a, b) == pytest.approx(3.0)


def test_gap_is_euclidean_on_corner():
    a = (0.0, 0.0, 1.0, 1.0)
    b = (3.0, 3.0, 4.0, 4.0)
    assert geom.gap(a, b) == pytest.approx(math.hypot(2.0, 2.0))


def test_gap_touching_is_zero():
    a = (0.0, 0.0, 1.0, 1.0)
    b = (1.0, 0.0, 2.0, 1.0)
    assert geom.gap(a, b) == pytest.approx(0.0)


def test_gap_overlap_is_negative():
    """重叠返回负值，绝对值是较浅那一轴的重叠深度。"""
    a = (0.0, 0.0, 2.0, 2.0)
    b = (1.5, 1.4, 3.0, 3.0)   # x 重叠 0.5，y 重叠 0.6 → 取 0.5
    assert geom.gap(a, b) == pytest.approx(-0.5)


def test_gap_is_symmetric():
    a = (0.0, 0.0, 1.0, 1.0)
    b = (2.0, 0.5, 3.0, 1.5)
    assert geom.gap(a, b) == pytest.approx(geom.gap(b, a))


def _row(rows, clause, item):
    return next(r for r in rows if r["clause"] == clause and r["item"] == item)


def test_62d_not_applicable_when_no_props():
    m = {"props_total": 0, "props_spawned": 0, "min_prop_gap": None}
    r = _row(cj.check_ch6(m, 60.0), "6.2", "d)")
    assert r["state"] == cj.NA and "未布置" in r["evidence"]


def test_62d_not_evaluable_when_nothing_spawned():
    """场景写了三根护栏、一根没生成：不能判通过，也不能说车没撞。"""
    m = {"props_total": 3, "props_spawned": 0, "props_missing": 3, "min_prop_gap": None}
    r = _row(cj.check_ch6(m, 60.0), "6.2", "d)")
    assert r["state"] == cj.NE and "一处都没生成" in r["evidence"]


def test_62d_pass_with_positive_gap():
    m = {"props_total": 2, "props_spawned": 2, "props_missing": 0, "min_prop_gap": 0.71}
    r = _row(cj.check_ch6(m, 60.0), "6.2", "d)")
    assert r["state"] == cj.PASS and "保守下界" in r["evidence"]


def test_62d_fail_on_overlap():
    m = {"props_total": 2, "props_spawned": 2, "props_missing": 0, "min_prop_gap": -0.12}
    r = _row(cj.check_ch6(m, 60.0), "6.2", "d)")
    assert r["state"] == cj.FAIL and "重叠" in r["evidence"]


def test_62d_partial_spawn_limits_the_claim():
    m = {"props_total": 3, "props_spawned": 2, "props_missing": 1, "min_prop_gap": 0.5}
    r = _row(cj.check_ch6(m, 60.0), "6.2", "d)")
    assert r["state"] == cj.PASS
    assert "1 处未生成" in r["evidence"] and "不成立" in r["evidence"]


def test_43f_is_record_only():
    m = {"props_total": 2, "props_spawned": 2, "min_prop_gap": 0.5}
    r = _row(cj.check_record(m), "4.3", "f)")
    assert r["state"] == cj.PASS
    assert "记录项只判是否记录" in r["evidence"]
    assert "6.2 d)" in r["evidence"]


def test_43f_not_evaluable_without_props():
    r = _row(cj.check_record({"props_total": 0, "props_spawned": 0}), "4.3", "f)")
    assert r["state"] == cj.NE


def test_prop_contact_rule_maps_to_verdict():
    """6.2 d) 判失败必须变成一条 Verdict，否则报告封面和矩阵会打架。"""
    rows = [{"clause": "6.2", "item": "d)", "requirement": "不与道路基础设施发生碰撞",
             "state": cj.FAIL, "evidence": "外轮廓与基础设施最小间隙 -0.2 m", "missing": ""}]
    v = cj.as_verdicts(rows)
    assert len(v) == 1 and v[0].rule == "S62d_infrastructure"
