"""marking_geo 的单测：用 stub 模拟一条直线多车道，核对 (s, lat) 对不对。

不起 CARLA 也要能测，因为这一层的错误全是"静默"的——lat 差 3.5 m 不会报错，
只会让判据把"在左道"判成"在本道"，结论静悄悄地反了。
"""
from __future__ import annotations

import math

import pytest

from sim_evidence.adapters.marking_geo import LaneReference, MarkingProbe


class V:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def __sub__(self, o):
        return V(self.x - o.x, self.y - o.y, self.z - o.z)


class TF:
    def __init__(self, loc, fwd=(1.0, 0.0, 0.0), right=(0.0, 1.0, 0.0)):
        self.location = loc
        self._f, self._r = V(*fwd), V(*right)

    def get_forward_vector(self):
        return self._f

    def get_right_vector(self):
        return self._r


class WP:
    def __init__(self, road, lane, y, width=3.5):
        self.road_id, self.lane_id, self.lane_width = road, lane, width
        self.transform = TF(V(0.0, y, 0.0))
        self._y = y
        self._w = width
        self._peers = None
        self._idx = None

    def get_left_lane(self):
        return self._neighbor(-1)

    def get_right_lane(self):
        return self._neighbor(+1)

    def _neighbor(self, direction):
        # 必须返回"地图里真实的相邻车道"，不能按自身宽度临时造一个：
        # 车道宽不等时，造出来的邻道宽度是错的，链上的 offset 会静悄悄算错。
        if self._peers is None:
            return None
        i = self._idx + direction  # 列表左→右排列，lane_id 左侧更小
        if 0 <= i < len(self._peers):
            return self._peers[i]
        return None


class Map:
    def __init__(self, lanes):
        self._lanes = lanes

    def get_waypoint(self, loc, project_to_road=True):
        return min(self._lanes, key=lambda w: abs(w._y - loc.y))


def build(widths=(3.5, 3.5, 3.5)):
    """构造一条从左到右的三车道直路，返回 (map, 中心车道 waypoint)。"""
    mid = len(widths) // 2
    lanes = []
    y = 0.0
    center = None
    for i, w in enumerate(widths):
        off = i - mid
        # 车道 y：中心车道 y=0，往左 y 变负
        if off < 0:
            y = sum(widths[max(0, mid + off):mid]) * -1.0
        elif off == 0:
            y = 0.0
        else:
            y = sum(widths[mid + 1:mid + 1 + off]) * 1.0
        lanes.append(WP(1, off, y, w))
        if off == 0:
            center = lanes[-1]
    for i, w in enumerate(lanes):
        w._peers, w._idx = lanes, i
    return Map(lanes), center


def test_center_lat_is_zero():
    m, c = build()
    r = LaneReference(m, c)
    s, lat = r.sample(V(0.0, 0.0, 0.0))
    assert s == pytest.approx(0.0)
    assert lat == pytest.approx(0.0)


def test_left_lane_is_one_lane_width():
    m, c = build()
    r = LaneReference(m, c)
    s, lat = r.sample(V(0.0, -3.5, 0.0))
    assert lat == pytest.approx(3.5, abs=1e-6), "在左道应该报 +3.5，不是 0"


def test_right_lane_is_negative():
    m, c = build()
    r = LaneReference(m, c)
    s, lat = r.sample(V(0.0, 3.5, 0.0))
    assert lat == pytest.approx(-3.5, abs=1e-6)


def test_partial_offset_within_lane():
    m, c = build()
    r = LaneReference(m, c)
    s, lat = r.sample(V(0.0, -1.0, 0.0))
    assert lat == pytest.approx(1.0, abs=1e-6), "压线时刻的中间态要连续"


def test_uneven_lane_widths():
    m, c = build(widths=(4.0, 2.8, 2.8))
    r = LaneReference(m, c)
    left = [w for w in m._lanes if w.lane_id == -1][0]
    s, lat = r.sample(V(0.0, left._y, 0.0))
    # 中心道宽 2.8、左道宽 4.0 → 中心间距 (2.8+4.0)/2 = 3.4，不是 3.5
    assert lat == pytest.approx(3.4, abs=1e-6), "车道宽不等时不能用 3.5 顶替"


def test_s_accumulates_along_forward():
    m, c = build()
    r = LaneReference(m, c)
    r.sample(V(0.0, 0.0, 0.0))
    s, _ = r.sample(V(10.0, 0.0, 0.0))
    assert s == pytest.approx(10.0, abs=1e-6)
    s, _ = r.sample(V(25.0, 0.0, 0.0))
    assert s == pytest.approx(25.0, abs=1e-6)


def test_s0_offsets_origin():
    m, c = build()
    r = LaneReference(m, c, s0=120.0)
    s, lat = r.sample(V(0.0, 0.0, 0.0))
    assert s == pytest.approx(120.0)
    assert lat == pytest.approx(0.0)


def test_outside_chain_returns_none_not_zero():
    m, c = build()
    r = LaneReference(m, c)
    # 车道链外：换一张不带这条路的地图
    other = Map([WP(7, 1, 99.0)])
    r2 = LaneReference(other, other._lanes[0])
    r2.chain.clear()
    s, lat = r2.sample(V(0.0, 0.0, 0.0))
    assert lat is None, "算不出来就报 None，绝不能用 0 顶替"
    assert r2.errors >= 1


def test_probe_annotates_frame():
    m, c = build()
    p = MarkingProbe(m, c, s0=5.0)
    f = p.annotate({"t": 0.1}, V(3.0, -3.5, 0.0))
    assert f["ego_s"] == pytest.approx(5.0)
    assert f["marking_lat"] == pytest.approx(3.5, abs=1e-3)
    assert p.summary()["marking_lanes"] >= 3


def test_probe_reports_track_envelope():
    m, c = build()
    p = MarkingProbe(m, c)
    p.annotate({}, V(0.0, -1.2, 0.0))
    p.annotate({}, V(30.0, 0.8, 0.0))
    sm = p.summary()
    assert sm["marking_lat_min"] == pytest.approx(-0.8, abs=1e-3)
    assert sm["marking_lat_max"] == pytest.approx(1.2, abs=1e-3)
    assert sm["marking_s_max"] == pytest.approx(30.0, abs=1e-3)


def test_probe_skips_none_fields():
    m, c = build()
    other = Map([WP(7, 1, 99.0)])
    p = MarkingProbe(other, other._lanes[0])
    p.ref.chain.clear()
    f = p.annotate({}, V(0.0, 0.0, 0.0))
    assert "marking_lat" not in f, "没有 lat 就不要写进去，让下游判 not_evaluable"
