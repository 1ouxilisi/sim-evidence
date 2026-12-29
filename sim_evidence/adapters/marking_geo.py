"""把 CARLA 的世界坐标投成 (s, lat)，供导向标线判据使用。

为什么要有这一层：`markings.py` 的判据是纯几何的，输入只有 (s, lat) 两个数。
mock 侧天然就有这两个数（场景本身就是 Frenet 描述），CARLA 侧没有——车在那里
是一串世界坐标。不把这步接上，6.2 c) 就永远只能"在 mock 口径下成立"。

坐标定义（与场景标注必须一致，否则判据再对也判错）：

- s：沿行进方向的累积里程，以自车起点为 s0（默认取自场景 ego.s0），单位米。
  用逐帧位移在道路切向上的投影累加，而不是 waypoint.s——后者在路口会重置。
- lat：相对**起始车道中心线**的横向偏移，左为正。不是相对"当前所在车道"的
  中心线；车换到左道后 lat 应该约等于一个车道宽，而不是回到 0。

lat 拆成两段算：`车道序号偏移` + `车道内偏移`。前者由车道链（沿左右历遍）
得到，后者由当前 waypoint 中心点投到车的向量得到。这样换道过程中压线的
中间态也是连续的，不会出现"跨过车道线那一帧跳 3.5 m"。

本模块不 import carla（只用 Waypoint 的公开属性和 Vector3 运算），可配 stub 单测。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

DEFAULT_LANE_WIDTH = 3.5
MAX_CHAIN = 8


def _key(wp: Any) -> Tuple[Any, Any]:
    return (getattr(wp, "road_id", None), getattr(wp, "lane_id", None))


def _lw(wp: Any) -> float:
    return float(getattr(wp, "lane_width", DEFAULT_LANE_WIDTH) or DEFAULT_LANE_WIDTH)


def _dot(a: Any, b: Any) -> float:
    return float(a.x) * float(b.x) + float(a.y) * float(b.y)


class LaneReference:
    """以某条车道中心线为原点的 (s, lat) 投影器。

    ref_wp 传自车起点所在车道的 waypoint（CARLA adapter 里的 base_wp）。
    """

    def __init__(self, map_: Any, ref_wp: Any, s0: float = 0.0):
        self._map = map_
        self._s = float(s0)
        self._prev: Optional[Tuple[float, float]] = None
        self._errors = 0
        self.chain: Dict[Tuple[Any, Any], float] = {}
        self._build_chain(ref_wp)

    def _build_chain(self, ref_wp: Any) -> None:
        """沿左右历遍，记下每条车道的 center-offset（左正）。

        相邻车道中心间距用两者车道宽的均值，不是写死 3.5——CARLA 的
        Town 里车道宽从 2.8 到 4.0 都有，写死会让 lat 系统性偏几十厘米。
        """
        self.chain[_key(ref_wp)] = 0.0
        cur, off = ref_wp, 0.0
        for _ in range(MAX_CHAIN):
            nxt = _safe(cur, "get_left_lane")
            if nxt is None:
                break
            off += (_lw(cur) + _lw(nxt)) / 2.0
            self.chain[_key(nxt)] = off
            cur = nxt
        cur, off = ref_wp, 0.0
        for _ in range(MAX_CHAIN):
            nxt = _safe(cur, "get_right_lane")
            if nxt is None:
                break
            off -= (_lw(cur) + _lw(nxt)) / 2.0
            self.chain[_key(nxt)] = off
            cur = nxt

    def sample(self, location: Any) -> Tuple[Optional[float], Optional[float]]:
        """返回 (s, lat)。任一算不出来就返回 None，绝不用 0 顶替。

        0 是有物理含义的数（正好在参考线上），拿它顶替"没算出来"，会让
        "贴着中心线跑"和"根本没采到"在报告里长得一样。
        """
        from .road import project  # 避免循环导入

        wp = project(self._map, location)
        if wp is None:
            self._errors += 1
            return None, None

        x, y = float(location.x), float(location.y)
        if self._prev is not None:
            try:
                fwd = wp.transform.get_forward_vector()
                self._s += (x - self._prev[0]) * float(fwd.x) + (y - self._prev[1]) * float(fwd.y)
            except Exception:
                self._errors += 1
        self._prev = (x, y)

        off = self.chain.get(_key(wp))
        if off is None:
            # 车开出了建链范围（跨 road 或超出 8 条道）。此时 lat 无定义，
            # 报 None 让判据判"判不了"，不要猜。
            self._errors += 1
            return self._s, None

        try:
            rp = wp.transform.get_right_vector()
            d = location - wp.transform.location
            lat_in = -_dot(d, rp)
        except Exception:
            self._errors += 1
            return self._s, None
        return self._s, off + lat_in

    @property
    def errors(self) -> int:
        return self._errors

    @property
    def lane_count(self) -> int:
        return len(self.chain)


def _safe(wp: Any, name: str) -> Any:
    try:
        return getattr(wp, name)()
    except Exception:
        return None


class MarkingProbe:
    """帧级探针：给 CARLA adapter 用，逐帧写 ego_s / marking_lat。"""

    def __init__(self, map_: Any, ref_wp: Any, s0: float = 0.0):
        self.ref = LaneReference(map_, ref_wp, s0=s0)
        self.usable = self.ref.lane_count >= 1
        self._lat_min: Optional[float] = None
        self._lat_max: Optional[float] = None
        self._s_max: Optional[float] = None

    def annotate(self, frame: Dict[str, Any], location: Any) -> Dict[str, Any]:
        s, lat = self.ref.sample(location)
        if s is not None:
            frame["ego_s"] = round(float(s), 4)
        if lat is not None:
            frame["marking_lat"] = round(float(lat), 4)
            self._lat_min = lat if self._lat_min is None else min(self._lat_min, lat)
            self._lat_max = lat if self._lat_max is None else max(self._lat_max, lat)
        if s is not None:
            self._s_max = s if self._s_max is None else max(self._s_max, s)
        return frame

    def summary(self) -> Dict[str, Any]:
        # 轨迹包络：真机第一次跑完，靠它决定导流区标在哪，而不是凭猜。
        # 标注是人工的，凭猜画出来的几何会让判据在真机上直接判错。
        return {
            "marking_lanes": self.ref.lane_count,
            "marking_probe_errors": self.ref.errors,
            "marking_lat_min": None if self._lat_min is None else round(self._lat_min, 3),
            "marking_lat_max": None if self._lat_max is None else round(self._lat_max, 3),
            "marking_s_max": None if self._s_max is None else round(self._s_max, 3),
        }
