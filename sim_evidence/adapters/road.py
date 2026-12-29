"""路线投影层：把场景的 (s, lane) 语义落到真实道路几何上。

为什么必须单独做一层：场景是 Frenet 描述（沿路纵向距离 + 车道号），
而仿真器要的是世界坐标位姿。直线道路用"前向偏移"凑合一下还行，一进弯道
就全错——车会摆在路外面，或摆在弯道切线上，横纵向指标全失真。

约定：
- s 沿道路参考线，单位米，从自车起点起算；
- lane > 0 表示左侧车道，lane < 0 表示右侧；0 为自车所在车道；
- 纵向距离取路线的 s 差值（弯道上准确），横向取局部右向量的几何投影。

本模块只依赖 CARLA 的 Waypoint / Map 接口，不 import carla 本体，
所以可以配 stub 做单元测试。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

LANE_WIDTH = 3.5


def project(map_, location) -> Optional[Any]:
    """把世界坐标投到最近车道参考线上。"""
    try:
        return map_.get_waypoint(location, project_to_road=True)
    except TypeError:
        return map_.get_waypoint(location)
    except Exception:
        return None


def advance(wp, distance: float, chunk: float = 25.0) -> Any:
    """沿参考线前进 distance 米。分段调用 next()，避免路口处一次跨太远。"""
    remaining = max(0.0, float(distance))
    cur = wp
    guard = 0
    while remaining > 1e-3 and guard < 2000:
        step = min(remaining, chunk)
        nxt = cur.next(step)
        if not nxt:
            break
        cur = nxt[0]
        remaining -= step
        guard += 1
    return cur


def shift_lane(wp, lane: int) -> Any:
    """切换车道。lane > 0 向左，lane < 0 向右；越界时返回原车道。"""
    cur = wp
    for _ in range(abs(int(lane))):
        try:
            nxt = cur.get_left_lane() if lane > 0 else cur.get_right_lane()
        except Exception:
            nxt = None
        if nxt is None:
            break
        cur = nxt
    return cur


def pose(map_, base_wp, s: float, lane: int = 0):
    """按 (s, lane) 求世界位姿：先在车道上平移，再沿参考线前进。"""
    wp = shift_lane(base_wp, lane)
    if s:
        wp = advance(wp, s)
    tf = wp.transform
    loc = tf.location
    new_loc = type(loc)(x=loc.x, y=loc.y, z=loc.z + 0.3)
    return type(tf)(location=new_loc, rotation=tf.rotation)


def relative(map_, ego_loc, other_loc, fallback_right=None, fallback_fwd=None) -> Tuple[float, float]:
    """求他车相对自车的 (纵向, 横向)，左为正。

    纵向用参考线 s 差，弯道上仍然准确；横向用局部右向量投影，符号取反成"左为正"。
    两个点不在同一条 road 上时退回平面投影，并让调用方知道精度下降。
    """
    we = project(map_, ego_loc)
    wo = project(map_, other_loc)
    same_road = (
        we is not None
        and wo is not None
        and getattr(we, "road_id", None) == getattr(wo, "road_id", None)
    )
    if same_road:
        lon = float(wo.s) - float(we.s)
        # 横向用车道号差：弯道上几何投影会把同车道前车算成偏出十几米，
        # 这正是不做路线计算时"弯道假失败"的来源。
        lat = (float(wo.lane_id) - float(we.lane_id)) * lane_width_of(we)
        # 车道号差在换道过程中会"假保持"：目标车正在从邻道切进来，车已经压到
        # 本车道半边（几何偏移 1.1 m），lane_id 却还是邻道的，差值恒等于一个
        # 车道宽，判定器就一直认不出它是"本车道前车"，min_gap 恒为 None。
        # 反过来，几何投影在弯道上会把同车道前车算成偏出十几米（"弯道假失败"）。
        # 两者各有盲区，取绝对值更小的那个：直道和换道段听几何的，弯道听车道号的。
        rp = None
        try:
            rp = we.transform.get_right_vector()
        except Exception:
            rp = None
        if rp is not None:
            d = other_loc - ego_loc
            geo = -(d.x * rp.x + d.y * rp.y)
            if abs(geo) < abs(lat):
                lat = geo
        return lon, lat
    lon = float("nan")

    rp = None
    if we is not None:
        try:
            rp = we.transform.get_right_vector()
        except Exception:
            rp = None
    rp = rp or fallback_right

    if rp is None:
        return lon, float("nan")
    d = other_loc - ego_loc
    lat = -(d.x * rp.x + d.y * rp.y)
    if math.isnan(lon):
        fwd = fallback_fwd
        if fwd is None:
            return lon, lat
        lon = d.x * fwd.x + d.y * fwd.y + d.z * fwd.z
    return lon, lat


def lane_width_of(wp) -> float:
    return float(getattr(wp, "lane_width", LANE_WIDTH) or LANE_WIDTH)


def lane_state(map_, loc, half_car_width: float = 0.9) -> Optional[dict]:
    """自车中心相对所在车道的横向状态，用于 6.2 a) / 4.3 e)。

    余量 margin = 半车道宽 −(|中心横向偏移| + 半车宽)。margin < 0 表示
    车轮外沿已经越过车道边界线，也就是"骑轧车道线"。这一项必须用外沿
    而不是质心：车宽 1.8 m、车道 3.5 m，质心最多只能偏到边界，外沿早就
    压出去了，用质心判永远判不出骑轧。

    solid 是"此处禁止变道"的代理：OpenDRIVE 里 LaneChange.None 表示两侧
    都是实线。这是代理判据，不是标线类型真值——导流线、路口待转区这类
    特殊标线它识别不了，报告里必须写明，不能当成实线真值用。
    """
    wp = project(map_, loc)
    if wp is None:
        return None
    rp = None
    try:
        rp = wp.transform.get_right_vector()
    except Exception:  # noqa: BLE001
        rp = None
    if rp is None:
        return None
    d = loc - wp.transform.location
    off = -(d.x * rp.x + d.y * rp.y)  # 左为正
    half_lane = lane_width_of(wp) / 2.0
    margin = half_lane - (abs(off) + float(half_car_width))

    # CARLA 的 lane_change 是分左右侧的，不能只看"是不是 None"：
    #   Both  = 两侧可自由变道
    #   Left  = 只能向左变道 → 右边界是实线
    #   Right = 只能向右变道 → 左边界是实线
    #   None  = 两侧都是实线
    # 只判 None 会把"右侧实线向左可越"当成两侧都能越，越右侧实线就漏判了。
    lc = str(getattr(wp, "lane_change", "") or "").upper()
    allow_left = ("LEFT" in lc) or ("BOTH" in lc)
    allow_right = ("RIGHT" in lc) or ("BOTH" in lc)
    crossed = margin < 0
    solid_cross = False
    if crossed:
        solid_cross = not (allow_left if off > 0 else allow_right)

    try:
        limit = float(getattr(wp, "speed_limit", 0.0) or 0.0)
    except (TypeError, ValueError):
        limit = 0.0
    return {
        "lat": off,
        "margin": margin,
        "crossed": crossed,
        "solid_cross": solid_cross,
        "road_id": getattr(wp, "road_id", None),
        "speed_limit_kmh": limit,
        "lane_width": half_lane * 2.0,
    }


def speed_limits(map_) -> Dict[int, float]:
    """从 OpenDRIVE 解析每条 road 的限速（km/h）。

    CARLA 0.9.15 的 Waypoint 没有 speed_limit 属性（实测 AttributeError），
    唯一能拿到真值的路径是 map.to_opendrive() 里的 <speed max unit>。
    单位要换算：Town05 标的是 55 mph（≈88.5 km/h），不是 km/h——
    直接当 km/h 用会把限速放大 1.6 倍，超速就永远判不出来。

    解析失败返回空 dict，调用方退回场景声明值，并把这个来源写进报告。
    """
    try:
        xml = map_.to_opendrive()
        root = ET.fromstring(xml)
    except Exception:  # noqa: BLE001
        return {}
    out: Dict[int, float] = {}
    for rd in root.iter("road"):
        rid = rd.get("id")
        sp = rd.find(".//speed")
        if rid is None or sp is None:
            continue
        try:
            v = float(sp.get("max"))
        except (TypeError, ValueError):
            continue
        unit = (sp.get("unit") or "m/s").strip().lower()
        if unit == "mph":
            v *= 1.609344
        elif unit == "m/s":
            v *= 3.6
        try:
            out[int(rid)] = v
        except (TypeError, ValueError):
            continue
    return out
