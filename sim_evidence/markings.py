"""导向标线几何：6.2 c) 唯一缺的那条判据。

标准原文只有一句"不违反车道导向标线行驶"。这句话要变成判据，必须先回答一个
标准没回答的问题：**什么叫违反**。这里把它拆成两件可观测的事：

1. 进入导流区（chevron）：纯几何，无歧义。车体矩形与多边形相交即算。
2. 车道方向冲突：在"只允许左转"的车道上，通过路口后没有左转。

第 2 条只判"明确冲突"，不判"应该左转却没转"——后者涉及意图推测，
拿它当判据会把"临时改路线"也判成违规，那不成立。

坐标一律用 (s, lat)：沿参考线弧长 + 横向偏移（左正）。用这个坐标系而不是世界
坐标，是为了让 mock 与 CARLA 共用同一份标注——两套引擎的 yaw 定义不同，
世界坐标对不齐，s/lat 对得齐。

**这些几何是人工标注的，不是地图真值。** CARLA 的 OpenDRIVE 里没有箭头语义，
所以标注质量就是判据质量。报告里必须写明 `source`，不能让人误以为是地图给的。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float]

# 车体尺寸，用于把"车辆占多大地方"考虑进去。判据看的是车体是否压线，
# 不是质心是否压线——3.5 m 车道里质心压线时车身早出去半米了。
HALF_WIDTH = 0.9
HALF_LENGTH = 2.3


def point_in_polygon(pt: Point, poly: Sequence[Point]) -> bool:
    """射线法。边界点算"在内"——压线就是违规，不能因为恰好在边上就放过。"""
    x, y = pt
    n = len(poly)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        # 落在边上的快速判断
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 \
                and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < xin:
                inside = not inside
    return inside


def rect_corners(s: float, lat: float,
                 half_len: float = HALF_LENGTH,
                 half_w: float = HALF_WIDTH) -> List[Point]:
    """车体四角，在 (s, lat) 平面里就是轴对齐矩形——因为坐标系已经沿路了。"""
    return [(s - half_len, lat - half_w), (s + half_len, lat - half_w),
            (s + half_len, lat + half_w), (s - half_len, lat + half_w)]


@dataclass
class Markings:
    """一个场景里的导向标线。空对象表示"本场景没有导向标线要求"。"""
    chevrons: List[List[Point]] = field(default_factory=list)
    arrows: List[Dict[str, Any]] = field(default_factory=list)
    source: str = "manual"

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Markings":
        d = d or {}
        chev = [[(float(p[0]), float(p[1])) for p in poly]
                for poly in (d.get("chevrons") or []) if len(poly) >= 3]
        return cls(chevrons=chev, arrows=list(d.get("arrows") or []),
                   source=str(d.get("source") or "manual"))

    def empty(self) -> bool:
        return not self.chevrons and not self.arrows


def check(frames: Iterable[Dict[str, Any]], markings: Markings,
          lat_of=None) -> Dict[str, Any]:
    """逐帧判。返回可直接进 metrics 的一组数。

    lat_of: 从帧里取横向偏移的函数。mock 的帧里有 lane_offset（目标车的），
    ego 的横向偏移默认 0（沿参考线走）；CARLA 侧要传入"投影到参考线后的 lat"。
    """
    if markings.empty():
        return {"applicable": False}

    lat_of = lat_of or (lambda f: 0.0)
    no_lat = 0
    chev_frames = 0
    first_at: Optional[float] = None
    deepest = 0.0
    arrow_conflicts: List[Dict[str, Any]] = []
    prev_lat: Optional[float] = None
    prev_s: Optional[float] = None

    for f in frames:
        s = float(f.get("ego_s", 0.0))
        try:
            _lat = lat_of(f)
        except Exception:
            _lat = None
        if _lat is None:
            # 采不到横向位置就跳过这一帧，且必须计数：把缺采的帧当成
            # "正好在参考线上"（lat=0）会让判据在数据断流时反而判通过。
            no_lat += 1
            continue
        lat = float(_lat)
        # 1. 导流区侵入：四角任一落在多边形内即算
        for poly in markings.chevrons:
            hit = [c for c in rect_corners(s, lat) if point_in_polygon(c, poly)]
            if hit:
                chev_frames += 1
                if first_at is None:
                    first_at = float(f.get("t", 0.0))
                # 侵入深度用"角点到多边形边的最近距离"不划算，
                # 用"有多少个角在里面"作为严重度的粗代理即可，报告里也这么写。
                deepest = max(deepest, len(hit) / 4.0)
                break

        # 2. 车道方向冲突：跨过箭头位置时，看横向变化方向是否被允许
        for arr in markings.arrows:
            a_s = float(arr.get("s", 0.0))
            allowed = {str(x) for x in (arr.get("allowed") or [])}
            if prev_s is None or not (prev_s <= a_s < s):
                continue
            d_lat = lat - (prev_lat if prev_lat is not None else 0.0)
            if abs(d_lat) < 0.3:
                # 直行通过左/右转专用道：这属于"占错道"，但工具无法区分
                # "本来就要直行"与"临时改路线"，所以不判，只记录。
                arrow_conflicts.append({"s": a_s, "t": float(f.get("t", 0.0)),
                                        "d_lat": round(d_lat, 3), "verdict": "not_judged"})
                continue
            direction = "left" if d_lat > 0 else "right"
            ok = direction in allowed
            arrow_conflicts.append({"s": a_s, "t": float(f.get("t", 0.0)),
                                    "d_lat": round(d_lat, 3), "direction": direction,
                                    "allowed": sorted(allowed),
                                    "verdict": "ok" if ok else "conflict"})
        prev_lat, prev_s = lat, s

    return {
        "applicable": True,
        "source": markings.source,
        "chevron_frames": chev_frames,
        "chevron_first_at": None if first_at is None else round(first_at, 3),
        "chevron_severity": round(deepest, 3),
        "arrow_events": arrow_conflicts,
        "arrow_conflicts": sum(1 for e in arrow_conflicts if e.get("verdict") == "conflict"),
        # 横向位置缺失的帧数。>0 时报告要写"部分帧未采到"，
        # 因为那些帧既不能算侵入、也不能算没侵入。
        "frames_no_lat": no_lat,
    }
