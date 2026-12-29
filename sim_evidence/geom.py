"""车体与静态物的二维包围盒间隙。

为什么不用三维 OBB 精确求距离
------------------------------
6.2 d) 判的是"会不会撞上"，4.3 f) 要的是"最小距离是多少"。这两个数
用轴对齐包围盒（AABB）算出来偏保守——车身斜置时 AABB 比实际轮廓大，
量出来的间隙会比真值小。对"有没有撞"这个问题，保守方向恰好是对的：
把没撞算成撞，评审当场能查出来；把撞算成没撞，是要命的。

所以这里刻意选 AABB，并把"这是保守估计"写进报告，而不是去实现一套
OBB 分离轴算法再让人怀疑数值。要精确值，得用 CARLA 的碰撞检测事件，
那是另一条路。

约定
----
框用 (minx, miny, maxx, maxy) 四元组表示，单位米，世界坐标。
间隙 > 0 表示分开的距离；间隙 < 0 表示重叠，绝对值是重叠深度。
"""
from __future__ import annotations

import math
from typing import Tuple

Box = Tuple[float, float, float, float]


def half_extent_along(ex: float, ey: float, yaw_deg: float) -> Tuple[float, float]:
    """把带航向的半长半宽，投影到世界 X / Y 轴上的半宽（AABB 用）。

    车身转 45° 时 AABB 的半宽是 (ex+ey)/√2，比正的 ex 或 ey 都大——
    这正是"保守"的来源。
    """
    r = math.radians(float(yaw_deg))
    c, s = abs(math.cos(r)), abs(math.sin(r))
    return c * float(ex) + s * float(ey), s * float(ex) + c * float(ey)


def aabb(center_x: float, center_y: float, ex: float, ey: float, yaw_deg: float) -> Box:
    hx, hy = half_extent_along(ex, ey, yaw_deg)
    return (float(center_x) - hx, float(center_y) - hy,
            float(center_x) + hx, float(center_y) + hy)


def gap(a: Box, b: Box) -> float:
    """两个 AABB 的间隙。分开为正，重叠为负（负值是重叠深度）。"""
    gx = max(a[0] - b[2], b[0] - a[2])
    gy = max(a[1] - b[3], b[1] - a[3])
    if gx > 0.0 or gy > 0.0:
        return math.hypot(max(gx, 0.0), max(gy, 0.0))
    # 两轴都重叠：取重叠较浅的那一轴作为穿透深度。
    # 取较浅而不是较深，是因为较浅的那一轴才是"再挪这么点就分开了"。
    return -min(-gx, -gy)
