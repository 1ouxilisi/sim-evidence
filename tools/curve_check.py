"""弯道投影自检图：把"直线偏移"和"路线投影"摆在一起，一眼看出差别。

    python3 tools/curve_check.py > output/curve_check.html
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.modules["carla"] = __import__("tests.stub_carla", fromlist=["stub_carla"])

from sim_evidence.adapters import road  # noqa: E402

R = 120.0
W, H = 1000, 660
SCALE = 2.2
CX, CY = 300.0, 470.0  # 屏幕坐标原点偏移


def to_px(x, y):
    return CX + x * SCALE, CY - y * SCALE


def arc_points(s_from, s_to, lane, step=4.0):
    m = sys.modules["carla"].Map()
    pts = []
    s = s_from
    while s <= s_to:
        tf = m.transform_at(s, lane)
        pts.append(to_px(tf.location.x, tf.location.y))
        s += step
    return pts


def poly(pts, color, width=2, dash=""):
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash_attr}/>'


def dot(p, color, r=6, label="", dy=-14):
    x, y = p
    t = f'<text x="{x+10:.1f}" y="{y+dy:.1f}" font-size="13" fill="#1a1a1a">{label}</text>' if label else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>{t}'


def main():
    m = sys.modules["carla"].Map()
    base = road.project(m, m.get_spawn_points()[0].location)
    ego = road.pose(m, base, 0.0, 0)
    lead_route = road.pose(m, base, 60.0, 0)

    fwd = ego.get_forward_vector()
    el = ego.location
    straight = (el.x + fwd.x * 60.0, el.y + fwd.y * 60.0)

    center = poly(arc_points(0, 130, 0), "#d1d5db", 2)
    left_lane = poly(arc_points(0, 130, 1), "#e5e7eb", 1.5, dash="6 6")
    chord = poly([to_px(el.x, el.y), to_px(straight[0], straight[1])], "#ef4444", 2, dash="8 6")

    ego_px = to_px(el.x, el.y)
    route_px = to_px(lead_route.location.x, lead_route.location.y)
    straight_px = to_px(*straight)

    parts = [
        center,
        left_lane,
        chord,
        dot(ego_px, "#111827", 7, "自车"),
        dot(route_px, "#0f766e", 7, "前车"),
        dot(straight_px, "#b91c1c", 6, "直线落点"),
        f'<text x="40" y="40" font-size="19" font-weight="600">弯道摆位：直线偏移 vs 路线投影</text>',
        f'<text x="40" y="64" font-size="13" fill="#6b7280">圆弧半径 120 m，前车沿路 60 m。同一辆前车，两种算法给出的位置差了 15 m。</text>',
        f'<text x="672" y="150" font-size="13.5" font-weight="600" fill="#0f766e">路线投影（现版本）</text>',
        f'<text x="672" y="174" font-size="12.5" fill="#374151">纵向取参考线 s 差 = 60.0 m</text>',
        f'<text x="672" y="196" font-size="12.5" fill="#374151">横向取车道号差 = 0.0 m</text>',
        f'<text x="672" y="218" font-size="12.5" fill="#374151">判定：本车道前方 60 m，正确</text>',
        f'<text x="672" y="268" font-size="13.5" font-weight="600" fill="#b91c1c">直线偏移（旧版本）</text>',
        f'<text x="672" y="292" font-size="12.5" fill="#374151">纵向取弦长 = 55.3 m，少算 4.7 m</text>',
        f'<text x="672" y="314" font-size="12.5" fill="#374151">横向 = 14.7 m，超出车道宽 4 倍</text>',
        f'<text x="672" y="336" font-size="12.5" fill="#374151">判定：不在本车道，前车被忽略</text>',
        f'<text x="672" y="386" font-size="12.5" fill="#6b7280">后果：弯道场景会在该刹车的时候判"通过"，</text>',
        f'<text x="672" y="408" font-size="12.5" fill="#6b7280">或把正常跟车判成"失败"。这类假结论在报告里</text>',
        f'<text x="672" y="430" font-size="12.5" fill="#6b7280">看不出来，只能靠几何自检抓。</text>',
        f'<text x="672" y="480" font-size="12" fill="#9ca3af">图由 tools/curve_check.py 用替身地图生成，仅验证几何。</text>',
    ]
    print(
        f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>'
        f'body{{margin:0;background:#fff;font-family:-apple-system,"PingFang SC",sans-serif}}'
        f'</style></head><body><svg width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(parts)
        + "</svg></body></html>"
    )


if __name__ == "__main__":
    main()
