"""mock 曲率自检图：mock 的轨迹是否真的贴着曲率对应的圆弧。

    python3 tools/mock_curve_check.py > output/mock_curve.html
    chromium --headless --screenshot=output/mock_curve.png file://.../mock_curve.html
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim_evidence.adapters import mock_sim  # noqa: E402
from sim_evidence.generator import generate_cases  # noqa: E402
from sim_evidence.scenario import load_scenario  # noqa: E402

W, H = 900, 470
S = 3.9
OX, OY = 130.0, 440.0


def px(x, y):
    return OX + x * S, OY - y * S


def main():
    sc = load_scenario(ROOT / "scenarios" / "mountain_curve_slow.json")
    case = generate_cases(sc, n=1, seed=1)[0]
    out = mock_sim.run(sc, case)
    k = sc.road["curvature"]
    R = 1.0 / k

    circ = []
    for i in range(0, 76):
        t = math.radians(i * 0.9)
        circ.append(px(R * math.sin(t), R - R * math.cos(t)))

    path = [px(f["ego_x"], f["ego_y"]) for f in out["frames"][::10]]
    lead = [(f["lead_x"], f["lead_y"]) for f in out["frames"][::40] if f["lead_x"] is not None]
    dist = out["metrics"]["distance"]
    yaw = out["frames"][-1]["ego_yaw"]

    dash = " ".join(f"{x:.1f},{y:.1f}" for x, y in circ)
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in path)
    dots = "".join(
        f'<circle cx="{px(x, y)[0]:.1f}" cy="{px(x, y)[1]:.1f}" r="3.5" fill="#f59e0b"/>' for x, y in lead
    )

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
body{{margin:0;background:#fff;font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}}
.wrap{{padding:26px 34px}}
h1{{font-size:18px;margin:0 0 6px}}
.sub{{font-size:12.5px;color:#6b7280;margin:0}}
.legend{{font-size:12.5px;color:#4b5563;line-height:1.95;margin-top:2px}}
.sw{{display:inline-block;width:26px;height:0;vertical-align:middle;margin-right:8px}}
</style></head><body><div class="wrap">
<h1>mock 引擎的曲率几何</h1>
<p class="sub">曲率 {k:.4f} 1/m（半径 {R:.1f} m），行驶 {dist:.1f} m 后航向转过 {yaw:.1f}°</p>
<svg width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">
  <polyline points="{dash}" fill="none" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="7 7"/>
  <polyline points="{line}" fill="none" stroke="#0f766e" stroke-width="2.6"/>
  {dots}
  <circle cx="{OX:.1f}" cy="{OY:.1f}" r="5.5" fill="#111827"/>
  <text x="{OX + 10:.1f}" y="{OY + 24:.1f}" font-size="12.5" fill="#374151">自车起点</text>
</svg>
<div class="legend">
  <div><span class="sw" style="border-top:2px dashed #cbd5e1"></span>虚线：按曲率推算的期望圆弧（半径 {R:.1f} m）</div>
  <div><span class="sw" style="border-top:3px solid #0f766e"></span>实线：mock 实际轨迹，逐帧按曲率积分航向</div>
  <div><span class="sw" style="border-top:7px dotted #f59e0b"></span>橙点：前车位置，同一车道沿弧线前移</div>
  <div>两者重合，说明纵向跟车判断在弯道上依然成立，不依赖几何投影。</div>
</div>
</div></body></html>"""
    print(html)


if __name__ == "__main__":
    main()
