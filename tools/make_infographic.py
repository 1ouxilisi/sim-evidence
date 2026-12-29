#!/usr/bin/env python3
"""生成《27 条结论，0 条能复算》信息图（1200×1560，竖版）。

数据来源：m1/public/*.json，跑 tools/aggregate_public.py 得到。
用法：python3 tools/make_infographic.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 1560
BG = (20, 22, 26)
FG = (242, 243, 245)
MUT = (138, 144, 153)
ACC = (224, 80, 60)
CARD = (30, 33, 39)
LINE = (52, 57, 64)

BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def f(path, size):
    return ImageFont.truetype(path, size, index=2)


def text(d, xy, s, font, fill=FG, anchor="la"):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def main():
    rows = []
    for p in sorted(Path("m1/public").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        judged = d.get("judged", [])
        from collections import Counter
        c = Counter(j["layer"] for j in judged if j.get("layer") in ("L1", "L2", "L3", "L4"))
        rows.append({
            "name": d["report"]["title"].split(" · ")[0],
            "n": sum(c.values()),
            "L1": c.get("L1", 0), "L2": c.get("L2", 0),
            "L3": c.get("L3", 0), "L4": c.get("L4", 0),
            "miss": sum(len(j.get("missing", [])) for j in judged),
        })
    order = {"问界 M6": 0, "极氪 9X": 1, "传祺 M8": 2}
    rows.sort(key=lambda r: order.get(r["name"], 9))

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # 顶部
    text(d, (80, 84), "GB/T 47025 附录 F.4.4 · 证据链核查", f(REG, 26), MUT)
    text(d, (80, 138), "27 条结论，0 条能复算", f(BOLD, 86))
    d.line([(80, 262), (250, 262)], fill=ACC, width=4)
    text(d, (80, 286), "三份 2026 批次公开测评报告，逐条看结论依赖的中间量给没给", f(REG, 29), MUT)

    # 三张卡
    y, h, w, gap = 372, 352, 310, 45
    for i, r in enumerate(rows):
        x = 80 + i * (w + gap)
        d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=CARD, outline=LINE)
        text(d, (x + 26, y + 24), r["name"], f(BOLD, 32))
        text(d, (x + 26, y + 82), "在范围陈述", f(REG, 21), MUT)
        text(d, (x + 26, y + 108), str(r["n"]), f(BOLD, 72))
        yy = y + 200
        for label, val, col in (
            ("可复算", r["L1"], ACC),
            ("部分可复算", r["L2"], (222, 168, 68)),
            ("不可复算", r["L3"], MUT),
        ):
            text(d, (x + 26, yy), label, f(REG, 21), MUT)
            text(d, (x + w - 26, yy), str(val), f(BOLD, 21), col, anchor="ra")
            yy += 31
        text(d, (x + 26, y + h - 32), f"缺字段 {r['miss']} 项", f(REG, 20), MUT)

    # 缺失排行
    text(d, (80, 772), "最常缺的四个量", f(BOLD, 40))
    bars = [("报警触发时刻", 10), ("相对速度序列", 9), ("自车减速度序列", 8), ("制动起始时刻", 7)]
    yy = 852
    maxw = 640
    for name, v in bars:
        text(d, (80, yy), name, f(REG, 28))
        bx = 400
        d.rounded_rectangle([bx, yy + 6, bx + maxw * v / 10, yy + 32], radius=4, fill=ACC)
        text(d, (bx + maxw * v / 10 + 16, yy + 2), str(v), f(BOLD, 26), MUT)
        yy += 62
    text(d, (80, yy + 8), "缺的全是「什么时候、多快发生」——不是数据问题，是颗粒度问题", f(REG, 26), MUT)

    # 收尾
    d.line([(80, 1226), (1120, 1226)], fill=LINE, width=1)
    text(d, (80, 1262), "这不是造假。", f(BOLD, 46), ACC)
    text(d, (80, 1326), "数据是真的，只是没被要求给到能被复算的颗粒度。", f(REG, 30))
    text(d, (80, 1392), "100 项缺失里，41 项是帧级时序量——这类量不给，第三方无论如何都算不出结论。", f(REG, 24), MUT)
    text(d, (80, 1462), "sim-evidence · 判定口径写死在代码里，同一份报告谁都能复跑", f(REG, 23), MUT)

    out = Path("m1/public/27条结论0条能复算.png")
    img.save(out)
    print("wrote", out, img.size)


if __name__ == "__main__":
    main()
