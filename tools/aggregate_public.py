#!/usr/bin/env python3
"""把多份核查 JSON 聚合成一张横向对比表 + 缺失字段频次。

用法：python3 tools/aggregate_public.py m1/public/*.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

LAYERS = ("L1", "L2", "L3", "L4")


def main():
    files = [Path(p) for p in sys.argv[1:]]
    rows, miss_all, frame_all = [], Counter(), Counter()
    tot = {k: 0 for k in LAYERS}
    n_claims = n_in = n_miss = n_frame = 0

    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        judged = d.get("judged", [])
        title = d.get("report", {}).get("title", f.stem).split(" · ")[0]
        cnt = Counter(j["layer"] for j in judged if j.get("layer") in LAYERS)
        missing = [m for j in judged for m in j.get("missing", [])]
        frame = [m for j in judged for m in j.get("missing_frame", [])]
        in_scope = sum(cnt.values())

        rows.append({
            "title": title,
            "claims": in_scope,
            "in_scope": in_scope,
            **{k: cnt.get(k, 0) for k in LAYERS},
            "missing": len(missing),
            "frame": len(frame),
        })
        miss_all.update(missing)
        frame_all.update(frame)
        for k in LAYERS:
            tot[k] += cnt.get(k, 0)
        n_claims += rows[-1]["claims"]
        n_in += in_scope
        n_miss += len(missing)
        n_frame += len(frame)

    print("| 报告 | 在范围陈述 | L1 可复算 | L2 部分 | L3 不可 | L4 配置 | 缺字段 | 其中帧级 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['title']} | {r['claims']} | {r['L1']} | {r['L2']} | {r['L3']} | {r['L4']} | "
              f"{r['missing']} | {r['frame']} |")
    print(f"| **合计** | **{n_claims}** | **{tot['L1']}** | **{tot['L2']}** | **{tot['L3']}** | "
          f"**{tot['L4']}** | **{n_miss}** | **{n_frame}** |")

    print()
    print(f"可复算占比：{tot['L1']}/{n_in} = {tot['L1']/n_in:.0%}")
    print(f"部分可复算占比：{tot['L2']}/{n_in} = {tot['L2']/n_in:.0%}")
    print(f"完全不可复算占比：{tot['L3']}/{n_in} = {tot['L3']/n_in:.0%}")
    print(f"平均每条陈述缺 {n_miss/n_in:.1f} 项，其中帧级时序量 {n_frame/n_in:.1f} 项")

    print()
    print("## 最常缺的量（跨报告合计）")
    print()
    print("| 缺失字段 | 出现次数 |")
    print("|---|---|")
    for name, n in miss_all.most_common(12):
        mark = " ⏱" if name in frame_all else ""
        print(f"| {name}{mark} | {n} |")


if __name__ == "__main__":
    main()
