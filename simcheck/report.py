"""核查报告（给人看的那一份）。

内部 JSON 是给机器复核的；这份 Markdown 是交付物，客户拿到手要能直接读。
两条纪律写在正文里，不藏在页脚：
- 只回答「数能不能被第三方复算」，不判断模型准不准，不出合规结论；
- 每条结论都能指回原文第几页的哪一句。
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from collections import Counter

BACKEND_NAME = {
    "rule": "规则抽取（零依赖，仅供预览，精度显著低于模型）",
    "preset": "预置陈述（人工/已确认）",
}

LAYER_NAME = {
    "L1": "可复算",
    "L2": "部分可复算",
    "L3": "不可复算",
    "L4": "配置项（一次给出即穷尽）",
}


def _fingerprint(doc) -> str:
    return hashlib.sha256(doc.raw.encode("utf-8", "ignore")).hexdigest()[:16]


def render(result, summary: dict, fd, doc, full: bool = True,
           tool_version: str = "0.1.0") -> str:
    claims = [c for c in result.claims if c.status != "out_of_scope"]
    judged = {j["id"]: j for j in summary["judged"]}
    layers = summary["layers"]
    total = summary["in_scope"]

    L = []
    L.append("# 仿真报告证据链核查结果")
    L.append("")
    L.append(f"**报告**：{result.report.get('title', '-')}")
    src = getattr(doc, "source", "") or "文本"
    L.append(f"**数据来源**：{Path(src).name if src != '文本' else src}")
    L.append(f"**报告指纹**：`{_fingerprint(doc)}`")
    L.append(f"**核查时间**：{time.strftime('%Y-%m-%d %H:%M')}")
    L.append(f"**工具**：simcheck {tool_version} / 字段词典 {fd.version}")
    backend = (result.extractor or {}).get("backend", "-")
    L.append(f"**抽取方式**：{BACKEND_NAME.get(backend, backend)}")
    L.append("")

    # 一句话结论
    L.append("## 结论")
    L.append("")
    worst = max(layers.items(), key=lambda kv: kv[1])[0] if layers else "-"
    L.append(
        f"本报告共核查 **{total}** 条可检验陈述。"
        f"其中可复算（L1）**{layers.get('L1', 0)}** 条，"
        f"部分可复算（L2）**{layers.get('L2', 0)}** 条，"
        f"不可复算（L3）**{layers.get('L3', 0)}** 条，"
        f"配置项（L4）**{layers.get('L4', 0)}** 条。"
    )
    L.append("")
    L.append(
        f"缺失字段合计 **{summary['missing_total']}** 项，其中帧级时序量 "
        f"**{summary['missing_frame_total']}** 项——这类量不给，第三方无论如何都算不出结论。"
    )
    if worst in ("L3", "L2"):
        L.append("")
        L.append("> 也就是说：报告给了结论，但没有给出把结论重算一遍所需要的中间数据。")
    L.append("")

    # 分层表
    L.append("## 一、等级分布")
    L.append("")
    L.append("| 等级 | 含义 | 条数 |")
    L.append("|---|---|---|")
    for k in ("L1", "L2", "L3", "L4"):
        L.append(f"| {k} | {LAYER_NAME[k]} | {layers.get(k, 0)} |")
    L.append("")

    # 逐条
    L.append("## 二、逐条核查")
    L.append("")
    shown = claims if full else claims[:2]
    L.append("| 编号 | 页 | 陈述 | 依赖量 | 已给出 | 覆盖率 | 等级 |")
    L.append("|---|---|---|---|---|---|---|")
    for c in shown:
        j = judged.get(c.id, {})
        text = c.claim.replace("|", "｜")
        if len(text) > 46:
            text = text[:45] + "…"
        L.append(
            f"| {c.id} | {c.page if c.page is not None else '-'} | {text} | "
            f"{j.get('total', 0)} | {j.get('got', 0)} | "
            f"{j.get('coverage', 0):.0%} | {j.get('layer', '-')} |"
        )
    if not full and len(claims) > len(shown):
        L.append("")
        L.append(f"> 免费版只显示前 {len(shown)} 条，完整 {len(claims)} 条需解锁。")
    L.append("")

    # 缺什么
    counter: Counter = Counter()
    for j in summary["judged"]:
        for m in j.get("missing", []):
            counter[m] += 1
    if counter:
        L.append("## 三、最常缺的量")
        L.append("")
        L.append("| 缺失字段 | 涉及陈述数 |")
        L.append("|---|---|")
        items = counter.most_common(10 if full else 3)
        for name, n in items:
            L.append(f"| {name} | {n} |")
        L.append("")

    # 证据样例
    if full:
        ev_rows = [
            (j["id"], k, v)
            for j in summary["judged"]
            for k, v in (j.get("evidence") or {}).items()
        ]
        if ev_rows:
            L.append("## 四、判定依据（摘录）")
            L.append("")
            L.append("「已给出」不是听报告自己说，是在原文里找到词和数字。以下为命中的原文片段：")
            L.append("")
            L.append("| 陈述 | 字段 key | 原文片段 |")
            L.append("|---|---|---|")
            for cid, k, v in ev_rows[:20]:
                L.append(f"| {cid} | `{k}` | {v.replace('|', '｜')} |")
            L.append("")

    L.append("## 说明")
    L.append("")
    L.append("1. 本核查只回答一个问题：**报告给出的数据，第三方能不能复算出来**。")
    L.append("2. 不判断仿真模型准不准，不判断测试是否合规，不出任何合规结论。")
    L.append("3. 等级口径依 GB/T 47025 附录 F.4.4：全部依赖量给出为可复算，部分给出为部分可复算，")
    L.append("   一个都没给出为不可复算；纯静态配置一次给出即穷尽，单列为 L4。")
    L.append("4. 每条判定的原文片段见上表，可逐条回查。")
    return "\n".join(L)
