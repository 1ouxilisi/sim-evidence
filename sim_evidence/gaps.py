"""差距分析层：把"标准要求"和"我们做到了哪一步"放在同一张表上。

为什么单独成层：

1. **条款集不是达标清单。** 条款集回答"哪条要求被哪条用例覆盖"，
   但一条要求可能只在纸面上被覆盖（挂了场景、判据不全）。差距表回答的是
   "这条要求缺什么、缺到什么程度、补齐要多少成本"。
2. **缺口必须能被看见。** 把未实现的要求从条款集里删掉，报告会变得很干净，
   也很危险——客户以为你全做了。所以 gap 是显式登记的，统计里单独算一类。
3. **只输出可核查的事实。** 不做"合规度 87 分"这种加权评分：分数会被人拿去
   当结论用，而这里的每一条都需要评审人自己判断。
"""
from __future__ import annotations

import html
from typing import Any, Dict, List

from .clauses import Clause, clauses_of

STATUS_LABEL = {"scene": "场景可证", "process": "流程可证", "partial": "部分实现", "gap": "未实现"}
LEVEL_ORDER = {"强制": 0, "推荐": 1, "内部": 2, "": 3}


def analyse(doc: Dict[str, Any]) -> Dict[str, Any]:
    cs: List[Clause] = clauses_of(doc)
    by_status: Dict[str, List[Clause]] = {"scene": [], "process": [], "partial": [], "gap": []}
    for c in cs:
        by_status.setdefault(c.status, []).append(c)

    mandatory = [c for c in cs if c.level == "强制"]
    mandatory_gap = [c for c in mandatory if c.status in ("gap", "partial")]

    gaps = sorted(by_status["gap"], key=lambda c: (LEVEL_ORDER.get(c.level, 3), c.standard, c.article))
    partials = sorted(by_status["partial"], key=lambda c: (LEVEL_ORDER.get(c.level, 3), c.standard, c.article))
    unverified = [c for c in cs if c.article and c.verified != "原文"]

    return {
        "total": len(cs),
        "counts": {k: len(v) for k, v in by_status.items()},
        "scene": by_status["scene"],
        "process": by_status["process"],
        "gap": gaps,
        "partial": partials,
        "mandatory": len(mandatory),
        "mandatory_gap": [{"id": c.id, "article": c.article, "title": c.title} for c in mandatory_gap],
        "unverified": [{"id": c.id, "standard": c.standard, "article": c.article, "verified": c.verified} for c in unverified],
        "standards": sorted({c.standard for c in cs if c.standard}),
    }


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def render_text(rep: Dict[str, Any]) -> str:
    c = rep["counts"]
    lines = [
        f"条款 {rep['total']} 条：场景可证 {c.get('scene', 0)} · 流程可证 {c.get('process', 0)} · "
        f"部分实现 {c.get('partial', 0)} · 未实现 {c.get('gap', 0)}",
        f"依据标准：{'、'.join(rep['standards'])}",
        f"强制条款 {rep['mandatory']} 条，其中未实现 {len(rep['mandatory_gap'])} 条："
        + ("、".join(f"{g['id']}({g['article']})" for g in rep["mandatory_gap"]) or "无"),
    ]
    if rep.get("partial"):
        lines.append("\n部分实现（有能力，但缺环节）：")
        for g in rep["partial"]:
            lines.append(f"  [{g.level or '—'}] {g.id}  {g.standard} {g.article}  {g.title}")
            if g.note:
                lines.append(f"        → {g.note}")
    if rep["gap"]:
        lines.append("\n未实现的要求（按效力排序）：")
        for g in rep["gap"]:
            lines.append(f"  [{g.level or '—'}] {g.id}  {g.standard} {g.article}")
            lines.append(f"        {g.title}")
            if g.note:
                lines.append(f"        → {g.note}")
    if rep["unverified"]:
        lines.append("\n原文待核对（只有条款号，没有逐字原文）：")
        for u in rep["unverified"]:
            lines.append(f"  {u['id']}  {u['standard']} {u['article']}  核对状态={u['verified'] or '未标注'}")
    return "\n".join(lines)


def render_markdown(rep: Dict[str, Any]) -> str:
    c = rep["counts"]
    out = [
        "## 标准符合性差距",
        "",
        f"- 条款总数 **{rep['total']}**：场景可证 {c.get('scene', 0)} / 流程可证 {c.get('process', 0)} / "
        f"部分实现 {c.get('partial', 0)} / 未实现 {c.get('gap', 0)}",
        f"- 依据：{'、'.join(rep['standards']) or '—'}",
        f"- 强制条款 {rep['mandatory']} 条，未实现 {len(rep['mandatory_gap'])} 条",
        "",
        "| 条款 | 条文 | 效力 | 标准要求 | 我们的差距 |",
        "|---|---|---|---|---|",
    ]
    for g in rep["gap"]:
        out.append(f"| {g.id} | {g.standard} {g.article} | {g.level or '—'} | {g.title} | {(g.note or '').strip()} |")
    return "\n".join(out)


CSS = """
:root{--ink:#1a1a1a;--muted:#6b7280;--line:#e5e7eb;--ok:#0f766e;--bad:#b91c1c;--warn:#92400e;--soft:#f7f7f8}
*{box-sizing:border-box}
body{margin:0 auto;padding:40px 32px 64px;max-width:1080px;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
color:var(--ink);line-height:1.65;font-size:14px}
h1{font-size:24px;margin:0 0 6px;letter-spacing:-.2px}
h2{font-size:16px;margin:34px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin:0 0 22px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0 6px}
.kpi{flex:1 1 130px;border:1px solid var(--line);border-radius:8px;padding:14px 16px;background:var(--soft)}
.kpi .n{font-size:22px;font-weight:600}
.kpi .l{color:var(--muted);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;margin:10px 0;font-size:12.5px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#fafafa;font-size:12px;color:#374151}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;border:1px solid}
.t-must{color:var(--bad);border-color:#fecaca;background:#fef2f2}
.t-rec{color:var(--warn);border-color:#fde68a;background:#fffbeb}
.q{color:var(--muted);font-size:12px;margin-top:4px;border-left:2px solid var(--line);padding-left:8px}
.note{color:var(--muted);font-size:12px;margin-top:8px}
"""


def render_html(rep: Dict[str, Any], title: str = "标准符合性差距报告") -> str:
    c = rep["counts"]

    def row(cl: Clause, show_quote: bool = True) -> str:
        lvl = cl.level or "—"
        cls = "t-must" if lvl == "强制" else "t-rec"
        quote = f'<div class="q">{_esc(cl.quote)}</div>' if (show_quote and cl.quote) else ""
        return (
            "<tr>"
            f'<td class="mono">{_esc(cl.id)}</td>'
            f'<td class="mono">{_esc(cl.standard)}<br>{_esc(cl.article)}</td>'
            f'<td><span class="tag {cls}">{_esc(lvl)}</span></td>'
            f"<td>{_esc(cl.title)}{quote}</td>"
            f'<td class="note">{_esc(cl.note)}</td>'
            "</tr>"
        )

    gap_rows = "".join(row(g) for g in rep["gap"]) or '<tr><td colspan="5" class="note">没有登记缺口</td></tr>'
    partial_rows = "".join(row(g) for g in rep.get("partial", [])) or '<tr><td colspan="5" class="note">没有部分实现项</td></tr>'

    scene_rows = "".join(
        "<tr>"
        f'<td class="mono">{_esc(x.id)}</td>'
        f'<td class="mono">{_esc(x.standard)} {_esc(x.article)}</td>'
        f"<td>{_esc(x.title)}</td>"
        f'<td class="mono">{_esc("、".join(x.scenarios))}</td>'
        "</tr>"
        for x in rep["scene"]
    ) or '<tr><td colspan="4" class="note">—</td></tr>'

    unver = "".join(
        f'<tr><td class="mono">{_esc(u["id"])}</td><td class="mono">{_esc(u["standard"])} {_esc(u["article"])}</td>'
        f'<td>{_esc(u["verified"] or "未标注")}</td></tr>'
        for u in rep["unverified"]
    )

    body = f"""
<h1>{_esc(title)}</h1>
<p class="sub">按 GB 44721—2026、GB/T 47025—2026 原文逐条对照 · 生成时间 {_esc(__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"))}</p>
<div class="kpis">
  <div class="kpi"><div class="n">{rep['total']}</div><div class="l">条款总数</div></div>
  <div class="kpi"><div class="n">{c.get('scene', 0)}</div><div class="l">场景可证</div></div>
  <div class="kpi"><div class="n">{c.get('process', 0)}</div><div class="l">流程可证</div></div>
  <div class="kpi"><div class="n">{c.get('partial', 0)}</div><div class="l">部分实现</div></div>
  <div class="kpi"><div class="n">{c.get('gap', 0)}</div><div class="l">未实现</div></div>
  <div class="kpi"><div class="n">{len(rep['mandatory_gap'])}/{rep['mandatory']}</div><div class="l">强制条款缺口</div></div>
</div>
<p class="note">这张表不是合规结论。它只回答两件事：标准提了什么要求，我们做到哪一步、缺什么。</p>

<h2>一、部分实现</h2>
<table><thead><tr><th style="width:13%">条款</th><th style="width:15%">条文</th><th style="width:6%">效力</th><th style="width:34%">标准要求</th><th>还缺哪一环</th></tr></thead>
<tbody>{partial_rows}</tbody></table>

<h2>二、未实现的要求</h2>
<table><thead><tr><th style="width:13%">条款</th><th style="width:15%">条文</th><th style="width:6%">效力</th><th style="width:40%">标准要求</th><th>差距与补齐路径</th></tr></thead>
<tbody>{gap_rows}</tbody></table>

<h2>三、可用场景证明的要求</h2>
<table><thead><tr><th style="width:15%">条款</th><th style="width:22%">条文</th><th>要求</th><th style="width:22%">对应场景</th></tr></thead>
<tbody>{scene_rows}</tbody></table>

<h2>四、原文待核对</h2>
<table><thead><tr><th style="width:20%">条款</th><th style="width:30%">条文</th><th>核对状态</th></tr></thead>
<tbody>{unver or '<tr><td colspan="3" class="note">全部条款均已核对原文</td></tr>'}</tbody></table>
<p class="note">“待核对”意味着只确认了条款位置，没有逐字核对原文；上正式项目前必须补齐，否则等同引用了一个自己没读过的条款。</p>
"""
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{_esc(title)}</title><style>{CSS}</style></head><body>{body}</body></html>'


def write_html(rep: Dict[str, Any], path: str, title: str = "标准符合性差距报告") -> str:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(rep, title), encoding="utf-8")
    return str(p)
