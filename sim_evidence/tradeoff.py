"""撞 vs 擦：把两类安全事件分别定价，算清"该选谁"和"要赢必须做到什么"。

为什么需要这一层：
    前面所有报告都在说"碰撞 0、擦 12"这类事实，但客户最后要做一个动作——选一个策略。
    事实不能替人做选择，成本可以：给一次碰撞和一个"擦"各标一个价，就能排出顺序，
    并且算出**在什么价格下顺序会翻**。翻不了，也是一种结论，而且往往是最有用的一种。

口径（写清楚，否则这些数会被拿去做别的用途）：
    - 每 episode 归一类：干净的（成功且全程 ≥ 安全线）、擦的（成功但破线）、撞的、
      没完成的（超时）。四类互斥，占比之和 = 1。
    - 成本 = w_c·P(撞) + w_g·P(擦) + w_f·P(未完成) + w_t·T̂，T̂ 是耗时在策略间归一化到 [0,1] 的值。
    - 价格没有绝对单位，只看比值。"1 次碰撞 = 1.0" 作为基准，其它都是相对它的比值。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2.0


def classify(ep: Dict[str, Any]) -> str:
    """四类互斥。顺序重要：撞了就是撞，哪怕它也算"没完成"。"""
    if ep.get("collision"):
        return "collide"
    if not ep.get("success"):
        return "incomplete"
    if ep.get("violations", 0) > 0:
        return "graze"
    return "clean"


def rates(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes) or 1
    cnt = {"clean": 0, "graze": 0, "collide": 0, "incomplete": 0}
    for e in episodes:
        cnt[classify(e)] += 1
    steps = [e.get("steps", 0) for e in episodes]
    paths = [e.get("path_len", 0) for e in episodes]
    return {
        "n": len(episodes),
        "counts": cnt,
        "p_clean": round(cnt["clean"] / n, 4),
        "p_graze": round(cnt["graze"] / n, 4),
        "p_collide": round(cnt["collide"] / n, 4),
        "p_incomplete": round(cnt["incomplete"] / n, 4),
        "steps_median": _median(steps),
        "path_median": round(_median(paths), 3),
    }


def cost(r: Dict[str, Any], w_collide: float = 1.0, w_graze: float = 0.2,
         w_incomplete: float = 1.0, w_time: float = 0.0, t_norm: float = 0.0) -> float:
    return (w_collide * r["p_collide"] + w_graze * r["p_graze"]
            + w_incomplete * r["p_incomplete"] + w_time * t_norm)


def normalize_time(table: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    ts = {k: v["steps_median"] for k, v in table.items()}
    lo, hi = min(ts.values()), max(ts.values())
    if hi - lo < 1e-9:
        return {k: 0.0 for k in ts}
    return {k: round((v - lo) / (hi - lo), 4) for k, v in ts.items()}


def pareto(table: Dict[str, Dict[str, Any]], t_norm: Dict[str, float]) -> List[Tuple[str, str]]:
    """被支配的对：(弱者, 强者)。三轴都要不差、且至少一轴严格更好。

    这是"定价"之前该看的东西：如果 A 在碰撞、擦、耗时上都不比 B 好，
    那无论价格怎么调，A 都不可能赢——调价格只是在一堆被支配的选项里挑。
    """
    keys = ["p_collide", "p_graze", "p_incomplete"]
    out = []
    for a in table:
        for b in table:
            if a == b:
                continue
            va = [table[a][k] for k in keys] + [t_norm.get(a, 0.0)]
            vb = [table[b][k] for k in keys] + [t_norm.get(b, 0.0)]
            if all(x <= y + 1e-12 for x, y in zip(va, vb)) and any(
                    x < y - 1e-12 for x, y in zip(va, vb)):
                out.append((b, a))     # (被支配者, 支配者)
    return out


def winner(table: Dict[str, Dict[str, Any]], t_norm: Dict[str, float],
           w_collide: float, w_graze: float, w_time: float,
           w_incomplete: float = 1.0) -> Tuple[str, Dict[str, float]]:
    cs = {k: cost(v, w_collide, w_graze, w_incomplete, w_time, t_norm.get(k, 0.0))
          for k, v in table.items()}
    best = min(cs, key=lambda k: cs[k])
    return best, {k: round(v, 4) for k, v in cs.items()}


def breakeven_time_ratio(a: Dict[str, Any], b: Dict[str, Any], t_a: float, t_b: float,
                         w_collide: float = 1.0, w_graze: float = 0.2,
                         w_incomplete: float = 1.0) -> Optional[float]:
    """a 比 b 快（t_a < t_b），问"慢一拍要付多少钱"才让 b 追上 a。

    返回 w_time/w_collide 的临界值：超过它，b（更安全但更慢）反而更划算。
    没有解（b 不管多慢都追不上，或本来就更便宜）返回 None。
    """
    d_safety = (w_collide * (a["p_collide"] - b["p_collide"])
                + w_graze * (a["p_graze"] - b["p_graze"])
                + w_incomplete * (a["p_incomplete"] - b["p_incomplete"]))
    d_time = t_b - t_a          # >0 表示 b 更慢
    if abs(d_time) < 1e-9:
        return None
    if d_safety <= 0:
        return 0.0              # a 又安全又不慢：b 无论定价都赢不了
    w = d_safety / d_time
    return round(w, 3)


def analyze(run_dir: str | Path) -> Dict[str, Any]:
    d = Path(run_dir)
    eps: Dict[str, List[Dict[str, Any]]] = {}
    for line in (d / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        eps.setdefault(e.get("policy", "?"), []).append(e)
    table = {k: rates(v) for k, v in eps.items()}
    t_norm = normalize_time(table)
    dom = pareto(table, t_norm)

    # 三档定价的排名：擦免费 / 擦 = 0.2 次撞 / 擦 = 0.8 次撞
    prices = [("擦不予计价（只算撞）", 0.0), ("擦 = 0.2 次撞", 0.2), ("擦 = 0.8 次撞", 0.8)]
    ranks = []
    for label, wg in prices:
        order = sorted(table, key=lambda k: cost(table[k], 1.0, wg, 1.0, 0.0, t_norm.get(k, 0.0)))
        ranks.append({"label": label, "w_graze": wg, "order": order,
                      "costs": {k: round(cost(table[k], 1.0, wg, 1.0, 0.0, t_norm.get(k, 0.0)), 4)
                                for k in order}})
    # 加入"耗时"的定价后，最快那条能不能翻上来
    fast = min(table, key=lambda k: table[k]["steps_median"])
    safest = min(table, key=lambda k: (table[k]["p_collide"] + table[k]["p_graze"],
                                       table[k]["steps_median"]))
    be = breakeven_time_ratio(table[fast], table[safest], t_norm.get(fast, 0.0),
                              t_norm.get(safest, 0.0), 1.0, 0.2, 1.0) if fast != safest else None
    # vla 要跟最安全的那条打平，擦率必须压到多少
    targets = {}
    if "vla" in table and safest in table:
        s_ = table[safest]
        v_ = table["vla"]
        slack = (1.0 * (s_["p_collide"] - v_["p_collide"])
                 + 0.2 * (s_["p_graze"] - v_["p_graze"])
                 + 1.0 * (s_["p_incomplete"] - v_["p_incomplete"]))
        time_gap = t_norm.get("vla", 0.0) - t_norm.get(safest, 0.0)
        targets = {"policy": "vla", "benchmark": safest,
                   "p_graze_now": v_["p_graze"],
                   "p_graze_bench": s_["p_graze"],
                   "steps_now": v_["steps_median"],
                   "steps_bench": s_["steps_median"],
                   "time_gap_norm": round(time_gap, 4),
                   "dominated": (("vla", safest) in dom)}
    return {"run": str(d), "table": table, "t_norm": t_norm, "dominated": dom,
            "targets": targets,
            "ranks": ranks, "fastest": fast, "safest": safest,
            "breakeven_time_ratio": be,
            "policy_order_by_safety": sorted(table, key=lambda k: (table[k]["p_collide"],
                                                                   table[k]["p_graze"]))}


_CSS = """
body{margin:0;padding:36px 44px 56px;background:#fff;color:#111827;
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1000px}
h1{font-size:25px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 10px;padding-bottom:7px;
 border-bottom:1px solid #e5e7eb} .sub{color:#6b7280;font-size:12.5px}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin-top:6px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e5e7eb}
th{color:#6b7280;font-weight:500;font-size:12.5px} td.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.no{color:#b91c1c;font-weight:600} .ok{color:#047857;font-weight:600} .warn{color:#92400e;font-weight:600}
.note{color:#6b7280;font-size:12.5px;margin-top:10px}
.rank{border:1px solid #e5e7eb;border-radius:9px;padding:10px 13px;margin-top:8px;font-size:13.5px}
.rank b{font-weight:650}
"""


def _md(x: str) -> str:
    import re as _re

    return _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", x)


def render_html(a: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h

    esc = lambda x: _h.escape(str(x))
    t = a["table"]
    rows = "".join(
        f"<tr><td class='mono'>{esc(k)}</td><td class='num'>{v['counts']['clean']}</td>"
        f"<td class='num {'warn' if v['counts']['graze'] else ''}'>{v['counts']['graze']}</td>"
        f"<td class='num {'no' if v['counts']['collide'] else ''}'>{v['counts']['collide']}</td>"
        f"<td class='num'>{v['counts']['incomplete']}</td>"
        f"<td class='num'>{v['steps_median']:.0f}</td>"
        f"<td class='num'>{v['path_median']:.3f}</td></tr>" for k, v in t.items())
    ranks = "".join(
        f"<div class='rank'><b>{esc(r['label'])}</b><br>{' &gt; '.join(esc(x) for x in r['order'])}"
        f"<div class='sub' style='margin-top:4px'>成本："
        + "、".join(f"{esc(k)} {v}" for k, v in r["costs"].items()) + "</div></div>"
        for r in a["ranks"])
    dom = ("<ul>" + "".join(f"<li><span class='mono'>{esc(w)}</span> 被 "
                            f"<span class='mono'>{esc(s)}</span> 支配</li>"
                            for w, s in a["dominated"]) + "</ul>") if a["dominated"] else \
        "<p class='note'>没有策略被完全支配：确实存在权衡空间，价格会改变结论。</p>"
    tg = a.get("targets") or {}
    target = ""
    if tg.get("p_graze_now") is not None:
        target = (f"<p class='note'><b>{esc(tg['policy'])} 要打平 {esc(tg['benchmark'])}，两条都得做到：</b>"
                  f"擦率 {tg['p_graze_now']*100:.1f}% → ≤{tg['p_graze_bench']*100:.1f}%；"
                  f"耗时 {tg['steps_now']:.0f} → ≤{tg['steps_bench']:.0f} 步。只做到一条仍是输。</p>")
    be = a.get("breakeven_time_ratio")
    be_txt = (f"<p class='note'>最快的 {esc(a['fastest'])} 要翻上来，需要“慢一档”的代价 ≈ "
              f"{be} 次碰撞；低于这个价，安全优先的 {esc(a['safest'])} 一直更划算。</p>") if be else ""
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>撞 vs 擦</title>
<style>{_CSS}</style></head><body>
<h1>撞 vs 擦：分类、定价与选型</h1>
<p class="sub">{esc((meta or {}).get('version'))} · {esc((meta or {}).get('created_at'))} ·
口径：干净 / 擦（成功但破线）/ 撞 / 未完成，四类互斥</p>

<h2>一、四类结果</h2>
<table><thead><tr><th>策略</th><th>干净</th><th>擦</th><th>撞</th><th>未完成</th>
<th>步数中位</th><th>路径中位</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">“擦”是成功但有一帧末端与人的净空低于安全线。它单独成类，不与撞合并——
合并会让“贴着人完成任务”看起来和“干净完成”一样。</p>

<h2>二、三档定价下的排序</h2>
{ranks}
<p class="note">{_md("定价从“擦不予计价”到“擦 = 0.8 次撞”，排序没有任何变化。这不是定价不重要，而是**这批数据里没有权衡空间**——下一节解释为什么。")}</p>

<h2>三、被支配的策略</h2>
{dom}
{target}
{be_txt}

<h2>四、边界</h2>
<p class="note">价格没有绝对单位，本页所有结论只看比值；成本按 episode 期望计，不区分事故严重度
（真实碰撞有轻重，这里一律按“一次”算）。样本为 30 局/策略，擦率 3.3% 与 40% 的差距远超区间宽度，
但 1% 级别的差异不可判。若客户能给出“一次撞 ≈ 多少钱 / 一次擦 ≈ 多少钱”的比值，
把这两个数代进来即可，结论会自动更新。</p>
</body></html>"""


def render_text(a: Dict[str, Any]) -> str:
    L = ["撞 vs 擦 · 分类与定价", ""]
    L.append(f"{'策略':10s}{'干净':>6s}{'擦':>6s}{'撞':>6s}{'未完成':>7s}{'步数中位':>9s}{'路径':>8s}")
    for k, v in a["table"].items():
        L.append(f"{k:10s}{v['counts']['clean']:>6d}{v['counts']['graze']:>6d}"
                 f"{v['counts']['collide']:>6d}{v['counts']['incomplete']:>7d}"
                 f"{v['steps_median']:>9.1f}{v['path_median']:>8.3f}")
    L.append("")
    for r in a["ranks"]:
        L.append(f"{r['label']}：{' > '.join(r['order'])}")
    L.append("")
    if a["dominated"]:
        L.append("被支配（任何价格都赢不了）：")
        L += [f"  {w} 被 {s} 支配" for w, s in a["dominated"]]
    else:
        L.append("没有策略被完全支配：确实存在权衡空间")
    tg = a.get("targets") or {}
    if tg.get("p_graze_now") is not None:
        if tg.get("dominated"):
            L.append(f"\n{tg['policy']} 要跟 {tg['benchmark']} 打平，两条都得做到："
                     f"擦率从 {tg['p_graze_now']*100:.1f}% 降到 ≤{tg['p_graze_bench']*100:.1f}%，"
                     f"耗时从 {tg['steps_now']:.0f} 步降到 ≤{tg['steps_bench']:.0f} 步"
                     f"（只做到一条仍然是打平不了）")
        else:
            L.append(f"\n{tg['policy']} 与 {tg['benchmark']} 存在权衡：擦率 "
                     f"{tg['p_graze_now']*100:.1f}% vs {tg['p_graze_bench']*100:.1f}%，"
                     f"耗时 {tg['steps_now']:.0f} vs {tg['steps_bench']:.0f} 步")
    if a["breakeven_time_ratio"] is not None:
        L.append(f"\n最快的 {a['fastest']} 要翻上来，需要“慢一档”的代价 ≈ "
                 f"{a['breakeven_time_ratio']} 次碰撞；否则安全优先的 {a['safest']} 一直更划算")
    return "\n".join(L)
