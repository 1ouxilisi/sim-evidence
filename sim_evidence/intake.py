"""外部数据接入与体检：读别人给的表，判断它能撑住什么结论。

为什么要有这一层：
    做"第三方证据体检"，第一道坎不是分析，是**对方给的东西能不能用**。
    客户（或供应商）通常只给一张导出的结果表：case_id、场景、结论，可能连种子都没有。
    这时候最糟的回答是"数据不全，做不了"，最好的回答是分三档讲清：

        能证明的   ——  这张表足以支撑的部分（例如某场景通过率与其置信下界）
        不能证明的 ——  缺字段导致做不到的部分（无轨迹 → 不能做实现间比对/配准）
        要补什么   ——  具体缺哪几列，补上之后能多做哪几件事

    这三档本身就有商业价值：客户拿到的不是"报告"，是"下一步该补什么"。
    而且它把责任划清了——我们不对数据里没有的东西下结论。

数据格式：CSV（带表头）或 JSONL，字段名走 alias 表；不要求客户改格式，也别要求他们装东西。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import reliability as rel

# 三档字段：没有必填项就没法开工；缺推荐项要降级说明；缺增强项只是少做几件事
REQUIRED = {
    "case_id": ("case_id", "case", "id", "用例"),
    "scenario": ("scenario", "scenario_id", "scene", "场景"),
    "passed": ("passed", "pass", "result", "ok", "结论"),
}
RECOMMENDED = {
    "seed": ("seed", "random_seed", "种子"),
    "min_gap": ("min_gap", "min_gap_m", "gap", "min_distance"),
    "ttc_min": ("ttc_min", "ttc", "ttc_min_s"),
    "max_decel": ("max_decel", "decel", "max_decel_ms2"),
    "max_jerk": ("max_jerk", "jerk", "max_jerk_ms3"),
    "settled_speed": ("settled_speed", "final_speed", "v_end"),
}
# 有了这些才谈得上"复算"与"跨实现比对"
ENHANCERS = {
    "t": ("t", "time", "timestamp"),
    "v": ("v", "speed", "ego_v"),
    "x": ("x", "ego_x", "pos_x"),
    "y": ("y", "ego_y", "pos_y"),
    "yaw": ("yaw", "heading", "ego_yaw"),
}

TRUTHY = {"1", "true", "pass", "passed", "ok", "yes", "y", "通过", "合格", "是"}
FALSY = {"0", "false", "fail", "failed", "no", "n", "不通过", "不合格", "否"}


def _get(row: Dict[str, Any], alias: Sequence[str]) -> Optional[str]:
    for k in alias:
        for rk in row:
            if str(rk).strip().lower() == k:
                v = row[rk]
                if v is None or str(v).strip() == "":
                    return None
                return str(v).strip()
    return None


def _as_bool(s: Optional[str]) -> Optional[bool]:
    if s is None:
        return None
    t = s.strip().lower()
    if t in TRUTHY:
        return True
    if t in FALSY:
        return False
    return None


def _as_float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_table(path: str | Path) -> Dict[str, Any]:
    """读表。CSV 或 JSONL；列名大小写、中英文都认。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到数据文件：{p}")
    text = p.read_text(encoding="utf-8-sig", errors="replace").strip()
    rows: List[Dict[str, Any]] = []
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        for line in text.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        lines = [x for x in text.splitlines() if x.strip()]
        if not lines:
            return {"available": False, "reason": "文件为空"}
        sep = "\t" if "\t" in lines[0] and "," not in lines[0] else ","
        head = [h.strip() for h in lines[0].split(sep)]
        for line in lines[1:]:
            cells = line.split(sep)
            rows.append({head[i]: cells[i] for i in range(min(len(head), len(cells)))})
    if not rows:
        return {"available": False, "reason": "没有解析出任何数据行"}
    return {"available": True, "path": str(p), "rows": rows, "columns": list(rows[0].keys())}


def normalise(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append({
            "case_id": _get(r, REQUIRED["case_id"]),
            "scenario": _get(r, REQUIRED["scenario"]),
            "passed": _as_bool(_get(r, REQUIRED["passed"])),
            **{k: _as_float(_get(r, v)) for k, v in RECOMMENDED.items()},
        })
    return out


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def audit(data: Dict[str, Any], thresholds_declared: bool = False,
          conf: float = 0.95, target: float = 0.99) -> Dict[str, Any]:
    """体检：分三档——能证明 / 不能证明 / 要补什么。"""
    if not data.get("available"):
        return {"available": False, "reason": data.get("reason", "无数据")}
    rows = normalise(data["rows"])
    columns = [str(c).strip().lower() for c in data.get("columns") or []]

    missing_required = [k for k, al in REQUIRED.items()
                        if any(a in columns for a in al) is False]
    # case_id 值级别的缺失（列在但有空）
    blank_id = sum(1 for r in rows if not r["case_id"])
    outside = [r for r in rows if r["passed"] is None]
    has = {k: any(r.get(k) is not None for r in rows) for k in RECOMMENDED}
    enh = {k: any(a in columns for a in al) for k, al in ENHANCERS.items()}

    ids = [r["case_id"] for r in rows if r["case_id"]]
    dup_ids = len(ids) - len(set(ids))
    scenarios = sorted({r["scenario"] for r in rows if r["scenario"]})
    per_sc: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if not r["scenario"] or r["passed"] is None:
            continue
        d = per_sc.setdefault(r["scenario"], {"n": 0, "k": 0})
        d["n"] += 1
        d["k"] += 1 if r["passed"] else 0

    usable = [r for r in rows if r["passed"] is not None]
    n, k = len(usable), sum(1 for r in usable if r["passed"])
    ci = rel.clopper_pearson(k, n, conf) if n else (0.0, 1.0)
    need = rel.required_n(target, conf)["n"]

    # 三档
    can: List[str] = []
    cannot: List[str] = []
    todo: List[str] = []

    if n and not missing_required:
        can.append(f"{len(scenarios)} 个场景、{n} 条用例的通过率与 {conf:.0%} 置信区间（总体 {_pct(k / n)}，"
                   f"下界 {_pct(ci[0])}）")
        can.append("逐场景通过率对比（但样本少于 ~50 条时差距多半不显著，见下）")
    if has["min_gap"] or has["ttc_min"] or has["max_decel"] or has["max_jerk"]:
        rules = [x for x, ok in (("R1 净距", has["min_gap"]), ("R2 TTC", has["ttc_min"]),
                                 ("R3 减速度", has["max_decel"]), ("R4 jerk", has["max_jerk"])) if ok]
        can.append("按已给指标复核判定：" + "、".join(rules) + "（可以查“结论与指标是否自相矛盾”）")
    if has["min_gap"] or has["max_decel"]:
        can.append("口径脆弱性：换一档阈值，看多少条结论翻转")

    if not has["min_gap"] and not has["ttc_min"]:
        cannot.append("复核判定一致性——没有原始指标，只能接受对方给的“通过/不通过”")
    if not (enh["x"] and enh["y"]):
        cannot.append("轨迹配准与实现间交叉验证——需要世界坐标（ego_x/ego_y）与航迹")
    if not enh["t"] or not enh["v"]:
        cannot.append("时间对齐与车速剖面比对——需要时间戳与车速序列")
    if not has["seed"]:
        cannot.append("可复算性——没有随机种子，同一条用例重跑无法核对")
    if not thresholds_declared:
        cannot.append("口径合规性——对方没提供阈值文件，“通过”是按什么阈值判的无法核对")
    if n < need:
        cannot.append(f"“跑够”的论证——要证 {target:.0%}（{conf:.0%} 置信、零失败）需 {need} 条，现 {n} 条")

    if missing_required:
        todo.append("补必填列：" + "、".join(missing_required))
    if not has["max_decel"]:
        todo.append("补 max_decel（最大减速度）——没有它，结论最敏感的那条规则无法复核")
    if not has["seed"]:
        todo.append("补 seed —— 否则这份数据永远只能“信”，不能“验”")
    if not (enh["x"] and enh["y"]):
        todo.append("补逐帧轨迹（t, x, y, yaw, v）——这一步能多做“实现间比对”和“位姿配准”")
    todo.append("补阈值文件（判定用了哪档、哪一版）——否则通过率无法被第三方复核")

    # 逐场景：样本量太小就直接点出来
    weak = [sid for sid, d in per_sc.items() if d["n"] < 20]

    return {
        "available": True,
        "path": data.get("path"),
        "cases": len(rows),
        "usable": n,
        "passed": k,
        "rate": round(k / n, 4) if n else None,
        "ci": [round(ci[0], 4), round(ci[1], 4)],
        "conf": conf,
        "target": target,
        "need_n": need,
        "scenarios": {sid: {**d, "rate": round(d["k"] / d["n"], 4)} for sid, d in per_sc.items()},
        "weak_scenarios": weak,
        "missing_required": missing_required,
        "unparsed_verdicts": len(outside),
        "duplicate_ids": dup_ids,
        "blank_ids": blank_id,
        "fields": {"recommended": has, "enhancers": enh},
        "thresholds_declared": thresholds_declared,
        "can_prove": can,
        "cannot_prove": cannot,
        "to_supply": todo,
        "grade": _grade(missing_required, has, enh, n, need),
    }


def _grade(missing_required: List[str], has: Dict[str, bool], enh: Dict[str, bool],
           n: int, need: int) -> Dict[str, str]:
    if missing_required:
        return {"level": "C", "label": "不可开工", "why": "缺必填列，连通过率都算不出来"}
    if not enh["x"] or not enh["y"]:
        level, label = "B", "只能核账，不能复核"
        why = "有结论与指标，但没有轨迹：能查“结论与指标是否矛盾”“口径是否敏感”，不能做实现间比对与配准"
    else:
        level, label = "A", "可做完整证据链"
        why = "有轨迹：可做时间对齐、位姿配准、跨实现交叉验证"
    if n < need:
        why += f"；另外样本 {n} 条不足以论证 {need} 条级的可靠性"
    return {"level": level, "label": label, "why": why}


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1120px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:150px}
.kpi .n{font-size:23px;font-weight:650;letter-spacing:-.5px}
.kpi .l{color:var(--muted);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12.5px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}.warn{color:var(--warn);font-weight:600}
.note{color:var(--muted);font-size:12.5px;margin-top:8px}
.cols{display:flex;gap:22px;flex-wrap:wrap;margin-top:16px}
.col{flex:1 1 300px;border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.col h3{margin:0 0 8px;font-size:14px}
.col ul{margin:0;padding-left:18px}
.col li{margin:6px 0;font-size:13.5px}
.grade{display:inline-block;font-size:13px;padding:2px 8px;border-radius:999px;background:#eef2f7;font-weight:600}
"""


def render_text(rep: Dict[str, Any]) -> str:
    if not rep.get("available"):
        return f"体检不可用：{rep.get('reason')}"
    g = rep["grade"]
    lines = [f"证据体检 · {rep['path']}", ""]
    lines.append(f"  分级 {g['level']}（{g['label']}）：{g['why']}")
    lines.append(f"  用例 {rep['cases']} 条（可用 {rep['usable']}）· 场景 {len(rep['scenarios'])} 个"
                 f" · 通过 {rep['passed']}（{_pct(rep['rate'])}，95% 区间 {_pct(rep['ci'][0])}~{_pct(rep['ci'][1])}）")
    if rep["duplicate_ids"] or rep["blank_ids"] or rep["unparsed_verdicts"]:
        lines.append(f"  ⚠ 重复 case_id {rep['duplicate_ids']} 个 / 空 id {rep['blank_ids']} 个"
                     f" / 判读不出的结论 {rep['unparsed_verdicts']} 条")
    lines.append("")
    lines.append("  能证明：")
    lines += [f"    + {x}" for x in rep["can_prove"]] or ["    （几乎没有）"]
    lines.append("  不能证明：")
    lines += [f"    - {x}" for x in rep["cannot_prove"]]
    lines.append("  要补什么：")
    lines += [f"    · {x}" for x in rep["to_supply"]]
    if rep["weak_scenarios"]:
        lines.append("")
        lines.append(f"  样本偏少的场景（<20 条）：{', '.join(rep['weak_scenarios'])}")
    lines.append("")
    lines.append("只对数据里有的东西下结论；数据里没有的，写“不能证明”，不猜。")
    return "\n".join(lines)


def render_html(rep: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x if x is not None else "—"))
    if not rep.get("available"):
        return (f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>证据体检</title></head>"
                f"<body><h2>不可用</h2><p>{esc(rep.get('reason'))}</p></body></html>")
    meta = meta or {}
    g = rep["grade"]
    li = lambda xs, cls="": "".join(f"<li class='{cls}'>{esc(x)}</li>" for x in xs) or "<li>（没有）</li>"
    rows = "".join(
        f"<tr><td class='mono'>{esc(sid)}</td><td class='num'>{d['n']}</td><td class='num'>{d['k']}</td>"
        f"<td class='num'>{_pct(d['rate'])}</td>"
        f"<td>{'样本偏少' if d['n'] < 20 else ''}</td></tr>"
        for sid, d in sorted(rep["scenarios"].items()))
    f = rep["fields"]
    frows = "".join(
        f"<tr><td>{esc(k)}</td><td class='{'ok' if v else 'no'}'>{'有' if v else '缺'}</td></tr>"
        for k, v in list(f["recommended"].items()) + list(f["enhancers"].items()))
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>证据体检</title><style>{_CSS}</style></head><body>
<h1>证据体检报告</h1>
<p class="sub">数据 {esc(rep['path'])} · 工具版本 {esc(meta.get('version'))} ·
{esc(meta.get('created_at'))} · 置信 {rep['conf']:.0%} · 目标可靠度 {rep['target']:.0%}</p>

<div class="kpis">
  <div class="kpi"><div class="n">{g['level']}</div><div class="l">{esc(g['label'])}</div></div>
  <div class="kpi"><div class="n">{rep['usable']}</div><div class="l">可用用例</div></div>
  <div class="kpi"><div class="n">{_pct(rep['rate']) if rep['rate'] is not None else '—'}</div><div class="l">通过率（对方口径）</div></div>
  <div class="kpi"><div class="n">{_pct(rep['ci'][0])}</div><div class="l">95% 置信下界</div></div>
</div>
<p class="note">分级说明：A 有轨迹可做完整证据链；B 只有结论与指标，能核账不能复核；C 缺必填列，不可开工。</p>

<h2>一、能证明什么</h2>
<ul>{li(rep['can_prove'])}</ul>

<h2>二、不能证明什么</h2>
<ul>{li(rep['cannot_prove'], 'no')}</ul>
<p class="note">这一节是本报告最有用的部分：它把“我们没做”和“数据里没有”分开写，
不把做不到的悄悄省略，也不把做不到的说成“暂不支持”。</p>

<h2>三、要补什么</h2>
<ul>{li(rep['to_supply'], 'warn')}</ul>

<h2>四、逐场景</h2>
<table><thead><tr><th>场景</th><th>用例</th><th>通过</th><th>通过率</th><th>备注</th></tr></thead>
<tbody>{rows}</tbody></table>

<h2>五、字段盘点</h2>
<table><thead><tr><th>字段</th><th>状态</th></tr></thead><tbody>{frows}</tbody></table>
<p class="note">缺 max_decel 时，“结论最敏感的那条规则”无法复核——这不是小瑕疵，因为口径敏感性分析里
减速度阈值是唯一真正决定结论的数（见 docs/20）。</p>

<div class="note" style="margin-top:26px;border-top:1px solid var(--line);padding-top:12px">
本报告只就所给数据作判断，不对数据本身的真实性负责；不构成合规结论，也不替代实车试验。
{('数据校验：重复 case_id ' + str(rep['duplicate_ids']) + ' 个 · 空 id ' + str(rep['blank_ids']) + ' 个')
 if (rep['duplicate_ids'] or rep['blank_ids']) else ''}
</div>
</body></html>"""
