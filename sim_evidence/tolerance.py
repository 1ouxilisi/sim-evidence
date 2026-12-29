"""判据口径：阈值不是真理，是约定。这一层把约定显式化、版本化，并量出它值多少钱。

为什么要单开一层：
    报告上的"通过率 62.5%"里，有多少是车的能力，有多少是阈值恰好取在那里？
    客户问"这个 0.2 m 是哪来的"，如果答案是"我们拍的"，整份报告的权威性就掉一半。
    所以：① 阈值全部外置成带出处的 profile；② 换一档口径重判一遍，看结论翻不翻；
             ③ 找出"离阈值最近"的那几条——它们才是真正决定结论的用例。

判定与仿真解耦，是这里能成立的前提：
    `results.jsonl` 里存了全部指标，重判不需要再跑仿真（160 条 0.1 秒）。
    这不是巧合，是 `judge.py` 一开始就把"跑"和"判"分开的回报——口径变更可以离线复算，
    而不用重新出一遍报告再雇人看一遍视频。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import judge as judge_mod
from .models import Verdict

PROFILE_DIR = Path(__file__).resolve().parent.parent / "rules" / "tolerances"

# 单参数边际影响：把某一个阈值单独拧一档，看多少条结论翻转。
# 这一列比"三档通过率"更有用——它告诉客户结论到底取决于哪个数。
MARGIN_STEPS = {
    "min_gap_m": 1.5,     # ×1.5 / ÷1.5
    "ttc_min_s": 1.3,
    "max_decel_ms2": 0.8,
    "max_jerk_ms3": 0.75,
    "mrm_stop_speed": 0.5,
}

RULE_OF = {
    "min_gap_m": "R1_no_contact",
    "ttc_min_s": "R2_ttc_margin",
    "max_decel_ms2": "R3_decel_limit",
    "max_jerk_ms3": "R4_jerk_limit",
    "mrm_stop_speed": "R5_mrm_stop",
}


def load_profile(name_or_path: str) -> Dict[str, Any]:
    p = Path(name_or_path)
    if not p.exists():
        p = PROFILE_DIR / f"{name_or_path}.json"
    if not p.exists():
        raise FileNotFoundError(f"找不到口径文件：{name_or_path}")
    d = json.loads(p.read_text(encoding="utf-8"))
    th = d.get("thresholds") or {k: d[k] for k in judge_mod.DEFAULT_THRESHOLDS}
    merged = {**judge_mod.DEFAULT_THRESHOLDS, **th}
    d["thresholds"] = merged
    d.setdefault("name", p.stem)
    d["sha8"] = hashlib.sha256(
        json.dumps(merged, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return d


def list_profiles() -> List[Dict[str, Any]]:
    return [load_profile(p.stem) for p in sorted(PROFILE_DIR.glob("*.json"))]


def _read_results(run_dir: str | Path) -> List[Dict[str, Any]]:
    p = Path(run_dir) / "results.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{run_dir} 里没有 results.jsonl")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_case(rec: Dict[str, Any], tags: Sequence[str], th: Dict[str, Any]) -> List[Verdict]:
    return judge_mod.judge(rec.get("metrics") or {}, list(tags), th)


def rejudge(run_dir: str | Path, profiles: Sequence[Dict[str, Any]],
            tags_of: Dict[str, Sequence[str]]) -> Dict[str, Any]:
    """用多档口径重判一遍，返回通过率矩阵、翻案清单与单参数边际影响。"""
    recs = _read_results(run_dir)
    if not recs:
        return {"available": False, "reason": "results.jsonl 为空"}

    names = [p["name"] for p in profiles]
    base = profiles[0]["name"]
    rows: List[Dict[str, Any]] = []
    for rec in recs:
        sid = rec.get("scenario_id", "")
        tags = tags_of.get(sid, [])
        per: Dict[str, Any] = {}
        for p in profiles:
            vs = judge_case(rec, tags, p["thresholds"])
            per[p["name"]] = {"passed": judge_mod.overall(vs),
                              "failed_rules": [v.rule for v in vs if not v.passed]}
        # 每条规则离阈值的相对距离：|实测-阈值| / 阈值，越小越"贴线"
        margins: Dict[str, float] = {}
        m = rec.get("metrics") or {}
        dth = profiles[0]["thresholds"]
        if m.get("min_gap") is not None:
            margins["R1_no_contact"] = round((m["min_gap"] - dth["min_gap_m"]) / dth["min_gap_m"], 4)
        if m.get("ttc_min") is not None:
            margins["R2_ttc_margin"] = round((m["ttc_min"] - dth["ttc_min_s"]) / dth["ttc_min_s"], 4)
        if m.get("max_decel") is not None:
            margins["R3_decel_limit"] = round((dth["max_decel_ms2"] - m["max_decel"]) / dth["max_decel_ms2"], 4)
        if m.get("max_jerk") is not None:
            margins["R4_jerk_limit"] = round((dth["max_jerk_ms3"] - m["max_jerk"]) / dth["max_jerk_ms3"], 4)
        sv = m.get("settled_speed", m.get("final_speed"))
        if sv is not None and "mrm" in tags:
            margins["R5_mrm_stop"] = round((dth["mrm_stop_speed"] - sv) / max(dth["mrm_stop_speed"], 1e-6), 4)

        verdicts = [per[n]["passed"] for n in names]
        # “最贴线”的规则：失败用例只看导致它失败的那几条，否则会指向一条它明明过了的规则
        base_failed = [r for r in per[base]["failed_rules"] if r in margins]
        pool = base_failed or list(margins)
        closest = min(pool, key=lambda k: abs(margins[k])) if pool else None
        rows.append({
            "case_id": rec.get("case_id"),
            "scenario_id": sid,
            "by_profile": per,
            "decided_by_profile": len(set(verdicts)) > 1,
            "margins": margins,
            "closest_rule": closest,
        })

    by_profile = {}
    for n in names:
        ok = sum(1 for r in rows if r["by_profile"][n]["passed"])
        by_profile[n] = {"passed": ok, "total": len(rows), "rate": round(ok / len(rows), 4)}

    flips = [r for r in rows if r["decided_by_profile"]]
    # 单参数边际影响：只动一个阈值，看基线通过集合变化多少
    marginal = {}
    base_th = profiles[0]["thresholds"]
    for key, step in MARGIN_STEPS.items():
        for direction, factor in (("紧", step), ("松", 1 / step)):
            th = dict(base_th)
            th[key] = round(base_th[key] * factor, 4)
            changed = 0
            for r in rows:
                tags = tags_of.get(r["scenario_id"], [])
                rec = next(x for x in recs if x.get("case_id") == r["case_id"])
                new = judge_mod.overall(judge_case(rec, tags, th))
                if new != r["by_profile"][base]["passed"]:
                    changed += 1
            marginal.setdefault(key, {})[direction] = {
                "value": th[key], "changed": changed,
                "changed_rate": round(changed / len(rows), 4)}

    # 贴线用例：在最敏感的规则上 margin 绝对值 < 8%
    tight = sorted(
        [r for r in rows if r["closest_rule"] and abs(r["margins"][r["closest_rule"]]) < 0.08],
        key=lambda r: abs(r["margins"][r["closest_rule"]]))[:15]

    return {
        "available": True,
        "run_dir": str(run_dir),
        "cases": len(rows),
        "profiles": [{"name": p["name"], "title": p.get("title", p["name"]),
                      "sha8": p["sha8"], "status": p.get("status", ""),
                      "source": p.get("source", ""), "thresholds": p["thresholds"]}
                     for p in profiles],
        "by_profile": by_profile,
        "spread": round(max(x["rate"] for x in by_profile.values())
                        - min(x["rate"] for x in by_profile.values()), 4),
        "flips": [{"case_id": r["case_id"], "scenario_id": r["scenario_id"],
                   "by_profile": {n: r["by_profile"][n]["passed"] for n in names},
                   "failed_rules": {n: r["by_profile"][n]["failed_rules"] for n in names}}
                  for r in flips],
        "marginal": marginal,
        "tight": [{"case_id": r["case_id"], "rule": r["closest_rule"],
                   "margin": r["margins"][r["closest_rule"]],
                   "passed": r["by_profile"][base]["passed"]} for r in tight],
        "rows": rows,
    }


def tags_map(lib: Dict[str, Any]) -> Dict[str, Sequence[str]]:
    return {sid: list(getattr(sc, "tags", []) or []) for sid, sc in lib.items()}


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1180px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:150px}
.kpi .n{font-size:24px;font-weight:650;letter-spacing:-.5px}
.kpi .l{color:var(--muted);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12.5px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}.warn{color:var(--warn);font-weight:600}
.note{color:var(--muted);font-size:12.5px;margin-top:8px}
.box{border:1px solid var(--line);border-left:3px solid var(--warn);border-radius:8px;
 padding:14px 16px;margin-top:18px;font-size:13.5px;background:#fffbeb}
"""


def _esc(x: Any) -> str:
    import html as _h
    return _h.escape(str(x if x is not None else "—"))


def render_text(rep: Dict[str, Any]) -> str:
    if not rep.get("available"):
        return f"口径重判不可用：{rep.get('reason')}"
    profs = rep["profiles"]
    lines = [f"判据口径重判 · 用例 {rep['cases']} 条 · 口径 {len(profs)} 档", ""]
    for p in profs:
        st = rep["by_profile"][p["name"]]
        lines.append(f"  {p['title']:<22} 通过 {st['passed']:>3}/{st['total']}  ({st['rate'] * 100:.1f}%)"
                     f"   阈值 sha {p['sha8']}  [{p['status']}]")
    lines.append("")
    lines.append(f"口径跨度：通过率最高与最低相差 {rep['spread'] * 100:.1f} 个百分点")
    lines.append(f"由口径决定的结论：{len(rep['flips'])} 条（换一档口径就翻）")
    if rep["flips"]:
        for f in rep["flips"][:8]:
            flags = " ".join(f"{k}={'过' if v else '否'}" for k, v in f["by_profile"].items())
            lines.append(f"  {f['case_id']:<26} {flags}")
    lines.append("")
    lines.append("单参数边际影响（只拧一个阈值，翻转多少条）：")
    for key, d in rep["marginal"].items():
        a, b = d.get("紧", {}), d.get("松", {})
        lines.append(f"  {key:<16} 收紧→{a.get('value')} 翻 {a.get('changed')} 条   "
                     f"放宽→{b.get('value')} 翻 {b.get('changed')} 条")
    lines.append("")
    lines.append(f"贴线用例（离阈值 8% 以内）：{len(rep['tight'])} 条")
    for t in rep["tight"][:6]:
        lines.append(f"  {t['case_id']:<26} {t['rule']:<16} 余量 {t['margin'] * 100:+.1f}%"
                     f"  {'通过' if t['passed'] else '失败'}")
    lines.append("")
    lines.append("口径是约定不是真理：所有阈值都是工程取值，标准未规定数值，需与检测机构确认后冻结。")
    return "\n".join(lines)


def render_html(rep: Dict[str, Any]) -> str:
    if not rep.get("available"):
        head = f"<h2>不可用</h2><p>{_esc(rep.get('reason'))}</p>"
        return f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>判据口径</title></head><body>{head}</body></html>"
    profs = rep["profiles"]
    kpis = "".join(
        f"<div class='kpi'><div class='n'>{rep['by_profile'][p['name']]['rate'] * 100:.1f}%</div>"
        f"<div class='l'>{_esc(p['title'])}</div></div>" for p in profs)
    kpis += (f"<div class='kpi'><div class='n'>{len(rep['flips'])}</div>"
             f"<div class='l'>由口径决定的结论</div></div>")
    kpis += (f"<div class='kpi'><div class='n'>{len(rep['tight'])}</div>"
             f"<div class='l'>贴线用例（余量 &lt;8%）</div></div>")

    prow = "".join(f"<th>{_esc(p['title'])}</th>" for p in profs)
    frow = "".join(
        "<tr><td class='mono'>" + _esc(f["case_id"]) + "</td>"
        + "".join(f"<td class='{'ok' if f['by_profile'][p['name']] else 'no'}'>"
                  f"{'过' if f['by_profile'][p['name']] else '否'}</td>" for p in profs)
        + "<td>" + _esc(", ".join(sorted({r for v in f['failed_rules'].values() for r in v}))) + "</td></tr>"
        for f in rep["flips"][:40])

    mrows = ""
    for key, d in rep["marginal"].items():
        a, b = d.get("紧", {}), d.get("松", {})
        mrows += (f"<tr><td class='mono'>{_esc(key)}</td><td class='num'>{a.get('value')}</td>"
                  f"<td class='num'>{a.get('changed')}</td><td class='num'>{b.get('value')}</td>"
                  f"<td class='num'>{b.get('changed')}</td></tr>")

    trow = "".join(
        f"<tr><td class='mono'>{_esc(t['case_id'])}</td><td>{_esc(t['rule'])}</td>"
        f"<td class='num'>{t['margin'] * 100:+.1f}%</td>"
        f"<td class='{'ok' if t['passed'] else 'no'}'>{'通过' if t['passed'] else '失败'}</td></tr>"
        for t in rep["tight"])

    ttable = "".join(
        f"<tr><td class='mono'>{_esc(k)}</td><td class='num'>{v}</td></tr>"
        for k, v in profs[0]["thresholds"].items())

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>判据口径与结论脆弱性</title>
<style>{_CSS}</style></head><body>
<h1>判据口径 · 结论脆弱性</h1>
<p class="sub">用例 {rep['cases']} 条 · 口径 {len(profs)} 档 · 口径跨度 {rep['spread'] * 100:.1f} 个百分点 ·
数据源 {_esc(rep.get('run_dir'))}（离线重判，未重跑仿真）</p>
<div class="kpis">{kpis}</div>

<h2>一、“通过率”有多少是阈值给的</h2>
<p>同一批指标，只换阈值，通过率就在 {min(rep['by_profile'].values(), key=lambda x: x['rate'])['rate'] * 100:.1f}% ~
{max(rep['by_profile'].values(), key=lambda x: x['rate'])['rate'] * 100:.1f}% 之间移动，
中间有 <b>{len(rep['flips'])} 条用例的通过/失败完全由口径决定</b>。
这不是缺点，是必须披露的事实：报告写“通过率 X%”时，必须同时写清用的是哪一档、哪一版阈值。</p>
<table><thead><tr><th>基线口径阈值</th><th>取值</th></tr></thead><tbody>{ttable}</tbody></table>
<p class="note">{_esc(profs[0].get('source'))}</p>

<h2>二、口径决定的用例</h2>
{'<table><thead><tr><th>用例</th>' + prow + '<th>涉及的规则</th></tr></thead><tbody>' + frow + '</tbody></table>' if rep['flips'] else '<p>三档口径下结论完全一致——这批用例对该口径不敏感。</p>'}
<p class="note">这些是用“argue 空间”最大的地方：同一份仿真数据，换一档口径就换一个结论。要么把它们跑得更实（加大重复次数、看分布），要么把口径谈定。</p>

<h2>三、单参数边际影响</h2>
<table><thead><tr><th>阈值</th><th>收紧到</th><th>翻转条数</th><th>放宽到</th><th>翻转条数</th></tr></thead>
<tbody>{mrows}</tbody></table>
<p class="note">这一列回答“结论到底取决于哪个数”。翻转条数最多的那个阈值，就是谈判桌上最该先谈定的那一个。</p>

<h2>四、贴线用例</h2>
{'<table><thead><tr><th>用例</th><th>最近规则</th><th>余量</th><th>基线结论</th></tr></thead><tbody>' + trow + '</tbody></table>' if rep['tight'] else '<p>没有余量在 8% 以内的用例。</p>'}
<p class="note">余量为负表示已超阈值。这些用例的数字离阈值只有几个百分点，任何数值噪声（步长、种子、感知抖动）都可能让结论翻转——它们是“脆”的那部分，交付时必须单列。</p>
</body></html>"""
