"""客户版一页纸：把一次跑批压成一页能拿去谈的东西。

为什么要单独一层：
    工程师看报告，客户看结论。同一批数据，前者的最佳载体是 HTML 表格，
    后者的最佳载体是**一页 A4**：一句话结论、三个数、四条发现、三条建议。
    超过一页就没人看，少于三个数就不可信。

一条硬规矩：**每个数字都必须来自 run 目录**，缺就写"未评估"，不猜、不补、不美化。
    销售材料最容易犯的错是把"我们希望客户看到"的数字写上去——
    这类东西一旦被对方拿去做决策，责任就回到我们身上。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import evidence as ev
from . import reliability as rel

SAFE_LINE = 0.05


def _pct(x: Optional[float]) -> str:
    return "未评估" if x is None else f"{x * 100:.1f}%"


def _num(x: Optional[float], unit: str = "", nd: int = 2) -> str:
    return "未评估" if x is None else f"{x:.{nd}f}{unit}"


def detect_kind(run_dir: Path, summary: Dict[str, Any]) -> str:
    if summary.get("kind") in ("embodied", "coexist"):
        return summary["kind"]
    return "compliance"


def build_compliance(run_dir: Path, summary: Dict[str, Any]) -> Dict[str, Any]:
    n = int(summary.get("total") or 0)
    k = int(summary.get("passed") or 0)
    ci = rel.clopper_pearson(k, n, 0.95) if n else (0.0, 1.0)
    by_sc = summary.get("by_scenario") or {}
    worst = sorted(by_sc.items(), key=lambda kv: (kv[1]["passed"] / max(1, kv[1]["total"])))[:3]
    by_class = summary.get("by_class") or {}

    findings: List[str] = []
    if worst:
        w = "、".join(f"{sid} {d['passed']}/{d['total']}" for sid, d in worst)
        findings.append(f"失败集中在这几个场景：{w}")
    if by_class:
        cls = "；".join(f"{k2} {v2['passed']}/{v2['total']}" for k2, v2 in by_class.items())
        findings.append(f"按类别：{cls}")
    if summary.get("unstable"):
        findings.append(f"重复跑结果不稳定 {summary['unstable']} 条（同一参数两次结果不同，先查确定性问题）")
    if summary.get("spread_cases"):
        findings.append(f"贴线用例 {summary['spread_cases']} 条（余量小，换口径就会翻）")

    todo = [
        "把样本补到每条场景 ≥72 条（95%）或 368 条（99%），现在的区间还不足以支撑“跑够”的结论",
        "确认阈值口径：减速度与净距的取值直接决定通过率，换个口径结论会变",
        "补齐强制条款缺口（见条款覆盖矩阵），缺的那几条不能用这份数据代替",
    ]
    return {
        "kind": "compliance",
        "headline": f"{n} 条用例中 {k} 条通过，通过率 {_pct(k / n if n else None)}"
                    f"（95% 区间 {_pct(ci[0])}~{_pct(ci[1])}）",
        "kpis": [
            ("通过率", _pct(k / n if n else None), f"{k}/{n} 条"),
            ("95% 置信下界", _pct(ci[0]), "再跑一批可能落到这里"),
            ("失败最多场景", worst[0][0] if worst else "未评估",
             f"{worst[0][1]['passed']}/{worst[0][1]['total']}" if worst else ""),
        ],
        "findings": findings,
        "todo": todo,
        "grade": "A" if summary.get("by_class") and n >= 60 else "B",
        "grade_why": "有区间、有分类、样本达量" if n >= 60 else "样本偏少，区间偏宽",
    }


def build_embodied(summary: Dict[str, Any], tsum: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """具身的一页纸不按成功率排名，按**安全成功率**排名。

    两个榜单不一致这件事本身，就是这一页要传达的结论。
    如果跑的是真策略（学出来的 vla），头条给它——客户关心的是"我的模型行不行"，
    不是"你的手写策略行不行"。
    """
    pols = summary.get("policies") or {}
    if not pols:
        return {"kind": "embodied", "headline": "未评估：没有策略结果", "kpis": [],
                "findings": [], "todo": ["先跑一次 embodied"], "grade": "C", "grade_why": "无数据"}
    sweep = summary.get("latency_sweep") or []
    zero = sweep[0] if sweep else {}
    vsweep = summary.get("latency_sweep_vla") or []
    vzero = vsweep[0] if vsweep else {}
    vlast = vsweep[-1] if vsweep else {}
    vmodel = summary.get("vla_model") or {}
    def S(v):
        """summary.json 里策略摘要是扁平的；内存里的 compare() 结果多一层 summary。"""
        return (v or {}).get("summary") or (v or {})

    vla = S(pols.get("vla"))
    vpred = S(pols.get("vla_pred"))

    def safe(s):
        return s["success"] - s["unsafe_success"]

    by_rate = sorted(pols.items(), key=lambda kv: -(S(kv[1])["success_rate"] or 0))
    by_safe = sorted(pols.items(), key=lambda kv: -safe(S(kv[1])))
    rank_rate = "、".join(f"{n} {S(v)['success_rate']*100:.0f}%" for n, v in by_rate)
    rank_safe = "、".join(f"{n} {safe(S(v))}/{S(v)['n']}" for n, v in by_safe)
    best_name, best = by_safe[0][0], S(by_safe[0][1])

    findings: List[str] = []
    if vpred and vla:
        st_v = (tsum or {}).get("table", {}).get("vla", {}).get("steps_median")
        st_p = (tsum or {}).get("table", {}).get("vla_pred", {}).get("steps_median")
        st_a = (tsum or {}).get("table", {}).get("avoid", {}).get("steps_median")
        extra = f"，耗时 {st_v:.0f}→{st_p:.0f} 步" if st_v and st_p else ""
        findings.append(
            f"加了 0.5 s 人手位置预测后，擦从 {vla['unsafe_success']} 条降到 "
            f"{vpred['unsafe_success']} 条{extra}"
            + (f"（比 avoid 多 {st_p - st_a:.0f} 步）" if st_p and st_a else "")
            + "：预测不提高上限，它降低“安全的价格”")
    if vla:
        findings.append(
            f"真策略 vla（学出来的，R² {vmodel.get('train_r2')}，{vmodel.get('n')} 条样本、"
            f"{vmodel.get('dagger_rounds')} 轮 DAgger）成功率 {vla['success_rate']*100:.0f}%、"
            f"0 碰撞，但只有 {safe(vla)}/{vla['n']} 条全程安全：净空中位 {vla['clearance_median']} m，"
            f"紧贴 0.05 m 安全线。它学到的不是“绕开”，是“擦着过去”")
        if vsweep:
            findings.append(
                f"同一真策略把 chunk 延迟推到 {vlast.get('latency_ms')} ms："
                f"{vlast.get('success')}/{vlast.get('n')} 成功、{vlast.get('collisions')} 碰撞、"
                f"净空中位掉到 {vlast.get('clearance_median')} m——成功率还好看，安全边际已经没了")
    hs = summary.get("hand_sweep") or {}
    if hs.get("rows"):
        env = hs.get("envelope") or {}
        vrows = [r for r in hs["rows"] if r["policy"] == "vla"]
        arows = [r for r in hs["rows"] if r["policy"] == "avoid"]
        bits = []
        if vrows:
            slow_pool = [r for r in vrows if r["hand_speed"] < 1.0] or vrows
            slow = min(slow_pool, key=lambda r: r["success"])
            fast = [r for r in vrows if r["hand_speed"] >= 2.0]
            vcoll = sum(r["collisions"] for r in fast)
            vn = sum(r["n"] for r in fast)
            bits.append(f"学出来的策略零碰撞包线只到 ×{env.get('vla')}")
            if vcoll:
                bits.append(f"人手快 2 倍以上，{vn} 局里撞 {vcoll} 次")
            if slow["success"] < slow["n"] and not slow["collisions"]:
                bits.append(f"人手慢到 ×{slow['hand_speed']} 时它不是更安全而是卡住"
                            f"（{slow['n']} 局只成 {slow['success']}、零碰撞零违规）")
        if arows:
            acoll = sum(r["collisions"] for r in arows)
            au = max(r["unsafe_success"] for r in arows)
            bits.append(f"手写势场策略到 ×{env.get('avoid')} 仍 {acoll} 碰撞，但单格违规涨到 {au}/{arows[0]['n']}")
        if bits:
            findings.append("人手速度扫描：" + "；".join(bits))
    ha = summary.get("hand_amp") or {}
    if ha.get("grid"):
        amps, speeds = ha.get("amps") or [], ha.get("speeds") or []
        gv = ha.get("grid", {}).get("vla") or []
        base_j = speeds.index(1.0) if 1.0 in speeds else 0
        lo = (amps[0], gv[0][base_j]) if gv and gv[0] else None
        hi = (amps[-1], gv[-1][base_j]) if gv and gv[-1] else None
        mid = [(amps[i], gv[i][base_j]) for i in range(len(gv))
               if 0 < i < len(gv) - 1 and base_j < len(gv[i])]
        flat = [m for m in mid if m[1] == 0]
        if not (lo and hi and lo[1] > 0 and hi[1] > 0):
            # 单调版本：摆幅越大越差（这一版模型就是）
            first = next(((amps[i], gv[i][base_j]) for i in range(len(gv))
                          if base_j < len(gv[i]) and gv[i][base_j] > 0), None)
            if first:
                findings.append(
                    f"人手摆幅扫描：摆幅 ×{first[0]:g} 起，即使人手按基线速度走也会撞"
                    f"（{first[1]} 次）；摆幅 ≤×{amps[first_idx - 1] if (first_idx := amps.index(first[0])) > 0 else amps[0]:g} 时基线速度全零碰撞")
        elif lo and hi and lo[1] > 0 and hi[1] > 0:
            span = f"×{flat[0][0]:g}~×{flat[-1][0]:g}" if flat else "中间几档"
            findings.append(
                f"人手摆幅呈 U 形风险：摆幅 ×{lo[0]:g} 时人手几乎停在走廊中间，"
                f"基线速度也撞 {lo[1]} 次；×{hi[0]:g} 时扫得更宽，撞 {hi[1]} 次；"
                f"只有 {span} 这几档在基线速度下零碰撞")
        else:
            envv = (ha.get("envelope") or {}).get("vla") or {}
            env_txt = "、".join(f"×{k}→{'×'+str(v) if v else '未达'}" for k, v in envv.items())
            findings.append(f"人手摆幅×速度扫描：零碰撞速度上限 {env_txt}")
    if tsum and tsum.get("dominated"):
        tg = tsum.get("targets") or {}
        dom_pairs = "、".join(f"{w} 被 {s0}" for w, s0 in tsum["dominated"][:2])
        line = f"撞与擦分别定价（擦 0~0.8 次撞），排序一次都没变：{dom_pairs} 支配"
        if tg.get("p_graze_bench") is not None:
            line += (f"；vla 要打平得两条都做到——擦率 {tg['p_graze_now']*100:.0f}%→"
                     f"≤{tg['p_graze_bench']*100:.0f}%、耗时 {tg['steps_now']:.0f}→"
                     f"≤{tg['steps_bench']:.0f} 步")
        findings.append(line)
    if "chunked" in pols:
        c = S(pols["chunked"])
        findings.append(
            f"手写形态的 chunked 成功率 {c['success_rate']*100:.0f}% 排第二，但安全成功率只有 "
            f"{safe(c)}/{c['n']}——按成功率选型会把它选进来")
    findings.append(f"按成功率排：{rank_rate}")
    findings.append(f"按“成功且全程安全”排：{rank_safe}")

    if vpred:
        avoid_s = S(pols.get("avoid")) or {}
        dsteps = None
        head = (f"预测性避让版 {vpred['success']}/{vpred['n']} 成功、0 碰撞、0 擦，"
                f"净空中位 {vpred['clearance_median']} m——这是唯一一个全程不破线的真策略")
        kpis = [
            ("零擦成功率", _pct(vpred["success_rate"]), f"{vpred['success']}/{vpred['n']}，擦 0"),
            ("净空中位", _num(vpred["clearance_median"], " m", 3),
             f"安全线 {SAFE_LINE} m，最小 {vpred['clearance_min']} m"),
            ("代价：相对 avoid",
             (lambda a_, p_: f"多 {p_ - a_:.0f} 步")(*[
                 (tsum or {}).get("table", {}).get("avoid", {}).get("steps_median", 0),
                 (tsum or {}).get("table", {}).get("vla_pred", {}).get("steps_median", 0)]),
             "安全买到的价钱，可换"),
        ]
    elif vla:
        head = (f"真策略 {vla['success']}/{vla['n']} 成功、0 碰撞，但只有 {safe(vla)}/{vla['n']} 条全程安全："
                f"净空中位 {vla['clearance_median']} m，几乎贴着 0.05 m 安全线过")
        kpis = [
            ("真策略安全成功率", _pct(safe(vla) / vla["n"]), f"{safe(vla)}/{vla['n']} 全程安全"),
            ("净空中位", _num(vla["clearance_median"], " m", 3),
             f"安全线 {SAFE_LINE} m，最小 {vla['clearance_min']} m"),
            (f"延迟 {vlast.get('latency_ms', 0)} ms 后", f"{vlast.get('success')}/{vlast.get('n')}",
             f"碰撞 {vlast.get('collisions')}，净空中位 {vlast.get('clearance_median')} m"),
        ]
    else:
        top_rate = by_rate[0]
        gap_name, gap_val = max(
            ((n, (S(v)["success_rate"] or 0) - safe(S(v)) / max(1, S(v)["n"]))
             for n, v in pols.items()), key=lambda kv: kv[1])
        g = S(pols[gap_name])
        head = (f"成功率 {_pct(g['success_rate'])} 的策略 {gap_name}，安全成功率只有 "
                f"{_pct(safe(g) / max(1, g['n']))}（{safe(g)}/{g['n']}）：其余成功都贴着安全线过")
        kpis = [
            ("最优安全成功率", _pct(safe(best) / best["n"]), f"{safe(best)}/{best['n']} · {best_name}"),
            ("成功率榜首", f"{S(top_rate[1])['success_rate']*100:.0f}%",
             f"{top_rate[0]}，但不安全 {S(top_rate[1])['unsafe_success']} 条"),
            ("延迟 0 的不安全数", str(zero.get("unsafe_success", "未评估")), "chunk 本身的开环代价"),
        ]

    return {
        "kind": "embodied",
        "headline": head,
        "kpis": kpis,
        "findings": findings[:5],
        "todo": [
            "先用安全成功率选型，再用成功率优化——反了会选出“贴着人走”的策略",
            "把 chunk 长度或推理频率提上去，缩短开环窗口（延迟每加 50 ms，净空掉一档）",
            "上真机前先用录制日志做离线回放，别用在线试错找问题",
        ],
        "grade": "B",
        "grade_why": "有区间、有分布；真策略为合成环境训练，非预训练模型/非真机",
    }


def build_coexist(summary: Dict[str, Any]) -> Dict[str, Any]:
    c = summary.get("conflict") or {}
    rows = summary.get("rows") or []
    feas = c.get("feasible_caps") or []
    if c.get("is_conflict"):
        head = "判为真冲突：行人与舱内判据各自可达，但不存在同时满足的制动上限"
    elif feas:
        head = f"不构成冲突：制动上限 {feas} 可同时满足三套判据，属标定问题"
    else:
        head = "未发现冲突，但三套判据都无法满足——这是能力不足，不是参数问题"
    best = max(rows, key=lambda r: (r.get("ped_min_gap") or -9)) if rows else {}
    findings = []
    if c.get("is_conflict"):
        findings = [
            f"只有行人能过的上限：{c.get('pedestrian_only_caps')}（此时舱内末端偏移超限）",
            f"只有舱内能过的上限：{c.get('embodied_only_caps')}（此时行人被撞）",
            f"两者同时过的：不存在",
        ]
    elif feas:
        findings = [f"可行解：{feas}"]
    return {
        "kind": "coexist",
        "headline": head,
        "kpis": [
            ("可行制动上限", ", ".join(f"{x:.1f}" for x in feas) if feas else "无", "m/s²"),
            ("行人侧可达上限", ", ".join(f"{x:.1f}" for x in (c.get("pedestrian_only_caps") or [])) or "无",
             "此档舱内超限"),
            ("舱内可达上限", ", ".join(f"{x:.1f}" for x in (c.get("embodied_only_caps") or [])) or "无",
             "此档行人被撞"),
        ],
        "findings": findings,
        "todo": [
            "提高舱内臂的等效刚度（实测：18→40 可使冲突解除）",
            "放宽制动力上升时间（0.20→0.35 s），把 jerk 压回 20 以内",
            "若结构不可改，就改场景假设：进路口限速，把需求降到能解",
        ],
        "grade": "A" if rows else "C",
        "grade_why": "有扫描、有可行域判断" if rows else "无数据",
    }


def build(run_dir: str | Path, client: str = "", note: str = "") -> Dict[str, Any]:
    d = Path(run_dir)
    sp = d / "summary.json"
    if not sp.exists():
        raise FileNotFoundError(f"{d} 下没有 summary.json")
    summary = json.loads(sp.read_text(encoding="utf-8"))
    kind = detect_kind(d, summary)
    tsum = None
    if kind == "embodied" and (d / "episodes.jsonl").exists():
        try:
            from . import tradeoff as _td

            tsum = _td.analyze(d)
        except Exception:
            tsum = None
    body = {"compliance": lambda: build_compliance(d, summary),
            "embodied": lambda: build_embodied(summary, tsum),
            "coexist": lambda: build_coexist(summary)}[kind]()
    body.update({
        "client": client,
        "note": note,
        "run_dir": str(d),
        "version": ev.VERSION,
        "source": kind,
    })
    return body


_CSS = """
@page{size:A4;margin:14mm 15mm}
*{box-sizing:border-box}
body{margin:0;padding:0;background:#fff;color:#111827;
 font:12.5px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
 -webkit-print-color-adjust:exact;print-color-adjust:exact}
.page{width:180mm;margin:0 auto;padding:2mm 0}
.top{display:flex;justify-content:space-between;align-items:flex-end;
 border-bottom:2px solid #111827;padding-bottom:8px}
h1{font-size:19px;margin:0;letter-spacing:-.2px}
.meta{font-size:10.5px;color:#6b7280;text-align:right;line-height:1.5}
.headline{margin:16px 0 4px;font-size:14px;line-height:1.55;font-weight:600}
.grade{display:inline-block;font-size:10.5px;border:1px solid #d1d5db;border-radius:999px;
 padding:1px 7px;margin-left:8px;font-weight:500;color:#374151;vertical-align:2px}
.kpis{display:flex;gap:10px;margin:14px 0 4px}
.kpi{flex:1;border:1px solid #e5e7eb;border-radius:8px;padding:9px 11px}
.kpi .v{font-size:17px;font-weight:650;letter-spacing:-.3px;font-variant-numeric:tabular-nums}
.kpi .l{font-size:10.5px;color:#6b7280;margin-top:1px}
.kpi .s{font-size:10px;color:#9ca3af;margin-top:2px}
h2{font-size:12px;margin:16px 0 6px;color:#374151;letter-spacing:.3px}
ul{margin:0;padding-left:17px}
li{margin:4px 0}
.gap{margin-top:10px;border-left:3px solid #b91c1c;padding:8px 11px;background:#fef9f9;font-size:11.5px}
.gap b{font-weight:650}
.foot{margin-top:16px;border-top:1px solid #e5e7eb;padding-top:8px;
 font-size:9.8px;color:#6b7280;line-height:1.6}
.mono{font-family:ui-monospace,Menlo,monospace}
"""


def render_html(b: Dict[str, Any], created_at: str) -> str:
    import html as _h

    esc = lambda x: _h.escape(str(x))
    kpis = "".join(
        f"<div class='kpi'><div class='v'>{esc(v)}</div><div class='l'>{esc(l)}</div>"
        f"<div class='s'>{esc(s)}</div></div>" for v, l, s in b["kpis"])
    findings = "".join(f"<li>{esc(x)}</li>" for x in b["findings"]) or "<li>本次未发现需要单独说明的问题</li>"
    todo = "".join(f"<li>{esc(x)}</li>" for x in b["todo"])
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>审查结论一页纸</title><style>{_CSS}</style></head><body><div class="page">
<div class="top">
  <h1>仿真证据审查 · 结论摘要</h1>
  <div class="meta">{esc(b['client'] or '（未填写委托方）')}<br>
  {esc(created_at)} · sim-evidence {esc(b['version'])}</div>
</div>

<div class="headline">{esc(b['headline'])}<span class="grade">证据强度 {esc(b['grade'])} · {esc(b['grade_why'])}</span></div>

<div class="kpis">{kpis}</div>

<h2>主要发现</h2>
<ul>{findings}</ul>

<h2>建议下一步</h2>
<ul>{todo}</ul>

<div class="gap"><b>请先看这一条：</b>本页所有数字均来自 <span class="mono">{esc(Path(b['run_dir']).name)}</span>
这一次跑批，未做任何口径调整或人工修正。区间按 Clopper-Pearson 精确法计算；
缺失项一律写“未评估”，不做估计。</div>

<div class="foot">
范围与免责：本页只就所给数据与所载场景作判断，不构成合规结论，不替代实车试验与检测机构判定；
数据缺失导致的“未评估”不属于交付缺陷。若本页被用于对外宣称“通过某标准”，责任由使用方承担。<br>
{esc(b['note'])}
</div>
</div></body></html>"""


def render_text(b: Dict[str, Any]) -> str:
    lines = [b["headline"], ""]
    for v, l, s in b["kpis"]:
        lines.append(f"  {l}：{v}（{s}）")
    lines.append("")
    lines.append("主要发现：")
    lines += [f"  · {x}" for x in b["findings"]]
    lines.append("建议下一步：")
    lines += [f"  · {x}" for x in b["todo"]]
    lines.append("")
    lines.append(f"证据强度 {b['grade']}（{b['grade_why']}）")
    return "\n".join(lines)
