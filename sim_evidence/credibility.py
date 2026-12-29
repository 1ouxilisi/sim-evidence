"""仿真可信度评估：按 GB/T 47025 附录 A 的四段框架，把能做的做掉，做不了的写清楚。

附录 A 要四件事：管理（A.2）、分析（A.3）、验证（A.4）、确认（A.5）。
本模块覆盖的是 **A.4 验证** 三项 + **A.5.7 不确定性** 的一半：

| 本模块的检查 | 对应附录 A | 做了什么 |
|---|---|---|
| `code` | A.4.2 代码验证 | 参数空间边界扫描：极端参数下是否出现非物理输出（负速度、NaN、步长错位） |
| `calculation` | A.4.3 计算验证 | 步长收敛性：dt 减半再减半，指标相对差是否随之收缩 |
| `sensitivity` | A.4.4 敏感性分析 | 参数扰动对输出的影响排序，找出最关键的输入 |
| `uncertainty` | A.5.7 不确定性特征 | 感知噪声下的蒙特卡洛分布（P5/P50/P95），给出结论的稳定区间 |
| `confirmation` | A.5 建模与仿真确认 | **不做**——需要实车数据。只输出"缺什么"的清单 |

最后一项刻意做成永远 unavailable：一个可信度报告如果五项全绿，那它大概率在骗人。
真引擎接进来之后，`confirmation` 仍然要靠客户提供实车对标数据，这一点在报告里写死。
"""
from __future__ import annotations

import html
import json
import math
import statistics
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapters import registry
from .generator import generate_cases
from .models import Scenario

CHECKS = ("code", "calculation", "sensitivity", "uncertainty")


# ---------- A.4.2 代码验证：参数空间边界扫描 ----------

def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def check_code(lib: Dict[str, Scenario], make_adapter) -> Dict[str, Any]:
    rows = []
    issues: List[Dict[str, str]] = []
    for sid in sorted(lib):
        sc = lib[sid]
        adapter = make_adapter()
        cases = generate_cases(sc, n=3, seed=3)
        # 追加两组极端参数：采样下界与上界
        extremes = []
        for pname, spec in ((sc.ego or {}).get("param_space") or {}).items():
            if spec is None:
                continue
            rng = spec if isinstance(spec, list) else None
            if rng and len(rng) == 2:
                for v in rng:
                    c = generate_cases(sc, n=1, seed=3)[0]
                    extremes.append(replace(c, params=dict(c.params, **{pname: v}), case_id=f"{c.case_id}-edge"))
        bad = 0
        for c in cases + extremes:
            try:
                out = adapter.run(sc, c)
            except Exception as exc:  # noqa: BLE001
                bad += 1
                issues.append({"scenario": sid, "case": c.case_id, "issue": f"执行抛异常 {type(exc).__name__}: {exc}"})
                continue
            m = out["metrics"]
            if m.get("final_speed", 0) < -1e-6:
                bad += 1
                issues.append({"scenario": sid, "case": c.case_id, "issue": f"出现负车速 {m['final_speed']}"})
            if m.get("steps") != int(round(sc.duration / sc.dt)):
                bad += 1
                issues.append({"scenario": sid, "case": c.case_id,
                               "issue": f"步数与 duration/dt 不一致：{m.get('steps')}"})
            for key in ("min_gap", "ttc_min", "max_decel", "max_jerk"):
                v = m.get(key)
                if v is not None and not _finite(v):
                    bad += 1
                    issues.append({"scenario": sid, "case": c.case_id, "issue": f"{key} 非有限值：{v}"})
        rows.append({"scenario": sid, "cases": len(cases) + len(extremes), "violations": bad})
    return {
        "id": "code",
        "title": "代码验证 · 参数空间边界扫描",
        "clause": "GB/T 47025 A.4.2",
        "ok": not issues,
        "rows": rows,
        "issues": issues,
        "note": "只证明“边界参数下没有非物理输出”，不等于代码级静态验证（无形式化方法、无覆盖率统计）。",
    }


# ---------- A.4.3 计算验证：步长收敛 ----------

def check_calculation(lib: Dict[str, Scenario], make_adapter, target_rel: float = 0.05) -> Dict[str, Any]:
    rows = []
    for sid in sorted(lib):
        sc = lib[sid]
        case = generate_cases(sc, n=1, seed=5)[0]
        seq = []
        for div in (1, 2, 4):
            dt = round(sc.dt / div, 6)
            s2 = replace(sc, dt=dt)
            m = make_adapter().run(s2, case)["metrics"]
            seq.append({"dt": dt, "min_gap": m.get("min_gap"), "max_decel": m.get("max_decel"),
                        "distance": m.get("distance")})
        rel = []
        for i in range(1, len(seq)):
            a, b = seq[i - 1]["min_gap"], seq[i]["min_gap"]
            if _finite(a) and _finite(b) and abs(a) > 1e-9:
                rel.append(abs(b - a) / abs(a))
        final = rel[-1] if rel else None
        # “收敛”不等于“相对差逐次变小”：min_gap 会被 0.1 s 的控制步长量化，
        # 步长减半时差值可能在 0.1%~0.3% 之间来回跳。判据因此是两条之一：
        #   ① 相对差单调下降；② 最终相对差已落到 1% 以下（抖动在数值噪声级）。
        monotonic = len(rel) == 2 and rel[1] < rel[0]
        last_abs = None
        if len(seq) >= 2 and _finite(seq[-1]["min_gap"]) and _finite(seq[-2]["min_gap"]):
            last_abs = abs(seq[-1]["min_gap"] - seq[-2]["min_gap"])
        # 相对差对接近 0 的量（雾天停车只剩 2.5 m 间距）会放大噪声，所以再给一条绝对判据：
        # 最终步长变化量的绝对值 ≤ 0.05 m，也算落到噪声级。
        noise_floor = ((final is not None and final <= 0.01)
                       or (last_abs is not None and last_abs <= 0.05))
        shrinking = bool(monotonic or noise_floor)
        rows.append({
            "scenario": sid,
            "series": seq,
            "rel_diff": [round(x, 6) for x in rel],
            "converging": bool(shrinking),
            "abs_diff_m": round(last_abs, 6) if last_abs is not None else None,
            "ok": (final is None) or final <= target_rel,
        })
    bad = [r for r in rows if not r["ok"]]
    return {
        "id": "calculation",
        "title": "计算验证 · 步长收敛",
        "clause": "GB/T 47025 A.4.3",
        "ok": not bad,
        "rows": rows,
        "issues": [{"scenario": r["scenario"], "issue": f"dt 减半后最小车距相对变化 {r['rel_diff']}"} for r in bad],
        "note": (f"判据：dt 连续减半（1→1/2→1/4），最终相对差 ≤ {target_rel*100:.0f}% 记为可接受；"
                 "“收敛”取二选一——相对差单调下降，或最终相对差 ≤1%（绝对差 ≤0.05 m），"
                 "即已落在 0.1 s 控制步长的量化噪声里。未收敛说明结论对步长敏感，报出的数字不能当定论。"),
    }


# ---------- A.4.4 敏感性分析：影响排序 ----------

def check_sensitivity(lib: Dict[str, Scenario], make_adapter) -> Dict[str, Any]:
    rows = []
    for sid in sorted(lib):
        sc = lib[sid]
        base_case = generate_cases(sc, n=1, seed=7)[0]
        try:
            base = make_adapter().run(sc, base_case)["metrics"]
        except Exception:  # noqa: BLE001
            continue
        impacts = []
        for pname, value in base_case.params.items():
            if not isinstance(value, (int, float)) or abs(float(value)) < 1e-9:
                continue
            best = 0.0
            for factor in (0.8, 1.2):
                c = replace(base_case, params=dict(base_case.params, **{pname: round(float(value) * factor, 4)}))
                m = make_adapter().run(sc, c)["metrics"]
                for key in ("min_gap", "distance"):
                    a, b = base.get(key), m.get(key)
                    if _finite(a) and _finite(b) and abs(a) > 1e-6:
                        best = max(best, abs(b - a) / abs(a))
            impacts.append({"param": pname, "impact": round(best, 4)})
        impacts.sort(key=lambda x: -x["impact"])
        rows.append({"scenario": sid, "ranking": impacts, "top": impacts[0]["param"] if impacts else None})
    return {
        "id": "sensitivity",
        "title": "敏感性分析 · 关键参数排序",
        "clause": "GB/T 47025 A.4.4",
        "ok": True,
        "rows": rows,
        "issues": [],
        "note": ("影响度 = 参数上下浮动 20% 时，最小车距与行驶距离的最大相对变化。排在前面的参数必须做鲁棒校准，"
                 "否则结论主要由它决定。注意 friction 普遍为 0.00：mock 的运动学模型只有触到极限制动时摩擦才起作用，"
                 "说明“路面附着”这条路在本引擎里几乎是断的，需在 CARLA 上复核。"),
    }


# ---------- A.5.7 不确定性：感知噪声下的分布 ----------

def _pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    vals = sorted(values)
    idx = max(0, min(len(vals) - 1, int(round(q * (len(vals) - 1)))))
    return round(vals[idx], 4)


def check_uncertainty(lib: Dict[str, Scenario], make_adapter, n: int = 30) -> Dict[str, Any]:
    rows = []
    for sid in sorted(lib):
        sc = lib[sid]
        if not sc.perception:
            continue
        base = generate_cases(sc, n=1, seed=9)[0]
        gaps, decels, detects, collisions = [], [], [], 0
        for i in range(n):
            c = replace(base, seed=i, case_id=f"{base.case_id}-mc{i}")
            m = make_adapter().run(sc, c)["metrics"]
            if _finite(m.get("min_gap")):
                gaps.append(float(m["min_gap"]))
            decels.append(float(m.get("max_decel") or 0.0))
            if m.get("detect_rate") is not None:
                detects.append(float(m["detect_rate"]))
            if m.get("collision"):
                collisions += 1
        rows.append({
            "scenario": sid,
            "runs": n,
            "min_gap": {"p5": _pct(gaps, 0.05), "p50": _pct(gaps, 0.5), "p95": _pct(gaps, 0.95)},
            "max_decel": {"p50": _pct(decels, 0.5), "p95": _pct(decels, 0.95)},
            "detect_rate": {"p5": _pct(detects, 0.05), "p50": _pct(detects, 0.5)},
            "collision_rate": round(collisions / n, 3),
            "spread": round(max(gaps) - min(gaps), 4) if len(gaps) > 1 else 0.0,
        })
    return {
        "id": "uncertainty",
        "title": "不确定性 · 感知噪声下的蒙特卡洛",
        "clause": "GB/T 47025 A.5.7",
        "ok": True,
        "rows": rows,
        "issues": [],
        "note": "同一用例换随机种子跑 N 次，给出最小车距与漏检率的分布。分布很宽说明单条用例的结论不稳，报“通过”时要带上这个区间。",
    }


# ---------- A.5 确认：只输出缺什么 ----------

def check_confirmation(lib: Dict[str, Scenario]) -> Dict[str, Any]:
    return {
        "id": "confirmation",
        "title": "建模与仿真确认 · 与实车结果一致性",
        "clause": "GB/T 47025 A.5.1~A.5.6 / GB 44721 6.2.1.9.2",
        "ok": False,
        "status": "unavailable",
        "rows": [],
        "issues": [{"scenario": "-", "issue": "缺少实车对标数据，本工具无法自行完成确认"}],
        "note": "这一项不可能由仿真工具单方面完成，也不该被算进“通过率”。",
        "requires": [
            "同一具体场景的实车试验数据（≥10 组），含自车轨迹、目标车轨迹、触发时刻",
            "性能观测量定义（离散值 / 时间演化 / 状态变化三类至少要选一类）",
            "相关性阈值（KPI 的可接受偏差，需由制造商与检测机构约定）",
            "统计学比较方法（如均方根误差、Bland-Altman、T 检验）",
        ],
    }


def run_all(lib: Dict[str, Scenario], adapter_name: str = "mock",
            adapter_opts: Optional[Dict[str, Any]] = None, n_unc: int = 30,
            tool_version: str = "") -> Dict[str, Any]:
    opts = adapter_opts or {}

    def make_adapter():
        return registry.create(adapter_name, opts)

    checks = {
        "code": check_code(lib, make_adapter),
        "calculation": check_calculation(lib, make_adapter),
        "sensitivity": check_sensitivity(lib, make_adapter),
        "uncertainty": check_uncertainty(lib, make_adapter, n=n_unc),
        "confirmation": check_confirmation(lib),
    }
    done = [c for k, c in checks.items() if k in CHECKS]
    return {
        "tool_version": tool_version,
        "adapter": adapter_name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scenarios": sorted(lib),
        "checks": checks,
        "summary": {
            "done": len(done),
            "passed": sum(1 for c in done if c["ok"]),
            "total": len(CHECKS),
            "unavailable": ["confirmation"],
            "verdict": "本报告不构成可信度评估结论：A.2 管理、A.3 分析、A.5 确认三部分仍需另行完成。",
        },
    }


# ---------- 渲染 ----------

def render_text(rep: Dict[str, Any]) -> str:
    lines = []
    for key in ("code", "calculation", "sensitivity", "uncertainty", "confirmation"):
        c = rep["checks"].get(key)
        if not c:
            continue
        mark = "✓" if c["ok"] else ("—" if c.get("status") == "unavailable" else "✗")
        lines.append(f"{mark} {c['title']}  [{c['clause']}]")
        if key == "calculation":
            for r in c["rows"]:
                lines.append(f"    {r['scenario']:26s} rel_diff={r['rel_diff']} 收敛={r['converging']}")
        elif key == "sensitivity":
            for r in c["rows"]:
                top = "、".join(f"{x['param']}({x['impact']:.2f})" for x in r["ranking"][:3])
                lines.append(f"    {r['scenario']:26s} {top}")
        elif key == "uncertainty":
            for r in c["rows"]:
                g = r["min_gap"]
                lines.append(f"    {r['scenario']:26s} min_gap P5/P50/P95={g['p5']}/{g['p50']}/{g['p95']}"
                             f" 碰撞率={r['collision_rate']}")
        elif key == "confirmation":
            for req in c.get("requires", []):
                lines.append(f"    需要：{req}")
        else:
            for r in c["rows"]:
                lines.append(f"    {r['scenario']:26s} 用例 {r['cases']}  违规 {r['violations']}")
    s = rep["summary"]
    lines.append(f"\n可执行检查 {s['done']}/{s['total']} 通过 {s['passed']}；{s['verdict']}")
    return "\n".join(lines)


CSS = """
:root{--ink:#1a1a1a;--muted:#6b7280;--line:#e5e7eb;--ok:#0f766e;--bad:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0 auto;padding:40px 32px 64px;max-width:1000px;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
color:var(--ink);line-height:1.65;font-size:14px}
h1{font-size:23px;margin:0 0 6px}
h2{font-size:15px;margin:30px 0 8px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin:0 0 20px}
.ok{color:var(--ok);font-weight:600}.no{color:var(--bad);font-weight:600}.na{color:var(--warn);font-weight:600}
table{width:100%;border-collapse:collapse;margin:8px 0;font-size:12.5px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#fafafa;font-size:12px;color:#374151}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.note{color:var(--muted);font-size:12px;margin-top:6px}
.box{border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:10px 0;background:#fbfbfc}
ul{margin:6px 0 0 18px;padding:0}
"""


def render_html(rep: Dict[str, Any]) -> str:
    def esc(x: Any) -> str:
        return html.escape("" if x is None else str(x))

    blocks = []
    for key in ("code", "calculation", "sensitivity", "uncertainty", "confirmation"):
        c = rep["checks"].get(key)
        if not c:
            continue
        cls = "ok" if c["ok"] else ("na" if c.get("status") == "unavailable" else "no")
        label = "通过" if c["ok"] else ("未执行" if c.get("status") == "unavailable" else "未通过")
        inner = ""
        if key in ("code",):
            inner = "<table><tr><th>场景</th><th>用例</th><th>违规</th></tr>" + "".join(
                f'<tr><td class="mono">{esc(r["scenario"])}</td><td>{r["cases"]}</td>'
                f'<td class="{"no" if r["violations"] else "ok"}">{r["violations"]}</td></tr>' for r in c["rows"]) + "</table>"
        elif key == "calculation":
            inner = "<table><tr><th>场景</th><th>相对差（dt/2、dt/4）</th><th>收敛</th></tr>" + "".join(
                f'<tr><td class="mono">{esc(r["scenario"])}</td><td class="mono">{esc(r["rel_diff"])}</td>'
                f'<td class="{"ok" if r["converging"] else "no"}">{"是" if r["converging"] else "否"}</td></tr>'
                for r in c["rows"]) + "</table>"
        elif key == "sensitivity":
            def _rank_cell(r):
                # 3.10 兼容：内层格式串先算成字符串，不在 f-string 里再嵌 f-string
                parts = ["%s(%.2f)" % (x["param"], x["impact"]) for x in r["ranking"][:3]]
                return esc("、".join(parts))

            inner = "<table><tr><th>场景</th><th>关键参数（影响度）</th></tr>" + "".join(
                f'<tr><td class="mono">{esc(r["scenario"])}</td><td>{_rank_cell(r)}</td></tr>'
                for r in c["rows"]) + "</table>"
        elif key == "uncertainty":
            inner = ("<table><tr><th>场景</th><th>min_gap P5/P50/P95 (m)</th><th>最大减速度 P95</th>"
                     "<th>漏检率 P5</th><th>碰撞率</th></tr>" + "".join(
                         f'<tr><td class="mono">{esc(r["scenario"])}</td>'
                         f'<td class="mono">{r["min_gap"]["p5"]} / {r["min_gap"]["p50"]} / {r["min_gap"]["p95"]}</td>'
                         f'<td>{r["max_decel"]["p95"]}</td><td>{r["detect_rate"]["p5"]}</td>'
                         f'<td>{r["collision_rate"]}</td></tr>' for r in c["rows"]) + "</table>")
        elif key == "confirmation":
            inner = "<div class='box'><b>本工具无法完成，需客户提供：</b><ul>" + "".join(
                f"<li>{esc(x)}</li>" for x in c.get("requires", [])) + "</ul></div>"
        blocks.append(f'<h2>{esc(c["title"])} <span class="mono">[{esc(c["clause"])}]</span> '
                      f'<span class="{cls}">{label}</span></h2>{inner}<p class="note">{esc(c["note"])}</p>')

    s = rep["summary"]
    body = f"""
<h1>仿真可信度评估</h1>
<p class="sub">引擎 {esc(rep['adapter'])} · 工具版本 {esc(rep['tool_version'])} · 生成于 {esc(rep['generated_at'])} ·
覆盖 {len(rep['scenarios'])} 个场景</p>
<div class="box"><b>{esc(s['verdict'])}</b><br>
可执行检查 {s['done']} 项，通过 {s['passed']} 项；不可执行 {len(s['unavailable'])} 项（{esc('、'.join(s['unavailable']))}）。</div>
{''.join(blocks)}
<p class="note">按 GB/T 47025 附录 A 组织，但只覆盖 A.4 与 A.5.7 的一部分。A.2 管理、A.3 分析、A.5 确认未完成，
因此这份文件不能作为“可信度评估报告”交付给检测机构，只能作为内部自查记录。</p>
"""
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>仿真可信度评估</title><style>{CSS}</style></head><body>{body}</body></html>'


def write(rep: Dict[str, Any], html_path: str, json_path: Optional[str] = None) -> Dict[str, str]:
    p = Path(html_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(rep), encoding="utf-8")
    out = {"html": str(p)}
    if json_path:
        q = Path(json_path)
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        out["json"] = str(q)
    return out
