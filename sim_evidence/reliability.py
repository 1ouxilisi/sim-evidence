"""可靠性样本量：回答“跑够了吗”这个没人愿意正面回答的问题。

问题不是“跑了多少条”，而是“这些条数能支撑多强的结论”。
20 条全过，听起来很棒；但二项分布的 95% 置信下界只有 83%——
也就是说，真实通过率可能低到 83%，只是这 20 条没抽到坏样本。
想证明 99%，零失败条件下至少要 299 条。

三个工具：
    clopper_pearson(k, n)  精确置信区间（不是正态近似，小样本时才不会给出 >1 的荒谬上界）
    required_n(target, conf) 要证到目标可靠度需要多少条（零失败/按实测失败率两种）
    compare_two(k1, n1, k2, n2) 两组通过率差异是否显著（两比例 z 检验）

一个刻意的保守：区间一律报**双侧**。客户问“最差能差到哪”，给的是双侧下界，
比单侧下界更难看，但那是真的。只报点估计（62.5%）等于假装样本无限。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_CONF = 0.95
DEFAULT_TARGET = 0.99


# ---------- 正则化不完全贝塔函数（Clopper-Pearson 需要） ----------

def _betacf(a: float, b: float, x: float, itmax: int = 200, eps: float = 3e-12) -> float:
    """不完全贝塔函数的连分式（Lentz 法）。"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """正则化不完全贝塔 I_x(a,b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_quantile(p: float, a: float, b: float) -> float:
    """二分求贝塔分位数，够用且不依赖 scipy。"""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, conf: float = DEFAULT_CONF, sided: int = 2) -> Tuple[float, float]:
    """二项比例的精确置信区间。k 通过 / n 总数。

    sided=2 是默认（双侧），因为客户问的是“最差能差到哪”，双侧下界更保守。
    sided=1 时下界更松（20 条全过：双侧 83.2% vs 单侧 86.1%），可靠性论断里常用单侧。
    两种都给，别让人以为只有一个答案。
    """
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(k, n))
    alpha = 1.0 - conf
    tail = alpha if sided == 1 else alpha / 2
    lo = 0.0 if k == 0 else _beta_quantile(tail, k, n - k + 1)
    hi = 1.0 if k == n else _beta_quantile(1 - tail, k + 1, n - k)
    return (round(lo, 6), round(hi, 6))


def wilson(k: int, n: int, conf: float = DEFAULT_CONF) -> Tuple[float, float]:
    """Wilson 区间：用作 CP 的交叉校验（正态近似在小样本上会给出负下界）。"""
    if n <= 0:
        return (0.0, 1.0)
    z = _z(conf)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def _z(conf: float) -> float:
    table = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}
    for c, z in table.items():
        if abs(conf - c) < 1e-9:
            return z
    lo, hi = 0.0, 6.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < 0.5 + conf / 2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def required_n(target: float, conf: float = DEFAULT_CONF, failure_rate: float = 0.0,
               sided: int = 2) -> Dict[str, Any]:
    """要证到 target 可靠度，至少多少条。

    failure_rate=0 是“零失败”口径；failure_rate>0 时按实测失败率外推。
    失败率高于 1-target 时**数学上不可能**，返回 possible=False——这一点必须说出来，
    不能让客户以为"再多跑几千条就行了"。
    """
    if not 0 < target < 1:
        raise ValueError("target 必须在 (0,1)")
    if failure_rate > (1 - target):
        return {"n": None, "possible": False, "assumed_failure_rate": failure_rate,
                "confidence": conf, "target": target, "sided": sided,
                "note": f"实测失败率 {failure_rate:.1%} 高于 {1 - target:.1%}，再多样本也证不到 {target:.0%}"}
    if failure_rate <= 0:
        n = max(1, math.ceil(math.log(1 - conf) / math.log(target)))
        while clopper_pearson(n, n, conf, sided)[0] < target:
            n += 1
        return {"n": n, "possible": True, "assumed_failure_rate": 0.0, "confidence": conf,
                "target": target, "sided": sided,
                "note": "零失败口径：全部通过时才成立"}
    lo, hi = 1, 2_000_000
    while lo < hi:
        mid = (lo + hi) // 2
        k = int(round(mid * (1 - failure_rate)))
        if clopper_pearson(k, mid, conf, sided)[0] >= target:
            hi = mid
        else:
            lo = mid + 1
    return {"n": lo, "possible": True, "assumed_failure_rate": failure_rate, "confidence": conf,
            "target": target, "sided": sided, "note": "按实测失败率外推，假设失败率不随样本量变化"}


def compare_two(k1: int, n1: int, k2: int, n2: int) -> Dict[str, Any]:
    """两比例 z 检验：标准组与泛化组的差距是不是抽样噪声。"""
    if n1 <= 0 or n2 <= 0:
        return {"available": False}
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"available": True, "diff": 0.0, "z": 0.0, "p_value": 1.0, "significant": False}
    z = (p1 - p2) / se
    p_value = 2 * (1 - _norm_cdf(abs(z)))
    return {"available": True, "p1": round(p1, 4), "p2": round(p2, 4),
            "diff": round(p1 - p2, 4), "z": round(z, 3), "p_value": round(p_value, 4),
            "significant": p_value < 0.05}


def assess(run_dir: str | Path, conf: float = DEFAULT_CONF, target: float = DEFAULT_TARGET,
           tags_of: Optional[Dict[str, Sequence[str]]] = None,
           class_of: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """读一个 run，给出总体与逐场景的可靠性下界，以及“还差多少条”。"""
    p = Path(run_dir) / "results.jsonl"
    if not p.exists():
        return {"available": False, "reason": f"{run_dir} 里没有 results.jsonl"}
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not recs:
        return {"available": False, "reason": "results.jsonl 为空"}

    def _block(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        k = sum(1 for r in rows if r.get("passed"))
        lo, hi = clopper_pearson(k, n, conf)
        wlo, whi = wilson(k, n, conf)
        need0 = required_n(target, conf)["n"]
        req = required_n(target, conf, failure_rate=1 - k / n) if k < n else {"n": need0, "possible": True}
        need_obs = req.get("n")
        return {"n": n, "passed": k, "rate": round(k / n, 4), "ci_low": lo, "ci_high": hi,
                "wilson": [wlo, whi], "ci_width": round(hi - lo, 4),
                "need_zero_failure": need0, "need_at_observed_rate": need_obs,
                "possible": bool(req.get("possible", True)),
                "shortfall": max(0, (need_obs or 0) - n)}

    overall = _block(recs)
    by_scenario = {}
    for sid in sorted({r["scenario_id"] for r in recs}):
        by_scenario[sid] = _block([r for r in recs if r["scenario_id"] == sid])

    classes: Dict[str, Dict[str, Any]] = {}
    if tags_of:
        for r in recs:
            sc = tags_of.get(r["scenario_id"]) or []
            key = "mrm" if "mrm" in sc else "other"
            classes.setdefault(key, {"n": 0, "passed": 0})
            classes[key]["n"] += 1
            classes[key]["passed"] += 1 if r.get("passed") else 0

    cmp_out = None
    if class_of:
        st = [r for r in recs if class_of.get(r["scenario_id"]) == "standard"]
        ge = [r for r in recs if class_of.get(r["scenario_id"]) == "generalized"]
        if st and ge:
            k1, n1 = sum(1 for r in st if r.get("passed")), len(st)
            k2, n2 = sum(1 for r in ge if r.get("passed")), len(ge)
            c = compare_two(k1, n1, k2, n2)
            c.update({"k1": k1, "n1": n1, "k2": k2, "n2": n2,
                      "ci1": clopper_pearson(k1, n1, conf), "ci2": clopper_pearson(k2, n2, conf),
                      "ci1_sided": clopper_pearson(k1, n1, conf, 1),
                      "ci2_sided": clopper_pearson(k2, n2, conf, 1)})
            cmp_out = c

    # 逐场景 20 条时，区间宽度普遍在 ±10 个百分点以上——这个数本身就是结论
    widths = [b["ci_width"] for b in by_scenario.values()]
    return {
        "available": True,
        "run_dir": str(run_dir),
        "conf": conf,
        "target": target,
        "overall": overall,
        "by_scenario": by_scenario,
        "median_ci_width": round(sorted(widths)[len(widths) // 2], 4) if widths else None,
        "compare": cmp_out,
        "verdict": _verdict(overall, target),
    }


def _verdict(overall: Dict[str, Any], target: float) -> str:
    if overall["ci_low"] >= target:
        return f"样本量足以支撑 {target:.0%} 的可靠性下界（95% 置信），可以写进结论。"
    if not overall.get("possible", True):
        return (f"样本量不足以支撑 {target:.0%}：当前 95% 置信下界 {overall['ci_low']:.1%}，"
                f"且实测失败率 {1 - overall['rate']:.1%} 已高于 {1 - target:.1%}——再多跑也证不到，得先改车。")
    return (f"样本量不足以支撑 {target:.0%} 的可靠性下界：当前 95% 置信下界只有 "
            f"{overall['ci_low']:.1%}。要写到 {target:.0%}，零失败条件下需 {overall['need_zero_failure']} 条"
            f"（现 {overall['n']} 条，差 {overall['shortfall']}）。")


# ---------- 呈现 ----------

def curve_width(p: float, conf: float = DEFAULT_CONF,
                ns: Sequence[int] = (20, 50, 100, 160, 300, 500, 800, 1200)) -> List[Dict[str, Any]]:
    """固定点估计下，区间宽度随样本量收缩的速度。用来回答“再加多少条能收窄多少”。"""
    out = []
    for n in ns:
        k = int(round(n * p))
        lo, hi = clopper_pearson(k, n, conf)
        out.append({"n": n, "k": k, "rate": round(k / n, 4), "low": lo, "high": hi,
                    "width": round(hi - lo, 4)})
    return out


def render_text(rep: Dict[str, Any]) -> str:
    if not rep.get("available"):
        return f"可靠性评估不可用：{rep.get('reason')}"
    o = rep["overall"]
    lines = [f"可靠性样本量 · {o['n']} 条 · {rep['conf']:.0%} 置信 · 目标可靠度 {rep['target']:.0%}", ""]
    lines.append(f"  总体通过 {o['passed']}/{o['n']} = {o['rate'] * 100:.1f}%"
                 f"   95% 区间 [{o['ci_low'] * 100:.1f}%, {o['ci_high'] * 100:.1f}%]"
                 f"   宽 {o['ci_width'] * 100:.1f} 个百分点")
    lines.append(f"  逐场景区间宽度中位：{rep['median_ci_width'] * 100:.1f} 个百分点")
    lines.append(f"  要证到 {rep['target']:.0%}（零失败、双侧）：需 {o['need_zero_failure']} 条/场景")
    lines.append("")
    for sid, b in rep["by_scenario"].items():
        need = (f"需 {b['need_at_observed_rate']} 条" if b["possible"] and b["need_at_observed_rate"]
                else "再多也证不到")
        lines.append(f"  {sid:<24} {b['passed']:>2}/{b['n']:<3} {b['rate'] * 100:5.1f}%"
                     f"  区间 [{b['ci_low'] * 100:5.1f}%, {b['ci_high'] * 100:5.1f}%]  {need}")
    if rep.get("compare"):
        c = rep["compare"]
        lines.append("")
        lines.append(f"标准 vs 泛化：{c['p1'] * 100:.1f}% vs {c['p2'] * 100:.1f}%，"
                     f"差 {c['diff'] * 100:.1f} 个百分点，p={c['p_value']}"
                     f"（{'差异显著' if c['significant'] else '不能排除抽样噪声'}）")
    lines.append("")
    lines.append(rep["verdict"])
    return "\n".join(lines)


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1180px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:160px}
.kpi .n{font-size:23px;font-weight:650;letter-spacing:-.5px}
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
.bar{height:9px;background:#eef2f7;border-radius:5px;position:relative;overflow:hidden}
.bar i{position:absolute;height:100%;background:#93b4e6;border-radius:5px}
.bar b{position:absolute;width:2px;height:100%;background:#111827}
"""


def _svg_width_curve(rep: Dict[str, Any], w: int = 760, h: int = 200) -> str:
    cur = curve_width(rep["overall"]["rate"], rep["conf"])
    pad_l, pad_b, pad_t = 46, 28, 12
    xs = [c["n"] for c in cur]
    max_x, max_y = max(xs), max(c["width"] for c in cur)
    pts = []
    for c in cur:
        x = pad_l + (c["n"] / max_x) * (w - pad_l - 12)
        y = pad_t + (1 - c["width"] / max_y) * (h - pad_t - pad_b)
        pts.append(f"{x:.1f},{y:.1f}")
    dots = "".join(
        f"<circle cx='{p.split(',')[0]}' cy='{p.split(',')[1]}' r='2.5' fill='#3b6fb6'/>" for p in pts)
    labels = "".join(
        f"<text x='{pad_l + (c['n'] / max_x) * (w - pad_l - 12):.0f}' y='{h - 8}' font-size='10' "
        f"fill='#9ca3af' text-anchor='middle'>{c['n']}</text>" for c in cur)
    return (f"<svg width='{w}' height='{h}' role='img' aria-label='区间宽度随样本量收缩'>"
            f"<line x1='{pad_l}' y1='{h - pad_b}' x2='{w - 12}' y2='{h - pad_b}' stroke='#e5e7eb'/>"
            f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{h - pad_b}' stroke='#e5e7eb'/>"
            f"<polyline fill='none' stroke='#3b6fb6' stroke-width='2' points='{' '.join(pts)}'/>{dots}{labels}"
            f"<text x='6' y='{pad_t + 4}' font-size='10' fill='#9ca3af'>{max_y * 100:.0f}%</text>"
            f"<text x='14' y='{h - pad_b}' font-size='10' fill='#9ca3af'>0</text></svg>")


def render_html(rep: Dict[str, Any]) -> str:
    import html as _h
    if not rep.get("available"):
        return (f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>可靠性</title></head>"
                f"<body><h2>不可用</h2><p>{_h.escape(str(rep.get('reason')))}</p></body></html>")
    esc = lambda x: _h.escape(str(x))
    o = rep["overall"]
    rows = ""
    for sid, b in rep["by_scenario"].items():
        mark = "ok" if b["possible"] else "no"
        need = f"{b['need_at_observed_rate']}" if b["possible"] and b["need_at_observed_rate"] else "—"
        rows += (f"<tr><td class='mono'>{esc(sid)}</td><td class='num'>{b['passed']}/{b['n']}</td>"
                 f"<td class='num'>{b['rate'] * 100:.1f}%</td>"
                 f"<td class='num'>[{b['ci_low'] * 100:.1f}%, {b['ci_high'] * 100:.1f}%]</td>"
                 f"<td class='num'>{b['ci_width'] * 100:.1f}</td>"
                 f"<td class='num'>{need}</td>"
                 f"<td class='{mark}'>{'可达' if b['possible'] else '再多也证不到'}</td></tr>")

    cmp_html = ""
    if rep.get("compare"):
        c = rep["compare"]
        cmp_html = (f"<h2>三、标准组与泛化组的差距</h2>"
                    f"<table><thead><tr><th>组</th><th>通过/总数</th><th>点估计</th><th>95% 区间</th></tr></thead><tbody>"
                    f"<tr><td>标准</td><td class='num'>{c['k1']}/{c['n1']}</td>"
                    f"<td class='num'>{c['p1'] * 100:.1f}%</td>"
                    f"<td class='num'>[{c['ci1'][0] * 100:.1f}%, {c['ci1'][1] * 100:.1f}%]</td></tr>"
                    f"<tr><td>泛化</td><td class='num'>{c['k2']}/{c['n2']}</td>"
                    f"<td class='num'>{c['p2'] * 100:.1f}%</td>"
                    f"<td class='num'>[{c['ci2'][0] * 100:.1f}%, {c['ci2'][1] * 100:.1f}%]</td></tr>"
                    f"</tbody></table>"
                    f"<p>差 {c['diff'] * 100:.1f} 个百分点，两比例 z 检验 z={c['z']}，p={c['p_value']}——"
                    f"{'差异显著' if c['significant'] else '不能排除抽样噪声'}。"
                    f"但两个区间{'重叠' if c['ci1'][0] <= c['ci2'][1] else '不重叠'}，"
                    f"说明方向可信、幅度不可靠。</p>")

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>可靠性样本量</title><style>{_CSS}</style></head><body>
<h1>跑够了吗 · 可靠性样本量</h1>
<p class="sub">{o['n']} 条用例 · {rep['conf']:.0%} 置信 · 目标可靠度 {rep['target']:.0%} ·
数据源 {esc(rep.get('run_dir'))}</p>
<div class="kpis">
  <div class="kpi"><div class="n">{o['rate'] * 100:.1f}%</div><div class="l">总体通过率（点估计）</div></div>
  <div class="kpi"><div class="n">{o['ci_low'] * 100:.1f}%</div><div class="l">95% 置信下界</div></div>
  <div class="kpi"><div class="n">±{o['ci_width'] * 100 / 2:.1f}pp</div><div class="l">点估计的不确定度</div></div>
  <div class="kpi"><div class="n">{o['need_zero_failure']}</div><div class="l">要证 {rep['target']:.0%} 所需条数/场景</div></div>
</div>

<h2>一、62.5% 这句话到底有多准</h2>
<p>区间是 <b>[{o['ci_low'] * 100:.1f}%, {o['ci_high'] * 100:.1f}%]</b>，宽
{o['ci_width'] * 100:.1f} 个百分点。也就是说：真实通过率可能比报告上的数低
{(o['rate'] - o['ci_low']) * 100:.1f} 个百分点，而这个差距<b>不来自车，来自样本量</b>。
逐场景 20 条时，区间宽度中位 <b>{rep['median_ci_width'] * 100:.1f} 个百分点</b>——比场景之间的差距还大。</p>
<div class="box">{esc(rep['verdict'])}</div>

<h2>二、逐场景</h2>
<table><thead><tr><th>场景</th><th>通过</th><th>点估计</th><th>95% 区间</th><th>区间宽度(pp)</th>
<th>按实测失败率需条数</th><th>能否证到目标</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">“再多也证不到”不是话说重了：实测失败率高于 {1 - rep['target']:.1%} 时，无论跑多少条，
95% 置信下界都到不了 {rep['target']:.0%}。这种情况该改车，不是加跑。</p>
{cmp_html}
<h2>{'四' if cmp_html else '三'}、多跑多少能收窄多少</h2>
<p>固定点估计 {o['rate'] * 100:.1f}%，区间宽度随样本量收缩（{rep['conf']:.0%} 置信）：</p>
{_svg_width_curve(rep)}
<p class="note">20 条的区间宽约 25 个百分点，160 条约 15 个，1200 条约 5 个。样本量的回报是平方根级的——
想在现有 160 条基础上把区间砍一半，得跑到 640 条左右。</p>
</body></html>"""
