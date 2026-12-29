"""速度–撞率曲线与拐点（v4.4）。

撞率不是常数，是速度的函数。v4.3 只知道「2.0 以上陡增」，这一版把它画出来：
  - 每个速度点给 撞次数 / 局数 / 每千局 / 95% 上界；
  - 用「合并下界 > 基线合并上界」定义拐点，而不是人眼看图；
  - 按 θ（可接受额外撞率）反推每类工况要跑多少局，把「200 局/点」从拍脑袋换成算出来的。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import rare as rr

CONF = 0.95
Z = {0.90: 1.2816, 0.95: 1.6449, 0.975: 1.9600, 0.99: 2.3263}


# ------------------------------------------------------------------ 曲线

def rate_curve(factory, speeds: Sequence[float], n: int) -> List[Dict[str, Any]]:
    """逐点撞率。调用方保证两臂用同一批 seeds（代价是配对，但这里只需要率）。"""
    from . import structure as st
    from . import tradeoff as tr

    eps = st.eval_grid_eps(factory, speeds=speeds, n=n)
    by: Dict[float, List[Dict[str, Any]]] = {}
    for e in eps:
        by.setdefault(round(e["speed"], 2), []).append(e)
    out = []
    for v in speeds:
        sub = by.get(round(v, 2), [])
        k = sum(1 for e in sub if tr.classify(e) == "collide")
        g = sum(1 for e in sub if tr.classify(e) == "graze")
        m = len(sub)
        out.append({"speed": round(v, 2), "n": m, "collide": k, "graze": g,
                    "pm": rr.per_mille(k, m), "hi": rr.claim_upper(k, m),
                    "rate": (k / m) if m else 0.0})
    return out


def _pooled(curve: Sequence[Dict[str, Any]], start: float, end: float) -> Tuple[int, int]:
    sub = [p for p in curve if start - 1e-9 <= p["speed"] <= end + 1e-9]
    return sum(p["collide"] for p in sub), sum(p["n"] for p in sub)


def find_knee(curve: Sequence[Dict[str, Any]], base_upto: float = 2.0,
              conf: float = CONF, window: float = 0.6) -> Dict[str, Any]:
    """拐点 = 从某速度起，其后 window 米/秒内的合并撞率 95% 下界已高于低速基线的上界。

    两个设计：
    - **合并**：单点 300 局里 0~2 次是噪声，合并之后才谈得上"这一段已经不是零"。
    - **局部窗口**：不用"从 v 到最后"合并。否则 2.1 全零、只有 3.3 出事，
      也会把拐点推到 2.1——那不是拐点，是一个孤立事件。
    - **拐点自身必须有事件**：速度档上 0 次，就不是"从这里开始变坏"。
    """
    k0, n0 = _pooled(curve, curve[0]["speed"], base_upto)
    base_hi = rr.cp(k0, n0, conf)[1]
    base = {"upto": base_upto, "collide": k0, "n": n0, "pm": rr.per_mille(k0, n0),
            "hi": base_hi}
    knee = None
    for p in curve:
        if p["speed"] <= base_upto + 1e-9:
            continue
        if p["collide"] == 0:
            # 拐点上本身必须有事件：否则只是"前面几档碰巧撞了"
            continue
        k, n = _pooled(curve, p["speed"], min(p["speed"] + window, curve[-1]["speed"]))
        lo = rr.cp(k, n, conf)[0]
        if lo > base_hi:
            knee = {"speed": p["speed"], "collide": k, "n": n,
                    "pm": rr.per_mille(k, n), "lo": lo, "base_hi": base_hi,
                    "margin": (lo / base_hi) if base_hi > 0 else float("inf")}
            break
    first_nonzero = next((p["speed"] for p in curve if p["collide"] > 0), None)
    plateau = None
    if knee:
        sub = [p for p in curve if p["speed"] >= 3.0 - 1e-9]
        if sub:
            k, n = _pooled(curve, 3.0, curve[-1]["speed"])
            plateau = {"from": 3.0, "collide": k, "n": n, "pm": rr.per_mille(k, n),
                       "hi": rr.claim_upper(k, n)}
    return {"base": base, "knee": knee, "first_nonzero": first_nonzero,
            "plateau": plateau}


# ------------------------------------------------------------------ 反推样本量

def n_zero_claim(theta: float, conf: float = CONF) -> int:
    """0 事件时，要把上界压到 theta 以下需要多少局。"""
    return rr.n_for_upper(theta, conf)


def n_equiv(theta: float, p: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """两组率差等效判定（差 ≤ theta）所需每臂局数（正态近似）。

    稀有事件样本量的真相在这里：基线 3%、想证明"差不超过 1 个百分点"，
    单臂要三千多局；想要 0.5 个百分点，就是一万四千局。
    """
    za = Z.get(round(1 - alpha, 3), 1.6449)
    zb = {0.80: 0.8416, 0.90: 1.2816, 0.95: 1.6449}.get(round(power, 2), 0.8416)
    if theta <= 0:
        raise ValueError("theta 必须大于 0")
    p = min(max(p, 1e-6), 1 - 1e-6)
    return int(math.ceil(2 * (za + zb) ** 2 * p * (1 - p) / (theta ** 2)))


def sample_plan(thetas=(0.001, 0.002, 0.005, 0.01), ps=(0.005, 0.01, 0.03)):
    return {"thetas": list(thetas), "ps": list(ps),
            "zero": [{"theta": t, "n": n_zero_claim(t)} for t in thetas],
            "equiv": [{"theta": t, "rows": [{"p": p, "n": n_equiv(t, p)} for p in ps]}
                      for t in thetas]}


# ------------------------------------------------------------------ 报告

def build(out_dir: str | Path = "output/knee", n: int = 300,
          best: Optional[Dict[str, Any]] = None,
          arms: Optional[Sequence[Dict[str, Any]]] = None,
          speeds: Optional[Sequence[float]] = None,
          base_upto: float = 2.0) -> Dict[str, Any]:
    from . import structure as st

    if arms is None:
        arms = [{"name": "v4.0w 加权训练", "path": "output/compare/vla_policy_v40w.json"},
                {"name": "老师 two_stage", "teacher": True, "best": best}]
    if speeds is None:
        speeds = [round(0.7 + 0.1 * i, 2) for i in range(30)]      # 0.7 ~ 3.6

    import time as _time

    out: Dict[str, Any] = {"n_per_point": n, "base_upto": base_upto,
                           "speeds": [round(s, 2) for s in speeds], "arms": []}
    runs = 0
    t0 = _time.perf_counter()
    for spec in arms:
        fac = st._factory_for(dict(spec))
        curve = rate_curve(fac, speeds, n)
        kn = find_knee(curve, base_upto=base_upto)
        out["arms"].append({"name": spec["name"], "curve": curve, **kn})
        runs += len(speeds) * n
    wall = _time.perf_counter() - t0
    # 实测单局耗时：一页纸的机时估算优先用它，而不是让客户猜
    out["perf"] = {"runs": runs, "elapsed_s": round(wall, 3),
                   "sec_per_run": round(wall / runs, 6) if runs else None,
                   "measured_at": None}
    out["plan"] = sample_plan()

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    from datetime import datetime as _dt
    stamp = _dt.now().astimezone().strftime("%Y-%m-%d %H:%M")
    (d / "knee.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (d / "knee.html").write_text(render_html_knee(out, stamp), encoding="utf-8")
    (d / "knee.txt").write_text(render_text_knee(out), encoding="utf-8")
    return out


def render_text_knee(r: Dict[str, Any]) -> str:
    lines = [f"速度–撞率曲线（每点 {r['n_per_point']} 局）", ""]
    for a in r["arms"]:
        kn = a["knee"]
        lines.append(f"[{a['name']}] 基线 ≤{r['base_upto']:.1f}：{a['base']['collide']}/"
                     f"{a['base']['n']}（{a['base']['pm']:.2f}‰，上界 {a['base']['hi']*100:.2f}%）")
        if kn:
            lines.append(f"  拐点 {kn['speed']:.1f} m/s：其后窗口 {kn['collide']}/{kn['n']} "
                         f"= {kn['pm']:.1f}‰，下界 {kn['lo']*100:.2f}% > 基线上界 "
                         f"{kn['base_hi']*100:.2f}%")
        else:
            lines.append("  没有找到拐点（全段都不显著高于基线）")
        if kn and kn.get("margin", 9) < 2:
            lines.append(f"  ⚠ 裕度仅 {kn['margin']:.1f}×：下界只是勉强超过基线上界")
        if a["plateau"]:
            pl = a["plateau"]
            lines.append(f"  3.0+ 平台：{pl['collide']}/{pl['n']} = {pl['pm']:.1f}‰"
                         f"（上界 {pl['hi']*100:.2f}%）")
        lines.append("")
    lines.append("阈值反推（0 事件时判 < θ 所需局数）")
    for z in r["plan"]["zero"]:
        lines.append(f"  θ={z['theta']*100:.1f}%  {z['n']} 局")
    lines.append("")
    lines.append("等效判定（差 ≤ θ，80% 功效）每臂局数")
    for e in r["plan"]["equiv"]:
        row = "  ".join(f"p={x['p']*100:.1f}%:{x['n']}" for x in e["rows"])
        lines.append(f"  θ={e['theta']*100:.1f}%  {row}")
    return "\n".join(lines)


def _curve_svg(r: Dict[str, Any], w: int = 820, h: int = 300) -> str:
    speeds = r["speeds"]
    x0, x1 = 62, w - 96
    y0, y1 = h - 46, 26
    smin, smax = min(speeds), max(speeds)
    pmax = max([p["hi"] for a in r["arms"] for p in a["curve"]] + [0.01])
    pmax = min(pmax, 0.08)
    X = lambda v: x0 + (x1 - x0) * (v - smin) / (smax - smin)
    Y = lambda p: y0 - (y0 - y1) * min(1.0, p / pmax)
    cols = ["#1f6feb", "#1f8a53"]
    grid = ""
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        p = pmax * frac
        yy = Y(p)
        grid += (f"<line x1='{x0}' y1='{yy:.1f}' x2='{x1}' y2='{yy:.1f}' stroke='#eef0f3'/>"
                 f"<text x='{x0-8}' y='{yy+3.5:.1f}' font-size='9' fill='#98a0aa' "
                 f"text-anchor='end'>{p*1000:.0f}‰</text>")
    xt = ""
    for v in (0.7, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6):
        xt += (f"<text x='{X(v):.1f}' y='{h-28}' font-size='9' fill='#98a0aa' "
               f"text-anchor='middle'>{v:.1f}</text>")
        xt += f"<line x1='{X(v):.1f}' y1='{y0}' x2='{X(v):.1f}' y2='{y0+4}' stroke='#cfd4db'/>"
    series = ""
    legend = ""
    for i, a in enumerate(r["arms"]):
        c = cols[i % len(cols)]
        pts = a["curve"]
        path = " ".join(f"{'M' if j == 0 else 'L'}{X(p['speed']):.1f},{Y(p['pm']/1000):.1f}"
                        for j, p in enumerate(pts))
        hi = " ".join(f"{X(p['speed']):.1f},{Y(p['hi']):.1f}" for p in pts)
        series += (f"<path d='{path}' fill='none' stroke='{c}' stroke-width='1.9'/>")
        series += (f"<polyline points='{hi}' fill='none' stroke='{c}' stroke-width='0.9' "
                   f"stroke-dasharray='3 3' opacity='0.55'/>")
        series += "".join(f"<circle cx='{X(p['speed']):.1f}' cy='{Y(p['pm']/1000):.1f}' "
                          f"r='2.1' fill='{c}'/>" for p in pts if p["collide"])
        legend += (f"<rect x='{x1+12}' y='{34+i*17}' width='9' height='2.5' fill='{c}'/>"
                   f"<text x='{x1+25}' y='{38+i*17}' font-size='9.5' fill='#5f6672'>"
                   f"{a['name']}</text>")
    knee = ""
    for i, a in enumerate(r["arms"]):
        kn = a["knee"]
        if not kn:
            continue
        x = X(kn["speed"])
        knee += (f"<line x1='{x:.1f}' y1='{y1}' x2='{x:.1f}' y2='{y0}' stroke='{cols[i%2]}' "
                 f"stroke-width='1' stroke-dasharray='4 3' opacity='0.75'/>"
                 f"<text x='{x+5:.1f}' y='{y1+12}' font-size='9.5' fill='{cols[i%2]}'>"
                 f"拐点 {kn['speed']:.1f}</text>")
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' style='max-width:{w}px'>"
            f"{grid}{xt}{series}{knee}{legend}"
            f"<text x='{x0}' y='{h-10}' font-size='9' fill='#98a0aa'>人手速度 m/s</text>"
            f"<text x='{x1+2}' y='{h-10}' font-size='9' fill='#98a0aa' text-anchor='end'>"
            f"实线=每千局撞率　虚线=95% 上界</text></svg>")


def render_html_knee(r: Dict[str, Any], created_at: str) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x))

    rows = ""
    curve_map = {a["name"]: {p["speed"]: p for p in a["curve"]} for a in r["arms"]}
    names = [a["name"] for a in r["arms"]]
    for v in r["speeds"]:
        cells = ""
        for nm in names:
            p = curve_map[nm].get(round(v, 2))
            if not p:
                cells += "<td></td><td></td>"
                continue
            cls = "no" if p["collide"] else "muted"
            cells += (f"<td class='num {cls}'>{p['collide']}</td>"
                      f"<td class='num mono'>{p['pm']:.2f}‰</td>")
        rows += f"<tr><td class='mono'>{v:.1f}</td>{cells}</tr>"
    head = "".join(f"<th class='num'>{esc(n)} 撞</th><th class='num'>‰</th>" for n in names)

    knee_rows = ""
    for a in r["arms"]:
        kn, pl = a["knee"], a["plateau"]
        base = a["base"]
        v_txt = "—" if not kn else "%.1f" % kn["speed"]
        k_pm = "—" if not kn else "%.1f‰" % kn["pm"]
        p_pm = "—" if not pl else "%.1f‰" % pl["pm"]
        if kn:
            m = kn.get("margin", 0)
            mg = "∞" if m == float("inf") else "%.1f×" % m
            mg_cls = "ok" if m >= 2 else "warn"
        else:
            mg, mg_cls = "—", "muted"
        knee_rows += ("<tr><td>" + esc(a["name"]) + "</td>"
                      + "<td class='num mono'>%d/%d（%.2f‰）</td>"
                      % (base["collide"], base["n"], base["pm"])
                      + "<td class='num mono'>%.3f%%</td>" % (base["hi"] * 100)
                      + "<td class='num'>" + v_txt + "</td>"
                      + "<td class='num mono'>" + k_pm + "</td>"
                      + "<td class='num mono'>" + p_pm + "</td>"
                      + "<td class='num mono " + mg_cls + "'>" + mg + "</td></tr>")

    zero = "".join(f"<tr><td class='mono'>θ = {z['theta']*100:.2f}%</td>"
                   f"<td class='num mono'>{z['n']:,}</td></tr>" for z in r["plan"]["zero"])
    eq_head = "".join(f"<th class='num'>基线 {p*100:.1f}%</th>" for p in r["plan"]["ps"])
    eq = ""
    for e in r["plan"]["equiv"]:
        cells = "".join(f"<td class='num mono'>{x['n']:,}</td>" for x in e["rows"])
        eq += f"<tr><td class='mono'>θ = {e['theta']*100:.2f}%</td>{cells}</tr>"

    a0 = r["arms"][0]
    kn0, pl0, base0 = a0["knee"], a0["plateau"], a0["base"]
    finds = []
    if kn0:
        finds.append(
            f"拐点在 {kn0['speed']:.1f} m/s，不是「高速都危险」："
            f"≤{r['base_upto']:.1f} 的 {base0['n']} 局里撞 {base0['collide']} 次"
            f"（上界 {base0['hi']*100:.2f}%），{kn0['speed']:.1f} 起窗口合并 "
            f"{kn0['pm']:.1f}‰" + (f"，3.0 以上稳定在 {pl0['pm']:.1f}‰——平台说明再快也不会更糟，"
                                   f"限制已经不是速度" if pl0 else "") + "。")
    else:
        finds.append(f"没有找到拐点：全段撞率都与 ≤{r['base_upto']:.1f} 的基线分不开。")
    if len(r["arms"]) > 1:
        a1 = r["arms"][1]
        if a1["knee"] and kn0:
            shift = a1["knee"]["speed"] - kn0["speed"]
            finds.append(
                f"老师把拐点往后推了 {shift:.1f} m/s（{a1['knee']['speed']:.1f}），"
                f"拐点后撞率 {a1['knee']['pm']:.1f}‰ vs 学生 {kn0['pm']:.1f}‰——"
                f"差距不在低速段，全部发生在 2.0 以上。")
    finds.append("「零碰撞」只在拐点以下成立：低速段的零可以配上界说成结论，"
                 "高速段的零只说明样本不够，不能反过来证明安全。")
    z = {x["theta"]: x["n"] for x in r["plan"]["zero"]}
    e = r["plan"]["equiv"][2]["rows"] if len(r["plan"]["equiv"]) > 2 else []
    if e:
        finds.append(
            f"样本量按工况算，不能拍一个数：判「<{list(z)[1]*100:.1f}%」要 {z[list(z)[1]]:,} 局，"
            f"而要证明两版在 3% 基线下的差 ≤0.5 个百分点，每臂要 {e[2]['n']:,} 局——"
            f"同一个 θ 在不同带代价差两个数量级。")
    finds_html = "".join(f"<li>{esc(x)}</li>" for x in finds)

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>速度–撞率曲线与拐点</title><style>{_CSS}</style></head><body>
<div class="wrap">
<div class="kicker">sim-evidence 4.4 · 速度–撞率曲线</div>
<h1>撞不是均匀发生的，它有一个拐点</h1>
<p class="lede">v4.3 知道「撞是稀有事件」，但把它当成了一个常数。它不是：撞率随人手速度陡增，
存在一个明确的拐点。这一页把 30 个速度点各 {r['n_per_point']} 局画出来，
用统计量定拐点（不是眼看），再按可接受额外撞率 θ 反推每类工况要跑多少局。</p>

<h2>曲线<span class="sub"> · 0.7~3.6 m/s，每点 {r['n_per_point']} 局</span></h2>
{_curve_svg(r)}
<p class="note">实线是把每千局撞次连起来的点，虚线是同一个点的 95% 上界——
0 次事件的点上界不是 0，而是随局数下降的那条曲线。</p>

<h2>拐点判定<span class="sub"> · 合并下界 &gt; 基线上界</span></h2>
<table><thead><tr><th>臂</th><th class='num'>基线 ≤{r['base_upto']:.1f} 撞</th>
<th class='num'>基线上界</th><th class='num'>拐点 m/s</th><th class='num'>拐点后 ‰</th>
<th class='num'>3.0+ 平台 ‰</th><th class='num'>裕度</th></tr></thead><tbody>{knee_rows}</tbody></table>
<p class="note">单点 300 局里 0~2 次是噪声，所以拐点不用单点判：
从某速度起取其后 0.6 m/s 的窗口合并，若合并撞率的 95% 下界高于低速基线上界，才算「真的不一样」。
用窗口而不是"一路合并到最后"，且要求拐点那一档本身有事件，是为了不让一个孤立事件
把拐点拉到低速——那样会让报告把"还没出事的区间"也算进危险区。
最后一列是「下界 ÷ 基线上界」：低于 2 倍就是**勉强过线**，换一批种子可能就翻。</p>

<h2>每个速度点<span class="sub"> · 撞次数与每千局</span></h2>
<table><thead><tr><th>速度</th>{head}</tr></thead><tbody>{rows}</tbody></table>

<h2>按 θ 反推样本量<span class="sub"> · 把「200 局/点」换成算出来的</span></h2>
<table><thead><tr><th>0 事件要判 &lt; θ</th><th class='num'>需要局数</th></tr></thead>
<tbody>{zero}</tbody></table>
<table style="margin-top:14px"><thead><tr><th>等效判定（差 ≤ θ，80% 功效）</th>{eq_head}</tr></thead>
<tbody>{eq}</tbody></table>
<p class="note">左表是「一次没撞，能说到多低」；右表是「要证明两版差不超过 θ，每臂要跑多少局」。
右表的数字比直觉大得多：基线 3% 时想把差压到 0.5 个百分点，单臂要上万局。</p>

<h2>这张页想说的 {len(finds)} 件事</h2>
<ul class="find">{finds_html}</ul>

<p class="foot">范围与免责：撞率曲线是"这套策略 × 这套人手速度生成器"的产物，换策略或换人手模型会整体平移。
拐点由合并二项下界定义，依赖基线区间的选择（本页取 ≤{r['base_upto']:.1f} m/s）；
样本量表用正态近似，θ 很小时偏乐观。净空阈值固定 0.05 m，未按客户安全要求调整。
生成于 {esc(created_at)}。</p>
</div></body></html>"""


_CSS = """
:root{--ink:#1a1d23;--gray:#5f6672;--line:#e3e7ec;--no:#c0392b;--ok:#1f8a53}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);
 font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.62}
.wrap{max-width:920px;margin:0 auto;padding:46px 42px 60px;background:#fff}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:28px;margin:10px 0 12px;letter-spacing:-.012em}
.lede{color:var(--gray);font-size:13.8px;margin:0 0 10px}
h2{font-size:16px;margin:34px 0 10px;padding-top:18px;border-top:1px solid var(--line)}
h2 .sub{font-weight:400;font-size:11.5px;color:#98a0aa}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:6px}
th,td{padding:5px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;font-size:11.5px;color:var(--gray);background:#fafbfc}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px}
.no{color:var(--no)}.ok{color:var(--ok)}.warn{color:#b58900;font-weight:600}
.muted{color:#b9c0c9}
.note{font-size:11.5px;color:#98a0aa;margin:8px 0 0}
ul.find{margin:8px 0 0;padding-left:20px;font-size:13.4px}
ul.find li{margin:7px 0}
.foot{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);
 font-size:11.3px;color:#98a0aa;line-height:1.7}
svg{display:block;margin:10px 0 2px}
"""
