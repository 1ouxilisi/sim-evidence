"""稀有事件的计数口径（v4.3）。

撞和擦是稀有事件：几百局里 0 次或者 1 次。这时候
  - 百分点差会退化成 0.0 → 0.0 的假相等；
  - 配对自助法在 0 事件时区间塌成 [0, 0]，看着像"完全一样"。

本模块只干一件事：把"零碰撞"翻译成一个客户能拿去用的句子——
"在 N 局里 0 次碰撞，95% 上界为 X‰"。所有结论都必须带 N 和 X。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import reliability as rel

CONF = 0.95


# ------------------------------------------------------------------ 基本量

def upper_zero(n: int, conf: float = CONF) -> float:
    """n 局 0 次事件的精确上界：1 - alpha^(1/n)。

    n=300 → 0.99%，n=3000 → 0.10%，n=6000 → 0.05%。
    这就是"零碰撞"这句话的全部含金量。
    """
    if n <= 0:
        return 1.0
    return 1.0 - (1.0 - conf) ** (1.0 / n)


def n_for_upper(target: float, conf: float = CONF) -> int:
    """要把 0 事件的上界压到 target 以下，至少要跑多少局。"""
    if not 0 < target < 1:
        raise ValueError("target 必须在 (0,1)")
    return int(math.ceil(math.log(1.0 - conf) / math.log(1.0 - target)))


def cp(k: int, n: int, conf: float = CONF, sided: int = 1) -> Tuple[float, float]:
    """Clopper-Pearson。默认单侧：稀有事件问的是"最坏能到哪"。"""
    return rel.clopper_pearson(k, n, conf, sided=sided)


def per_mille(k: int, n: int) -> float:
    """每千局次数。稀有事件用这个报，不用百分比。"""
    if n <= 0:
        return 0.0
    return round(1000.0 * k / n, 3)


def claim_upper(k: int, n: int, conf: float = CONF) -> float:
    """给定 (k, n)，能把发生率的上界说到多少（k=0 时就是 upper_zero）。

    单侧 95%：客户问的是"最坏能到哪"，不是"两头都别错"。
    单侧上界与 upper_zero 的口径必须一致，否则同一件事会出现两个数。
    """
    return cp(k, n, conf)[1]


# ------------------------------------------------------------------ 差值：区间相减

def diff_bounds(k1: int, n1: int, k2: int, n2: int, conf: float = CONF) -> Dict[str, float]:
    """两组稀有事件发生率的差值保守界（B − A）。

    做法是区间相减：下界 = lo_B − hi_A，上界 = hi_B − lo_A。
    这不是精确覆盖的区间（会比真正需要的宽），但它有一个好处：
    **0 事件时不会塌成 [0,0]**。两臂都 0 次时，它给出的是
    ±(上界)，而不是"完全一样"——这句话才是对的。
    """
    a = cp(k1, n1, conf)
    b = cp(k2, n2, conf)
    return {"delta": (k2 / n2 if n2 else 0.0) - (k1 / n1 if n1 else 0.0),
            "lo": b[0] - a[1], "hi": b[1] - a[0]}


def equivalence(k1: int, n1: int, k2: int, n2: int, theta: float,
                conf: float = CONF) -> Dict[str, Any]:
    """等效性判定：能不能声称"两臂之差不超过 theta"。

    稀有事件里"测不出差别"不等于"一样好"。要有结论，必须先给 theta——
    这就是 TOST 的思路：判定的是"落在等效界内"，不是"p 大于 0.05"。
    """
    d = diff_bounds(k1, n1, k2, n2, conf)
    if d["lo"] > -theta and d["hi"] < theta:
        verdict = "equivalent"          # 整段落在 ±θ：可以声称"差不超过 θ"
    elif d["lo"] >= theta or d["hi"] <= -theta:
        verdict = "beyond_theta"        # 整段在 θ 之外：差确实超过 θ
    elif d["lo"] > 0 or d["hi"] < 0:
        verdict = "diff_undetermined"   # 有差（不含 0），但幅度是否超 θ 判不了
    else:
        verdict = "inconclusive"        # 区间含 0：连有没有差都说不了
    return {"theta": theta, **d, "verdict": verdict}


# ------------------------------------------------------------------ 报告

def _bands_of(grid: Sequence[Dict[str, Any]], bands) -> List[Dict[str, Any]]:
    rows = []
    for lo, hi, w in bands:
        sub = [g for g in grid if lo - 1e-9 <= g["speed"] <= hi + 1e-9]
        if not sub:
            continue
        n = sum(g["n"] for g in sub)
        rows.append({"lo": lo, "hi": hi, "w": w, "n": n,
                     "collide": sum(g["collide"] for g in sub),
                     "graze": sum(g["graze"] for g in sub),
                     "incomplete": sum(g.get("incomplete", 0) for g in sub),
                     "success": sum(g["success"] for g in sub)})
    return rows


def build(out_dir: str | Path = "output/rare", n: int = 200,
          best: Optional[Dict[str, Any]] = None,
          arms: Optional[Sequence[Dict[str, Any]]] = None,
          grids: Optional[Sequence[Tuple[str, Sequence[float], Any]]] = None,
          theta: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """在大样本上数稀有事，把"零碰撞"换成带 N 和上界的句子。"""
    from . import structure as st
    from . import tradeoff as tr

    if arms is None:
        arms = [{"name": "v4.0w 加权训练", "path": "output/compare/vla_policy_v40w.json"},
                {"name": "老师 two_stage", "teacher": True, "best": best}]
    if grids is None:
        grids = (("饱和区 0.70~3.00", st.COMPARE_SPEEDS, st.COMPARE_BANDS),
                 ("边界区 3.10~3.60", st.BOUNDARY_SPEEDS, None))

    # 等效界按指标分开：撞是事故，擦是磨损/投诉，前者不能和后者用同一个容差
    if theta is None:
        theta = {"collide": 0.005, "graze": 0.02}

    plan = [{"target": t, "n": n_for_upper(t)} for t in (0.01, 0.005, 0.002, 0.001)]

    out: Dict[str, Any] = {"n_per_point": n, "theta": theta, "plan": plan,
                           "grids": []}
    for gname, speeds, bands in grids:
        rows = []
        evs = {}
        for spec in arms:
            fac = st._factory_for(dict(spec))
            eps = st.eval_grid_eps(fac, speeds=speeds, n=n)
            by: Dict[float, Dict[str, Any]] = {}
            for e in eps:
                acc = by.setdefault(e["speed"], {"speed": e["speed"], "n": 0,
                                                 "collide": 0, "graze": 0,
                                                 "incomplete": 0, "success": 0})
                acc["n"] += 1
                kind = tr.classify(e)          # 四类互斥，与全工具同一口径
                acc[kind] = acc.get(kind, 0) + 1
                acc["success"] += 1 if e["success"] else 0
            grid = [by[k] for k in sorted(by)]
            tot_n = sum(g["n"] for g in grid)
            tot_c = sum(g["collide"] for g in grid)
            tot_g = sum(g["graze"] for g in grid)
            tot_inc = sum(g.get("incomplete", 0) for g in grid)
            # 同一批种子只取前 30 局/点：模拟"少样本时我们会说什么"
            small = [e for e in eps if (e["seed"] - 20261204) // 37 < 30]
            small_n = len(small)
            small_c = sum(1 for e in small if e["collision"])
            evs[spec["name"]] = {"n": tot_n, "collide": tot_c, "graze": tot_g}
            rows.append({"name": spec["name"], "n": tot_n, "incomplete": tot_inc,
                         "small_n": small_n, "small_collide": small_c,
                         "collide": tot_c, "graze": tot_g,
                         "collide_pm": per_mille(tot_c, tot_n),
                         "graze_pm": per_mille(tot_g, tot_n),
                         "collide_hi": claim_upper(tot_c, tot_n),
                         "graze_hi": claim_upper(tot_g, tot_n),
                         "bands": _bands_of(grid, bands) if bands else []})
        pairs = []
        if len(arms) >= 2:
            a, b = arms[0]["name"], arms[1]["name"]
            ea, eb = evs[a], evs[b]
            pairs.append({
                "a": a, "b": b, "n_a": ea["n"], "n_b": eb["n"],
                "collide": equivalence(ea["collide"], ea["n"], eb["collide"], eb["n"],
                                       theta["collide"]),
                "graze": equivalence(ea["graze"], ea["n"], eb["graze"], eb["n"],
                                     theta["graze"])})
        out["grids"].append({"name": gname, "points": len(speeds), "rows": rows,
                             "pairs": pairs})

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    from datetime import datetime as _dt
    stamp = _dt.now().astimezone().strftime("%Y-%m-%d %H:%M")
    (d / "rare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (d / "rare.html").write_text(render_html_rare(out, stamp), encoding="utf-8")
    (d / "rare.txt").write_text(render_text_rare(out), encoding="utf-8")
    return out


def render_text_rare(r: Dict[str, Any]) -> str:
    lines = ["稀有事件计数口径（每千局 + 精确上界）", ""]
    for g in r["grids"]:
        lines.append(f"[{g['name']}]")
        for row in g["rows"]:
            lines.append(f" {row['name']:16s} n={row['n']:5d}  撞 {row['collide']:2d}"
                         f"（{row['collide_pm']:.2f}‰，上界 {row['collide_hi']*100:.3f}%）"
                         f"  擦 {row['graze']:3d}（{row['graze_pm']:.1f}‰，"
                         f"上界 {row['graze_hi']*100:.2f}%） 未完成 {row['incomplete']}")
        for p in g["pairs"]:
            for k in ("collide", "graze"):
                e = p[k]
                lines.append(f" 差值 {k}：{e['delta']*100:+.3f}pp "
                             f"[{e['lo']*100:+.3f},{e['hi']*100:+.3f}] θ={e['theta']*100:.1f}pp "
                             f"→ {e['verdict']}")
        lines.append("")
    lines.append("样本量规划（0 事件要压到这个上界，需要多少局）")
    for pl in r["plan"]:
        lines.append(f"  < {pl['target']*100:.2f}%  需要 {pl['n']} 局")
    return "\n".join(lines)


def _curve_svg(w: int = 780, h: int = 220) -> str:
    import math as _m
    ns = [300, 600, 900, 1200, 1800, 2400, 3000, 4200, 6000, 9000, 12000]
    pts = []
    xmax = _m.log(12000.0 / 300.0)
    for n in ns:
        x = 60 + (w - 100) * (_m.log(n / 300.0) / xmax if n > 300 else 0)
        v = upper_zero(n)
        y = h - 34 - (h - 70) * min(1.0, v / 0.011)
        pts.append((x, y, n, v))
    path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}"
                    for i, (x, y, _, _) in enumerate(pts))
    grid = ""
    for t in (0.010, 0.005, 0.002, 0.001):
        y = h - 34 - (h - 70) * (t / 0.011)
        grid += (f"<line x1='58' y1='{y:.1f}' x2='{w-30}' y2='{y:.1f}' stroke='#eef0f3'/>"
                 f"<text x='52' y='{y+3.5:.1f}' font-size='9' fill='#98a0aa' "
                 f"text-anchor='end'>{t*100:.1f}%</text>")
    dots = "".join(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='2.4' fill='#1f6feb'/>"
                   for x, y, _, _ in pts)
    labs = "".join(f"<text x='{x:.1f}' y='{h-16}' font-size='8.5' fill='#98a0aa' "
                   f"text-anchor='middle'>{n}</text>" for x, _, n, _ in pts[::2])
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' style='max-width:{w}px'>"
            f"{grid}<path d='{path}' fill='none' stroke='#1f6feb' stroke-width='1.8'/>"
            f"{dots}{labs}"
            f"<text x='60' y='12' font-size='10' fill='#5f6672'>0 次事件时的 95% 上界 vs 局数（横轴等距取对数）</text>"
            f"</svg>")


def render_html_rare(r: Dict[str, Any], created_at: str) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x))
    VERD = {"equivalent": ("等效（差 &lt; θ）", "ok"),
            "beyond_theta": ("差超过 θ", "no"),
            "diff_undetermined": ("有差，幅度未定", "warn"),
            "inconclusive": ("测不出差（区间跨 0）", "warn")}

    g0 = r["grids"][0]["rows"][0] if r["grids"] and r["grids"][0]["rows"] else None
    small_txt = (f"{g0['small_collide']} 次（{g0['small_n']} 局）→ {g0['collide']} 次"
                 f"（{g0['n']} 局）") if g0 else "—"

    panels = ""
    for g in r["grids"]:
        rows = ""
        for row in g["rows"]:
            rows += (f"<tr><td>{esc(row['name'])}</td>"
                     f"<td class='num'>{row['n']}</td>"
                     f"<td class='num'>{row['collide']}</td>"
                     f"<td class='num mono'>{row['collide_pm']:.2f}‰</td>"
                     f"<td class='num mono'>{row['collide_hi']*100:.3f}%</td>"
                     f"<td class='num'>{row['graze']}</td>"
                     f"<td class='num mono'>{row['graze_pm']:.1f}‰</td>"
                     f"<td class='num mono'>{row['graze_hi']*100:.2f}%</td>"
                     f"<td class='num'>{row['incomplete']}</td></tr>")
        bands = ""
        for row in g["rows"]:
            if not row["bands"]:
                continue
            for b in row["bands"]:
                bands += (f"<tr><td>{esc(row['name'])}</td><td class='mono'>"
                          f"{b['lo']:.1f}~{b['hi']:.1f}</td>"
                          f"<td class='num'>{b['n']}</td><td class='num'>{b['collide']}</td>"
                          f"<td class='num mono'>{per_mille(b['collide'], b['n']):.2f}‰</td>"
                          f"<td class='num'>{b['graze']}</td>"
                          f"<td class='num mono'>{per_mille(b['graze'], b['n']):.1f}‰</td>"
                          f"<td class='num mono'>{claim_upper(b['graze'], b['n'])*100:.2f}%</td>"
                          f"</tr>")
        sb = ""
        for row in g["rows"]:
            sb += (f"<tr><td>{esc(row['name'])}</td>"
                   f"<td class='num'>{row['small_n']}</td>"
                   f"<td class='num'>{row['small_collide']}</td>"
                   f"<td class='num mono'>{per_mille(row['small_collide'], row['small_n']):.2f}‰</td>"
                   f"<td class='num'>{row['n']}</td><td class='num'>{row['collide']}</td>"
                   f"<td class='num mono'>{row['collide_pm']:.2f}‰</td></tr>")
        pair_tbl = ""
        for p in g["pairs"]:
            for k, lab in (("collide", "碰撞率"), ("graze", "擦率")):
                e = p[k]
                vl, cls = VERD[e["verdict"]]
                pair_tbl += (f"<tr><td>{esc(p['a'])} vs {esc(p['b'])}</td><td>{lab}</td>"
                             f"<td class='num mono'>{e['delta']*100:+.3f}pp</td>"
                             f"<td class='num mono'>[{e['lo']*100:+.3f}, {e['hi']*100:+.3f}]</td>"
                             f"<td class='num mono'>±{e['theta']*100:.1f}pp</td>"
                             f"<td class='{cls}'>{vl}</td></tr>")
        panels += (f"<h2>{esc(g['name'])}<span class='sub'> · {g['points']} 个速度点 × "
                   f"{r['n_per_point']} 局</span></h2>"
                   f"<table><thead><tr><th>臂</th><th class='num'>局数</th>"
                   f"<th class='num'>撞</th><th class='num'>每千局</th><th class='num'>撞 95% 上界</th>"
                   f"<th class='num'>擦</th><th class='num'>每千局</th><th class='num'>擦 95% 上界</th>"
                   f"<th class='num'>未完成</th></tr></thead><tbody>{rows}</tbody></table>"
                   + (f"<h3>按速度带<span class='sub'> · 擦为什么必须分带</span></h3>"
                      f"<table><thead><tr><th>臂</th><th>速度带</th><th class='num'>局数</th>"
                      f"<th class='num'>撞</th><th class='num'>撞 ‰</th><th class='num'>擦</th>"
                      f"<th class='num'>擦 ‰</th><th class='num'>擦上界</th></tr></thead>"
                      f"<tbody>{bands}</tbody></table>" if bands else "")
                   + (f"<h3>同一个模型，两种样本量<span class='sub'> · 少样本会说什么</span></h3>"
                      f"<table><thead><tr><th>臂</th><th class='num'>30 局/点（局数）</th>"
                      f"<th class='num'>撞</th><th class='num'>每千局</th>"
                      f"<th class='num'>{r['n_per_point']} 局/点（局数）</th>"
                      f"<th class='num'>撞</th><th class='num'>每千局</th></tr></thead>"
                      f"<tbody>{sb}</tbody></table>"
                      f"<p class='note'>左半是「只跑 30 局/点」会得到的数字，右半是同一批种子扩到 "
                      f"{r['n_per_point']} 局/点。撞这种事件，少样本给出的「零」是没看见，不是没有。</p>")
                   + (f"<h3>差值：判定的是「落在等效界内」<span class='sub'> · 区间相减，"
                      f"不在 0 事件时塌成 [0,0]</span></h3>"
                      f"<table><thead><tr><th>对比</th><th>指标</th><th class='num'>Δ</th>"
                      f"<th class='num'>保守界</th><th class='num'>等效界</th><th>判定</th>"
                      f"</tr></thead><tbody>{pair_tbl}</tbody></table>" if pair_tbl else ""))

    plan = "".join(f"<tr><td class='mono'>&lt; {p['target']*100:.2f}%</td>"
                   f"<td class='num mono'>{p['n']:,}</td>"
                   f"<td class='note'>{'当前样本已够' if p['n'] <= r['grids'][0]['rows'][0]['n'] else '需要加样本'}</td></tr>"
                   for p in r["plan"])

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>稀有事件：把"零碰撞"说成一句能站住的话</title><style>{_CSS}</style></head><body>
<div class="wrap">
<div class="kicker">sim-evidence 4.3 · 稀有事件口径</div>
<h1>「零碰撞」这句话，值多少局</h1>
<p class="lede">撞和擦是稀有事件。几百局里 0 次的时候，百分比会退化成
<b>0.0% 对 0.0%</b>，看着像"两版一样好"——其实什么都不成立。
这一页只做一件事：给每个"零"配一个局数和一个精确上界。稀有事件一律按
<b>每千局次数（‰）</b>报，并给出 95% 上界。</p>

<h2>先说结论要多少局<span class="sub"> · 0 次事件时的精确上界 1−α^(1/n)</span></h2>
<table><thead><tr><th>想声称碰撞率低于</th><th class='num'>最少局数</th><th>相对饱和区样本</th>
</tr></thead><tbody>{plan}</tbody></table>
{_curve_svg()}
<p class="note">横轴是局数，纵轴是"0 次碰撞"在 95% 置信下的上界。要说到 &lt;0.5% 得 598 局，
说到 &lt;0.1% 得 2995 局。低于这个数还说"零碰撞"，等于没说。</p>

{panels}

<h2>四条口径，写清楚才敢往报告里放</h2>
<ul class="find">
<li><b>零事件不是零风险，是"上界"。</b>N 局 0 次，只能说"发生率 &lt; 1−0.05^(1/N)"。
这一页把所有"0"都换算成了上界，客户可以自己乘回去核对。</li>
<li><b>差值不做百分点减法。</b>两臂都 0 时，百分点差是 0.000，但那是算术巧合。
改用区间相减：差值被夹在 [lo_B−hi_A, hi_B−lo_A]——0 事件时它给出 ±上界，而不是 0。</li>
<li><b>少样本的「零」是没看见，不是没有。</b>同一批种子，30 局/点时 {small_txt}；
任何「零碰撞」都必须写明局数，否则不可反驳也不可采信。</li>
<li><b>判"一样"要给等效界。</b>"测不出差别"不等于"一样好"。这页用 TOST 的思路：
先给 ±θ，再判差值是否整段落在 θ 内；落在里面的结论是"之差不超 θ"，不是"完全相同"。</li>
</ul>

<p class="foot">范围与免责：本页统计口径只覆盖抽样不确定性，不覆盖模型结构错、场景错、
传感器模型失真。擦的判定沿用净空阈值（0.05 m），阈值本身未按客户安全要求调整。
对偶区间为 Clopper-Pearson 精确区间；差值保守界由两侧区间相减得到，比精确方法更宽，
但保证在 0 事件时不产生"完全无差"的假结论。生成于 {esc(created_at)}。</p>
</div></body></html>"""


_CSS = """
:root{--ink:#1a1d23;--gray:#5f6672;--line:#e3e7ec;--ok:#1f8a53;--no:#c0392b;--warn:#b58900}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);
 font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.62}
.wrap{max-width:900px;margin:0 auto;padding:46px 42px 60px;background:#fff}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:28px;margin:10px 0 12px;letter-spacing:-.012em}
.lede{color:var(--gray);font-size:13.8px;margin:0 0 10px}
h2{font-size:16px;margin:34px 0 10px;padding-top:18px;border-top:1px solid var(--line)}
h2 .sub,h3 .sub{font-weight:400;font-size:11.5px;color:#98a0aa}
h3{font-size:12.8px;margin:22px 0 6px;color:#3b4149}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:6px}
th,td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;font-size:11.5px;color:var(--gray);background:#fafbfc}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}
.warn{color:var(--warn);font-weight:600}
.note{font-size:11.5px;color:#98a0aa;margin:8px 0 0}
ul.find{margin:8px 0 0;padding-left:20px;font-size:13.4px}
ul.find li{margin:7px 0}
.foot{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);
 font-size:11.3px;color:#98a0aa;line-height:1.7}
svg{display:block;margin:10px 0 2px}
"""
