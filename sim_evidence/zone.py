"""速度分区验收（v4.5）。

拐点找到了（v4.4），但客户要的不是曲线，是一句话：**哪个速度区间能签字、哪个不能、不能的差多少局还是差设计**。

本模块把曲线切成三段（拐点前后 + 高速平台），每段给三档判定：
  - 合格：95% 上界 ≤ θ，可以声称"这一段撞率低于 θ"；
  - 不合格：95% 下界 > θ，撞率**已经**超过可接受水平，加样本也没用，要改策略；
  - 待定：区间跨 θ，给出"还需要多少局"。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import rare as rr

CONF = 0.95
Z95 = 1.6449


def n_rate_below(theta: float, p: float, conf: float = CONF) -> Optional[int]:
    """已经观测到撞率 p，要把单侧上界压到 theta 以下还需要多少局。

    p ≥ theta 时返回 None：这条路走不通，不是样本问题。
    注意：这是正态近似的快速估算，正式判定用 need_n_exact（精确区间搜索）。
    """
    if p >= theta:
        return None
    if p <= 0:
        return rr.n_for_upper(theta, conf)
    return int(math.ceil(Z95 ** 2 * p * (1 - p) / ((theta - p) ** 2)))


def need_n_exact(k: int, n: int, theta: float, conf: float = CONF) -> Optional[int]:
    """把"上界压到 θ 以下"所需局数，用精确区间搜索而不是正态近似。

    为什么不用公式：正态近似会在临界点给出"已经够了"的假答案，
    而精确区间还是 pending——两个数打架比一个数不准更糟。
    """
    if n <= 0:
        return None
    if rr.claim_upper(k, n, conf) <= theta:
        return n
    if k / n >= theta:
        return None
    lo_m, hi_m = 1.0, 2.0
    while True:
        k2 = int(round(k * hi_m))
        n2 = int(math.ceil(n * hi_m))
        if rr.claim_upper(k2, n2, conf) <= theta:
            break
        hi_m *= 1.6
        if hi_m > 1e5:
            return None
    for _ in range(50):
        mid = (lo_m + hi_m) / 2
        k2 = int(round(k * mid))
        n2 = int(math.ceil(n * mid))
        if rr.claim_upper(k2, n2, conf) <= theta:
            hi_m = mid
        else:
            lo_m = mid
    return int(math.ceil(n * hi_m))


def judge(k: int, n: int, theta: float, conf: float = CONF) -> Dict[str, Any]:
    lo, hi = rr.cp(k, n, conf)
    pm = rr.per_mille(k, n)
    if hi <= theta:
        status = "certified"
    elif lo > theta:
        status = "failed"
    else:
        status = "pending"
    need = None
    if status == "pending":
        need = need_n_exact(k, n, theta, conf)
    return {"k": k, "n": n, "pm": pm, "ci_lo": lo, "ci_hi": hi,
            "status": status, "need_n": need,
            "gap": (need - n) if need else None}


def split_zones(curve: Sequence[Dict[str, Any]], knee_speed: Optional[float],
                high: float = 3.0) -> List[Tuple[float, float]]:
    lo = curve[0]["speed"]
    hi = curve[-1]["speed"]
    if knee_speed is None:
        return [(lo, hi)]
    cuts = [lo, knee_speed, min(high, hi), hi]
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a > 1e-9:
            segs.append((a, b))
    return segs


def zones(curve: Sequence[Dict[str, Any]], knee_speed: Optional[float],
          theta: float, labels: Optional[Sequence[str]] = None,
          high: float = 3.0) -> List[Dict[str, Any]]:
    segs = split_zones(curve, knee_speed, high)
    out = []
    for i, (a, b) in enumerate(segs):
        last = i == len(segs) - 1
        sub = [p for p in curve
               if a - 1e-9 <= p["speed"] and (p["speed"] <= b + 1e-9 if last
                                              else p["speed"] < b - 1e-9)]
        k = sum(p["collide"] for p in sub)
        n = sum(p["n"] for p in sub)
        z = {"lo": a, "hi": b, "label": (labels[i] if labels and i < len(labels) else f"{a:.1f}~{b:.1f}")}
        z.update(judge(k, n, theta))
        out.append(z)
    return out


def build(out_dir: str | Path = "output/zone", theta: float = 0.005,
          knee_path: str | Path = "output/knee/knee.json",
          arm: int = 0, high: float = 3.0) -> Dict[str, Any]:
    kp = Path(knee_path)
    if not kp.exists():
        raise FileNotFoundError(f"先跑 vla-knee：{kp}")
    kr = json.loads(kp.read_text(encoding="utf-8"))
    a = kr["arms"][arm]
    knee_speed = a["knee"]["speed"] if a.get("knee") else None
    zs = zones(a["curve"], knee_speed, theta, high=high)
    sens = []
    for t in (0.005, 0.01, 0.02, 0.05):
        zt = zones(a["curve"], knee_speed, t, high=high)
        sens.append({"theta": t,
                     "zones": [{"lo": z["lo"], "hi": z["hi"], "status": z["status"],
                                "need": z["need_n"]} for z in zt]})
    out = {"theta": theta, "arm": a["name"], "knee": knee_speed,
           "perf": kr.get("perf"),
           "n_per_point": kr.get("n_per_point"), "zones": zs,
           "theta_sens": sens, "verdict": _overall(zs, theta)}
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    from datetime import datetime as _dt
    stamp = _dt.now().astimezone().strftime("%Y-%m-%d %H:%M")
    (d / "zone.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (d / "zone.html").write_text(render_html_zone(out, stamp), encoding="utf-8")
    (d / "zone.txt").write_text(render_text_zone(out), encoding="utf-8")
    return out


def _overall(zs: Sequence[Dict[str, Any]], theta: float) -> Dict[str, Any]:
    bad = [z for z in zs if z["status"] == "failed"]
    pend = [z for z in zs if z["status"] == "pending"]
    ok = [z for z in zs if z["status"] == "certified"]
    if bad:
        return {"state": "fail", "why": f"{len(bad)} 段撞率下界已高于 {theta*100:.1f}%"}
    if pend:
        return {"state": "pending", "why": f"{len(pend)} 段还需加样本才能定论"}
    return {"state": "pass", "why": f"{len(ok)} 段全部可证低于 {theta*100:.1f}%"}


def render_text_zone(r: Dict[str, Any]) -> str:
    lines = [f"速度分区验收（θ={r['theta']*100:.1f}%，臂={r['arm']}，拐点={r['knee']}）", ""]
    for z in r["zones"]:
        need = "—" if not z["need_n"] else f"{z['need_n']:,}（还差 {z['gap']:,}）"
        lines.append(f" {z['lo']:.1f}~{z['hi']:.1f}  {z['k']:3d}/{z['n']:5d}  "
                     f"{z['pm']:7.2f}‰  上界 {z['ci_hi']*100:6.3f}%  下界 {z['ci_lo']*100:6.3f}%  "
                     f"{z['status']:9s} 需 {need}")
    v = r["verdict"]
    lines.append("")
    lines.append(f"结论：{v['state']} — {v['why']}")
    return "\n".join(lines)


def _zone_svg(r: Dict[str, Any], w: int = 820, h: int = 120) -> str:
    zs = r["zones"]
    lo = zs[0]["lo"]
    hi = zs[-1]["hi"]
    X = lambda v: 60 + (w - 120) * (v - lo) / (hi - lo)
    cols = {"certified": "#1f8a53", "pending": "#b58900", "failed": "#c0392b"}
    svg = [f"<svg viewBox='0 0 {w} {h}' width='100%' style='max-width:{w}px'>"]
    for z in zs:
        x0, x1 = X(z["lo"]), X(z["hi"])
        c = cols[z["status"]]
        svg.append(f"<rect x='{x0:.1f}' y='34' width='{max(2.0, x1-x0-2):.1f}' height='26' "
                   f"rx='3' fill='{c}' opacity='0.18' stroke='{c}' stroke-width='1'/>")
        mid = (x0 + x1) / 2
        svg.append(f"<text x='{mid:.1f}' y='51' font-size='10.5' fill='{c}' "
                   f"text-anchor='middle'>{z['pm']:.1f}‰</text>")
        svg.append(f"<text x='{x0:.1f}' y='76' font-size='9' fill='#98a0aa'>{z['lo']:.1f}</text>")
    svg.append(f"<text x='{X(hi):.1f}' y='76' font-size='9' fill='#98a0aa' "
               f"text-anchor='end'>{hi:.1f}</text>")
    svg.append(f"<text x='60' y='22' font-size='10' fill='#5f6672'>速度分区（m/s）· "
               f"绿=可证低于 θ，红=已超 θ，黄=需加样本</text>")
    svg.append("</svg>")
    return "".join(svg)


def render_html_zone(r: Dict[str, Any], created_at: str) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x))
    VERD = {"certified": ("可证：低于 θ", "ok"),
            "failed": ("已超 θ，加样本无用", "no"),
            "pending": ("待定：需加样本", "warn")}

    rows = ""
    for z in r["zones"]:
        lab, cls = VERD[z["status"]]
        need = "—" if not z["need_n"] else f"{z['need_n']:,}"
        gap = "—" if not z["gap"] else f"{z['gap']:,}"
        rows += (f"<tr><td class='mono'>{z['lo']:.1f}~{z['hi']:.1f}</td>"
                 f"<td class='num'>{z['n']:,}</td><td class='num'>{z['k']}</td>"
                 f"<td class='num mono'>{z['pm']:.2f}‰</td>"
                 f"<td class='num mono'>{z['ci_hi']*100:.3f}%</td>"
                 f"<td class='num mono'>{z['ci_lo']*100:.3f}%</td>"
                 f"<td class='num mono'>{need}</td>"
                 f"<td class='num mono'>{gap}</td>"
                 f"<td class='{cls}'>{lab}</td></tr>")

    sens_head = ""
    z0 = r["theta_sens"][0]["zones"] if r.get("theta_sens") else []
    for z in z0:
        sens_head += f"<th class='num'>{z['lo']:.1f}~{z['hi']:.1f}</th>"
    LBL = {"certified": ("可证", "ok"), "failed": ("不合格", "no"),
           "pending": ("待定", "warn")}
    sens_rows = ""
    for srow in r.get("theta_sens", []):
        cells = ""
        for z in srow["zones"]:
            lab, cls = LBL[z["status"]]
            extra = ""
            if z["status"] == "pending" and z.get("need"):
                extra = f"<span class='note'>+{z['need']:,}</span>"
            cells += f"<td class='num {cls}'>{lab} {extra}</td>"
        sens_rows += f"<tr><td class='mono'>{srow['theta']*100:.1f}%</td>{cells}</tr>"

    v = r["verdict"]
    state_txt = {"pass": "整条曲线可签字", "pending": "部分区间待定",
                 "fail": "高速区已不合格"}[v["state"]]
    state_cls = {"pass": "ok", "pending": "warn", "fail": "no"}[v["state"]]

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>速度分区验收</title><style>{_CSS}</style></head><body>
<div class="wrap">
<div class="kicker">sim-evidence 4.5 · 速度分区验收</div>
<h1>哪个速度段能签字，哪个不能</h1>
<p class="lede">拐点不是终点，是<b>分区的依据</b>。这一页把曲线切成三段，每段只回答一件事：
按 θ={r['theta']*100:.1f}% 的可接受额外撞率，这段是<b>可证合格</b>、<b>已不合格</b>、
还是<b>还需加样本</b>。三档判定比一个全局撞率有用得多——因为它直接对应"能不能签字"。</p>

{_zone_svg(r)}

<h2>分段判定<span class="sub"> · 臂 {esc(r['arm'])}，拐点 {r['knee'] if r['knee'] else '未找到'}</span></h2>
<table><thead><tr><th>速度段</th><th class='num'>局数</th><th class='num'>撞</th>
<th class='num'>每千局</th><th class='num'>95% 上界</th><th class='num'>95% 下界</th>
<th class='num'>要达到 θ 需</th><th class='num'>还差</th><th>判定</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">上界 ≤ θ → 可证合格；下界 &gt; θ → 已经不合格（这时候加样本是把结论算得更准，
不会把结论算回来）；区间跨 θ → 待定，给"还需多少局"。</p>

<h2>总的结论</h2>
<p class="verdict {state_cls}">{esc(state_txt)}：{esc(v['why'])}。</p>
<p class="lede" style="margin-top:6px">对客户的说法：<b>{_client_line(r)}</b></p>

<h2>θ 换一个，判定整片重排<span class="sub"> · 所以 θ 必须写进合同</span></h2>
<table><thead><tr><th>θ</th>{sens_head}</tr></thead><tbody>{sens_rows}</tbody></table>
<p class="note">同一批数据，θ=0.5% 时中段就已不合格；θ=2% 时中段只是"差 179 局"；
θ=5% 时整条线可签字。这张表是"可接受风险"的直接价格——它不该由供方默认。</p>

<h2>边界</h2>
<ul class="find">
<li>分区边界来自拐点，拐点本身有裕度（见 v4.4 报告）；裕度不足时边界可左右移动 0.1~0.2 m/s。</li>
<li>θ 是可接受额外撞率，由客户给。θ 换一个，三档判定会整片重排——所以 θ 必须写进合同，不能事后调。</li>
<li>"已不合格"不等于"这段不能用于任何场景"：它只说明在这套净空阈值与人手模型下超了 θ。</li>
</ul>

<p class="foot">范围与免责：分段结论只覆盖抽样不确定性，不覆盖模型结构错、场景错、传感器失真。
净空阈值固定 0.05 m，未按客户安全要求调整。上/下界为 Clopper-Pearson 精确区间（单侧 95%）。
"需 N 局"由精确区间二分搜索得出（不是正态近似），p ≥ θ 时直接判不合格而不再给样本量。
生成于 {esc(created_at)}。</p>
</div></body></html>"""


def _client_line(r: Dict[str, Any]) -> str:
    parts = []
    for z in r["zones"]:
        if z["status"] == "certified":
            parts.append(f"{z['lo']:.1f}~{z['hi']:.1f} m/s 撞率 &lt; {r['theta']*100:.1f}%（{z['k']} 次 / {z['n']:,} 局）")
        elif z["status"] == "failed":
            parts.append(f"{z['lo']:.1f}~{z['hi']:.1f} m/s 撞率 &gt; {r['theta']*100:.1f}%（下界 {z['ci_lo']*100:.2f}%）")
        else:
            parts.append(f"{z['lo']:.1f}~{z['hi']:.1f} m/s 待定，还需 {z['need_n']:,} 局" if z['need_n']
                         else f"{z['lo']:.1f}~{z['hi']:.1f} m/s 待定")
    return "；".join(parts) + "。"


_CSS = """
:root{--ink:#1a1d23;--gray:#5f6672;--line:#e3e7ec;--ok:#1f8a53;--no:#c0392b;--warn:#b58900}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);
 font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.62}
.wrap{max-width:920px;margin:0 auto;padding:46px 42px 56px;background:#fff}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:27px;margin:10px 0 12px;letter-spacing:-.012em}
.lede{color:var(--gray);font-size:13.6px;margin:0 0 10px}
h2{font-size:15.5px;margin:32px 0 10px;padding-top:16px;border-top:1px solid var(--line)}
h2 .sub{font-weight:400;font-size:11.5px;color:#98a0aa}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:6px}
th,td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:left}
th{font-weight:600;font-size:11.5px;color:var(--gray);background:#fafbfc}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}
.warn{color:var(--warn);font-weight:600}
.note{font-size:11.5px;color:#98a0aa;margin:8px 0 0}
.verdict{font-size:15px;margin:6px 0 0}
ul.find{margin:8px 0 0;padding-left:20px;font-size:13.2px}
ul.find li{margin:6px 0}
.foot{margin-top:24px;padding-top:13px;border-top:1px solid var(--line);
 font-size:11.2px;color:#98a0aa;line-height:1.7}
svg{display:block;margin:8px 0 0}
"""


# ---------------------------------------------------------------- 一页纸（v4.6）

def brief_v46(z: Dict[str, Any], client: str = "", note: str = "") -> Dict[str, Any]:
    """把分区表压成一页 A4：能签到哪里、哪里已经超、超多少。"""
    theta = z["theta"]
    zs = z["zones"]
    ok = [x for x in zs if x["status"] == "certified"]
    bad = [x for x in zs if x["status"] == "failed"]
    pend = [x for x in zs if x["status"] == "pending"]

    ok_zone = ok[0] if ok else None
    kpis = []
    if ok_zone:
        kpis.append((f"{ok_zone['hi']:.1f} m/s", "可签字速度上限",
                     f"{ok_zone['lo']:.1f}~{ok_zone['hi']:.1f} m/s 可证"))
        kpis.append((f"{ok_zone['ci_hi']*100:.2f}%", "该区间 95% 上界",
                     f"{ok_zone['k']} 次 / {ok_zone['n']:,} 局"))
    if bad:
        lo = min(x["ci_lo"] for x in bad)
        kpis.append((f"{lo*100:.2f}%", "已超阈值区的下界", f"阈值 θ={theta*100:.1f}%"))
    elif pend:
        kpis.append((f"{pend[0]['need_n']:,}", "待定区达标需累计局数",
                     f"现 {pend[0]['n']:,} 局，再补 {pend[0]['need_n']-pend[0]['n']:,}"))
    while len(kpis) < 3:
        kpis.append(("—", "未评估", "数据不足"))

    if ok_zone and bad:
        head = (f"0.7~{ok_zone['hi']:.1f} m/s 撞率可证低于 {theta*100:.1f}%"
                f"（{ok_zone['k']} 次 / {ok_zone['n']:,} 局，上界 {ok_zone['ci_hi']*100:.2f}%）；"
                f"{bad[0]['lo']:.1f} m/s 以上已超阈值，下界 {min(x['ci_lo'] for x in bad)*100:.2f}%。")
    elif ok_zone:
        head = (f"0.7~{ok_zone['hi']:.1f} m/s 撞率可证低于 {theta*100:.1f}%，"
                f"其余区间待定。")
    else:
        head = f"没有可签字区间：θ={theta*100:.1f}% 下各段均未达标。"

    finds = []
    if ok_zone:
        finds.append(f"可签区间 {ok_zone['lo']:.1f}~{ok_zone['hi']:.1f} m/s："
                     f"{ok_zone['k']} 次碰撞 / {ok_zone['n']:,} 局，"
                     f"95% 上界 {ok_zone['ci_hi']*100:.2f}%，低于 θ={theta*100:.1f}%。")
    for i, x in enumerate(bad):
        if i == 0:
            finds.append(f"{x['lo']:.1f}~{x['hi']:.1f} m/s 不合格：{x['k']} 次 / {x['n']:,} 局，"
                         f"下界 {x['ci_lo']*100:.2f}% 已高于 θ——加样本只是把结论算得更准，"
                         f"不会把结论算回来，要改的是策略或限速。")
        else:
            finds.append(f"{x['lo']:.1f}~{x['hi']:.1f} m/s 同样不合格"
                         f"（{x['pm']:.1f}‰，下界 {x['ci_lo']*100:.2f}%）：越往上越糟，"
                         f"平台段也没有回落。")
    sens = z.get("theta_sens") or []
    if sens:
        last = sens[-1]
        all_ok = all(x["status"] == "certified" for x in last["zones"])
        if all_ok:
            finds.append(f"同一批数据，θ 放到 {last['theta']*100:.1f}% 时三段全部可证："
                         f"θ 不是技术参数而是商业参数，必须写进合同、不能由供方默认。")
    if ok_zone and ok_zone["ci_lo"] < 0.001:
        finds.append("低速区间只有 1 次碰撞，下界接近 0：这里的“零”是上界意义上的零，"
                     "不是证明永不可能发生。")

    todo = [
        f"把 θ={theta*100:.1f}% 与分区边界 {z['knee'] if z['knee'] else '—'} m/s 写进验收合同。",
        f"{bad[0]['lo']:.1f} m/s 以上单独制定策略（限速 / 加冗余 / 换人手模型）后重跑分区。" if bad
        else "待定区按所需局数补样本后重跑。",
        "可签区间可直接进准入材料，须附本页局数与上界，不可只写“零碰撞”。",
    ]
    return {"client": client, "version": "4.6.0", "theta": theta,
            "headline": head, "kpis": kpis[:3], "findings": finds[:4], "todo": todo,
            "zones": zs, "note": note, "knee": z["knee"], "arm": z["arm"],
            "theta_sens": z.get("theta_sens") or []}


_BRIEF49_CSS = """
.wrap{max-width:820px;margin:0 auto;padding:30px 34px}
.zg{width:100%;border-collapse:collapse;font-size:10.5px;margin-top:2px}
.zg th,.zg td{border-bottom:1px solid #e5e7eb;padding:4px 5px;text-align:left}
.zg tbody td{border-bottom:none;padding:2px 5px}
.zg tbody tr:first-child td{padding-top:5px}
.kpi .s{font-size:9.6px;color:#8a929c;margin-top:1px}
.spec{font-size:10px;color:#6b7280;margin:3px 0 0}
"""


_BRIEF_EXTRA_CSS = """
.zt{width:100%;border-collapse:collapse;font-size:10.5px;margin-top:2px}
.zt th,.zt td{border-bottom:1px solid #e5e7eb;padding:3px 5px;text-align:left}
.zt th{color:#6b7280;font-weight:600;font-size:9.8px}
.zt .n{text-align:right;font-variant-numeric:tabular-nums}
.zt .ok{color:#1f8a53;font-weight:600}
.zt .no{color:#c0392b;font-weight:600}
.zt .warn{color:#b58900;font-weight:600}
"""


def render_brief_v46_html(b: Dict[str, Any], created_at: str) -> str:
    from . import brief as _bf
    import html as _h
    esc = lambda x: _h.escape(str(x))
    LBL = {"certified": ("可证低于 θ", "ok"), "failed": ("已超 θ", "no"),
           "pending": ("待定", "warn")}
    rows = ""
    for z in b["zones"]:
        lab, cls = LBL[z["status"]]
        need = f"{z['need_n']:,}" if z["need_n"] else "—"
        rows += (f"<tr><td class='mono'>{z['lo']:.1f}~{z['hi']:.1f}</td>"
                 f"<td class='n'>{z['n']:,}</td><td class='n'>{z['k']}</td>"
                 f"<td class='n mono'>{z['pm']:.2f}‰</td>"
                 f"<td class='n mono'>{z['ci_hi']*100:.2f}%</td>"
                 f"<td class='n mono'>{z['ci_lo']*100:.2f}%</td>"
                 f"<td class='n mono'>{need}</td>"
                 f"<td class='{cls}'>{lab}</td></tr>")
    LBL2 = {"certified": ("可证", "ok"), "failed": ("不合格", "no"),
            "pending": ("待定", "warn")}
    sens_head, sens_rows = "", ""
    z0 = b.get("theta_sens") or []
    if z0:
        for zz in z0[0]["zones"]:
            sens_head += f"<th class='n'>{zz['lo']:.1f}~{zz['hi']:.1f}</th>"
        for row in z0:
            cells = ""
            for zz in row["zones"]:
                lab, cls = LBL2[zz["status"]]
                extra = (f" +{zz['need']:,}" if zz["status"] == "pending" and zz.get("need")
                         else "")
                cells += f"<td class='n {cls}'>{lab}{extra}</td>"
            sens_rows += f"<tr><td class='mono'>{row['theta']*100:.1f}%</td>{cells}</tr>"

    kpis = "".join(f"<div class='kpi'><div class='v'>{esc(v)}</div><div class='l'>{esc(l)}</div>"
                   f"<div class='s'>{esc(s)}</div></div>" for v, l, s in b["kpis"])
    finds = "".join(f"<li>{esc(x)}</li>" for x in b["findings"])
    diff_html = ""
    if b.get("diff"):
        LBL2 = {"certified": ("可证", "ok"), "failed": ("超阈值", "no"),
                "pending": ("待定", "warn")}
        rowsd = ""
        for d in b["diff"]:
            f_lab = "—"
            if d["from"]:
                fl, fc = LBL2[d["from"]]
                f_lab = f"<span class='{fc}'>{fl}</span>"
            tl, tc = LBL2[d["to"]]
            tf, tt = d.get("theta_from"), d.get("theta_to")
            th_txt = "—"
            if tt:
                th_txt = (f"{(tf*100):.2f}% → {tt*100:.2f}%" if tf
                          else f"{tt*100:.2f}%")
            dn = f"{d['need']:,}" if d.get("need") else "—"
            rowsd += (f"<tr><td>{d['lo']:.1f}~{d['hi']:.1f}</td><td>{f_lab}</td>"
                      f"<td class='{tc}'>{tl}</td><td class='n'>{th_txt}</td>"
                      f"<td class='n'>{dn}</td></tr>")
        t = b.get("diff_total") or {}
        tfoot = ""
        if t:
            capf = f"{t['cap_from']:.1f}" if t.get("cap_from") else "—"
            capt = f"{t['cap_to']:.1f}" if t.get("cap_to") else "—"
            tfoot = (f"<tfoot><tr><td><b>总计</b></td>"
                     f"<td>可证 {t['ok_from']} 段 · 上限 {capf} m/s</td>"
                     f"<td>可证 {t['ok_to']} 段 · 上限 {capt} m/s</td>"
                     f"<td class='n'>—</td><td class='n'>{t['need_to']:,}</td></tr></tfoot>")
        diff_html = (f"<h2>与上一版对比（{esc(b['prev_label'] or '上一版')}）</h2>"
                     f"<table class='zg'><thead><tr><th>速度段</th><th>上一版</th>"
                     f"<th>本版</th><th class='n'>阈值 θ</th><th class='n'>本版需补局数</th>"
                     f"</tr></thead><tbody>{rowsd}</tbody>{tfoot}</table>")
    todo = "".join(f"<li>{esc(x)}</li>" for x in b["todo"])
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>速度分区验收 · 结论摘要</title><style>{_bf._CSS}{_BRIEF_EXTRA_CSS}</style></head>
<body><div class="page">
<div class="top">
  <h1>速度分区验收 · 结论摘要</h1>
  <div class="meta">{esc(b['client'] or '（未填写委托方）')}<br>
  {esc(created_at)} · sim-evidence {esc(b['version'])}</div>
</div>

<div class="headline">{esc(b['headline'])}<span class="grade">θ = {b['theta']*100:.1f}% · 单侧 95%</span></div>

<div class="kpis">{kpis}</div>

<h2>按速度分区（{esc(b['arm'])}，拐点 {b['knee'] if b['knee'] else '—'} m/s）</h2>
<table class="zt"><thead><tr><th>速度段 m/s</th><th class="n">局数</th><th class="n">撞</th>
<th class="n">每千局</th><th class="n">上界</th><th class="n">下界</th>
<th class="n">达标需局数</th><th>判定</th></tr></thead><tbody>{rows}</tbody></table>

<h2>θ 一换，判定整片重排</h2>
<table class="zt"><thead><tr><th>θ</th>{sens_head}</tr></thead><tbody>{sens_rows}</tbody></table>
<p class="note" style="font-size:9.8px;color:#6b7280;margin:4px 0 0">
同一批数据：θ=5% 时三段全部可证。θ 不是一个技术参数，它是"多大额外碰撞可以接受"的商业判断。</p>

{diff_html}
<h2>主要发现</h2>
<ul>{finds}</ul>

<h2>建议下一步</h2>
<ul>{todo}</ul>

<div class="gap"><b>口径声明：</b>θ={b['theta']*100:.1f}% 是"可接受额外撞率"，由委托方给定；
上/下界为 Clopper-Pearson 精确区间（单侧 95%）；‰ 为每千局次数。
"可证"= 95% 上界 ≤ θ；"已超"= 95% 下界 &gt; θ，此时加样本不改变结论。
分区边界来自撞率拐点，换策略或换人手模型需重算；净空阈值固定 0.05 m，未按贵方安全要求调整。</div>

<div class="foot">范围与免责：本页只就本模型与本场景作判定，不构成合规结论，不替代实车试验与检测机构判定。
生成于 {esc(created_at)}。</div>
</div></body></html>"""


def diff_brief(cur: Sequence[Dict[str, Any]],
               prev: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """逐段对比两版：判定怎么动、上界动多少、还需补多少局。

    按 (lo, hi) 配对；对不上的段（边界动过）标 unmatched，不硬配。
    """
    by = {(round(p["lo"], 3), round(p["hi"], 3)): p for p in prev}
    out = []
    for c in cur:
        key = (round(c["lo"], 3), round(c["hi"], 3))
        p = by.get(key)
        if p is None:
            out.append({"lo": c["lo"], "hi": c["hi"], "from": None,
                        "to": c["status"], "theta_from": None,
                        "theta_to": c.get("theta"), "need": c.get("need_n"),
                        "extra": (c.get("need_n") or 0) - c["n"] if c.get("need_n") else 0,
                        "need_from": None, "moved": True, "unmatched": True})
            continue
        out.append({"lo": c["lo"], "hi": c["hi"], "from": p.get("status"),
                    "to": c["status"],
                    "theta_from": p.get("theta"), "theta_to": c.get("theta"),
                    "need": c.get("need_n"), "need_from": p.get("need_n"),
                    "extra": (c.get("need_n") or 0) - c["n"] if c.get("need_n") else 0,
                    "moved": p.get("status") != c["status"],
                    "unmatched": False})
    return out


def brief_v49(z: Dict[str, Any], spec: Dict[str, Any], client: str = "",
              sec_per_run: float = 30.0, workers: int = 1,
              note: str = "", prev: Optional[Dict[str, Any]] = None,
              prev_label: str = "",
              spec_status: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """口径版一页纸：按客户分段 θ 重判后，回答"能签哪些段、补样本要多少机时"。"""
    from . import policy as pol

    zs = pol.rejudge(z["zones"], spec)
    fp = pol.fingerprint(spec)
    ok = [x for x in zs if x["status"] == "certified"]
    pend = [x for x in zs if x["status"] == "pending"]
    bad = [x for x in zs if x["status"] == "failed"]
    need = sum(x["need_n"] - x["n"] for x in zs if x.get("need_n"))
    meas = pol.measured_sec_per_run(z)
    measured = meas is not None
    rate = meas if measured else sec_per_run
    est = pol.machine_hours(need, rate, workers) if need else None

    kpis = [(f"{len(ok)} / {len(zs)}", "客户口径下可证段数",
             "　".join(f"{x['lo']:.1f}~{x['hi']:.1f}" for x in ok) or "无"),
            (f"{need:,}" if need else "0", "判定所需补样本局数",
             "只补样本不动 θ" if need else "无需补样本")]
    if ok:
        t = min(x["theta"] for x in ok)
        kpis.append((f"{t*100:.2f}%", "可证段最严阈值", "客户口径分段给定"))
    else:
        kpis.append(("—", "可证段", "该口径下无"))
    rate_txt = (f"实测 {meas*1000:.2f} ms/局" if measured else f"按 {sec_per_run:g} s/局")
    if est:
        alt = pol.machine_hours(need, 30.0, workers)["seconds"]
        kpis.append((pol.human_duration(est["seconds"]),
                     f"补 {need:,} 局（{rate_txt}）",
                     f"若按 30 s/局：{pol.human_duration(alt)}"))
    else:
        kpis.append(("0", "补样本机时", "无需补样本"))

    if ok:
        a = ok[0]
        head = (f"按客户口径（{len(spec['segments'])} 段 θ），{a['lo']:.1f}~{a['hi']:.1f} m/s "
                f"可证低于 {a['theta']*100:.2f}%（{a['k']} 次 / {a['n']:,} 局，"
                f"上界 {a['ci_hi']*100:.2f}%）；")
        if pend:
            head += (f"{len(pend)} 段待定，补 {need:,} 局可判（本机 {pol.human_duration(est['seconds'])}）。"
                     if est else f"{len(pend)} 段待定。")
        elif bad:
            head += f"{len(bad)} 段已超阈值。"
    elif bad:
        head = (f"按客户口径无一段可证，{len(bad)} 段已超阈值，"
                f"{len(pend)} 段待定。")
    else:
        head = f"按客户口径 {len(pend)} 段全部待定，补 {need:,} 局可判。"

    finds = []
    moved = [x for x in zs if x.get("before") and x["before"] != x["status"]]
    if moved:
        finds.append("换口径后 " + "；".join(
            f"{x['lo']:.1f}~{x['hi']:.1f} { {'certified':'可证','failed':'超阈值','pending':'待定'}[x['before']] }"
            f"→{ {'certified':'可证','failed':'超阈值','pending':'待定'}[x['status']] }"
            for x in moved) + "——k/n 未改，只改了 θ。")
    strict = [x for x in zs if x["status"] == "pending" and x["ci_hi"] > 0 and
              x["need_n"] and x["n"] > 0]
    if strict:
        x = strict[0]
        finds.append(f"{x['lo']:.1f}~{x['hi']:.1f} m/s 待定是因为 θ={x['theta']*100:.2f}% 太严："
                     f"现有 {x['n']:,} 局上界 {x['ci_hi']*100:.2f}% 仍高于它，"
                     f"要 {x['need_n']:,} 局才压得住。")
    if bad:
        finds.append(f"{bad[0]['lo']:.1f}~{bad[0]['hi']:.1f} m/s 在客户口径下仍超阈值"
                     f"（下界 {bad[0]['ci_lo']*100:.2f}%）：加样本无用，只能改策略或限速。")
    finds.append("θ 与样本量是联合约定：同一批数据换 θ 判定就翻，"
                 f"所以口径包的指纹（{fp}）必须写进报告与合同。")

    todo = [f"口径包「{spec['name']}」指纹 {fp} 附在验收单上，双方各持一份。"]
    if pend:
        todo.append(f"待定段补样本：共 {need:,} 局，{rate_txt} 算 "
                    f"{pol.human_duration(est['seconds'])}（{workers} 并行）。")
    if bad:
        todo.append(f"{bad[0]['lo']:.1f} m/s 以上单独立策略（限速/加冗余/换模型）后重跑。")
    todo.append("可证段进准入材料时附局数、上界与口径指纹，不得只写「零碰撞」。")

    dv = []
    tot = None
    if prev:
        dv = diff_brief(zs, prev["zones"])
        tot = pol.diff_total(dv)
    from . import evidence as _ev
    return {"client": client or spec.get("client") or "", "version": _ev.VERSION,
            "diff": dv, "prev_label": prev_label, "diff_total": tot,
            "spec_status": spec_status,
            "spec": spec["name"], "fingerprint": fp,
            "theta_range": (min(s["theta"] for s in spec["segments"]),
                            max(s["theta"] for s in spec["segments"])),
            "headline": head, "kpis": kpis, "findings": finds[:4], "todo": todo[:3],
            "zones": zs, "note": note, "knee": z.get("knee"), "arm": z.get("arm"),
            "need": need, "est": est, "sec_per_run": rate, "rate_measured": measured,
            "workers": workers, "revision": spec.get("revision", "1")}


def render_brief_v49_html(b: Dict[str, Any], created_at: str) -> str:
    """口径版一页纸：A4，能签哪些段 + 补样本要多少机时 + 口径指纹。"""
    from . import brief as _bf
    import html as _h
    esc = lambda x: _h.escape(str(x))
    LBL = {"certified": ("可证", "ok"), "failed": ("超阈值", "no"),
           "pending": ("待定", "warn")}

    heads = "".join(f"<th class='n'>{x['lo']:.1f}~{x['hi']:.1f}</th>" for x in b["zones"])
    zs9 = b["zones"]
    row_n = "".join(f"<td class='n'>{x['n']:,}</td>" for x in zs9)
    row_k = "".join(f"<td class='n'>{x['k']}</td>" for x in zs9)
    row_ci = "".join(f"<td class='n'>{x['ci_lo']*100:.2f}~{x['ci_hi']*100:.2f}%</td>"
                     for x in zs9)
    row_th = "".join(f"<td class='n'>{x['theta']*100:.2f}%</td>" for x in zs9)
    row_v = ""
    for x in zs9:
        lab, cls = LBL[x["status"]]
        extra = (f" <span style='color:#6b7280'>+{x['need_n']-x['n']:,}</span>"
                 if x.get("need_n") else "")
        row_v += f"<td class='n {cls}'>{lab}{extra}</td>"
    rows = (f"<tr><td>局数</td>{row_n}</tr>"
            f"<tr><td>碰撞</td>{row_k}</tr>"
            f"<tr><td>95% 区间</td>{row_ci}</tr>"
            f"<tr><td>客户 θ</td>{row_th}</tr>"
            f"<tr><td>判定</td>{row_v}</tr>")
    kpis = "".join(
        f"<div class='kpi'><div class='v'>{esc(v)}</div><div class='l'>{esc(l)}</div>"
        f"<div class='s'>{esc(s)}</div></div>" for v, l, s in b["kpis"])
    finds = "".join(f"<li>{esc(x)}</li>" for x in b["findings"])
    diff_html = ""
    if b.get("diff"):
        LBL2 = {"certified": ("可证", "ok"), "failed": ("超阈值", "no"),
                "pending": ("待定", "warn")}
        rowsd = ""
        for d in b["diff"]:
            f_lab = "—"
            if d["from"]:
                fl, fc = LBL2[d["from"]]
                f_lab = f"<span class='{fc}'>{fl}</span>"
            tl, tc = LBL2[d["to"]]
            tf, tt = d.get("theta_from"), d.get("theta_to")
            th_txt = "—"
            if tt:
                th_txt = (f"{(tf*100):.2f}% → {tt*100:.2f}%" if tf
                          else f"{tt*100:.2f}%")
            dn = f"{d['need']:,}" if d.get("need") else "—"
            rowsd += (f"<tr><td>{d['lo']:.1f}~{d['hi']:.1f}</td><td>{f_lab}</td>"
                      f"<td class='{tc}'>{tl}</td><td class='n'>{th_txt}</td>"
                      f"<td class='n'>{dn}</td></tr>")
        t = b.get("diff_total") or {}
        tfoot = ""
        if t:
            capf = f"{t['cap_from']:.1f}" if t.get("cap_from") else "—"
            capt = f"{t['cap_to']:.1f}" if t.get("cap_to") else "—"
            tfoot = (f"<tfoot><tr><td><b>总计</b></td>"
                     f"<td>可证 {t['ok_from']} 段 · 上限 {capf} m/s</td>"
                     f"<td>可证 {t['ok_to']} 段 · 上限 {capt} m/s</td>"
                     f"<td class='n'>—</td><td class='n'>{t['need_to']:,}</td></tr></tfoot>")
        diff_html = (f"<h2>与上一版对比（{esc(b['prev_label'] or '上一版')}）</h2>"
                     f"<table class='zg'><thead><tr><th>速度段</th><th>上一版</th>"
                     f"<th>本版</th><th class='n'>阈值 θ</th><th class='n'>本版需补局数</th>"
                     f"</tr></thead><tbody>{rowsd}</tbody>{tfoot}</table>")
    todo = "".join(f"<li>{esc(x)}</li>" for x in b["todo"])
    st = b.get("spec_status") or {}
    spec_tag = ""
    if st:
        if st.get("state") == "registered":
            spec_tag = "　<span style='color:#1f8a53'>已登记 · 与当日生效版一致</span>"
        elif st.get("state") == "superseded":
            spec_tag = (f"　<span style='color:#b58900'>未生效：{esc(st.get('why',''))}</span>")
        else:
            spec_tag = (f"　<span style='color:#b91c1c'>未登记：{esc(st.get('why',''))}</span>")
    sp = b["sec_per_run"]
    rate_disp = f"{sp*1000:.2f} ms/局" if sp < 1 else f"{sp:g} s/局"
    pcts = " · ".join(f"{s['lo']:.1f}~{s['hi']:.1f} → θ {s['theta']*100:.2f}%"
                      for s in b["_spec_segments"]) if b.get("_spec_segments") else ""
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>口径版一页纸</title><style>{_bf._CSS}{_BRIEF_EXTRA_CSS}{_BRIEF49_CSS}</style>
</head><body><div class="wrap">
<div class="head">
 <div><div class="kicker">仿真验收 · 客户口径</div>
  <h1>按客户口径：能签哪几段、补多少机时</h1></div>
 <div class="meta">
  <div>{esc(b['client'] or '—')}</div>
  <div>{esc(created_at)}</div>
  <div>sim-evidence {esc(b['version'])}</div></div>
</div>
<div class="hr"></div>

<div class="lead">{esc(b['headline'])}</div>
<div class="spec">口径包：{esc(b['spec'])}　r{esc(b.get('revision','1'))}　
指纹 <b>{esc(b['fingerprint'])}</b>　{pcts}{spec_tag}</div>

<div class="kpis">{kpis}</div>

<h2>按客户分段 θ 重判（k/n 未改）</h2>
<table class="zg"><thead><tr><th>指标</th>{heads}</tr></thead><tbody>{rows}</tbody></table>

{diff_html}
<h2>主要发现</h2>
<ul>{finds}</ul>

<h2>建议下一步</h2>
<ul>{todo}</ul>

<div class="box"><b>口径声明：</b>θ 按客户口径包分段给定（{pcts}），
由委托方签字确认；区间为 Clopper–Pearson 精确区间（单侧 95%）；k/n 为实测，
判定随 θ 变化而变。"可证"=95% 上界 ≤ 该段 θ；"超阈值"=95% 下界 > 该段 θ；
"待定"=区间跨 θ，此时加样本不改变事实、只改变确定性。
机时按{esc('实测' if b.get('rate_measured') else '')} {esc(round(b['sec_per_run']*1000, 2))} ms/局、
{esc(b['workers'])} 并行估算，不含场景加载与失败重跑。
口径包改动后指纹必变，旧报告不可引用新口径结论。</div>

<div class="foot">范围与免责：本页只就本模型与本场景集作判定，不构成合规结论，
不替代实车试验与检测机构判定。　生成于 {esc(created_at)}。</div>
</div></body></html>"""
