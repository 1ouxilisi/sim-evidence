"""v4.7 措辞层：把分区数据变成能进检测报告的句子，并拦住不该说的话。

两个函数就够：
  build(zone, client=...)  → 分节报告文本 + 一段可直接粘贴的 prose + 复算命令
  lint(text)               → 找出禁用表述（"零碰撞""完全安全"…）

为什么需要 lint：v4.3 之前一页纸写过"零碰撞"，而实测是 29/4800。
零事件 ≠ 零风险，上界才是能签字的东西。这条规则不能靠人记，得靠代码拦。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence

def _ver() -> str:
    """版本只有一个来源。这里曾经自己写死 4.7.0，与包版本漂移了两个大版本。"""
    try:
        from .evidence import VERSION as _v
        return _v
    except Exception:  # noqa: BLE001
        return "0.0.0"


VERSION = _ver()

# 禁用表述 → 为什么不能用 → 应该怎么写
FORBIDDEN: Sequence[Dict[str, str]] = (
    {"term": "零碰撞", "why": "k=0 只是样本里没出现，上界仍为正（n=4200 时约 0.071%）",
     "replace": "撞率 95% 上界 x%（k 次 / n 局）"},
    {"term": "无碰撞", "why": "同上，观测为零不等于概率为零",
     "replace": "本轮 n 局内未观测到碰撞，95% 上界 x%"},
    {"term": "没有任何碰撞", "why": "同上", "replace": "未观测到碰撞（上界 x%）"},
    {"term": "零事故", "why": "事故口径未定义，且上界不为零", "replace": "碰撞事件上界 x%"},
    {"term": "零风险", "why": "风险不为零，只能给上界", "replace": "撞率上界 x%"},
    {"term": "完全安全", "why": "安全是相对阈值的判定，不是绝对属性",
     "replace": "在 θ=x% 口径下可证低于阈值"},
    {"term": "绝对安全", "why": "同上", "replace": "在 θ=x% 口径下可证低于阈值"},
    {"term": "100% 安全", "why": "同上", "replace": "可证撞率 < θ"},
    {"term": "保证安全", "why": "仿真结论不外推为实车保证", "replace": "本模型本场景下可证"},
    {"term": "已验证安全", "why": "只验证了撞率上界，未覆盖全部失效模式",
     "replace": "已在本场景集内验证撞率上界"},
    {"term": "零缺陷", "why": "未做缺陷全枚举", "replace": "本口径下未观测到越界事件"},
)

_CONF = 0.95


def _pct(x: float, nd: int = 2) -> str:
    v = round(abs(x) * 100, nd)
    return f"{0.0 if v == 0 else v:.{nd}f}%"


def lint(text: str, extra: Iterable[Dict[str, str]] = ()) -> List[Dict[str, str]]:
    """返回命中的禁用表述；空列表 = 可以发。extra 为客户口径包追加的禁词。"""
    hits = []
    seen = set()
    for f in list(FORBIDDEN) + list(extra):
        t = f["term"]
        if t in seen:
            continue
        seen.add(t)
        if t in text:
            hits.append(dict(f))
    return hits


def lint_report(r: Dict[str, Any],
                extra: Iterable[Dict[str, str]] = ()) -> List[Dict[str, str]]:
    return lint(flatten(r), extra)


def flatten(r: Dict[str, Any]) -> str:
    buf = [r.get("title", ""), r.get("prose", "")]
    for s in r.get("sections", []):
        buf.append(s.get("heading", ""))
        buf.extend(s.get("paras") or [])
        buf.extend(s.get("bullets") or [])
    buf.extend(r.get("commands") or [])
    return "\n".join(buf)


def _interval(z: Dict[str, Any], theta: float) -> str:  # noqa: D401
    """一段的规范表述，按判定分三种写法。"""
    lo, hi = z["lo"], z["hi"]
    if z["status"] == "certified":
        return (f"{lo:.1f}～{hi:.1f} m/s：{z['n']:,} 局中碰撞 {z['k']} 次"
                f"（{z['pm']:.2f}‰），撞率 95% 单侧上界 {_pct(z['ci_hi'])}，"
                f"低于 θ={theta*100:.2f}%，判为可证。")
    if z["status"] == "failed":
        return (f"{lo:.1f}～{hi:.1f} m/s：{z['n']:,} 局中碰撞 {z['k']} 次"
                f"（{z['pm']:.2f}‰），95% 单侧下界 {_pct(z['ci_lo'])}，"
                f"高于 θ={theta*100:.2f}%，判为超阈值；加大样本量只会收紧区间，"
                f"不能把该下界拉回阈值以下。")
    need = z.get("need_n")
    tail = f"，若要判定需再增 {need:,} 局" if need else ""
    return (f"{lo:.1f}～{hi:.1f} m/s：{z['n']:,} 局中碰撞 {z['k']} 次，"
            f"区间 {_pct(z['ci_lo'])}～{_pct(z['ci_hi'])} 跨 θ={theta*100:.2f}%，"
            f"当前样本不足以判定{tail}。")


def build(z: Dict[str, Any], client: str = "",
          model: str = "", scenario: str = "",
          safety_margin: str = "0.05 m",
          spec: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """分区 JSON → 报告措辞。不写时间戳，保证可复算。

    spec 给定时每段用自己的 θ（客户口径包），判定同时被重算。
    """
    from . import policy as pol

    extra = pol.load_forbidden(spec) if spec else []
    if spec:
        zs: List[Dict[str, Any]] = pol.rejudge(z["zones"], spec)
        safety_margin = spec.get("margin") or safety_margin
        client = client or spec.get("client") or ""
        theta = min(s["theta"] for s in spec["segments"])
    else:
        zs = list(z["zones"])
        theta = z["theta"]
    ok = [x for x in zs if x["status"] == "certified"]
    bad = [x for x in zs if x["status"] == "failed"]
    pend = [x for x in zs if x["status"] == "pending"]
    npt = z.get("n_per_point")
    npts = int(round(sum(x["n"] for x in zs) / npt)) if npt else None
    total = sum(x["n"] for x in zs)
    arm = z.get("arm") or "被测策略"

    secs: List[Dict[str, Any]] = []

    scope = []
    if npts and npt:
        scope.append(f"被测对象为 {arm}，在 {npts} 个速度点（步长 0.1 m/s）上"
                     f"各执行 {npt} 局，合计 {total:,} 局；每局的初始条件由"
                     f"速度索引确定性生成，同一速度点的局间差异来自场景随机化，"
                     f"与策略版本无关，因此不同版本可在同一批种子上配对比较。")
    else:
        scope.append(f"被测对象为{arm}，合计 {total:,} 局。")
    if scenario:
        scope.append(f"场景集：{scenario}。")
    scope.append(f"评价指标为碰撞事件率（每千局次数），净空阈值固定为 {safety_margin}，"
                 f"敏感度见分区表；本结论仅适用于上述阈值与场景集。")
    secs.append({"heading": "一、验收范围与样本量", "paras": scope})

    method = [
        f"撞率区间采用 Clopper–Pearson 精确法、单侧 {_CONF*100:.0f}% 置信水平。"
        f"可证判据：上界 ≤ θ；超阈值判据：下界 > θ；两者皆不满足判为待定并给出所需样本量。"
        f"θ 取 {theta*100:.1f}%，为委托方给定的可接受额外撞率，属商业参数，非行业标准。",
        "速度分区边界取撞率–速度曲线的拐点（局部窗口合并后，且拐点自身须有事件），"
        "分区用于隔离\"低速可证\"与\"高速超阈值\"两类结论，避免用全局均值掩盖尾部。",
    ]
    secs.append({"heading": "二、判定方法", "paras": method})

    concl = []
    for x in zs:
        concl.append(_interval(x, x.get("theta") or theta))
    secs.append({"heading": "三、分区结论", "paras": concl,
                 "table": _table(zs, theta)})

    # 可直接粘贴的连续段落
    prose_parts = []
    for a in ok:
        ta = a.get("theta") or theta
        prose_parts.append(
            f"在 {a['lo']:.1f}～{a['hi']:.1f} m/s 区间内，{a['n']:,} 局仿真中观测到碰撞 "
            f"{a['k']} 次，撞率 95% 单侧上界为 {_pct(a['ci_hi'])}，低于该区间约定的 "
            f"{ta*100:.2f}% 阈值，可判为满足要求。")
    for i, b in enumerate(bad):
        tb = b.get("theta") or theta
        lead = ("" if i == 0 else
                f"{b['lo']:.1f}～{b['hi']:.1f} m/s 同样超阈值：")
        body = (f"{b['lo']:.1f}～{b['hi']:.1f} m/s 区间 {b['n']:,} 局中碰撞 {b['k']} 次，"
                f"95% 单侧下界 {_pct(b['ci_lo'])}，已高于该区间 {tb*100:.2f}% 阈值")
        if i == 0:
            prose_parts.append(
                f"{b['lo']:.1f} m/s 以上撞率随速度上升，" + body +
                "，该区间不满足要求；增加样本量只会收窄区间，不会改变该判定。")
        else:
            prose_parts.append(lead + body + "。")
    if pend:
        names = "、".join(f"{p['lo']:.1f}～{p['hi']:.1f}" for p in pend)
        prose_parts.append(f"{names} m/s 区间置信区间跨阈值，现有样本不足以判定。")
    prose_parts.append("以上结论限于本仿真模型、本场景集与固定净空阈值，"
                       "不构成实车或道路实证结论。")
    prose = "".join(prose_parts)

    secs.append({"heading": "四、可直接引用的结论段", "paras": [prose]})

    cmd = z.get("_cmd") or ("python3 -m sim_evidence.cli vla-zone --theta "
                            f"{theta} --n {npt or 300}")
    repro = [
        f"复算命令：{cmd}",
        "区间计算与分区判定为确定性算法，同一输入必得同一输出，无随机性。",
        f"数据文件：output/zone/zone.json（含每段 k/n、区间、判定、θ 敏感性）。",
    ]
    if model:
        repro.append(f"被测模型：{model}。")
    secs.append({"heading": "五、复现方式", "paras": repro})

    limits = [
        "结论仅覆盖碰撞这一指标；舒适性、法规符合性、感知失效等未纳入。",
        f"净空阈值固定在 {safety_margin}，阈值变化会改变分区边界，需重算。",
        "拐点边界存在约 ±0.1～0.2 m/s 的定位不确定度，签约边界建议留余量。",
        "本工具不替代检测机构判定，仅提供可复算的证据与口径。",
    ]
    secs.append({"heading": "六、限制与外推边界", "paras": limits})

    r = {"version": VERSION, "client": client, "theta": theta,
         "spec": (spec or {}).get("name", ""), "extra_lint": extra,
         "title": f"{client} 仿真撞率验收结论" if client else "仿真撞率验收结论",
         "prose": prose, "sections": secs,
         "commands": [cmd],
         "counts": {"total": total, "certified": len(ok),
                    "failed": len(bad), "pending": len(pend)}}
    r["lint"] = lint_report(r, extra)
    return r


def _table(zs: Sequence[Dict[str, Any]], theta: float) -> List[List[str]]:
    per_zone = any(z.get("theta") for z in zs)
    head = ["速度段 m/s", "局数", "碰撞", "每千局", "95% 下界", "95% 上界"]
    if per_zone:
        head.append("θ")
    head.append("判定")
    rows = [head]
    for z in zs:
        lab = {"certified": "可证", "failed": "超阈值", "pending": "待定"}[z["status"]]
        row = [f"{z['lo']:.1f}～{z['hi']:.1f}", f"{z['n']:,}", str(z["k"]),
               f"{z['pm']:.2f}‰", _pct(z["ci_lo"]), _pct(z["ci_hi"])]
        if per_zone:
            row.append(f"{(z.get('theta') or theta)*100:.2f}%")
        row.append(lab)
        rows.append(row)
    return rows


def render_markdown(r: Dict[str, Any]) -> str:
    out = [f"# {r['title']}", ""]
    if r.get("client"):
        out += [f"委托方：{r['client']}　|　工具版本：sim-evidence {r['version']}", ""]
    for s in r["sections"]:
        out += [f"## {s['heading']}", ""]
        for p in s.get("paras") or []:
            out += [p, ""]
        if s.get("table"):
            rows = s["table"]
            out.append("| " + " | ".join(rows[0]) + " |")
            out.append("|" + "|".join(["---"] * len(rows[0])) + "|")
            for row in rows[1:]:
                out.append("| " + " | ".join(row) + " |")
            out.append("")
    out += ["---", "", f"措辞自查：{'通过' if not r['lint'] else '命中 ' + str(len(r['lint'])) + ' 处禁用表述'}", ""]
    return "\n".join(out)


def render_html_report(r: Dict[str, Any], created_at: str = "",
                       cmd: str = "") -> str:
    """报告措辞页：结论段 + 分区表 + 分节 + 措辞防火墙对照。"""
    css = """
:root{--ink:#1a1d23;--gray:#5f6672;--line:#e3e7ec;--ok:#1f8a53;--no:#c0392b}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);font:15px/1.62 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:980px;margin:0 auto;background:#fff;padding:44px 46px 40px}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:25px;margin:8px 0 6px;letter-spacing:-.01em}
.sub{color:var(--gray);font-size:13px;margin-bottom:22px}
.kg{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 6px}
.k{border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.k .v{font-size:21px;font-weight:600;letter-spacing:-.02em}
.k .l{font-size:11.5px;color:var(--gray);margin-top:2px}
h2{font-size:13px;color:#8a929c;font-weight:600;letter-spacing:.08em;margin:26px 0 10px}
.quote{background:#fbfcfd;border-left:3px solid #1f8a53;padding:14px 16px;border-radius:0 8px 8px 0;font-size:14.5px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:right;font-weight:600;color:var(--gray);font-size:11.5px;border-bottom:1px solid var(--line);padding:7px 8px}
th:first-child,td:first-child{text-align:left}
td{text-align:right;padding:7px 8px;border-bottom:1px solid #f1f3f6;font-variant-numeric:tabular-nums}
.fw{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:6px}
.fw>div{border:1px solid var(--line);border-radius:10px;padding:12px 14px;font-size:13px}
.fw .row{display:flex;gap:8px;margin-top:7px;line-height:1.5}
.fw .row .tag{flex:0 0 auto;height:19px}
.bad{border-color:#f0cfcb;background:#fdf7f6}
.good{border-color:#cfe8da;background:#f7fbf9}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:999px;margin-right:6px}
.tag.no{background:#fbe6e3;color:var(--no)}.tag.ok{background:#e3f3ea;color:var(--ok)}
ol{padding-left:18px;margin:6px 0}ol li{margin:4px 0;font-size:13.5px}
.foot{margin-top:26px;padding-top:12px;border-top:1px solid var(--line);color:#9aa2ac;font-size:11.5px}
"""
    rows = "".join(
        "<tr>" + "".join(f"<td{' class=mono' if i==0 else ''}>{c}</td>" for i, c in enumerate(row)) + "</tr>"
        for row in (_table(r.get("_zones") or [], r["theta"])[1:])) if r.get("_zones") else ""
    secs = "".join(f"<li><b>{s['heading']}</b>　{(s.get('paras') or [''])[0][:52]}…</li>"
                   for s in r["sections"])
    demo_bad = "本轮实现零碰撞，完全安全，可保证安全。"
    demo_hit = lint(demo_bad)
    bad_html = "".join(f"<div class='row'><span class='tag no'>{h['term']}</span>"
                       f"<span>{h['why']}</span></div>"
                       for h in demo_hit)
    nlint = len(r["lint"])
    state = ("通过" if nlint == 0 else f"命中 {nlint}")
    color = "#1f8a53" if nlint == 0 else "#c0392b"
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{r['title']}</title><style>{css}</style></head><body><div class="wrap">
<div class="kicker">sim-evidence {r['version']} · 报告措辞</div>
<h1>{r['title']}</h1>
<div class="sub">θ = {r['theta']*100:.1f}%　单侧 95%　样本 {r['counts']['total']:,} 局　
可证 {r['counts']['certified']} 段　超阈值 {r['counts']['failed']} 段　
{f"生成于 {created_at}" if created_at else ""}</div>

<div class="kg">
 <div class="k"><div class="v">{len(r['prose'])}</div><div class="l">结论段字数（可直接粘贴）</div></div>
 <div class="k"><div class="v">{len(r['sections'])}</div><div class="l">报告分节</div></div>
 <div class="k"><div class="v" style="color:{color}">{state}</div><div class="l">措辞防火墙（{len(FORBIDDEN)} 条禁用）</div></div>
 <div class="k"><div class="v">{r['counts']['total']:,}</div><div class="l">证据样本局数</div></div>
</div>

<h2>可直接引用的结论段</h2>
<div class="quote">{r['prose']}</div>

<h2>分区表（随文附上，避免只给均值）</h2>
<table><thead><tr><th>速度段 m/s</th><th>局数</th><th>碰撞</th><th>每千局</th><th>95% 下界</th><th>95% 上界</th><th>判定</th></tr></thead>
<tbody>{rows}</tbody></table>

<h2>报告结构</h2><ol>{secs}</ol>

<h2>措辞防火墙：同一件事，两种写法</h2>
<div class="fw">
 <div class="bad"><b>会被拦下</b><div style="margin:6px 0;color:#8a6d3b">“{demo_bad}”</div>{bad_html}</div>
 <div class="good"><span class="tag ok">放行</span>
  <div style="margin-top:6px">{r['prose'][:120]}…</div>
  <div style="margin-top:6px;color:#5f6672">理由：观测为零不等于概率为零，能签字的只有上界。</div></div>
</div>

<div class="foot">范围与免责：本页措辞由分区数据自动生成，数字与证据一致；不构成合规结论，不替代实车试验与检测机构判定。
{f"复算：{cmd}" if cmd else ""}</div>
</div></body></html>"""
