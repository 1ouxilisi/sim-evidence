"""v4.8 客户口径包：θ 分段 + 禁用词表，全部从配置文件来。

为什么要分段 θ：全曲线一个 0.5% 是工程默认，不是客户要求。
低速段泊车场景客户可能要 0.1%，高速段客户可能接受 5%——
同一批数据，口径一换，三段判定整个重排。这件事必须写在文件里，不能写死在代码里。

配置文件形状：
{
  "name": "客户甲 · 2026 版口径",
  "client": "客户甲",
  "margin": "0.05 m",
  "segments": [{"lo": 0.7, "hi": 2.1, "theta": 0.001}, ...],
  "forbidden": [{"term": "零碰撞", "why": "...", "replace": "..."}]
}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import rare as rr
from . import zone as zn


def _v() -> str:
    from . import evidence as _ev
    return _ev.VERSION

VERSION = None  # 由 evidence.VERSION 提供，避免版本漂移
EPS = 1e-9


class SpecError(ValueError):
    """口径包本身不合法——比算错更危险，必须直接拒绝。"""


def default_spec(theta: float = 0.005) -> Dict[str, Any]:
    return {"name": "默认口径", "client": "", "revision": "1", "margin": "0.05 m",
            "segments": [{"lo": 0.7, "hi": 3.6, "theta": theta}],
            "forbidden": []}


def load(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return validate(raw, source=str(p))


def validate(raw: Dict[str, Any], source: str = "") -> Dict[str, Any]:
    """四类校验：θ 合法、段有序、段不重叠不留缝、禁词完整。"""
    spec = default_spec()
    spec.update({k: v for k, v in raw.items() if k != "segments"})
    seps = raw.get("segments") or []
    if not seps:
        raise SpecError(f"{source}：segments 为空")
    norm = []
    for s in seps:
        try:
            lo, hi, th = float(s["lo"]), float(s["hi"]), float(s["theta"])
        except (KeyError, TypeError, ValueError) as e:
            raise SpecError(f"{source}：段字段缺失或非数值 {s}") from e
        if not (0 < th < 1):
            raise SpecError(f"{source}：θ={th} 不在 (0,1) 内，注意用小数（0.005 而非 0.5）")
        if th >= 0.2:
            raise SpecError(f"{source}：θ={th} 已超过 20%，像是把百分数当小数写了"
                            f"（0.5% 应写 0.005）；这个量级不构成验收阈值")
        if hi <= lo:
            raise SpecError(f"{source}：段 {lo}~{hi} 上界不大于下界")
        norm.append({"lo": lo, "hi": hi, "theta": th})
    norm.sort(key=lambda x: x["lo"])
    for a, b in zip(norm, norm[1:]):
        if b["lo"] > a["hi"] + EPS:
            raise SpecError(f"{source}：{a['hi']}~{b['lo']} 之间有缝隙，速度点会无所适从")
        if b["lo"] < a["hi"] - EPS:
            raise SpecError(f"{source}：{a['lo']}~{a['hi']} 与 {b['lo']}~{b['hi']} 重叠，"
                            f"同一速度会有两个 θ")
    rev = str(spec.get("revision") or "1")
    if not all(c.isalnum() or c in ".-" for c in rev):
        raise SpecError(f"{source}：revision「{rev}」只能用字母数字与 . -")
    spec["revision"] = rev
    for f in spec.get("forbidden") or []:
        if not f.get("term") or not f.get("replace"):
            raise SpecError(f"{source}：禁用词条目需同时有 term 与 replace：{f}")
    spec["segments"] = norm
    spec["source"] = source
    return spec


def theta_of(speed: float, spec: Dict[str, Any]) -> Optional[float]:
    """左闭右开，只有最后一段闭合。

    否则两个相邻段在公共端点（2.1、3.0）上会各自命中一次，
    取最严 θ 时会把下一段整段拉到上一段的阈值上——实测就是这个坑。
    """
    segs = spec["segments"]
    last = len(segs) - 1
    for i, s in enumerate(segs):
        if i == last:
            if s["lo"] - EPS <= speed <= s["hi"] + EPS:
                return s["theta"]
        elif s["lo"] - EPS <= speed < s["hi"] - EPS:
            return s["theta"]
    return None


def theta_for_zone(z: Dict[str, Any], spec: Dict[str, Any],
                   step: float = 0.01) -> float:
    """一段内若跨了不同 θ，取最严（最小）的那个——口径上永远往保守读。"""
    speeds: List[float] = []
    v = z["lo"]
    while v <= z["hi"] + EPS:
        speeds.append(round(v, 6))
        v += step
    speeds.append(z["hi"])
    vals = [theta_of(s, spec) for s in speeds]
    if any(x is None for x in vals):
        missing = sorted({round(s, 2) for s, x in zip(speeds, vals) if x is None})
        raise SpecError(f"速度 {missing} 不在任何 θ 段内")
    return min(vals)  # type: ignore[type-var]


def rejudge(zs: Sequence[Dict[str, Any]], spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """按分段 θ 重判每一段；k/n 不变，变的是判定和所需样本量。"""
    out = []
    for z in zs:
        th = theta_for_zone(z, spec)
        j = zn.judge(z["k"], z["n"], th)
        out.append({**z, "theta": th, **j, "lo": z["lo"], "hi": z["hi"],
                    "label": z.get("label", f"{z['lo']:.1f}~{z['hi']:.1f}"),
                    "before": z.get("status")})
    return out


def summarize(zs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(zs)
    return {"segments": n,
            "certified": sum(1 for z in zs if z["status"] == "certified"),
            "failed": sum(1 for z in zs if z["status"] == "failed"),
            "pending": sum(1 for z in zs if z["status"] == "pending"),
            "changed": sum(1 for z in zs if z.get("before") and z["before"] != z["status"])}


def fingerprint(spec: Dict[str, Any]) -> str:
    """口径包指纹：只对影响判定的字段做哈希，改一个 θ 数字就变号。"""
    import hashlib
    import json as _json

    core = {"margin": spec.get("margin"),
            "segments": [{"lo": s["lo"], "hi": s["hi"], "theta": s["theta"]}
                         for s in spec["segments"]],
            "forbidden": sorted(f["term"] for f in spec.get("forbidden") or [])}
    raw = _json.dumps(core, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def machine_hours(n_runs: int, sec_per_run: float, workers: int = 1) -> Dict[str, float]:
    """补样本的机时估算。sec_per_run 必须由使用方给（本机 1 ms，CARLA 30 s 起）。"""
    wall = n_runs * float(sec_per_run) / max(1, int(workers))
    return {"runs": n_runs, "sec_per_run": float(sec_per_run), "seconds": wall,
            "hours": round(wall / 3600, 2), "days_8h": round(wall / 3600 / 8, 1)}


def human_duration(sec: float) -> str:
    """毫秒级到天级都说人话：0.6 秒比 0.00 机时有用。"""
    if sec < 1:
        return f"{sec*1000:.0f} 毫秒"
    if sec < 90:
        return f"{sec:.1f} 秒"
    if sec < 5400:
        return f"{sec/60:.1f} 分钟"
    if sec < 172800:
        return f"{sec/3600:.1f} 机时"
    return f"{sec/86400:.1f} 天"


def load_forbidden(spec: Dict[str, Any]) -> List[Dict[str, str]]:
    return list(spec.get("forbidden") or [])


def render_html(payload: Dict[str, Any], created_at: str = "") -> str:
    """口径切换对照页：同一批数据，两套 θ，判定怎么翻。"""
    spec, zs, s = payload["spec"], payload["zones"], payload["summary"]
    css = """
:root{--ink:#1a1d23;--gray:#5f6672;--line:#e3e7ec;--ok:#1f8a53;--no:#c0392b;--warn:#b58900}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);font:15px/1.62 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:980px;margin:0 auto;background:#fff;padding:44px 46px 40px}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:25px;margin:8px 0 6px;letter-spacing:-.01em}
.sub{color:var(--gray);font-size:13px;margin-bottom:20px}
.kg{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0 4px}
.k{border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.k .v{font-size:21px;font-weight:600}
.k .l{font-size:11.5px;color:var(--gray);margin-top:2px}
h2{font-size:13px;color:#8a929c;font-weight:600;letter-spacing:.08em;margin:26px 0 10px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:right;font-weight:600;color:var(--gray);font-size:11.5px;border-bottom:1px solid var(--line);padding:7px 8px}
th:first-child,td:first-child{text-align:left}
td{text-align:right;padding:7px 8px;border-bottom:1px solid #f1f3f6;font-variant-numeric:tabular-nums}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}.warn{color:var(--warn);font-weight:600}
.arrow{color:#98a0aa;font-size:11.5px;margin-left:4px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 0}
.chip{background:#f4f6f8;border-radius:999px;padding:3px 10px;font-size:12px;color:var(--gray)}
.chip b{color:var(--ink)}
.box{background:#fbfcfd;border-left:3px solid #c9ced6;padding:12px 14px;border-radius:0 8px 8px 0;font-size:13.5px;margin-top:8px}
.foot{margin-top:24px;padding-top:12px;border-top:1px solid var(--line);color:#9aa2ac;font-size:11.5px}
"""
    LBL = {"certified": ("可证", "ok"), "failed": ("超阈值", "no"),
           "pending": ("待定", "warn")}
    rows = ""
    for z in zs:
        lab, cls = LBL[z["status"]]
        old = z.get("before")
        oldtxt = "—"
        if old and old != z["status"]:
            ol, oc = LBL[old]
            oldtxt = f"<span class='{oc}'>{ol}</span><span class='arrow'>→</span>"
        need = (f"（累计 {z['need_n']:,} 局 / +{z['need_n']-z['n']:,}）"
                if z.get("need_n") else "")
        rows += (f"<tr><td>{z['lo']:.1f}～{z['hi']:.1f}</td>"
                 f"<td>{z['n']:,}</td><td>{z['k']}</td>"
                 f"<td>{z['ci_lo']*100:.2f}%～{z['ci_hi']*100:.2f}%</td>"
                 f"<td>{z['theta']*100:.2f}%</td>"
                 f"<td>{oldtxt}<span class='{cls}'>{lab}</span>{need}</td></tr>")
    segs = "".join(f"<span class='chip'>{g['lo']:.1f}～{g['hi']:.1f} m/s　θ <b>{g['theta']*100:.2f}%</b></span>"
                   for g in spec["segments"])
    movers = [z for z in zs if z.get("before") and z["before"] != z["status"]]
    story = "；".join(
        f"{z['lo']:.1f}～{z['hi']:.1f} 由{LBL[z['before']][0]}变{LBL[z['status']][0]}" for z in movers)
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{spec['name']}</title><style>{css}</style></head><body><div class="wrap">
<div class="kicker">sim-evidence {VERSION} · 客户口径包</div>
<h1>θ 一换，三段判定全翻</h1>
<div class="sub">{spec['name']}　样本与 k/n 一字未改，只改每段的 θ　
{f"生成于 {created_at}" if created_at else ""}</div>

<div class="kg">
 <div class="k"><div class="v">{s['certified']}</div><div class="l">可证段（客户口径）</div></div>
 <div class="k"><div class="v">{s['failed']}</div><div class="l">超阈值段</div></div>
 <div class="k"><div class="v">{s['pending']}</div><div class="l">待定段</div></div>
 <div class="k"><div class="v">{s['changed']}</div><div class="l">判定发生变化的段</div></div>
</div>

<h2>口径包内容</h2>
<div class="chips">{segs}</div>
<div class="box">禁区外的追加禁词 {len(spec.get('forbidden') or [])} 条，与内置 11 条一并生效。
净空阈值沿用 {spec.get('margin','0.05 m')}。</div>

<h2>按段重判（同一批 k/n）</h2>
<table><thead><tr><th>速度段 m/s</th><th>局数</th><th>碰撞</th><th>95% 区间</th>
<th>θ</th><th>原 → 现</th></tr></thead><tbody>{rows}</tbody></table>

<h2>这说明什么</h2>
<div class="box">{story}。<b>方向还不一致</b>：低速段因为客户要求更严（0.10%）由可证退成待定，
高速段因为客户放宽（5.00%）反而从不合格变成可证。<br><br>
所以「这份仿真过没过」不是技术结论，是 <b>θ 与样本量的联合约定</b>。
θ 不写进合同，任何一方都能在同一个数字上得出相反结论。</div>

<h2>这个口径下要补多少样本</h2>
<div class="box">{"；".join(f"{z['lo']:.1f}～{z['hi']:.1f} 段累计需 {z['need_n']:,} 局（再补 {z['need_n']-z['n']:,}）" for z in zs if z.get('need_n')) or "无需补样本"}。
合计再补 {sum(z['need_n']-z['n'] for z in zs if z.get('need_n')):,} 局。
θ 更严不等于判不了，只等于要多跑：0.10% 用 4,200 局压不住，补到 4,740 局就压住了。</div>

<div class="foot">范围与免责：口径包由委托方提供并签字确认，本页只做事实验证与判定复算，不替代检测机构判定。</div>
</div></body></html>"""


def register(spec: Dict[str, Any], reg_dir: str | Path = "rules/specs",
             effective: str = "", now: str = "") -> Dict[str, Any]:
    """把口径包登记进注册表。

    同一 name + revision 但指纹不同 → conflict，绝不静默覆盖：
    那意味着有人改了阈值却复用了版本号，之后所有引用该版本的报告都会串。
    """
    import json as _json
    import shutil
    from datetime import datetime as _dt

    d = Path(reg_dir)
    d.mkdir(parents=True, exist_ok=True)
    idx_p = d / "index.json"
    idx = _json.loads(idx_p.read_text(encoding="utf-8")) if idx_p.exists() else {"specs": []}
    fp = fingerprint(spec)
    name, rev = spec.get("name", ""), spec.get("revision", "1")
    same = [x for x in idx["specs"] if x["name"] == name and x["revision"] == rev]
    if same and same[0]["fingerprint"] != fp:
        return {"ok": False, "conflict": True, "fingerprint": fp,
                "existing": same[0],
                "why": f"「{name}」r{rev} 已登记为指纹 {same[0]['fingerprint']}，"
                       f"当前文件指纹 {fp}：同一版本号下内容不同，请升 revision"}
    if same:
        return {"ok": True, "conflict": False, "unchanged": True,
                "fingerprint": fp, "file": same[0]["file"]}

    fn = f"spec-{fp}.json"
    shutil.copyfile(spec["source"], d / fn) if spec.get("source") and \
        Path(spec["source"]).exists() else (d / fn).write_text(
            _json.dumps({k: v for k, v in spec.items() if k != "source"},
                        ensure_ascii=False, indent=1), encoding="utf-8")
    rec = {"name": name, "revision": rev, "fingerprint": fp, "file": fn,
           "effective": effective, "client": spec.get("client", ""),
           "registered_at": now or _dt.now().astimezone().strftime("%Y-%m-%d %H:%M")}
    idx["specs"].append(rec)
    idx_p.write_text(_json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"ok": True, "conflict": False, "record": rec, "fingerprint": fp, "file": fn}


def history(reg_dir: str | Path = "rules/specs") -> List[Dict[str, Any]]:
    import json as _json
    p = Path(reg_dir) / "index.json"
    if not p.exists():
        return []
    return _json.loads(p.read_text(encoding="utf-8")).get("specs", [])


def measured_sec_per_run(z: Dict[str, Any],
                         search: Sequence[str | Path] = (
                             "output/carla_smoke/perf.json",)) -> Optional[float]:
    """优先用实测单局耗时；没有就找真机 smoke 落下的 perf，再退回 None。

    本机的 0.889 ms 与 CARLA 的 30 s 差三万倍，
    所以真机跑过一次以后，报告里的成本必须自动切到真机值，不能还印本机数。
    """
    import json as _json

    perf = z.get("perf") or {}
    v = perf.get("sec_per_run")
    if v:
        return float(v)
    for sid in search:
        p = Path(sid)
        if not p.exists():
            continue
        try:
            got = _json.loads(p.read_text(encoding="utf-8")).get("sec_per_run")
        except Exception:  # noqa: BLE001
            continue
        if got:
            return float(got)
    return None


def effective_on(date: str, reg_dir: str | Path = "rules/specs") -> Optional[Dict[str, Any]]:
    """查某个日期当天生效的口径包：若干个 effective ≤ 该日，取登记最晚的一条。

    用于追溯——半年前那份报告到底按哪版口径签的，不能靠记忆。
    """
    rows = [r for r in history(reg_dir) if (r.get("effective") or "") <= date]
    if not rows:
        return None
    return sorted(rows, key=lambda r: (r.get("effective", ""),
                                       r.get("registered_at", "")))[-1]


def load_registered(fp: str, reg_dir: str | Path = "rules/specs") -> Dict[str, Any]:
    """按指纹从注册表取出并加载口径包。"""
    for r in history(reg_dir):
        if r["fingerprint"] == fp:
            return load(Path(reg_dir) / r["file"])
    raise SpecError(f"注册表里没有指纹为 {fp} 的口径包")


def spec_status(spec: Dict[str, Any], date: str = "",
                reg_dir: str | Path = "rules/specs") -> Dict[str, Any]:
    """这份口径包在注册表里是什么状态：已登记 / 未登记 / 与当日生效版不一致。

    未登记不代表算错，但意味着"这份结论没有可追溯的版本"，页脚必须标出来。
    """
    fp = fingerprint(spec)
    rows = history(reg_dir)
    mine = [r for r in rows if r["fingerprint"] == fp]
    eff = effective_on(date, reg_dir) if date else (rows[-1] if rows else None)
    if mine:
        rec = mine[0]
        same = not eff or eff["fingerprint"] == fp
        return {"state": "registered" if same else "superseded",
                "fingerprint": fp, "record": rec, "effective_today": eff,
                "why": ("与当日生效版本一致" if same
                        else f"当日生效的是 r{eff['revision']}（{eff['fingerprint']}）")}
    return {"state": "unregistered", "fingerprint": fp, "record": None,
            "effective_today": eff,
            "why": ("注册表为空" if not eff
                    else f"注册表里当日生效的是 r{eff['revision']}（{eff['fingerprint']}）")}


def diff_total(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """对比栏的总计：可证段数、可签速度上限、需补局数，两版各一份。"""
    def cap(status: str, side: str) -> float:
        hs = [r["hi"] for r in rows if r.get(side) == status]
        return max(hs) if hs else 0.0

    def cnt(status: str, side: str) -> int:
        return sum(1 for r in rows if r.get(side) == status)

    return {"ok_from": cnt("certified", "from"), "ok_to": cnt("certified", "to"),
            "cap_from": cap("certified", "from"), "cap_to": cap("certified", "to"),
            "need_to": sum(r.get("extra") or 0 for r in rows)}


def month_ends(start: str, end: str, today: str | None = None) -> List[str]:
    """YYYY-MM … YYYY-MM 的每月最后一天（含端点月份），用于月度快照。"""
    from datetime import date
    import calendar

    y0, m0 = int(start[:4]), int(start[5:7])
    y1, m1 = int(end[:4]), int(end[5:7])
    out = []
    y, m = y0, m0
    stop = today or date.today().isoformat()
    while (y, m) <= (y1, m1):
        d = date(y, m, calendar.monthrange(y, m)[1]).isoformat()
        out.append(min(d, stop))   # 月末还没到就取今天，别给未来出结论
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def latest(reg_dir: str | Path = "rules/specs") -> Optional[Dict[str, Any]]:
    """注册表里生效日期最新的口径包——"今天的口径"。"""
    rows = history(reg_dir)
    if not rows:
        return None
    return sorted(rows, key=lambda r: (r.get("effective", ""),
                                       r.get("registered_at", "")))[-1]


def shadow(zones: Sequence[Dict[str, Any]], spec: Dict[str, Any],
           sec_per_run: float | None = None, workers: int = 1) -> Dict[str, Any]:
    """同一批数据按另一套口径会判成什么——回答"能不能按新口径重签"。

    sec_per_run 给了就顺带算重签成本：待定段的 gap（need_n−n）累加才是
    "还要补多少局"，need_n 本身是累计总量，直接加会翻十倍。
    """
    zs = rejudge(zones, spec)
    ok = [x for x in zs if x["status"] == "certified"]
    out = {"ok": len(ok), "pending": sum(1 for x in zs if x["status"] == "pending"),
           "failed": sum(1 for x in zs if x["status"] == "failed"),
           "cap": max((x["hi"] for x in ok), default=0.0)}
    out.update(resign_cost(zs, spec, sec_per_run=sec_per_run, workers=workers,
                          judged=True))
    out.pop("zones", None)
    return out


def resign_cost(zones: Sequence[Dict[str, Any]], spec: Dict[str, Any],
                sec_per_run: float | None = None, workers: int = 1,
                judged: bool = False) -> Dict[str, Any]:
    """按这套口径重签一份报告，要补多少局、花多少机时。"""
    zs = list(zones) if judged else rejudge(zones, spec)
    rows, total = [], 0
    for z in zs:
        if z["status"] != "pending":
            continue
        gap = z.get("gap")
        if gap is None and z.get("need_n"):
            gap = z["need_n"] - z["n"]
        if not gap or gap <= 0:
            continue
        total += int(gap)
        rows.append({"lo": z["lo"], "hi": z["hi"], "need_n": z.get("need_n"),
                     "n": z["n"], "gap": int(gap)})
    out = {"runs": total, "zones": rows, "human": ""}
    if sec_per_run:
        m = machine_hours(total, sec_per_run, workers)
        out.update({"sec_per_run": float(sec_per_run), "seconds": m["seconds"],
                    "hours": m["hours"], "human": human_duration(m["seconds"])})
    return out


def pick(ref: str = "latest", reg_dir: str | Path = "rules/specs"
         ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """把 "latest" / "r1.0" / 指纹 解析成一个登记记录 + 口径包。

    能拿历史版本对照，才有"按 r0.9 重签会怎样"这种问法。
    """
    rows = history(reg_dir)
    if not rows:
        return None, None
    key = (ref or "latest").strip()
    rec = None
    if key.lower() in ("latest", "today", ""):
        rec = sorted(rows, key=lambda r: (r.get("effective", ""),
                                          r.get("registered_at", "")))[-1]
    else:
        k = key[1:] if key.lower().startswith("r") else key
        for r in rows:
            if r["fingerprint"] == key or r["fingerprint"].startswith(key):
                rec = r
                break
            if str(r.get("revision")) == k or r.get("name") == key:
                rec = r
        # 同名多版本时取生效最晚的
        if rec:
            same = [r for r in rows if r.get("name") == rec.get("name")]
            if len(same) > 1:
                rec = sorted(same, key=lambda r: r.get("effective", ""))[-1]
    if not rec:
        raise SpecError(f"注册表里没有可对照的口径：{ref}")
    return rec, load(Path(reg_dir) / rec["file"])


def timeline(zones: Sequence[Dict[str, Any]], start: str, end: str,
             reg_dir: str | Path = "rules/specs",
             today: str | None = None,
             shadow_spec: Optional[Dict[str, Any]] = None,
             shadow_label: str = "",
             sec_per_run: float | None = None,
             workers: int = 1) -> List[Dict[str, Any]]:
    """按月回放：当月生效的口径包下，这批 k/n 会判成什么。

    这就是"同一批数据，换个口径换种结论"的时间版本——
    客户问"上季度那份报告为什么过了"，这里能答。
    """
    out = []
    for d in month_ends(start, end, today):
        rec = effective_on(d, reg_dir)
        if not rec:
            out.append({"date": d, "revision": None, "fingerprint": None,
                        "ok": 0, "failed": 0, "pending": len(zones),
                        "cap": 0.0, "known": False})
            continue
        spec = load(Path(reg_dir) / rec["file"])
        zs = rejudge(zones, spec)
        ok = [x for x in zs if x["status"] == "certified"]
        rec_row = {"date": d, "revision": rec["revision"],
                    "fingerprint": rec["fingerprint"], "spec": rec["name"],
                    "effective": rec.get("effective", ""), "known": True,
                    "ok": len(ok), "failed": sum(1 for x in zs if x["status"] == "failed"),
                    "pending": sum(1 for x in zs if x["status"] == "pending"),
                    "cap": max((x["hi"] for x in ok), default=0.0),
                    "zones": [{"lo": x["lo"], "hi": x["hi"], "status": x["status"]}
                              for x in zs]}
        if shadow_spec is not None:
            rec_row["now"] = shadow(zones, shadow_spec, sec_per_run=sec_per_run,
                                    workers=workers)
            rec_row["now_label"] = shadow_label
        out.append(rec_row)
    return out


def upcoming(zones: Sequence[Dict[str, Any]], reg_dir: str | Path = "rules/specs",
             today: str = "") -> List[Dict[str, Any]]:
    """还没生效的口径包：页面上要提前说"下一版会把判定改成什么"。"""
    stop = today or __import__("datetime").date.today().isoformat()
    out = []
    for rec in history(reg_dir):
        if (rec.get("effective") or "") <= stop:
            continue
        zs = rejudge(zones, load(Path(reg_dir) / rec["file"]))
        ok = [x for x in zs if x["status"] == "certified"]
        out.append({"revision": rec["revision"], "fingerprint": rec["fingerprint"],
                    "effective": rec["effective"], "ok": len(ok),
                    "pending": sum(1 for x in zs if x["status"] == "pending"),
                    "failed": sum(1 for x in zs if x["status"] == "failed"),
                    "cap": max((x["hi"] for x in ok), default=0.0)})
    return out


def render_timeline(rows: Sequence[Dict[str, Any]], title: str = "",
                    created_at: str = "",
                    next_up: Sequence[Dict[str, Any]] = (),
                    shadow_label: str = "今日") -> str:
    css = """
body{margin:0;background:#f6f7f9;font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;color:#1a1d23}
.wrap{max-width:960px;margin:0 auto;background:#fff;padding:42px 44px 36px}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:24px;margin:8px 0 4px}
.sub{color:#5f6672;font-size:13px;margin-bottom:20px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
th{text-align:left;font-size:11.5px;color:#5f6672;border-bottom:1px solid #e3e7ec;padding:7px 8px}
td{padding:7px 8px;border-bottom:1px solid #f1f3f6;font-variant-numeric:tabular-nums}
.ok{color:#1f8a53;font-weight:600}.no{color:#c0392b;font-weight:600}.warn{color:#b58900;font-weight:600}
.dim{color:#9aa2ac}
.foot{margin-top:22px;padding-top:12px;border-top:1px solid #e3e7ec;color:#9aa2ac;font-size:11.5px}
"""
    LBL = {"certified": ("可证", "ok"), "failed": ("超阈值", "no"), "pending": ("待定", "warn")}

    def _lbl(x: str) -> str:
        """默认"今日"不带空格，指定版本时前后留空格，免得"按r1.0口径"挤在一起。"""
        x = (x or "今日").strip()
        return "今日" if x == "今日" else f" {x} "
    # 阶梯图：可签上限
    ws, hs, pad = 820, 150, 40
    capmax = max([r["cap"] for r in rows]
                 + [n["cap"] for n in (next_up or [])] + [3.6]) or 3.6
    n = max(1, len(rows) - 1)
    step = (ws - 2 * pad) / (n + (1 if next_up else 0))
    pts = []
    for i, r in enumerate(rows):
        x = pad + i * step
        y = hs - 22 - (r["cap"] / capmax) * (hs - 50)
        pts.append((x, y, r))
    path = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}"
                    for i, (x, y, _) in enumerate(pts))
    dots = "".join(
        f"<circle cx='{x:.1f}' cy='{y:.1f}' r='3.4' fill='{'#1f8a53' if r['cap'] else '#c9ced6'}'/>"
        f"<text x='{x:.1f}' y='{y-9:.1f}' font-size='10.5' fill='#5f6672' text-anchor='middle'>"
        f"{r['cap']:.1f}</text>" for x, y, r in pts)
    labels = "".join(
        f"<text x='{x:.1f}' y='{hs-6:.1f}' font-size='10.5' fill='#9aa2ac' text-anchor='middle'>"
        f"{r['date'][2:7]}</text>" for x, y, r in pts)
    fc = ""
    if next_up:
        x0, y0, _ = pts[-1]
        xn = x0 + step
        yn = hs - 22 - (next_up[0]["cap"] / capmax) * (hs - 50)
        fc = (f"<line x1='{x0:.1f}' y1='{y0:.1f}' x2='{xn:.1f}' y2='{yn:.1f}' "
              f"stroke='#b58900' stroke-width='2' stroke-dasharray='4 4'/>"
              f"<circle cx='{xn:.1f}' cy='{yn:.1f}' r='3.4' fill='#fff' "
              f"stroke='#b58900' stroke-width='2'/>"
              f"<text x='{xn:.1f}' y='{yn-9:.1f}' font-size='10.5' fill='#b58900' "
              f"text-anchor='middle'>{next_up[0]['cap']:.1f} 待生效</text>")
    svg = (f"<svg width='100%' viewBox='0 0 {ws} {hs}' style='margin:6px 0 2px'>"
           f"<line x1='{pad}' y1='{hs-22}' x2='{ws-pad}' y2='{hs-22}' stroke='#e3e7ec'/>"
           f"<path d='{path}' fill='none' stroke='#1f8a53' stroke-width='2'/>{fc}{dots}{labels}</svg>")

    note = ""
    known = [r for r in rows if r.get("known") and r.get("now")]
    if known:
        reclaim = sum(1 for r in known if r["now"]["failed"] == 0 and r["failed"] > 0)
        best = max(r["now"]["cap"] for r in known)
        if reclaim:
            note = (f"<div style='margin:10px 0 0;padding:9px 12px;background:#f7fbf9;"
                    f"border-left:3px solid #1f8a53;border-radius:0 8px 8px 0;font-size:13px'>"
                    f"<b>{reclaim} 个月</b>若按{_lbl(shadow_label)}口径重签，可超阈值段全部转为待定，"
                    f"可签上限最高可到 <b>{best:.1f} m/s</b>；"
                    f"但待定段仍需补样本才能签字，不是自动通过。</div>")
    tb = ""
    for r in rows:
        if not r.get("known"):
            tb += (f"<tr><td>{r['date']}</td><td class='dim'>未登记口径</td>"
                   f"<td class='dim'>—</td><td class='n dim'>—</td>"
                   f"<td class='dim'>—</td><td class='dim'>—</td>"
                   f"<td class='dim'>—</td></tr>")
            continue
        chips = " ".join(f"<span class='{LBL[z['status']][1]}'>"
                         f"{z['lo']:.1f}~{z['hi']:.1f}</span>" for z in r["zones"])
        now = r.get("now")
        now_cell, verdict = "<td class='dim'>—</td>", "<td class='dim'>—</td>"
        cost_cell = "<td class='dim'>—</td>"
        if now:
            now_cell = (f"<td>{now['ok']}/{now['pending']}/{now['failed']}"
                        f"　<span class='n'>{now['cap']:.1f} m/s</span></td>")
            cost_cell = "<td class='dim'>无需补样本</td>"
            if now.get("runs"):
                cost_cell = (f"<td>补 {now['runs']:,} 局"
                             f"　<span class='dim'>{now.get('human') or ''}</span></td>")
            if now["failed"] == 0 and r["failed"] > 0 and now["pending"] > 0:
                verdict = "<td class='ok'>可重签（超阈值段转待定）</td>"
            elif now["failed"] == 0 and r["failed"] > 0:
                verdict = "<td class='ok'>可重签（当时超阈值段不再超）</td>"
            elif now["cap"] > r["cap"] + 1e-9:
                verdict = f"<td class='ok'>可扩到 {now['cap']:.1f} m/s</td>"
            elif now["cap"] < r["cap"] - 1e-9:
                verdict = f"<td class='no'>重签会收紧到 {now['cap']:.1f} m/s</td>"
            else:
                verdict = "<td class='dim'>结论不变</td>"
        tb += (f"<tr><td>{r['date']}</td><td>r{r['revision']}　"
               f"<span class='dim'>{r['fingerprint']}</span></td>"
               f"<td>{r['ok']}/{r['pending']}/{r['failed']}</td>"
               f"<td class='n'>{r['cap']:.1f} m/s</td>{now_cell}{cost_cell}{verdict}</tr>"
               f"<tr><td></td><td colspan='6' style='padding-top:0'>{chips}</td></tr>")
    tfoot = ""
    with_now = [r for r in rows if r.get("known") and r.get("now")]
    if with_now:
        n0 = with_now[-1]["now"]
        if n0.get("runs"):
            tfoot = (f"<tfoot><tr style='border-top:2px solid #e3e7ec'><td colspan='3'>"
                     f"<b>重签一份报告</b>（不是按月累加）</td>"
                     f"<td colspan='2'>补 <b>{n0['runs']:,} 局</b>"
                     f"　<span class='dim'>{n0.get('human') or ''}</span></td>"
                     f"<td colspan='2' class='dim'>机时按实测单局耗时折算</td></tr></tfoot>")
        else:
            tfoot = ("<tfoot><tr style='border-top:2px solid #e3e7ec'><td colspan='3'>"
                     "<b>重签一份报告</b></td><td colspan='4' class='dim'>"
                     "无需补样本</td></tr></tfoot>")
    chg = [r for r in rows if r.get("known")]
    next_html = ""
    if next_up:
        n = next_up[0]
        next_html = (
            f"<div style='margin-top:14px;padding:10px 12px;background:#fffdf5;"
            f"border-left:3px solid #b58900;border-radius:0 8px 8px 0;font-size:13px'>"
            f"<b>下一版尚未生效</b>：r{n['revision']}（{n['fingerprint']}）将于 "
            f"{n['effective']} 生效，届时同一批数据将变成 可证 {n['ok']} 段 / "
            f"待定 {n['pending']} 段 / 超阈值 {n['failed']} 段，可签上限 "
            f"{n['cap']:.1f} m/s。本页所有历史月份仍按当时生效版本判定。</div>")
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{title or '口径沿革'}</title><style>{css}</style></head><body><div class="wrap">
<div class="kicker">sim-evidence {_v()} · 口径沿革</div>
<h1>{title or '同一批数据，按每月生效口径回放'}</h1>
<div class="sub">k/n 不变，只按月套用当时生效的口径包　
{f"生成于 {created_at}" if created_at else ""}</div>
{svg}
{note}
<table><thead><tr><th>月末</th><th>生效口径</th><th>当时：可证/待定/超</th>
<th>当时上限</th><th>按{_lbl(shadow_label)}口径</th><th>重签成本</th><th>能否重签</th></tr></thead><tbody>{tb}</tbody>{tfoot}</table>
{next_html}
<div class="foot">范围与免责：本页只做口径回放，不重算仿真；
"未登记口径"表示当月注册表里没有生效版本，判定不可追溯。共 {len(chg)} 个月有可追溯口径。</div>
</div></body></html>"""
