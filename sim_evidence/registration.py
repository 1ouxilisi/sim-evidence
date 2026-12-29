"""轨迹配准：把两套实现跑出来的同一条场景，摆到同一个位姿上再比。

为什么必须做：
    两个引擎的"同一条场景"，出生点不会分毫不差——哪怕都是 Town05 的同一个 spawn point，
    也可能差 0.3 m 的横向偏移、0.8° 的航向、甚至整张地图原点不同。
    这些差异会让两条轨迹从一开始就平行错开半米，而报告只会写"两套实现差 0.5 m"。
    半米在一个 3.5 m 车道里已经是很显眼的东西，评审有理由怀疑模型。

两种对齐，用途完全不同（这是本模块最关键的取舍）：
    anchor（起点对齐）——只用前几帧估计旋转与平移。出生位姿是**场景输入**，
        不是可拟合的自由参数，所以这是"应该被校正"的部分。判据只看它。
    fit（全程最佳对齐）——用整段轨迹估计。它一定是"更好看"的那条残差，
        但**允许它当结论就等于允许把真实的模型偏差吸收掉**：
        车如果逐渐跑偏，一个全程拟合会把这部分漂移解释成"坐标系有点歪"。
        所以 best-fit 只作为诊断量：残差从 anchor 掉到 fit 掉掉多少，说明"这段差异里
        有多少只是位姿问题"。

航向从帧里的 ego_yaw 直接取，不从位置反解：
    直线路段上，"偏航 1°" 与 "横向每米漂 0.02 m" 在位姿上是**不可辨识**的——
    最小二乘会给出无数组同样好的解。既然帧里已经有姿态，就用它，别去猜。

判定口径：
    残差按纵向/横向分解（在 A 的航向坐标系里）。这一分解是有诊断意义的：
      横向残差大 → 转向/曲率/横向控制不一致（弯道投影最容易在这露馅）
      纵向残差大 → 速度剖面/加减速不一致
    残差按时间分成前/中/后三段，看它是匀速增长（系统性几何差）还是后段突然跳（事件时刻差）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .timesync import _interp, time_quality

Point = Tuple[float, float]

# 参与配准的几何字段。lead 也要一起搬，否则前后车相对关系会被破坏。
GEOM_KEYS = ("ego_x", "ego_y", "ego_yaw", "lead_x", "lead_y")

# 起点对齐用的帧数：默认前 3 帧。太少先验不稳（一帧噪声就把 yaw 带偏），
# 太多就把"起步后的真实差异"也当成位姿吞掉。
ANCHOR_FRAMES = 3

# 起点位姿差超过这些量，就不该悄悄校正，而应该报"这不是同一条场景"。
MAX_ANCHOR_YAW_DEG = 5.0
MAX_ANCHOR_SHIFT_M = 2.0

# 航向接近直线的判据：整段航向变化小于此值，横向与偏航的拟合会互相吸收。
STRAIGHT_TOTAL_YAW_DEG = 10.0


def _pts(frames: Sequence[Dict[str, Any]], prefix: str = "ego") -> List[Optional[Point]]:
    out: List[Optional[Point]] = []
    for f in frames:
        x, y = f.get(f"{prefix}_x"), f.get(f"{prefix}_y")
        out.append(None if x is None or y is None else (float(x), float(y)))
    return out


def available(frames: Sequence[Dict[str, Any]], prefix: str = "ego") -> bool:
    """只有真给了世界坐标才能配准。mock 一直有；某些引擎只回 s/v 时就报不可用，不硬凑。"""
    pts = _pts(frames, prefix)
    return sum(1 for p in pts if p is not None) >= 2


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals)


def _wrap_deg(a: float) -> float:
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def _circular_mean_deg(vals: Sequence[float]) -> float:
    s = _mean([math.sin(math.radians(v)) for v in vals])
    c = _mean([math.cos(math.radians(v)) for v in vals])
    return _wrap_deg(math.degrees(math.atan2(s, c)))


def _rot(p: Point, deg: float) -> Point:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1])


def on_common_grid(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """按时间把两边插到同一套时间点上。

    这一步不能省。B 若换了步长（0.025 vs 0.05），按帧序号配对会立刻得出几十米的假偏差——
    实测过 27 m。**时间不对齐，几何对齐毫无意义**；顺序必须是先时间、后位姿。
    """
    qa, qb = time_quality(frames_a), time_quality(frames_b)
    dt = round(max(float(qa.get("dt_median") or 0.05), float(qb.get("dt_median") or 0.05)), 6)
    t0 = max(float(frames_a[0]["t"]), float(frames_b[0]["t"]))
    t1 = min(float(frames_a[-1]["t"]), float(frames_b[-1]["t"]))

    def _grid(frames: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        t = t0
        while t <= t1 + 1e-9:
            row: Dict[str, Any] = {"t": round(t, 6)}
            for k in GEOM_KEYS:
                row[k] = _interp(frames, t, k)
            rows.append(row)
            t = round(t + dt, 6)
        return rows

    return _grid(frames_a), _grid(frames_b), dt


def estimate(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]],
             n: Optional[int] = ANCHOR_FRAMES) -> Dict[str, Any]:
    """估 B→A 的刚体位姿（yaw + 平移）。

    n 为参与估计的帧数，None 表示用全部重叠帧（即 fit 模式）。
    旋转取航向差的圆均值，平移取旋转后质心之差——两步都是闭式解，没有迭代初值问题。
    """
    if not (available(frames_a) and available(frames_b)):
        return {"available": False, "reason": "帧里没有世界坐标（ego_x/ego_y），无法配准"}
    m = min(len(frames_a), len(frames_b))
    k = m if n is None else min(n, m)
    if k < 1:
        return {"available": False, "reason": "没有重叠帧"}

    yaws = []
    pa: List[Point] = []
    pb: List[Point] = []
    for i in range(k):
        ya = frames_a[i].get("ego_yaw")
        yb = frames_b[i].get("ego_yaw")
        a_pt, b_pt = _pts([frames_a[i]])[0], _pts([frames_b[i]])[0]
        if a_pt is None or b_pt is None:
            continue
        if ya is not None and yb is not None:
            yaws.append(_wrap_deg(float(yb) - float(ya)))
        pa.append(a_pt)
        pb.append(b_pt)
    if not pa:
        return {"available": False, "reason": "没有可用的世界坐标对"}

    yaw = _circular_mean_deg(yaws) if yaws else 0.0
    # B 的帧旋转 +yaw 后会落在 A 的朝向上，再按质心差平移
    rot_b = [_rot(p, -yaw) for p in pb]
    cx_a, cy_a = _mean([p[0] for p in pa]), _mean([p[1] for p in pa])
    cx_b, cy_b = _mean([p[0] for p in rot_b]), _mean([p[1] for p in rot_b])
    tx, ty = cx_a - cx_b, cy_a - cy_b
    return {
        "available": True,
        "yaw_deg": round(yaw, 4),
        "tx": round(tx, 4),
        "ty": round(ty, 4),
        "shift_m": round(math.hypot(tx, ty), 4),
        "frames_used": len(pa),
        "mode": "fit" if n is None else "anchor",
    }


def apply(frames: Sequence[Dict[str, Any]], tr: Dict[str, Any],
          prefix: str = "ego") -> List[Dict[str, Any]]:
    """把 B 的帧摆到 A 的位姿上（只动几何字段，不动 s / v / gap 这些量）。"""
    if not tr.get("available"):
        return [dict(f) for f in frames]
    yaw, tx, ty = tr["yaw_deg"], tr["tx"], tr["ty"]
    out = []
    for f in frames:
        g = dict(f)
        for p in (prefix, "lead"):
            x, y = g.get(f"{p}_x"), g.get(f"{p}_y")
            if x is None or y is None:
                continue
            rx, ry = _rot((float(x), float(y)), -yaw)
            g[f"{p}_x"] = round(rx + tx, 4)
            g[f"{p}_y"] = round(ry + ty, 4)
        if g.get(f"{prefix}_yaw") is not None:
            g[f"{prefix}_yaw"] = round(_wrap_deg(float(g[f"{prefix}_yaw"]) + yaw), 4)
        out.append(g)
    return out


def residual(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]],
             prefix: str = "ego") -> Dict[str, Any]:
    """逐帧几何残差，并分解成纵向/横向（以 A 当时的航向为基准）。

    纵向为负表示 B 落后（车没跟上），横向为正表示 B 偏左。
    """
    pa, pb = _pts(frames_a, prefix), _pts(frames_b, prefix)
    lon: List[float] = []
    lat: List[float] = []
    for i in range(min(len(pa), len(pb))):
        a, b = pa[i], pb[i]
        if a is None or b is None:
            continue
        yaw = frames_a[i].get(f"{prefix}_yaw")
        yaw = 0.0 if yaw is None else float(yaw)
        r = math.radians(yaw)
        dx, dy = b[0] - a[0], b[1] - a[1]
        lon.append(dx * math.cos(r) + dy * math.sin(r))
        lat.append(-dx * math.sin(r) + dy * math.cos(r))
    if not lon:
        return {"available": False}
    dist = [math.hypot(l, t) for l, t in zip(lon, lat)]
    n = len(dist)

    def _seg(vals: List[float]) -> Dict[str, float]:
        return {
            "mean": round(_mean(vals), 4),
            "abs_mean": round(_mean([abs(v) for v in vals]), 4),
            "max_abs": round(max(abs(v) for v in vals), 4),
        }

    thirds = {}
    for name, lo, hi in (("early", 0, n // 3), ("mid", n // 3, 2 * n // 3), ("late", 2 * n // 3, n)):
        if hi > lo:
            d = dist[lo:hi]
            thirds[name] = round(math.sqrt(sum(v * v for v in d) / len(d)), 4)

    return {
        "available": True,
        "n": n,
        "rmse": round(math.sqrt(sum(v * v for v in dist) / n), 4),
        "p95": round(sorted(dist)[min(n - 1, int(0.95 * n))], 4),
        "max": round(max(dist), 4),
        "longitudinal": _seg(lon),
        "lateral": _seg(lat),
        "by_third": thirds,
    }


def total_yaw_change(frames: Sequence[Dict[str, Any]], prefix: str = "ego") -> float:
    yaws = [f.get(f"{prefix}_yaw") for f in frames if f.get(f"{prefix}_yaw") is not None]
    if len(yaws) < 2:
        return 0.0
    return round(max(float(y) for y in yaws) - min(float(y) for y in yaws), 2)


def register_pair(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]],
                  anchor_frames: int = ANCHOR_FRAMES,
                  prefix: str = "ego") -> Dict[str, Any]:
    """一次完整的配准：起点对齐 → 残差；全程最佳对齐 → 残差；两者差距即"位姿解释力"。"""
    if not (available(frames_a) and available(frames_b)):
        return {"available": False, "reason": "帧里没有世界坐标（ego_x/ego_y），无法配准"}
    ga, gb, grid_dt = on_common_grid(frames_a, frames_b)
    if len(ga) < 3:
        return {"available": False, "reason": "时间轴没有足够重叠"}
    frames_a, frames_b = ga, gb

    ta = estimate(frames_a, frames_b, n=anchor_frames)
    if not ta.get("available"):
        return {"available": False, "reason": ta.get("reason", "不可用")}

    tf = estimate(frames_a, frames_b, n=None)
    b_anchor = apply(frames_b, ta, prefix)
    b_fit = apply(frames_b, tf, prefix)
    r_anchor = residual(frames_a, b_anchor, prefix)
    r_fit = residual(frames_a, b_fit, prefix)

    pose_share = None
    if r_anchor.get("rmse") and r_fit.get("rmse") is not None and r_anchor["rmse"] > 0:
        pose_share = round(max(0.0, 1.0 - r_fit["rmse"] / r_anchor["rmse"]), 4)

    notes: List[str] = []   # 需要查的（起点差过大、残差后段跳变）
    caveats: List[str] = []  # 方法层面要知道的（不可辨识、只处理刚体）
    if abs(ta["yaw_deg"]) > MAX_ANCHOR_YAW_DEG or ta["shift_m"] > MAX_ANCHOR_SHIFT_M:
        notes.append(f"起点位姿差过大（{ta['yaw_deg']:.1f}° / {ta['shift_m']:.2f} m），"
                     f"两套实现可能没在跑同一条场景，先查出生点再谈模型差异")
    yaw_span = total_yaw_change(frames_a, prefix)
    if yaw_span < STRAIGHT_TOTAL_YAW_DEG and abs(ta["yaw_deg"]) > 0.5:
        caveats.append(f"近直线路段（航向变化 {yaw_span:.1f}°）：横向平移与偏航在几何上互相吸收，"
                       f"本结果的偏航完全由帧内姿态（ego_yaw）支撑；若目标引擎不输出姿态，这里就不可辨识")
    if r_anchor.get("by_third"):
        th = r_anchor["by_third"]
        if th.get("late") and th.get("early") is not None and th["late"] > max(0.2, 3 * max(th["early"], 1e-6)):
            notes.append("残差后段明显放大：像事件时刻或控制律差异，不是坐标系问题")

    return {
        "available": True,
        "anchor": ta,
        "fit": tf,
        "resid_anchor": r_anchor,
        "resid_fit": r_fit,
        "pose_share": pose_share,
        "yaw_span_deg": yaw_span,
        "grid_dt": grid_dt,
        "notes": notes,
        "caveats": caveats,
    }


def summarize(reports: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """把多个场景的配准结果汇总。汇总只看 anchor 残差——fit 只属于单条诊断。"""
    ok = [r for r in reports if r.get("available")]
    if not ok:
        return {"available": False, "count": 0}
    rm = [r["resid_anchor"]["rmse"] for r in ok]
    lat = [r["resid_anchor"]["lateral"]["abs_mean"] for r in ok]
    lon = [r["resid_anchor"]["longitudinal"]["abs_mean"] for r in ok]
    shares = [r["pose_share"] for r in ok if r.get("pose_share") is not None]
    return {
        "available": True,
        "count": len(ok),
        "rmse_median": round(sorted(rm)[len(rm) // 2], 4),
        "rmse_max": round(max(rm), 4),
        "lateral_median": round(sorted(lat)[len(lat) // 2], 4),
        "longitudinal_median": round(sorted(lon)[len(lon) // 2], 4),
        "pose_share_median": round(sorted(shares)[len(shares) // 2], 4) if shares else None,
        "flagged": [r.get("scenario_id") for r in ok if r.get("notes")],
        "caveated": [r.get("scenario_id") for r in ok if r.get("caveats")],
    }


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
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}.warn{color:var(--warn);font-weight:600}
.note{color:var(--muted);font-size:12.5px;margin-top:8px}
.box{border:1px solid var(--line);border-left:3px solid var(--warn);border-radius:8px;
 padding:14px 16px;margin-top:18px;font-size:13.5px;background:#fffbeb}
"""


def _esc(x: Any) -> str:
    import html as _h
    return _h.escape(str(x if x is not None else "—"))


def render_html(reports: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    s = summarize(reports)
    if not s.get("available"):
        body = "<h2>不可用</h2><p>所选实现没有输出世界坐标（ego_x/ego_y），无法做几何配准。</p>"
    else:
        rows = []
        for r in reports:
            if not r.get("available"):
                continue
            a, ra, rf = r["anchor"], r["resid_anchor"], r["resid_fit"]
            flag = "<span class='warn'>需查</span>" if r.get("notes") else "<span class='ok'>正常</span>"
            rows.append(
                f"<tr><td>{_esc(r.get('scenario_id'))}</td>"
                f"<td class='num'>{a['yaw_deg']:+.2f}°</td>"
                f"<td class='num'>{a['shift_m']:.2f} m</td>"
                f"<td class='num'>{ra['rmse']:.3f}</td>"
                f"<td class='num'>{ra['lateral']['abs_mean']:.3f}</td>"
                f"<td class='num'>{ra['longitudinal']['abs_mean']:.3f}</td>"
                f"<td class='num'>{rf['rmse']:.3f}</td>"
                f"<td class='num'>{'—' if r.get('pose_share') is None else format(r['pose_share'], '.0%')}</td>"
                f"<td>{flag}</td></tr>")
        notes = []
        for r in reports:
            for n in r.get("notes") or []:
                notes.append(f"<li><b>{_esc(r.get('scenario_id'))}</b>：{_esc(n)}</li>")
        caveats = []
        for r in reports:
            for n in r.get("caveats") or []:
                caveats.append(f"<li><b>{_esc(r.get('scenario_id'))}</b>：{_esc(n)}</li>")
        body = f"""
<div class="kpis">
  <div class="kpi"><div class="n">{s['rmse_median']:.3f} m</div><div class="l">起点对齐后残差中位</div></div>
  <div class="kpi"><div class="n">{s['rmse_max']:.3f} m</div><div class="l">最差场景</div></div>
  <div class="kpi"><div class="n">{s['lateral_median']:.3f} m</div><div class="l">横向残差中位</div></div>
  <div class="kpi"><div class="n">{s['longitudinal_median']:.3f} m</div><div class="l">纵向残差中位</div></div>
  <div class="kpi"><div class="n">{'—' if s['pose_share_median'] is None else format(s['pose_share_median'], '.0%')}</div>
    <div class="l">位姿解释力（仅供诊断）</div></div>
</div>
<h2>一、逐场景</h2>
<table><thead><tr><th>场景</th><th>起点航向差</th><th>起点平移</th>
<th>残差 RMSE</th><th>横向</th><th>纵向</th><th>全程拟合残差</th><th>位姿解释力</th><th>判定</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="note">残差列全部是<b>起点对齐</b>后的结果——判据只看这一列。全程拟合残差与“位姿解释力”只是诊断：
允许全程拟合当结论，等于允许它把真实的模型漂移吸收成“坐标系有点歪”。</p>
{('<div class="box"><b>需要查的几条</b><ul>' + ''.join(notes) + '</ul></div>') if notes else ''}
<h2>二、怎么读这张表</h2>
<p><b>横向残差大</b>：转向/曲率/横向控制不一致，弯道投影最容易在这里露馅。<br>
<b>纵向残差大</b>：速度剖面或加减速不一致，与横向无关。<br>
<b>残差随时间是匀速长还是后段跳</b>：匀速长多半是系统性几何差（曲率、轴距、转向比）；
后段突然放大，像事件时刻不同（谁先看到前车、谁先踩刹车）。</p>
{('<h2>三、方法提示</h2><ul class="note">' + ''.join(caveats) + '</ul>') if caveats else ''}
"""
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>轨迹配准</title><style>{_CSS}</style></head><body>
<h1>轨迹配准 · 两位姿对齐</h1>
<p class="sub">工具版本 {_esc(meta.get('version'))} · 场景 {len(reports)} 个 ·
起点对齐取前 {meta.get('anchor_frames')} 帧 · A = {_esc(meta.get('a'))} · B = {_esc(meta.get('b'))}</p>
{body}
<p class="note">这一步解决的是“同一条场景，出生位姿差了半米”被读成“模型差半米”。
它不解决地图原点不同——那属于场景标定，必须在场景库里钉死，不能靠拟合猜。</p>
</body></html>"""
