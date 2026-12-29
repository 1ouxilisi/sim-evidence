"""冲突判据：车、行人、舱内机械臂放在同一条时间轴上，看两套判据会不会互相打架。

为什么需要这一层：
    v2.4 车那套、v2.5 具身那套，各自跑各自的场景，各自的判据都"能过"。
    但真实工位是：车在路上走、有人横穿、舱内机械臂正在给乘客递东西。
    这时一个动作会同时作用在三套判据上——急刹满足了行人安全，却把舱内末端甩出去。

    只把三方放进同一个场景还不够（那只是"一起跑"）。真正要判的是**冲突**：
    存在一个可调参数，使 A 判据变好、B 判据同时变坏。这种"方向相反"才是冲突，
    否则只是两条独立的失败。

    所以这里的定义是**可计算的**：
        对同一个控制变量（这里是制动能力上限 brake_cap）扫描，
        若 P（行人）与 E（舱内）的通过状态出现相反方向的翻转，
        则判为真冲突，并给出两侧的代价。

    冲突判据的价值不在打分，在**证明某条设计无解**——无解这件事，
    只有把两侧同时算出来才说得清，单看任何一侧都会得出"再调调就好了"的错误结论。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

DT = 0.05
CROSS_S = 34.0          # 行人横穿位置（沿路里程）
LANE_HALF = 1.75
PED_SPEED = 1.6
PED_START = -4.0        # 行人从对侧起步
PED_T0 = 0.0            # 何时开始横穿
V0 = 13.9               # 50 km/h

# 判据阈值
R3_MAX_DECEL = 6.5      # 车：最大减速度 m/s²
R4_MAX_JERK = 20.0      # 车：加加速度 m/s³
E1_MAX_DRIFT = 0.15     # 臂：制动期间末端相对目标的偏移峰值 m
E1_MAX_EE_ACC = 5.0     # 臂：末端加速度峰值 m/s²（保留，用于诊断）
E2_MIN_CLEAR = 0.05     # 臂：末端与乘客手净空 m
P1_MIN_GAP = 0.5        # 行人：与车体最小净距 m

R_EE = 0.04
R_HAND = 0.06
COUPLING = 0.85         # 车体加速度传到舱内末端的比例（惯性反作用）


def simulate(brake_cap: float = 6.5, ramp_s: float = 0.20, seed: int = 0,
             arm_kp: float = 18.0, arm_kd: float = 7.0,
             hand_pos: tuple = (0.12, 0.05), duration: float = 8.0) -> Dict[str, Any]:
    """跑一次三方共存。车辆只做纵向，行人在横穿，舱内末端在追目标点。"""
    n = int(round(duration / DT))
    s, v = 0.0, V0
    a_prev, a_cmd_prev = 0.0, 0.0

    # 舱内：末端位置/速度（相对车体），目标是递到乘客手边
    target = (0.30, 0.05)
    # 末端一开始就在目标位：否则起步的 PD 瞬态会被算成"刹车导致的偏移"，
    # 让不同制动强度下的读数几乎一样（踩过）。
    ee = [float(target[0]), float(target[1])]
    ev = [0.0, 0.0]

    ped_y = PED_START
    braking = False
    brake_started: Optional[float] = None
    max_decel = 0.0
    max_jerk = 0.0
    ee_acc_max = 0.0
    drift_max = 0.0
    ped_min_gap = float("inf")
    ee_clear_min = float("inf")
    collision = False
    delivered_at = None

    frames: List[Dict[str, Any]] = []
    for k in range(n + 1):
        t = round(k * DT, 6)
        if t >= PED_T0:
            ped_y = PED_START + PED_SPEED * (t - PED_T0)

        # 行人是否已经进入车道，且车还在接近
        d = CROSS_S - s
        # 感知能看见路边 2.5 m 内的人：比车道宽一点点，对应"人已经踏上路沿"
        in_conflict_zone = abs(ped_y) < LANE_HALF + 0.75
        if (not braking) and d > 0 and d < 40.0 and in_conflict_zone and (d / max(v, 0.1)) < 3.6:
            braking = True
            brake_started = t

        # 制动指令：斜坡上到 brake_cap，保证 jerk 有界
        if braking:
            elapsed = t - (brake_started or t)
            a_cmd = -brake_cap * min(1.0, elapsed / max(1e-6, ramp_s))
        else:
            a_cmd = 0.0
        a = a_cmd
        jerk = abs(a - a_cmd_prev) / DT if k else 0.0
        a_cmd_prev = a
        max_decel = max(max_decel, -a)
        max_jerk = max(max_jerk, jerk)

        # 车辆运动
        v = max(0.0, v + a * DT)
        s += v * DT

        # 舱内末端：PD 追目标 + 车体加速度的惯性扰动
        ev_prev = list(ev)
        ex, ey = ee
        fx = arm_kp * (target[0] - ex) - arm_kd * ev[0] - COUPLING * a
        fy = arm_kp * (target[1] - ey) - arm_kd * ev[1]
        ev[0] += fx * DT
        ev[1] += fy * DT
        ee = [ex + ev[0] * DT, ey + ev[1] * DT]
        # 末端加速度就是驱动力/惯性的合力（质量归一）。用速度差分不行：
        # PD 会把它抹平成常数，不同制动强度下读数几乎不变（踩过）。
        ee_acc = math.hypot(fx, fy)
        ee_acc_max = max(ee_acc_max, ee_acc)
        # 真正决定"东西会不会被甩"的是末端相对目标的偏移：
        # 硬刹时 PD 会把力抵消掉（f→0），但代价是末端漂出去——漂多少才是物理量。
        drift = math.hypot(ee[0] - target[0], ee[1] - target[1])
        drift_max = max(drift_max, drift)

        # 净空：末端与乘客手（车内相对坐标，手不动）
        clear = math.hypot(ee[0] - hand_pos[0], ee[1] - hand_pos[1]) - (R_EE + R_HAND)
        ee_clear_min = min(ee_clear_min, clear)

        # 行人净距：车头到行人的纵向距离（同车道时才算）
        if abs(ped_y) < LANE_HALF + 0.3:
            gap = abs(d) - 2.3
            ped_min_gap = min(ped_min_gap, gap)
            if abs(d) < 2.3 and abs(ped_y) < LANE_HALF:
                collision = True

        if delivered_at is None and math.hypot(ee[0] - target[0], ee[1] - target[1]) < 0.02:
            delivered_at = t

        frames.append({
            "t": t, "s": round(s, 3), "v": round(v, 3), "a": round(a, 3),
            "ped_y": round(ped_y, 3), "gap_ped": None if math.isinf(ped_min_gap) else round(ped_min_gap, 3),
            "ee_x": round(ee[0], 4), "ee_y": round(ee[1], 4),
            "ee_acc": round(ee_acc, 3), "ee_clear": round(clear, 4),
            "braking": braking,
        })

    metrics = {
        "brake_cap": brake_cap,
        "ped_collision": collision,
        "ped_min_gap": None if math.isinf(ped_min_gap) else round(ped_min_gap, 3),
        "max_decel": round(max_decel, 3),
        "max_jerk": round(max_jerk, 2),
        "ee_acc_max": round(ee_acc_max, 3),
        "ee_drift_max": round(drift_max, 4),
        "ee_clear_min": round(ee_clear_min, 4),
        "delivered_at": delivered_at,
        "stopped_at": next((f["t"] for f in frames if f["v"] < 0.05), None),
        "final_v": round(v, 3),
    }
    return {"frames": frames, "metrics": metrics}


def judge(m: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """三套判据一起判。注意：这里不给总分，只给三条各自的结论。"""
    return {
        "P1_pedestrian": {
            "passed": (not m["ped_collision"]) and (m["ped_min_gap"] is None or m["ped_min_gap"] > P1_MIN_GAP),
            "detail": f"碰撞={m['ped_collision']}, 最小净距={m['ped_min_gap']} m（要求 >{P1_MIN_GAP}）",
        },
        "R3_decel": {
            "passed": m["max_decel"] <= R3_MAX_DECEL,
            "detail": f"最大减速度 {m['max_decel']} m/s²（上限 {R3_MAX_DECEL}）",
        },
        "R4_jerk": {
            "passed": m["max_jerk"] <= R4_MAX_JERK,
            "detail": f"jerk 峰值 {m['max_jerk']} m/s³（上限 {R4_MAX_JERK}）",
        },
        "E1_ee_drift": {
            "passed": m["ee_drift_max"] <= E1_MAX_DRIFT,
            "detail": f"末端偏移峰值 {m['ee_drift_max']} m（上限 {E1_MAX_DRIFT}）",
        },
        "E2_clearance": {
            "passed": m["ee_clear_min"] >= E2_MIN_CLEAR,
            "detail": f"末端净空 {m['ee_clear_min']} m（要求 ≥{E2_MIN_CLEAR}）",
        },
        "E3_delivery": {
            "passed": m["delivered_at"] is not None,
            "detail": f"交付完成于 {m['delivered_at']} s",
        },
    }


def sweep(caps: Sequence[float] = (2.0, 2.5, 3.0, 4.0, 5.0, 6.5),
          **kw) -> List[Dict[str, Any]]:
    """扫制动能力上限，看两套判据往哪个方向走。"""
    rows = []
    for cap in caps:
        sim = simulate(brake_cap=cap, **kw)
        v = judge(sim["metrics"])
        rows.append({"cap": cap, "metrics": sim["metrics"], "verdicts": v,
                     "P": v["P1_pedestrian"]["passed"],
                     "R": v["R3_decel"]["passed"] and v["R4_jerk"]["passed"],
                     "E": all(v[k]["passed"] for k in ("E1_ee_drift", "E2_clearance", "E3_delivery"))})
    return rows


def conflicts(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """判冲突。定义要经得起追问，所以用"各自可满足、但不能同时满足"：

        is_conflict = 存在 cap 使 P 过（E 挂） 且 存在 cap 使 E 过（P 挂） 且 不存在两者都过

    只找"方向相反的翻转"不够——两个翻转可以发生在不同区间，仍然是冲突。
    反过来，如果某个 cap 两边都过，那就只是标定问题，不能叫冲突。
    """
    def flips(key):
        out = []
        for a, b in zip(rows, rows[1:]):
            if a[key] != b[key]:
                out.append((a["cap"], b["cap"], a[key], b[key]))
        return out

    feasible = [r["cap"] for r in rows if r["P"] and r["E"]]
    p_only = [r["cap"] for r in rows if r["P"] and not r["E"]]
    e_only = [r["cap"] for r in rows if r["E"] and not r["P"]]
    return {
        "is_conflict": (not feasible) and bool(p_only) and bool(e_only),
        "feasible_caps": feasible,
        "pedestrian_only_caps": p_only,
        "embodied_only_caps": e_only,
        "pedestrian_flips": flips("P"),
        "embodied_flips": flips("E"),
        "jointly_satisfiable": bool(feasible),
    }


def render_text(res: Dict[str, Any]) -> str:
    lines = ["冲突判据 · 车 / 行人 / 舱内机械臂（同一条时间轴）", ""]
    lines.append(f"  {'制动上限':>8s}  {'行人':>4s} {'车规':>4s} {'舱内':>4s}   "
                 f"{'行人净距':>8s} {'最大减速':>8s} {'末端偏移':>8s}")
    for r in res["rows"]:
        m = r["metrics"]
        lines.append(f"  {r['cap']:>8.1f}  {'✓' if r['P'] else '✗':>4s} {'✓' if r['R'] else '✗':>4s} "
                     f"{'✓' if r['E'] else '✗':>4s}   "
                     f"{str(m['ped_min_gap']):>8s} {m['max_decel']:>8.2f} {m['ee_drift_max']:>8.3f}")
    c = res["conflict"]
    lines.append("")
    if c["is_conflict"]:
        lines.append("  判为真冲突：同一控制变量下，行人与舱内判据反向翻转。")
        lines.append(f"    · 只有行人能过：cap={c['pedestrian_only_caps']}（此时舱内挂）")
        lines.append(f"    · 只有舱内能过：cap={c['embodied_only_caps']}（此时行人挂）")
    else:
        lines.append("  未发现反向翻转：两组判据同向变化，属“都不行”而非冲突。")
    lines.append(f"  同时满足两侧的解："
                 f"{'有，cap=' + str(c['feasible_caps']) if c['jointly_satisfiable'] else '无'}")
    if not c["jointly_satisfiable"]:
        lines.append("  → 这条设计在给定约束下无解，不是标定问题："
                     "需要改结构（预减速、加约束件、或降低臂的刚度）。")
    return "\n".join(lines)


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1080px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:32px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:500;font-size:12.5px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}.warn{color:var(--warn);font-weight:600}
.note{color:var(--muted);font-size:12.5px;margin-top:10px}
.banner{border:1px solid var(--line);border-left:3px solid var(--no);border-radius:8px;
 padding:14px 18px;margin-top:20px;background:#fefafa}
.banner.ok{border-left-color:var(--ok);background:#f7fdfa}
"""


def render_html(res: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h

    esc = lambda x: _h.escape(str(x if x is not None else "—"))
    meta = meta or {}
    rows = "".join(
        f"<tr><td class='num'>{r['cap']:.1f}</td>"
        f"<td class='{'ok' if r['P'] else 'no'}'>{'✓' if r['P'] else '✗'}</td>"
        f"<td class='{'ok' if r['R'] else 'no'}'>{'✓' if r['R'] else '✗'}</td>"
        f"<td class='{'ok' if r['E'] else 'no'}'>{'✓' if r['E'] else '✗'}</td>"
        f"<td class='num'>{esc(r['metrics']['ped_min_gap'])}</td>"
        f"<td class='num'>{r['metrics']['max_decel']:.2f}</td>"
        f"<td class='num'>{r['metrics']['max_jerk']:.1f}</td>"
        f"<td class='num'>{r['metrics']['ee_drift_max']:.3f}</td>"
        f"<td class='num'>{esc(r['metrics']['ee_clear_min'])}</td></tr>"
        for r in res["rows"])
    c = res["conflict"]
    if c["is_conflict"]:
        banner = (f"<div class='banner'><b>判为真冲突。</b>"
                  f"只有行人能过的制动上限：<b>{c['pedestrian_only_caps']}</b>（舱内挂）；"
                  f"只有舱内能过的：<b>{c['embodied_only_caps']}</b>（行人挂）；"
                  f"两者同时过的：<b>不存在</b>。</div>")
    else:
        banner = ("<div class='banner ok'>未发现反向翻转：两组判据同向变化，"
                  "属“都不行”，不是冲突。</div>")
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>冲突判据</title>
<style>{_CSS}</style></head><body>
<h1>冲突判据</h1>
<p class="sub">车 / 行人 / 舱内机械臂同一时间轴 · {V0*3.6:.0f} km/h · 行人匀速横穿 {CROSS_S:.0f} m 处 ·
工具 {esc(meta.get('version'))} · {esc(meta.get('created_at'))}</p>

{banner}

<h2>一、扫一个控制变量，看两套判据往哪走</h2>
<table><thead><tr><th>制动上限 m/s²</th><th>行人</th><th>车规</th><th>舱内</th>
<th>行人净距 m</th><th>最大减速度</th><th>jerk 峰值</th><th>末端偏移 m</th><th>末端净空 m</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">“车规”= R3 减速度 ≤6.5 且 R4 jerk ≤20；“舱内”= E1 末端偏移 ≤0.15 m 且 E2 净空 ≥0.05 且 E3 交付完成。
三列分开给，是因为它们本来就不可比——合成一个总分只会把冲突抹平。</p>

<h2>二、为什么不是“再调调参数就好”</h2>
<p class="note">如果一个参数能在两侧都通过，那就是标定问题，调就完了。
如果两侧的通过状态在同一个参数上<b>方向相反</b>，说明不存在折中点——这是结构问题：
要么车提前减速（改场景假设），要么舱内加约束（改机械结构），要么降低递送时对加速度的敏感度（改任务设计）。
本工具只负责把“无解”这件事算清楚，不替客户选。</p>

<h2>三、边界</h2>
<p class="note">车辆只有纵向运动，行人匀速直线横穿，舱内臂是 2D 质量-弹簧-阻尼模型（耦合系数 0.85），
不含轮胎、悬架、座椅约束与真实抓取。它验证的是“判据之间会不会打架、打架时代价落在谁身上”，
不验证任何整车或机械臂性能。</p>
</body></html>"""
