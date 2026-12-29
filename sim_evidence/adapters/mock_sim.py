"""内置运动学仿真器（Mock Adapter）。

用途有两个：
1. 让整条证据链在没有 CARLA、没有 GPU、没有车厂环境的机器上就能跑通；
2. 作为对照基线：接真引擎之后，先用它对齐"同样的用例、同样的判定"是否一致。

模型：纵向 IDM（Intelligent Driver Model）+ 简化横向切入 + 恒定曲率几何。

动力学本身仍是一维的（沿路里程 s），因为跟车、制动这些判据本来就定义在
沿路方向上；几何上是三维的：按 road.curvature 积分出航向与世界坐标，所以
弯道场景能画出真实路径，也能和 CARLA 的路线投影对齐。

所有输出都是纯确定性计算，同参数同种子必然得到同轨迹——这是可复算性的基础。
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List

from .. import perception as percept
from ..models import Case, Scenario

LANE_WIDTH = 3.5


# 车道判据的进入/退出阈值：进入沿用 1.8 m（与旧结论可比），退出放宽到 2.2 m 形成滞回。
IN_LANE_ENTER_M = 1.8
IN_LANE_EXIT_M = 2.2


def in_lane_band(prev: bool, lateral_m: float) -> bool:
    """带滞回的车道归属判断：横向距离在 1.8/2.2 之间时保持上一状态。

    单点阈值在噪声下会逐帧翻转，IDM 于是在"有前车/没前车"之间跳，
    加速度出现 bang-bang。滞回是这类离散判据的标准做法。
    """
    if prev:
        return lateral_m <= IN_LANE_EXIT_M
    return lateral_m < IN_LANE_ENTER_M


def _hist_at(hist: List[Dict[str, float]], tt: float) -> Dict[str, float]:
    """取 t = tt 时刻的历史状态，帧间线性插值；越界则取端点。"""
    if tt <= hist[0]["t"]:
        return hist[0]
    if tt >= hist[-1]["t"]:
        return hist[-1]
    for i in range(len(hist) - 1, 0, -1):
        a, b = hist[i - 1], hist[i]
        if a["t"] <= tt <= b["t"]:
            span = b["t"] - a["t"]
            k = 0.0 if span <= 0 else (tt - a["t"]) / span
            return {"t": tt,
                    "s": a["s"] + (b["s"] - a["s"]) * k,
                    "v": a["v"] + (b["v"] - a["v"]) * k,
                    "off": a["off"] + (b["off"] - a["off"]) * k}
    return hist[-1]


def _idm(v: float, v_des: float, gap: float, dv: float, a_max: float, b: float, t_gap: float, s0: float) -> float:
    """IDM 加速度。gap 为净车距（米），dv 为自车相对前车速度差（正数表示自车更快）。"""
    if gap <= 0.05:
        return -9.0  # 已接触，全力制动
    s_star = s0 + max(0.0, v * t_gap + v * dv / (2.0 * math.sqrt(a_max * b)))
    free = 1.0 - (v / max(v_des, 0.1)) ** 4
    interact = (s_star / gap) ** 2
    return a_max * (free - interact)


def run(scenario: Scenario, case: Case) -> Dict[str, Any]:
    p = case.params
    dt = scenario.dt
    steps = int(round(scenario.duration / dt))

    ego = scenario.ego or {}
    v_des = float(p.get("ego_speed_ratio", 1.0)) * float(ego.get("desired_speed", 22.0))
    t_gap = float(ego.get("time_gap", 1.4))
    s0 = float(ego.get("min_gap", 1.8))
    a_max = float(ego.get("a_max", 2.8))
    # 路面附着：用例参数优先；用例未采样该维度时，必须回落到场景声明值，
    # 不能回落到硬编码 0.8。否则"按标准锁参数"跑出来的路面条件与场景文件不符，
    # 证据链上写的 0.85 与实际跑的 0.8 是两回事（docs/63）。
    friction = float(
        p["friction"]
        if p.get("friction") is not None
        else (scenario.weather or {}).get("friction", 0.8)
    )
    b = float(ego.get("b_comfort", 3.0))
    max_decel = 8.5 * (friction / 0.8)

    lead = next((a for a in scenario.actors if a.role in ("lead", "cutin")), None)
    ego_s = float(ego.get("s0", 0.0))
    # 恒定曲率几何：k 为曲率(1/m)，沿路每前进 ds，航向变化 k*ds
    curvature = float((scenario.road or {}).get("curvature", 0.0) or 0.0)
    ego_x, ego_y, ego_yaw = 0.0, 0.0, 0.0
    lead_lane = float(lead.lane) * LANE_WIDTH if lead else 0.0
    ego_v = float(ego.get("v0", v_des))
    lead_s = float(lead.s0) if lead else 1e6
    lead_v = float(lead.v0) if lead else 0.0
    lead_len = float(lead.length) if lead else 0.0
    offset = abs(float(lead.lane) * LANE_WIDTH) if lead else 1e6
    decel_at = lead.decel_at if lead else None
    decel = float(p.get("lead_decel", lead.decel if lead else 0.0))
    # 切入时刻由用例参数决定；场景里的 lane_change_at 只作为缺省值。
    # 少了这一句，cutin_time 就是个"生成了但没人用"的假参数，覆盖度注水。
    cutin_at = float(p["cutin_time"]) if (lead and "cutin_time" in p and p["cutin_time"] is not None) else (lead.lane_change_at if lead else None)
    # 时长与时刻一样必须可被用例参数覆盖，否则"三档切入点"只改了时刻、没改
    # 横移快慢，扫出来的差异有一部分来自参数本身没生效。
    cutin_dur = (float(p["cutin_duration"]) if (p.get("cutin_duration") is not None)
                 else (float(lead.lane_change_duration) if lead else 1.0))
    cutin_dur = max(cutin_dur, 0.1)
    # 时延必须是"秒"，不能先取整成帧数：round(0.35/0.05)=7→0.40 s，round(0.35/0.025)=14→0.35 s，
    # 同一物理时延在两套步长下差 25 ms，被感知放大后就是"谁先刹一脚"的差别（见 docs/16）。
    delay_s = float(p.get("sensor_delay", 0.0))
    # 感知能力包络（可关）。关掉时等价于真值感知，用于归因反事实对照。
    profile = None if p.get("perception_off") else percept.SensorProfile.from_dict(scenario.perception)
    visibility = (scenario.weather or {}).get("visibility_m")
    if profile is not None and profile.latency_s > 0:
        delay_s = float(p.get("sensor_delay", 0.0)) + profile.latency_s
    # 种子只跟"用例+种子"有关，不含重复执行的第几次：
    # mock 是确定性引擎，三次重复必须一模一样；按次随机化会把"引擎确定性"这个前提弄丢，
    # 也会让 verify 复算对不上（重放时没有 ~N 后缀）。抖动只该在 CARLA 上出现。
    rng = random.Random(f"{str(case.case_id).split('~')[0]}:{case.seed}")
    # 车道判据用滞回，不用单点阈值：
    # 横向位置带噪声、又正好在阈值附近时，单点判据会让"在不在本车道"逐帧翻转，
    # IDM 在"有前车/没前车"之间跳，加速度出现 bang-bang——跨实现对比里那 1 m/s 的
    # 速度毛刺就是这么来的（见 docs/16）。进入仍用 1.8 m（保持与旧结论可比），退出放宽到 2.2 m。
    sense_in_lane = False
    truth_in_lane = False
    prev_off_meas = 1e6  # 上一帧感知到的横向距离，用于帧内穿越时刻求解
    detected_frames = 0
    in_envelope_frames = 0

    frames: List[Dict[str, Any]] = []
    hist: List[Dict[str, float]] = []
    min_gap = float("inf")
    ttc_min = float("inf")
    max_decel_seen = 0.0
    max_jerk = 0.0
    a_filt = 0.0
    tau = 0.15  # 一阶低通时间常数，判定用滤波后的加速度，避免离散步长带来的假 jerk
    jerk_win = max(1, int(round(0.5 / dt)))  # jerk 用 0.5s 滑窗差分，抑制单帧毛刺
    a_hist = []
    collision_at = None
    t_first_low_ttc = None
    max_speed_seen = 0.0
    stop_run = 0.0
    max_stop_dur = 0.0

    for k in range(steps):
        t = round(k * dt, 6)

        # ---- 前车运动 ----
        if decel_at is not None and t >= decel_at:
            lead_v = max(0.0, lead_v - decel * dt)
        lead_s += lead_v * dt
        if cutin_at is not None and t >= cutin_at:
            prog = min(1.0, (t - cutin_at) / max(cutin_dur, 0.1))
            offset = abs(float(lead.lane) * LANE_WIDTH) * (1.0 - prog)

        # ---- 自车感知（带传感器延迟）----
        hist.append({"t": t, "s": lead_s, "v": lead_v, "off": offset})
        # 按时延秒数回看，并在相邻两帧之间插值：时延不再被步长量化
        seen = _hist_at(hist, t - delay_s)  # 时延之后的真实状态，之后再过探测与噪声
        dist = seen["s"] - lead_len - ego_s
        off_meas = seen["off"]
        if profile is not None:
            # 噪声必须按"时间槽"抽，不能按帧抽：否则步长减半就等于换了一组随机数，
            # 跨实现对比会比出"感知能力不同"，其实是采样频率不同（见 docs/15）。
            slot_rng = random.Random(f"{str(case.case_id).split('~')[0]}:{case.seed}:{int(round(t / 0.1))}")
            if percept.can_see(profile, max(dist, 0.0), seen["off"], visibility):
                in_envelope_frames += 1
            if percept.detect(profile, max(dist, 0.0), seen["off"], visibility, slot_rng):
                detected_frames += 1
                dist = percept.measure(dist, profile, slot_rng)
                off_meas = percept.measure(seen["off"], profile, slot_rng)
            else:
                # 没探到就当这条路是空的：这正是低能见度下追尾的成因，
                # 用真值算判定、用"看不见"算控制，两者分开才叫可信度。
                off_meas = 1e6
        # 车道归属：滞回 + 帧内事件定位。
        # 只做滞回的话，"归属在哪一帧翻转"仍受步长支配：横向以 2.7 m/s 穿过 1.8 m，
        # dt 0.05 落在第 73 帧、0.025 落在第 146 帧，物理时刻差 20 ms，制动起点跟着差 20 ms，
        # 最后变成 1 m 级的车距差（docs/16 第四节）。这里解出帧内穿越比例 f，
        # 把这一步的加速度按 f 分成"穿越前/穿越后"两段加权，翻转时刻不再由帧边界决定。
        prev_in_lane = sense_in_lane
        sense_in_lane = in_lane_band(sense_in_lane, off_meas)
        enter_frac = exit_frac = 0.0
        if sense_in_lane and not prev_in_lane:
            denom = prev_off_meas - off_meas
            if denom > 1e-9:
                enter_frac = min(1.0, max(0.0, (prev_off_meas - IN_LANE_ENTER_M) / denom))
        elif prev_in_lane and not sense_in_lane:
            denom = off_meas - prev_off_meas
            if denom > 1e-9:
                exit_frac = min(1.0, max(0.0, (IN_LANE_EXIT_M - prev_off_meas) / denom))
        prev_off_meas = off_meas

        gap = dist if sense_in_lane else float("inf")
        a_free = a_max * (1 - (ego_v / max(v_des, 0.1)) ** 4)
        a_track = _idm(ego_v, v_des, dist, ego_v - seen["v"], a_max, b, t_gap, s0) if dist > 0 else a_free
        if enter_frac > 0:
            a = a_free * enter_frac + a_track * (1.0 - enter_frac)
        elif exit_frac > 0:
            a = a_track * exit_frac + a_free * (1.0 - exit_frac)
        else:
            a = a_track if sense_in_lane else a_free
        a = max(-max_decel, min(a_max, a))
        prev_s = ego_s
        ego_v = max(0.0, ego_v + a * dt)
        ego_s += ego_v * dt
        ds = ego_s - prev_s
        ego_yaw += curvature * ds
        ego_x += math.cos(ego_yaw) * ds
        ego_y += math.sin(ego_yaw) * ds

        truth_in_lane = in_lane_band(truth_in_lane, offset)
        real_gap = (lead_s - lead_len - ego_s) if truth_in_lane else float("inf")
        if real_gap < min_gap:
            min_gap = real_gap
        if real_gap <= 0.0 and collision_at is None:
            collision_at = t
        if truth_in_lane and ego_v > lead_v and real_gap > 0:
            ttc = real_gap / max(1e-6, ego_v - lead_v)
            if ttc < ttc_min:
                ttc_min = ttc
            if ttc < 1.5 and t_first_low_ttc is None:
                t_first_low_ttc = t

        dec = max(0.0, -a)
        max_decel_seen = max(max_decel_seen, dec)
        alpha = dt / (tau + dt)
        a_filt = a_filt + alpha * (a - a_filt)
        a_hist.append(a_filt)
        base = a_hist[-jerk_win] if len(a_hist) >= jerk_win else a_hist[0]
        jerk = abs(a_filt - base) / (jerk_win * dt)
        max_jerk = max(max_jerk, jerk)

        lat_now = lead_lane if lead else 0.0
        lead_x = ego_x + math.cos(ego_yaw) * (real_gap if not math.isinf(real_gap) else 0.0) - math.sin(ego_yaw) * lat_now
        lead_y = ego_y + math.sin(ego_yaw) * (real_gap if not math.isinf(real_gap) else 0.0) + math.cos(ego_yaw) * lat_now
        frames.append(
            {
                "t": t,
                "ego_x": round(ego_x, 4),
                "ego_y": round(ego_y, 4),
                "ego_yaw": round(math.degrees(ego_yaw), 4),
                "lead_x": round(lead_x, 4) if lead else None,
                "lead_y": round(lead_y, 4) if lead else None,
                "ego_s": round(ego_s, 4),
                "ego_v": round(ego_v, 4),
                "lead_s": round(lead_s, 4) if lead else None,
                "lead_v": round(lead_v, 4) if lead else None,
                "gap": None if math.isinf(real_gap) else round(real_gap, 4),
                "lane_offset": round(offset, 4) if lead else None,
                "a": round(a, 4),
                # 滤波后的加速度也落盘：jerk 是用它算的，不存下来
                # 第三方从原始 a 重算就会差一点，然后"复算不一致"说不清是谁的错。
                "a_filt": round(a_filt, 5),
            }
        )

        max_speed_seen = max(max_speed_seen, ego_v)
        # 连续停车时长：条款（如 GB/T 47025 F.4.4 c)）看的是"是否出现 20 s 以上停车行为"，
        # 属于过程中最长连续停车，不是终点那一刻的车速。用终点速度代替会漏判
        # "中途停过 25 s、最后又起步"这种情形（docs/63）。
        if ego_v < 0.1:
            stop_run += dt
            max_stop_dur = max(max_stop_dur, stop_run)
        else:
            stop_run = 0.0

    metrics = {
        "min_gap": None if math.isinf(min_gap) else round(min_gap, 4),
        "ttc_min": None if math.isinf(ttc_min) else round(ttc_min, 4),
        "max_decel": round(max_decel_seen, 4),
        "max_jerk": round(max_jerk, 3),
        "collision": collision_at is not None,
        "collision_at": collision_at,
        "first_low_ttc_at": t_first_low_ttc,
        "final_speed": round(ego_v, 3),
        # "停住"必须看末段，而不是终点那一瞬间：终点速度会随步长在 0.10~0.15 m/s 之间抖，
        # 拿它比 0.1 m/s 的阈值，结论就取决于用了哪种步长（跨实现交叉验证第一次跑就抓到了）。
        "settled_speed": round(max([f["ego_v"] for f in frames if f["t"] >= frames[-1]["t"] - 1.0 - 1e-9] or [ego_v]), 3),
        "stopped": ego_v < 0.1,
        "max_speed": round(max_speed_seen, 4),
        "max_speed_kmh": round(max_speed_seen * 3.6, 2),
        "max_stop_duration_s": round(max_stop_dur, 3),
        "friction": friction,
        "curvature": curvature,
        "distance": round(ego_s - float(ego.get("s0", 0.0)), 3),
        "steps": len(frames),
        "perception": profile.name if profile else None,
        "detect_rate": round(detected_frames / in_envelope_frames, 4) if in_envelope_frames else None,
        "in_envelope_frames": in_envelope_frames,
    }
    # 6.2 c)：场景里没标导向标线就返回 applicable=False，条款会据此判"不适用"，
    # 而不是判"通过"——没标注不等于没违规。
    try:
        from ..markings import Markings, check as _mcheck
        metrics["marking"] = _mcheck(frames, Markings.from_dict(getattr(scenario, "markings", None)))
    except Exception as exc:  # noqa: BLE001
        metrics["marking"] = {"applicable": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"frames": frames, "metrics": metrics}
