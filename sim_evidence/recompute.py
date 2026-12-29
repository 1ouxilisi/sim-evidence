"""从逐帧记录重算指标——让结论可以被别人算一遍，而不是只能相信它。

为什么必须单独存在：

`results.jsonl` 里写着"最小净距 8.23 m"，但帧不落盘。于是这句话只有两种命运——
要么相信它，要么在 CARLA 上重跑一遍（几十块钱、几分钟、还要有那台机器）。
检测机构既不会相信，也不一定肯重跑。证据链断在这里。

现在把逐帧记录留下来，这个模块负责"从帧推回指标"。任何人拿到
`frames/<case>.jsonl` 加上本文件，就能自己算出 8.23 是不是 8.23，
不需要 CARLA、不需要我这台机器、也不需要信我。

边界（写在这里，不藏在报告脚注里）：

- 只重算**能从帧得到的**量。被测系统自报的（`ads_*`）和静态几何的
  （`min_prop_gap`）不在此列——它们不在帧里，硬算就是编。
- `a_filt` 优先取帧里存的（在线滤波值）。取不到时从原始 `a` 递推同一套
  一阶低通，并置 `a_filt_source="recomputed"`——两条路径会差一点，差多少
  要能看见，不能默认相等。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

JERK_TAU = 0.15          # 与适配器一致：判定用滤波后的加速度
JERK_WINDOW_S = 0.5      # jerk 差分窗口
STOP_SPEED = 0.1         # 停车判据
SETTLE_WINDOW_S = 1.0    # "停稳"看末段一秒，不看终点瞬间


def _ordered(frames: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(frames, key=lambda f: float(f.get("t", 0.0)))


def infer_dt(frames: Sequence[Dict[str, Any]], fallback: float = 0.05) -> float:
    """帧间隔取中位数。不等间隔时也给一个可用值，但调用方应把 `uniform` 记进报告。"""
    ts = [float(f.get("t", 0.0)) for f in frames]
    diffs = [b - a for a, b in zip(ts, ts[1:]) if b - a > 1e-9]
    if not diffs:
        return float(fallback)
    diffs.sort()
    return float(diffs[len(diffs) // 2])


def is_uniform(frames: Sequence[Dict[str, Any]], tol: float = 1e-6) -> bool:
    ts = [float(f.get("t", 0.0)) for f in frames]
    diffs = [b - a for a, b in zip(ts, ts[1:])]
    if not diffs:
        return True
    d0 = diffs[0]
    return all(abs(d - d0) <= tol for d in diffs)


def _a_filt_series(frames: List[Dict[str, Any]], dt: float) -> tuple[List[float], str]:
    """优先用帧里的在线滤波值；没有就按同一套低通从原始 a 递推。"""
    if all("a_filt" in f for f in frames):
        return [float(f["a_filt"]) for f in frames], "recorded"
    alpha = dt / (JERK_TAU + dt)
    out: List[float] = []
    # 初值必须是 0.0，与适配器一致（适配器从零状态起步，第一帧就会向 a 收敛）。
    # 若拿首帧的 a 当初值，整条滤波曲线会平移，jerk 差分因此凭空变小——
    # 这个错在真实数据上表现为"复算比报告小"，很难看出是初值的问题。
    prev = 0.0
    for f in frames:
        prev = prev + alpha * (float(f.get("a", 0.0)) - prev)
        out.append(prev)
    return out, "recomputed"


def metrics_from_frames(frames: Iterable[Dict[str, Any]], s0: Optional[float] = None,
                        markings: Any = None, dt: Optional[float] = None,
                        default_lat: Optional[float] = 0.0) -> Dict[str, Any]:
    """从帧重算指标。返回的键名与适配器写进 results.jsonl 的保持一致。"""
    fs = _ordered(list(frames))
    if not fs:
        return {"error": "没有帧"}

    step = float(dt) if dt else infer_dt(fs)
    a_filt, filt_src = _a_filt_series(fs, step)
    jerk_win = max(1, int(round(JERK_WINDOW_S / step)))

    gaps = [f["gap"] for f in fs if f.get("gap") is not None]
    min_gap = min(gaps) if gaps else None

    collision_at = None
    for f in fs:
        g = f.get("gap")
        if g is not None and float(g) <= 0.0:
            collision_at = float(f.get("t", 0.0))
            break

    ttc_min = None
    first_low = None
    for f in fs:
        g = f.get("gap")
        lv = f.get("lead_v")
        ev = f.get("ego_v")
        if g is None or lv is None or ev is None:
            continue
        g, lv, ev = float(g), float(lv), float(ev)
        if g > 0 and ev > lv:
            ttc = g / max(1e-6, ev - lv)
            if ttc_min is None or ttc < ttc_min:
                ttc_min = ttc
            if ttc < 1.5 and first_low is None:
                first_low = float(f.get("t", 0.0))

    max_decel = max((max(0.0, -float(f.get("a", 0.0))) for f in fs), default=0.0)

    max_jerk = 0.0
    for i, _f in enumerate(fs):
        # 索引对齐：适配器是先 append 再取 [-jerk_win]，所以第 i 帧的基准是
        # a_filt[i - jerk_win + 1]。写成 i - jerk_win 会整体错一帧，
        # 复算出来的 jerk 比报告偏大 1~2%——第一次跑复算就抓到过。
        base = a_filt[i - jerk_win + 1] if (i + 1) >= jerk_win else a_filt[0]
        max_jerk = max(max_jerk, abs(a_filt[i] - base) / (jerk_win * step))

    # 速度类指标：缺 ego_v 的帧不参与计算。整段都没有就一律 None——
    # 用 0 填会把"没采到"算成"停住了"，正是本项目明令禁止的那种口径。
    vels = [float(f["ego_v"]) for f in fs if f.get("ego_v") is not None]
    max_speed = max(vels) if vels else None

    # 连续停车时长：看过程里最长的一段，不看终点那一刻
    max_stop: Optional[float] = 0.0 if vels else None
    run = 0.0
    for f in fs:
        v = f.get("ego_v")
        if v is None:
            run = 0.0      # 断档不延续"连续"二字
            continue
        if float(v) < STOP_SPEED:
            run += step
            if max_stop is not None:
                max_stop = max(max_stop, run)
        else:
            run = 0.0

    t_last = float(fs[-1].get("t", 0.0))
    settle = [float(f["ego_v"]) for f in fs
              if f.get("ego_v") is not None
              and float(f.get("t", 0.0)) >= t_last - SETTLE_WINDOW_S - 1e-9]

    out: Dict[str, Any] = {
        "min_gap": None if min_gap is None else round(min_gap, 4),
        "ttc_min": None if ttc_min is None else round(ttc_min, 4),
        "first_low_ttc_at": first_low,
        "collision": collision_at is not None,
        "collision_at": collision_at,
        "max_decel": round(max_decel, 4),
        "max_jerk": round(max_jerk, 3),
        "max_speed": None if max_speed is None else round(max_speed, 4),
        "max_speed_kmh": None if max_speed is None else round(max_speed * 3.6, 2),
        "max_stop_duration_s": None if max_stop is None else round(max_stop, 3),
        "final_speed": round(vels[-1], 3) if vels else None,
        "settled_speed": round(max(settle), 3) if settle else None,
        "stopped": (vels[-1] < STOP_SPEED) if vels else None,
        "steps": len(fs),
        # 重算本身的元信息：用什么步长、滤波值是不是原样、间隔是否均匀。
        # 这三样不写清楚，"复算一致"就只是个说法。
        "recompute": {"dt": round(step, 6), "uniform": is_uniform(fs),
                      "a_filt_source": filt_src, "jerk_window_frames": jerk_win},
    }

    # 平均曲率：帧里的 yaw 是按 κ·ds 积分出来的，所以"总转角 ÷ 总弧长"能反推
    # 这辆车**实际走过**的曲率。它和场景参数里写的 curvature 是不是一回事，
    # 一算就知道——参数写了不等于车真的转了弯。
    # 直线场景 dyaw=0，结果是 0.0，这是"算出来是零"，不是"没算"。
    dyaw_total = 0.0
    arc_total = 0.0
    prev_yaw: Optional[float] = None
    prev_s: Optional[float] = None
    for f in fs:
        yaw = f.get("ego_yaw")
        sv = f.get("ego_s")
        if yaw is None or sv is None:
            prev_yaw, prev_s = None, None
            continue
        yaw, sv = float(yaw), float(sv)
        if prev_yaw is not None and prev_s is not None:
            d = yaw - prev_yaw
            # 帧里的 ego_yaw 存的是**度**（报告侧的 curvature 是 rad/m），
            # 折 ±180° 再累积，最后统一换算成弧度。
            while d > 180.0:
                d -= 360.0
            while d <= -180.0:
                d += 360.0
            dyaw_total += d
            arc_total += abs(sv - prev_s)
        prev_yaw, prev_s = yaw, sv
    if arc_total > 1e-6:
        out["curvature"] = round(math.radians(dyaw_total) / arc_total, 6)

    if s0 is not None and fs and fs[-1].get("ego_s") is not None:
        out["distance"] = round(float(fs[-1]["ego_s"]) - float(s0), 3)

    # 标线判定也复算：没有标注时照样产出 {"applicable": False}，与适配器写进
    # 报告的形状一致。只在"有标注"时才产，会让无标注的场景在比对里被误记成
    # "报告有、复算没有"，读起来像是缺证据。
    from .markings import Markings, check as _mcheck
    # default_lat 是"这个引擎的帧里本来就不给 lat"时的取值：
    # mock 的自车恒沿参考线走，lat 就是 0，这是模型假设不是数据缺失；
    # CARLA 测不到就是测不到，传 None 让判据判"判不了"，不能当 0。
    out["marking"] = _mcheck(fs, markings if markings is not None else Markings.from_dict(None),
                             lat_of=lambda f: f.get("marking_lat", default_lat))

    return out


def compare(claimed: Dict[str, Any], recomputed: Dict[str, Any],
            tol: float = 1e-6) -> Dict[str, Any]:
    """逐字段比对"报告上写的"与"从帧算出来的"。

    三态而不是两态：一致 / 不一致 / 该字段不在帧的重算范围内。
    把第三类混进前两类，要么冤枉工具，要么放过问题。
    """
    same, diff, skipped = [], [], []
    for k, v in recomputed.items():
        if k == "recompute":
            continue
        if k not in claimed:
            skipped.append({"field": k, "why": "报告里没有这个字段"})
            continue
        c = claimed[k]
        if isinstance(v, (int, float)) and isinstance(c, (int, float)) and not isinstance(v, bool):
            if math.isclose(float(v), float(c), rel_tol=0, abs_tol=tol):
                same.append(k)
            else:
                diff.append({"field": k, "claimed": c, "recomputed": v})
        elif v == c:
            same.append(k)
        else:
            diff.append({"field": k, "claimed": c, "recomputed": v})
    # 报告里有、但帧推不出来的量：它们不是"没算"，是"不在帧这一层"。
    # 必须单独列出来，否则读者会以为整份证据都已经复算通过。
    not_recomputed = sorted(set(claimed) - set(recomputed) - {"recompute"})
    return {"ok": not diff, "same": same, "diff": diff, "skipped": skipped,
            "not_recomputed": not_recomputed}
