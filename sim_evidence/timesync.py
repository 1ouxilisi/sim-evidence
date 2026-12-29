"""时间对齐：把"两条轨迹"变成"同一时刻的两条轨迹"。

为什么需要单独一层：
    跨实现对比最容易被误判成"模型不一致"的，其实是时间口径不一致：
      · CARLA 固定步长模式给的是仿真时间，实时模式给的是墙钟时间，两者会漂；
      · 两个引擎各自的 tick 相位不同，同一物理时刻被记在两个不同的 t 上；
      · 实时模式会丢帧、重复帧，帧间隔不是常数。

    不做对齐，比出来的偏差里混着"相位差"和"丢帧误差"，结论就不可用。
    做了对齐，剩下的偏差才敢说成"模型差异"。

三件事：
    1. time_quality —— 先看这条轨迹的时间轴靠不靠谱（抖动、丢帧、重复、乱序）；
    2. estimate_lag —— 在 ±max_lag 内找相位差，用最小 RMSE 判定；
    3. resample    —— 重采样到公共网格（可带 lag）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MAX_LAG = 0.5      # 秒。再大就不是"相位差"，是"两套时间轴不是一回事"
DEFAULT_LAG_STEP = 0.01    # 秒。搜索步长
DEFAULT_GRID_DT = 0.10     # 秒。对齐后的公共网格


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _ts(frames: Sequence[Dict[str, Any]]) -> List[float]:
    return [float(f["t"]) for f in frames if _finite(f.get("t"))]


def time_quality(frames: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """时间轴体检。这些数字进报告，评审能一眼看出"这条轨迹的时间是不是可信"。"""
    ts = _ts(frames)
    if len(ts) < 2:
        return {"n": len(ts), "dt_median": None, "jitter_s": None, "gaps": 0,
                "duplicates": 0, "monotonic": True, "jitter_ratio": None}
    dts = [b - a for a, b in zip(ts, ts[1:])]
    ordered = sorted(dts)
    med = ordered[len(ordered) // 2]
    mean = sum(dts) / len(dts)
    var = sum((d - mean) ** 2 for d in dts) / len(dts)
    gaps = sum(1 for d in dts if med > 0 and d > 1.5 * med)
    dups = sum(1 for d in dts if d <= 1e-9)
    mono = all(b >= a for a, b in zip(ts, ts[1:]))
    jitter = math.sqrt(var)
    return {
        "n": len(ts),
        "dt_median": round(med, 6),
        "jitter_s": round(jitter, 6),
        "jitter_ratio": round(jitter / med, 4) if med > 0 else None,
        "gaps": gaps,
        "duplicates": dups,
        "monotonic": mono,
        "span_s": round(ts[-1] - ts[0], 6),
    }


def _interp(frames: Sequence[Dict[str, Any]], t: float, key: str) -> Optional[float]:
    prev = None
    for f in frames:
        ft = f.get("t")
        if not _finite(ft):
            continue
        ft = float(ft)
        if ft == t:
            return float(f[key]) if _finite(f.get(key)) else None
        if ft > t:
            if prev is None:
                return None
            v0, v1 = prev.get(key), f.get(key)
            if not (_finite(v0) and _finite(v1)):
                return None
            span = ft - float(prev["t"])
            if span <= 0:
                return float(v0)
            k = (t - float(prev["t"])) / span
            return float(v0) + (float(v1) - float(v0)) * k
        prev = f
    return None


def _frange(start: float, stop: float, step: float) -> List[float]:
    out: List[float] = []
    n = int(math.floor((stop - start) / step + 1e-9))
    for i in range(n + 1):
        out.append(round(start + i * step, 6))
    return out


def estimate_lag(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]],
                 key: str = "ego_s", max_lag: float = DEFAULT_MAX_LAG,
                 step: float = DEFAULT_LAG_STEP, grid_dt: float = DEFAULT_GRID_DT,
                 refine: bool = False) -> Dict[str, Any]:
    """估 B 相对 A 的相位差。

    主口径用**时间戳**：lag = B 的首帧时刻 − A 的首帧时刻。
    理由很实在——时间戳是引擎自己给的，而按数值搜索（最小 RMSE）会被"两套实现本身的
    物理差异"带偏：实测偏 30~50 ms，校正过头比不校正更糟（多校 30 ms 在 16 m/s 下
    就是 0.5 m 的假位移）。

    refine=True 时才在起点差附近做数值微调，且只在 RMSE 明显下降（>20%）时采纳。

    约定：lag > 0 表示 B 的时间轴落后于 A（同一物理时刻，B 记在更大的 t 上）。
    限制：只处理"整段恒定的相位差"，逐帧漂移（实时模式的钟漂）不在这里解决。
    """
    if not frames_a or not frames_b:
        return {"lag_s": 0.0, "rmse": None, "rmse_before": None, "improvement": None,
                "samples": 0, "method": "time"}
    ta0, ta1 = float(frames_a[0]["t"]), float(frames_a[-1]["t"])
    tb0, tb1 = float(frames_b[0]["t"]), float(frames_b[-1]["t"])
    prior = round(tb0 - ta0, 6)
    if abs(prior) > max_lag:
        prior = 0.0  # 起点差大到不像相位差，多半是两套时间轴各从 0 开始，不做校正

    def _rmse(lag: float) -> Tuple[Optional[float], int]:
        lo = max(ta0, tb0 - lag)
        hi = min(ta1, tb1 - lag)
        if hi - lo < 2 * grid_dt:
            return None, 0
        errs: List[float] = []
        t = lo
        while t <= hi + 1e-9:
            va = _interp(frames_a, t, key)
            vb = _interp(frames_b, t + lag, key)
            if va is not None and vb is not None:
                errs.append(vb - va)
            t = round(t + grid_dt, 6)
        if len(errs) < 3:
            return None, 0
        return math.sqrt(sum(e * e for e in errs) / len(errs)), len(errs)

    base, n = _rmse(prior)
    best_lag, best_rmse = prior, base
    if refine and base is not None:
        for lag in _frange(prior - 0.03, prior + 0.03, step):
            r, _ = _rmse(lag)
            if r is not None and r < best_rmse * 0.8:
                best_lag, best_rmse = lag, r

    improvement = None
    if base and best_rmse is not None and base > 0:
        improvement = round(1.0 - best_rmse / base, 4)
    return {
        "lag_s": round(best_lag, 4),
        "rmse": None if best_rmse is None else round(best_rmse, 6),
        "rmse_before": None if base is None else round(base, 6),
        "improvement": improvement,
        "samples": n,
        "method": "time+refine" if refine else "time",
        "key": key,
    }


def resample(frames: Sequence[Dict[str, Any]], keys: Sequence[str],
             grid_dt: float = DEFAULT_GRID_DT, lag: float = 0.0,
             t0: Optional[float] = None) -> List[Dict[str, Any]]:
    """把一条轨迹重采样到均匀网格；lag 用于对齐另一条轨迹的相位。"""
    if not frames:
        return []
    start = float(frames[0]["t"]) if t0 is None else t0
    end = float(frames[-1]["t"]) + lag
    out: List[Dict[str, Any]] = []
    k = 0
    while True:
        t = round(start + k * grid_dt, 6)
        if t > end + 1e-9:
            break
        row: Dict[str, Any] = {"t": t}
        for key in keys:
            row[key] = _interp(frames, t - lag, key)
        out.append(row)
        k += 1
    return out


def align_pair(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]],
               keys: Sequence[str], grid_dt: float = DEFAULT_GRID_DT,
               max_lag: float = DEFAULT_MAX_LAG, auto_lag: bool = True) -> Dict[str, Any]:
    """一次完成"体检 → 估相位 → 重采样"三件事，返回给报告用的结构。"""
    qa = time_quality(frames_a)
    qb = time_quality(frames_b)
    lag_info = estimate_lag(frames_a, frames_b, key=keys[0] if keys else "ego_s",
                            max_lag=max_lag, grid_dt=grid_dt)
    lag = lag_info["lag_s"] if auto_lag else 0.0
    ra = resample(frames_a, keys, grid_dt)
    rb = resample(frames_b, keys, grid_dt, lag=lag)
    return {
        "quality_a": qa,
        "quality_b": qb,
        "lag": lag_info,
        "applied_lag": lag,
        "resampled_a": ra,
        "resampled_b": rb,
    }


def describe_quality(q: Dict[str, Any], label: str) -> str:
    if q["dt_median"] is None:
        return f"{label}：帧数不足，无法评估时间轴"
    parts = [f"dt 中位 {q['dt_median'] * 1000:.0f} ms", f"抖动 {q['jitter_s'] * 1000:.1f} ms"]
    if q["gaps"]:
        parts.append(f"丢帧 {q['gaps']} 处")
    if q["duplicates"]:
        parts.append(f"重复 {q['duplicates']} 处")
    if not q["monotonic"]:
        parts.append("时间乱序")
    return f"{label}：" + "，".join(parts)
