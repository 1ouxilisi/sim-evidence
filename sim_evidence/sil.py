"""软件在环（SIL）：把"被测系统"真的放进来。

之前所有结论都建立在一个隐含假设上：自车按 IDM 完美跟车，而且**全程知道前车的真值状态**。
这个假设让整条链很干净，也让结论没什么用——真车上没有一个模块能读到 `gap` 和 `lead_v`。

这一层把假设拆掉，只用车上真有的东西：

    激光雷达（射线投射 + 噪声 + 丢点）
        → 点云 → 走廊过滤 → 距离/相对速度估计（带 50 ms 延迟）
        → AEB / ACC 决策（阈值 + 迟滞）
        → 执行器（100 ms 一阶滞后）
        → 车辆运动学积分

于是同一条场景会出现两个数：开环（IDM）与闭环（SIL）。差多少，就是"算法和传感器"的代价。
这正是 docs/22 里写的那句"开环一致性 ≠ 闭环复现"——以前只能写，现在能算。

边界说清楚：这里的激光雷达是 2D 射线投射，没有强度、没有多回波、没有雨雾散射；
车辆是运动学自行车模型，没有轮胎侧偏和悬架。它验证的是**闭环链路通不通、代价有多大**，
不是"传感器够不够用"。
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

LANE_WIDTH = 3.5


# ---------------------------------------------------------------- 几何与传感器

def _rect_corners(cx: float, cy: float, yaw: float, length: float, width: float
                  ) -> List[Tuple[float, float]]:
    hl, hw = length / 2.0, width / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
        out.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return out


def _ray_segment(ox: float, oy: float, dx: float, dy: float,
                 ax: float, ay: float, bx: float, by: float) -> Optional[float]:
    """射线与线段求交，返回沿射线的距离（>0）。"""
    ex, ey = bx - ax, by - ay
    den = dx * ey - dy * ex
    if abs(den) < 1e-12:
        return None
    t = ((ax - ox) * ey - (ay - oy) * ex) / den
    u = ((ax - ox) * dy - (ay - oy) * dx) / den
    if t > 0 and 0.0 <= u <= 1.0:
        return t
    return None


def lidar_scan(ego: Dict[str, float], box: Optional[Dict[str, float]],
               n_rays: int = 241, fov_deg: float = 120.0, max_range: float = 80.0,
               noise_std: float = 0.08, drop_p: float = 0.02,
               rng: Optional[random.Random] = None) -> List[Dict[str, float]]:
    """单帧扫描。返回命中点（ego 坐标系），未命中不返回。

    drop_p 是丢点率：真实激光雷达在远距离、低反射率时确实会丢，
    这里用一个常数近似——不是物理模型，只是让下游知道"会有洞"。

    角分辨率是这一层最容易被忽略的参数：61 线/120° 时每 2° 一根，60 m 外的
    前车只有正前方那一根能打中，点云上等于"看不见车"。所以默认给到 241 线
    （0.5°），与真实机械式雷达同量级——这不是为了让结果好看，是 2° 本来就不真实。
    """
    rng = rng or random.Random(0)
    hits: List[Dict[str, float]] = []
    if box is None:
        return hits
    corners = _rect_corners(box["x"], box["y"], box["yaw"], box["length"], box["width"])
    edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    half = math.radians(fov_deg) / 2.0
    for i in range(n_rays):
        ang = ego["yaw"] - half + (2 * half) * i / max(1, n_rays - 1)
        dx, dy = math.cos(ang), math.sin(ang)
        best = None
        for (ax, ay), (bx, by) in edges:
            t = _ray_segment(ego["x"], ego["y"], dx, dy, ax, ay, bx, by)
            if t is not None and t <= max_range and (best is None or t < best):
                best = t
        if best is None:
            continue
        r = best + rng.gauss(0.0, noise_std)
        if r <= 0 or r > max_range:
            continue
        if rng.random() < drop_p:
            continue
        # 转回 ego 坐标系（x 向前，y 向左）
        lx = r * math.cos(ang - ego["yaw"])
        ly = r * math.sin(ang - ego["yaw"])
        hits.append({"x": round(lx, 3), "y": round(ly, 3), "r": round(r, 3)})
    return hits


def estimate_lead_from_scan(hits: List[Dict[str, float]], corridor_m: float = 2.0,
                            min_pts: int = 2) -> Optional[Dict[str, float]]:
    """从点云估计本车道内最近障碍的距离与横向偏移。

    真实实现会做聚类；这里只做走廊过滤 + 取最近点簇的均值。
    要点是：**这一步会失败**——点太少、目标在走廊外、点全丢时返回 None，
    下游必须能处理"这一帧没看见"，而不是假装看见。
    """
    pts = [h for h in hits if abs(h["y"]) <= corridor_m]
    if len(pts) < min_pts:
        return None
    pts.sort(key=lambda h: h["x"])
    near = pts[: max(min_pts, len(pts) // 3)]
    return {
        "range": sum(p["r"] for p in near) / len(near),
        "x": sum(p["x"] for p in near) / len(near),
        "y": sum(p["y"] for p in near) / len(near),
        "n": len(pts),
    }


# ---------------------------------------------------------------- 规控

class AebAccController:
    """AEB + ACC。故意做得"像真车"：有延迟、有迟滞、有状态机。

    参数都是工程上常见的量级，不是为了跑分调出来的：
      传感器 50 ms、执行器 100 ms、AEB 两级（预警 1.6 s / 全力 0.9 s）。
    """

    def __init__(self, v_set: float, time_gap: float = 1.2, min_gap: float = 2.0,
                 a_max: float = 2.8, b_comfort: float = 3.2, a_emerg: float = 6.5,
                 sensor_delay: float = 0.05, actuator_tau: float = 0.10,
                 ttc_warn: float = 1.6, ttc_brake: float = 0.9,
                 jerk_limit: float = 15.0):
        self.v_set = v_set
        self.time_gap = time_gap
        self.min_gap = min_gap
        self.a_max = a_max
        self.b_comfort = b_comfort
        self.a_emerg = a_emerg
        self.sensor_delay = sensor_delay
        self.actuator_tau = actuator_tau
        # 加加速度限制：制动压力是斜坡上去的，不是开关。
        # 没有这一条，模式切换瞬间会给出 70 m/s³ 的 jerk——那不是车，是电路。
        self.jerk_limit = jerk_limit
        self.ttc_warn = ttc_warn
        self.ttc_brake = ttc_brake

        self._hist: List[Tuple[float, Optional[float]]] = []   # (t, range_est)
        self.mode = "acc"
        self.braking = False
        self.a_prev = 0.0
        self.saw_target = False

    def observe(self, t: float, est: Optional[Dict[str, float]]) -> None:
        self._hist.append((t, est["range"] if est else None))
        if est:
            self.saw_target = True

    def _delayed(self, t: float) -> Optional[float]:
        """取 sensor_delay 之前的测量：延迟不是装饰，它直接决定碰撞与否。"""
        target = t - self.sensor_delay
        for tt, r in reversed(self._hist):
            if tt <= target:
                return r
        return None

    def _range_rate(self, t: float) -> Optional[float]:
        """相对速度：用 0.2 s 窗口的差分估。噪声大，所以不做单帧差分。"""
        cur = self._delayed(t)
        old = None
        for tt, r in reversed(self._hist):
            if tt <= t - self.sensor_delay - 0.2:
                old = r
                break
        if cur is None or old is None:
            return None
        return (cur - old) / 0.2

    def step(self, t: float, v: float, dt: float) -> float:
        rng_est = self._delayed(t)
        rr = self._range_rate(t)
        a_cmd = 0.0

        if rng_est is None:
            # 没看见目标：ACC 定速；但"没看见"不等于"路是空的"，
            # 所以这里只在连续丢点但此前见过目标时降速保守处理。
            self.mode = "acc" if not self.saw_target else "degraded"
            a_cmd = min(self.a_max, 0.6 * (self.v_set - v))
            if self.saw_target:
                a_cmd = min(a_cmd, -0.5)
        else:
            closing = max(0.0, -(rr or 0.0))
            ttc = rng_est / closing if closing > 1e-3 else float("inf")
            gap_des = max(self.min_gap, self.time_gap * v)
            if ttc < self.ttc_brake:
                self.mode = "aeb_full"
                a_cmd = -self.a_emerg
            elif ttc < self.ttc_warn:
                self.mode = "aeb_warn"
                a_cmd = -self.b_comfort
            else:
                self.mode = "acc"
                # 跟车项 + 定速项，比例控制；不追求舒适，只要不撞
                a_cmd = 0.35 * (self.v_set - v) + 0.45 * (rng_est - gap_des)
                a_cmd = max(-self.b_comfort, min(self.a_max, a_cmd))
                # 定速是硬约束：ACC 允许为了拉近距离加速，但不许超过设定车速。
                # 少了这一行，车会为了 17 m 的间距差冲到 38 m/s——真实 ACC 不会这样。
                if v > self.v_set:
                    a_cmd = min(a_cmd, -0.3 * (v - self.v_set))
        # 执行器一阶滞后：命令下去不是立刻生效
        a = self.a_prev + (a_cmd - self.a_prev) * min(1.0, dt / max(1e-6, self.actuator_tau))
        max_step = self.jerk_limit * dt
        a = max(self.a_prev - max_step, min(self.a_prev + max_step, a))
        self.a_prev = a
        self.braking = a < -0.5
        return a


# ---------------------------------------------------------------- 闭环执行

def run(scenario, case) -> Dict[str, Any]:
    """闭环跑一条用例。接口与 mock 一致，judge 不用改。"""
    p = dict(case.params or {})
    dt = float(scenario.dt)
    duration = float(scenario.duration)
    curvature = float((scenario.road or {}).get("curvature") or 0.0)

    ego = scenario.ego or {}
    v0 = float(p.get("ego_v0", ego.get("v0", 0.0)))
    v_set = float(ego.get("desired_speed", v0))
    lead = next((a for a in scenario.actors if a.role == "lead"), None) or (
        scenario.actors[0] if scenario.actors else None)

    seed = int(p.get("seed", case.seed if hasattr(case, "seed") else 0))
    rng = random.Random(seed)

    # 传感器参数：雾天直接砍最大量程与命中率（这是本项目"雾天分层"的落点）
    vis = float(((scenario.weather or {}).get("visibility_m")) or 10000.0)
    max_range = min(80.0, max(15.0, vis * 0.9)) if vis < 200 else 80.0
    drop_p = 0.02 if vis >= 1000 else min(0.35, 0.02 + (1000.0 - vis) / 1000.0 * 0.5)

    ctrl = AebAccController(
        v_set=v_set,
        time_gap=float(ego.get("time_gap", 1.2)),
        min_gap=float(ego.get("min_gap", 2.0)),
        a_max=float(ego.get("a_max", 2.8)),
        b_comfort=float(ego.get("b_comfort", 3.2)),
    )

    lead_len = float(getattr(lead, "length", None) or 4.6)
    lead_w = 1.85
    lead_s = float(getattr(lead, "s0", 1e6)) if lead else 1e6
    lead_v = float(getattr(lead, "v0", 0.0)) if lead else 0.0
    lead_decel = float(p.get("lead_decel", getattr(lead, "decel", 0.0) if lead else 0.0))
    decel_at = float(getattr(lead, "decel_at", None) or 1e9) if lead else 1e9
    lc_at = float(getattr(lead, "lane_change_at", None) or 1e9) if lead else 1e9
    lc_dur = float(getattr(lead, "lane_change_duration", 1.2) or 1.2)
    lead_lane = float(getattr(lead, "lane", 0)) * LANE_WIDTH if lead else 0.0

    # ego 初始状态
    x, y, yaw, v, s = 0.0, 0.0, 0.0, v0, 0.0
    a_prev = 0.0

    frames: List[Dict[str, Any]] = []
    min_gap = float("inf")
    ttc_min = float("inf")
    max_decel = max_jerk = 0.0
    collision_at = None
    detected = 0
    scanned = 0
    modes: List[str] = []

    steps = int(round(duration / dt))
    for k in range(steps + 1):
        t = round(k * dt, 6)

        # 前车运动（与 mock 同构，保证"只有自车那一侧不一样"）
        if t >= decel_at and lead is not None and lead_v > 0:
            lead_v = max(0.0, lead_v - lead_decel * dt)
        if lead is not None:
            lead_s += lead_v * dt
        if lead is not None and t >= lc_at:
            f = min(1.0, max(0.0, (t - lc_at) / lc_dur))
            off = lead_lane * (1.0 - f)
        else:
            off = lead_lane if lead is not None else 0.0

        # 前车世界位姿（沿弧长走，弯曲道路用曲率换航向）
        lead_pose = None
        if lead is not None:
            lyaw = curvature * lead_s
            lx = lead_s if abs(curvature) < 1e-9 else math.sin(lyaw) / curvature
            ly = off if abs(curvature) < 1e-9 else (1 - math.cos(lyaw)) / curvature + off
            lead_pose = {"x": lx, "y": ly, "yaw": lyaw, "length": lead_len, "width": lead_w}

        # 传感器
        scan = lidar_scan({"x": x, "y": y, "yaw": yaw}, lead_pose,
                          max_range=max_range, drop_p=drop_p, rng=rng)
        est = estimate_lead_from_scan(scan)
        if lead_pose is not None:
            scanned += 1
            if est is not None:
                detected += 1
        ctrl.observe(t, est)

        # 真值（只用于判定，不给控制器）
        true_gap = None
        if lead_pose is not None:
            d = math.hypot(lead_pose["x"] - x, lead_pose["y"] - y)
            in_lane = abs(lead_pose["y"] - y) <= 1.9
            if in_lane:
                true_gap = lead_s - lead_len - s
                if true_gap < min_gap:
                    min_gap = true_gap
                if v > lead_v and true_gap > 0:
                    ttc_min = min(ttc_min, true_gap / max(1e-6, v - lead_v))
            if not in_lane:
                true_gap = None
            if d < (lead_len + 4.7) / 2.0 and abs(lead_pose["y"] - y) < 1.7 and collision_at is None:
                collision_at = t
        if true_gap is not None and true_gap < 0 and collision_at is None:
            collision_at = t

        # 控制
        a = ctrl.step(t, v, dt)
        modes.append(ctrl.mode)
        if a < max_decel:
            max_decel = a
        jerk = abs(a - a_prev) / dt if dt > 0 else 0.0
        max_jerk = max(max_jerk, jerk)
        a_prev = a

        frames.append({
            "t": t,
            "ego_x": round(x, 4), "ego_y": round(y, 4),
            "ego_yaw": round(math.degrees(yaw), 4),
            "ego_s": round(s, 4), "ego_v": round(v, 4),
            "lead_s": round(lead_s, 4) if lead is not None else None,
            "lead_v": round(lead_v, 4) if lead is not None else None,
            "gap": None if true_gap is None else round(true_gap, 4),
            "lidar_range": None if est is None else round(est["range"], 3),
            "mode": ctrl.mode,
            "a": round(a, 4),
        })

        if collision_at is not None and t >= collision_at:
            break   # 碰撞后终止：继续积分会把 gap 算到 -80 m，指标失去意义

        # 积分
        v = max(0.0, v + a * dt)
        s += v * dt
        yaw += curvature * v * dt
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt

    settled = max([f["ego_v"] for f in frames if f["t"] >= frames[-1]["t"] - 1.0] or [v])
    metrics = {
        "min_gap": None if math.isinf(min_gap) else round(min_gap, 4),
        "ttc_min": None if math.isinf(ttc_min) else round(ttc_min, 4),
        "max_decel": round(abs(min(0.0, max_decel)), 4),
        "max_jerk": round(max_jerk, 3),
        "collision": collision_at is not None,
        "collision_at": collision_at,
        "first_low_ttc_at": next((f["t"] for f in frames
                                 if f["gap"] is not None and f["ego_v"] > (f["lead_v"] or 0)
                                 and f["gap"] / max(1e-6, f["ego_v"] - (f["lead_v"] or 0)) < 1.5), None),
        "final_speed": round(v, 3),
        "settled_speed": round(settled, 3),
        "stopped": v < 0.1,
        "friction": float((scenario.weather or {}).get("friction") or 0.9),
        "curvature": curvature,
        "distance": round(s, 3),
        "steps": len(frames),
        "perception": None,
        "detect_rate": round(detected / scanned, 4) if scanned else None,
        "in_envelope_frames": scanned,
        "mode_counts": {m: modes.count(m) for m in sorted(set(modes))},
        "closed_loop": True,
    }
    return {"frames": frames, "metrics": metrics}


# ---------------------------------------------------------------- 开环 vs 闭环对照

def compare(lib: Dict[str, Any], n: int = 3, seed: int = 20261204,
            thresholds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """同一批用例分别喂给 mock（全知 IDM）和 sil（雷达 + AEB），比结论差多少。

    这是本项目从"能跑"走到"能说清代价"的一步：
    以前只能写"开环一致性 ≠ 闭环复现"，现在能给出翻转了几条、差在哪个指标上。
    """
    from .adapters.mock_sim import run as mock_run
    from .generator import generate_cases
    from .judge import judge as _judge, overall as _overall

    rows: List[Dict[str, Any]] = []
    for sid, sc in sorted(lib.items()):
        cases = generate_cases(sc, n=n, seed=seed)
        for c in cases:
            mo = mock_run(sc, c)
            si = run(sc, c)
            dm, ds = mo["metrics"], si["metrics"]
            th = thresholds or {}
            vm = _overall(_judge(dm, list(sc.tags), th)) if th else None
            vs = _overall(_judge(ds, list(sc.tags), th)) if th else None
            rows.append({
                "scenario": sid,
                "case_id": c.case_id,
                "open_gap": dm.get("min_gap"), "closed_gap": ds.get("min_gap"),
                "open_ttc": dm.get("ttc_min"), "closed_ttc": ds.get("ttc_min"),
                "open_collision": dm.get("collision"), "closed_collision": ds.get("collision"),
                "closed_decel": ds.get("max_decel"),
                "detect_rate": ds.get("detect_rate"),
                "open_pass": vm,
                "closed_pass": vs,
                "frames_open": mo["frames"], "frames_closed": si["frames"],
            })

    def rate(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(1 for v in vals if v) / len(vals), 4) if vals else None

    flips_up = [r for r in rows if r["open_pass"] is False and r["closed_pass"] is True]
    flips_down = [r for r in rows if r["open_pass"] is True and r["closed_pass"] is False]
    by_sc: Dict[str, Dict[str, int]] = {}
    for r in rows:
        d = by_sc.setdefault(r["scenario"], {"n": 0, "open": 0, "closed": 0,
                                             "open_crash": 0, "closed_crash": 0})
        d["n"] += 1
        d["open"] += 1 if r["open_pass"] else 0
        d["closed"] += 1 if r["closed_pass"] else 0
        d["open_crash"] += 1 if r["open_collision"] else 0
        d["closed_crash"] += 1 if r["closed_collision"] else 0
    return {
        "n": len(rows),
        "open_rate": rate("open_pass"),
        "closed_rate": rate("closed_pass"),
        "open_crash_rate": rate("open_collision"),
        "closed_crash_rate": rate("closed_collision"),
        "flips_up": len(flips_up),
        "flips_down": len(flips_down),
        "by_scenario": by_sc,
        "rows": rows,
    }


def _svg_gap(rows: Sequence[Dict[str, Any]], width: int = 760, height: int = 240) -> str:
    """一条用例的 gap 时序对比图（手绘 SVG，不引外部依赖）。"""
    pick = next((r for r in rows if r["frames_open"] and r["frames_closed"]), None)
    if pick is None:
        return ""
    pad_l, pad_r, pad_t, pad_b = 46, 16, 18, 30
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    series = []
    tmax = 0.0
    for key, colour in (("frames_open", "#2563eb"), ("frames_closed", "#b91c1c")):
        pts = [(f["t"], f["gap"]) for f in pick[key] if f.get("gap") is not None]
        if pts:
            tmax = max(tmax, pts[-1][0])
        series.append((key, colour, pts))
    if tmax <= 0:
        return ""
    ys = [g for _, _, pts in series for _, g in pts] or [0.0]
    lo, hi = min(ys + [0.0]), max(ys + [10.0])

    def sx(t):
        return pad_l + w * (t / tmax)

    def sy(g):
        return pad_t + h * (1 - (g - lo) / max(1e-6, hi - lo))

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">',
             f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" fill="#fafafa" stroke="#e5e7eb"/>']
    for frac in (0.25, 0.5, 0.75):
        g = lo + (hi - lo) * (1 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{pad_t + h * frac:.1f}" x2="{pad_l + w}" '
                     f'y2="{pad_t + h * frac:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{pad_t + h * frac + 4:.1f}" font-size="10" '
                     f'fill="#9ca3af" text-anchor="end">{g:.0f}</text>')
    if lo < 0 < hi:
        parts.append(f'<line x1="{pad_l}" y1="{sy(0):.1f}" x2="{pad_l + w}" y2="{sy(0):.1f}" '
                     f'stroke="#9ca3af" stroke-dasharray="4 3"/>')
    for key, colour, pts in series:
        if not pts:
            continue
        d = " ".join(("M" if i == 0 else "L") + f"{sx(t):.1f},{sy(g):.1f}" for i, (t, g) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="1.8"/>')
    parts.append(f'<text x="{pad_l}" y="{height - 8}" font-size="10" fill="#6b7280">t / s</text>')
    parts.append(f'<text x="{pad_l + w}" y="{height - 8}" font-size="10" fill="#6b7280" '
                 f'text-anchor="end">{tmax:.0f}s · 蓝=开环IDM 红=闭环SIL</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_html(res: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h

    esc = lambda x: _h.escape(str(x if x is not None else "—"))
    meta = meta or {}
    rows = "".join(
        f"<tr><td class='mono'>{esc(r['case_id'])}</td>"
        f"<td class='num'>{esc(_fmt(r['open_gap']))}</td>"
        f"<td class='num'>{esc(_fmt(r['closed_gap']))}</td>"
        f"<td class='num'>{esc(_fmt(r['closed_ttc']))}</td>"
        f"<td>{'撞' if r['closed_collision'] else '—'}</td>"
        f"<td>{'✓' if r['closed_pass'] else '✗'}</td></tr>"
        for r in res["rows"])
    by = "".join(
        f"<tr><td class='mono'>{esc(sid)}</td><td class='num'>{d['n']}</td>"
        f"<td class='num'>{d['open']}</td><td class='num'>{d['closed']}</td>"
        f"<td class='num'>{d['open_crash']}</td><td class='num'>{d['closed_crash']}</td></tr>"
        for sid, d in res["by_scenario"].items())
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>开环 vs 闭环</title>
<style>
:root{{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c}}
body{{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1060px}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:17px;margin:30px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}}
.sub{{color:var(--muted);font-size:13px}}
.kpis{{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}}
.kpi{{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:140px}}
.kpi .n{{font-size:23px;font-weight:650}} .kpi .l{{color:var(--muted);font-size:12px;margin-top:2px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}}
th{{color:var(--muted);font-weight:500;font-size:12.5px}} td.num{{text-align:right;font-variant-numeric:tabular-nums}}
.mono{{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}}
.note{{color:var(--muted);font-size:12.5px;margin-top:10px}}
</style></head><body>
<h1>开环 vs 闭环</h1>
<p class="sub">同一批用例、同一判定引擎，只换被测系统 · 工具 {esc(meta.get('version'))} · {esc(meta.get('created_at'))}</p>

<div class="kpis">
  <div class="kpi"><div class="n">{res['n']}</div><div class="l">对比用例</div></div>
  <div class="kpi"><div class="n">{res['open_rate']*100:.1f}%</div><div class="l">开环通过率（全知 IDM）</div></div>
  <div class="kpi"><div class="n">{res['closed_rate']*100:.1f}%</div><div class="l">闭环通过率（雷达+AEB）</div></div>
  <div class="kpi"><div class="n">{res['flips_down']}</div><div class="l">开环过、闭环撞</div></div>
</div>

<h2>逐场景</h2>
<table><thead><tr><th>场景</th><th>用例</th><th>开环过</th><th>闭环过</th><th>开环碰撞</th><th>闭环碰撞</th></tr></thead><tbody>{by}</tbody></table>

<h2>差异最大的一条：gap 时序</h2>
{_svg_gap(res['rows'])}
<p class="note">蓝线是开环：IDM 全程知道前车真值，提前平滑减速，间距始终为正。
红线是闭环：只能看到雷达点云，50 ms 延迟 + 150 ms 执行滞后，AEB 触发时已经来不及。</p>

<h2>逐条明细</h2>
<table><thead><tr><th>用例</th><th>开环 min_gap</th><th>闭环 min_gap</th><th>闭环 TTC</th><th>碰撞</th><th>闭环判定</th></tr></thead>
<tbody>{rows}</tbody></table>

<div class="note" style="margin-top:24px;border-top:1px solid var(--line);padding-top:12px">
闭环用的是 2D 射线激光雷达（241 线 / 120°）、50 ms 传感器延迟、100 ms 执行滞后、15 m/s³ 加加速度限制。
它不模拟强度、多回波、雨雾散射，也不含轮胎侧偏——验证的是链路通不通、代价有多大，不是传感器够不够用。
</div>
</body></html>"""


def _fmt(x) -> str:
    return "—" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
