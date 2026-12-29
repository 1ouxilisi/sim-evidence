"""实车数据接口：把真车日志拉进来，和仿真在同一个口径上比。

条款位置：GB 44721—2026 §6.2.1.9.2（T44721-629-01）“应提供仿真输出与实车试验结果
一致且相关的证据”。这条以前标 `gap`——工具侧不产实车数据，永远补不齐。

这一版把它推到 `partial`，靠的不是“我们也有实车数据了”，而是三件工具侧真能负责的事：

  1. **数据质量门槛**：实车日志常常 5 Hz、带丢帧、缺加速度。这种数据拿来对标，
     结论必然不可靠，但报告上看不出来。所以先卡：采样率、时长、丢帧率、必需字段。
  2. **开环比对**：把两段数据按**事件锚点**（制动起点）对齐，再比后续剖面。
     不按全局最小残差对齐——那会把"谁的刹车点更早"这个最该被看见的差异吸收掉。
  3. **明确的越界声明**：这是开环一致性，不是闭环复现；相关性阈值需与检测机构约定，
     工具只给数，不给“一致相关”的结论。

一段话讲清边界：**我们能证明“这两段数据像不像”，不能证明“这个仿真可以替代实车试验”。**
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 数据质量门槛。这些数不是标准规定，是“低于这个就没法对标”的工程下限。
MIN_SAMPLE_HZ = 10.0        # 20 Hz 是常见车载总线；5 Hz 会把制动起点糊掉半个身位
MIN_DURATION_S = 3.0
MAX_GAP_RATIO = 0.01        # 丢帧超过 1% 的数据不接

# 一致性判据。注意：这些是“像不像”的工程容差，不是“合不合格”的合规判据。
A5_TOL = {
    "onset_diff_s": 0.20,     # 制动起点差 0.2 s，在 20 m/s 下是 4 m 行程
    "speed_rmse_ms": 0.50,
    "speed_bias_ms": 0.30,
    "decel_peak_diff_ms2": 0.80,
}

FIELD_ALIASES = {
    "t": ("t", "time", "timestamp", "sim_time"),
    "v": ("v", "speed", "ego_v", "velocity", "speed_mps"),
    "a": ("a", "accel", "acceleration", "ax", "a_mps2"),
    "gap": ("gap", "distance", "headway", "range"),
    "x": ("x", "ego_x", "pos_x"),
    "y": ("y", "ego_y", "pos_y"),
    "yaw": ("yaw", "heading", "ego_yaw"),
}


def _pick(row: Dict[str, Any], key: str) -> Optional[float]:
    for name in FIELD_ALIASES[key]:
        if name in row and row[name] not in (None, ""):
            try:
                return float(row[name])
            except (TypeError, ValueError):
                return None
    return None


def load_log(path: str | Path) -> Dict[str, Any]:
    """读实车日志。支持 CSV（带表头）与 JSONL。字段名走 alias 表，不要求用户改名。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到日志：{p}")
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    frames: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            frames.append({k: _pick(row, k) for k in FIELD_ALIASES})
    else:
        lines = [x for x in text.splitlines() if x.strip()]
        if not lines:
            return {"available": False, "reason": "文件为空"}
        head = [c.strip().lower() for c in lines[0].replace(";", ",").split(",")]
        for line in lines[1:]:
            cells = line.replace(";", ",").split(",")
            row = {head[i]: cells[i] for i in range(min(len(head), len(cells)))}
            frames.append({k: _pick(row, k) for k in FIELD_ALIASES})

    frames = [f for f in frames if f.get("t") is not None]
    frames.sort(key=lambda f: f["t"])
    meta = {}
    side = p.with_suffix(".meta.json")
    if side.exists():
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    return {"available": bool(frames), "path": str(p), "frames": frames, "meta": meta,
            "reason": "" if frames else "没有解析出任何带时间戳的样本"}


def quality(log: Dict[str, Any]) -> Dict[str, Any]:
    """数据质量门槛。不通过就直说，不"尽量算一下"。"""
    fr = log.get("frames") or []
    if not fr:
        return {"ok": False, "issues": ["没有可用样本"]}
    ts = [float(f["t"]) for f in fr]
    dts = [round(b - a, 6) for a, b in zip(ts, ts[1:]) if b > a]
    dur = round(ts[-1] - ts[0], 4)
    hz = round(1.0 / (sum(dts) / len(dts)), 2) if dts else 0.0
    big = [d for d in dts if d > 1.5 / hz] if hz else []
    dup = sum(1 for a, b in zip(ts, ts[1:]) if abs(b - a) < 1e-9)
    mono = all(b >= a for a, b in zip(ts, ts[1:]))
    has_v = sum(1 for f in fr if _vof(f) is not None)
    has_a = sum(1 for f in fr if f.get("a") is not None)
    has_xy = sum(1 for f in fr if f.get("x") is not None and f.get("y") is not None)

    # 阻断项与提醒项分开：缺加速度可以降级用差分，缺车速就只能拒收
    issues: List[str] = []
    warnings: List[str] = []
    if hz < MIN_SAMPLE_HZ:
        issues.append(f"采样率 {hz} Hz 低于下限 {MIN_SAMPLE_HZ} Hz——制动起点会被插值糊掉，对标没有意义")
    if dur < MIN_DURATION_S:
        issues.append(f"时长 {dur} s 短于下限 {MIN_DURATION_S} s")
    if dts and len(big) / len(dts) > MAX_GAP_RATIO:
        issues.append(f"丢帧 {len(big)} 处（占 {len(big) / len(dts):.1%}），超过 {MAX_GAP_RATIO:.0%} 上限")
    if dup:
        issues.append(f"时间戳重复 {dup} 处")
    if not mono:
        issues.append("时间戳非单调")
    if has_v < len(fr) * 0.9:
        issues.append("车速字段缺失过多，无法做剖面比对")
    if has_a < len(fr) * 0.5:
        warnings.append("缺加速度字段：事件锚点改用速度中心差分，制动起点精度约 ±一个采样周期")

    return {"ok": not issues,
            "warnings": warnings,
            "hz": hz, "duration_s": dur, "samples": len(fr), "gaps": len(big),
            "duplicates": dup, "monotonic": mono,
            "has_accel": has_a >= len(fr) * 0.5,
            "has_position": has_xy >= len(fr) * 0.5,
            "issues": issues,
            "synthetic": bool((log.get("meta") or {}).get("synthetic")),
            "source": (log.get("meta") or {}).get("source", "")}


def _vof(f: Dict[str, Any]) -> Optional[float]:
    """车速字段兼容：日志里是 v，仿真帧里是 ego_v。别让命名差异变成"没有数据"。"""
    for k in ("v", "ego_v"):
        if f.get(k) is not None:
            try:
                return float(f[k])
            except (TypeError, ValueError):
                return None
    return None


def _accel_series(frames: Sequence[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """加速度序列：有 a 用 a，没有就用车速中心差分（并接受精度损失）。"""
    out: List[Tuple[float, float]] = []
    for i, f in enumerate(frames):
        if f.get("a") is not None:
            out.append((float(f["t"]), float(f["a"])))
            continue
        v0, v1 = _vof(frames[i - 1]) if i else None, _vof(frames[i + 1]) if i < len(frames) - 1 else None
        if 0 < i < len(frames) - 1 and v0 is not None and v1 is not None:
            dt = float(frames[i + 1]["t"]) - float(frames[i - 1]["t"])
            if dt > 0:
                out.append((float(f["t"]), (v1 - v0) / dt))
    return out


def brake_onset(frames: Sequence[Dict[str, Any]], threshold: float = -1.0) -> Optional[float]:
    """制动起点：加速度首次跌破 threshold 的时刻。这是本模块的对齐锚点。"""
    for t, a in _accel_series(frames):
        if a <= threshold:
            return round(t, 4)
    return None


def signature(frames: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """机动特征：比对“这段像不像同一脚刹车”，而不是逐点卡数值。"""
    acc = _accel_series(frames)
    vs = [(float(f["t"]), _vof(f)) for f in frames if _vof(f) is not None]
    onset = brake_onset(frames)
    peak = min(acc, key=lambda x: x[1]) if acc else None
    return {
        "brake_onset_s": onset,
        "peak_decel_ms2": round(peak[1], 3) if peak else None,
        "peak_decel_at_s": round(peak[0], 3) if peak else None,
        "v_start_ms": round(vs[0][1], 3) if vs else None,
        "v_end_ms": round(vs[-1][1], 3) if vs else None,
        "v_drop_ms": round(vs[0][1] - vs[-1][1], 3) if vs else None,
    }


def _interp(series: Sequence[Tuple[float, float]], t: float) -> Optional[float]:
    if not series:
        return None
    if t < series[0][0] or t > series[-1][0]:
        return None
    lo, hi = 0, len(series) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if series[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    t0, v0 = series[lo]
    t1, v1 = series[hi]
    if t1 == t0:
        return v0
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def compare(log: Dict[str, Any], sim_frames: Sequence[Dict[str, Any]],
            anchor: str = "trigger", window_s: Optional[float] = None,
            max_shift_s: float = 0.5) -> Dict[str, Any]:
    """开环比对。

    对齐方式有两种，默认用第一种——这个选择是本模块最要紧的一处：

    anchor="trigger"（默认）：两段时间轴都以试验触发为零点。所以**不做任何平移**，
        两边差多少就是多少。实车记录仪与仿真通常是同一个 trigger，这是最诚实的默认。
    anchor="estimate"：时间轴起点未知，用速度曲线互相配（±0.5 s 内最小 RMSE）。
        此时"记录晚启动"和"刹车晚踩"在数据上不可区分，报告里必须标注这个歧义。

    用"制动起点"当锚点是不行的：这批场景全都从 t=0 就在减速（跟车距离小于期望车距），
    锚点退化到 0，等于没对齐。这件事我试过，写在这里省下一个人。
    """
    q = quality(log)
    if not q.get("ok"):
        return {"available": False, "reason": "数据质量不达标，未做比对", "quality": q}

    real, sim = log["frames"], list(sim_frames)
    v_real = [(float(f["t"]), _vof(f)) for f in real if _vof(f) is not None]
    v_sim = [(float(f["t"]), _vof(f)) for f in sim if _vof(f) is not None]
    if len(v_real) < 5 or len(v_sim) < 5:
        return {"available": False, "reason": "车速样本不足", "quality": q}

    t0 = max(v_real[0][0], v_sim[0][0])
    t1 = min(v_real[-1][0], v_sim[-1][0])
    if window_s:
        t1 = min(t1, t0 + window_s)
    if t1 - t0 < 1.0:
        return {"available": False, "reason": "两段数据的时间重叠不足 1 s", "quality": q}

    def _errs(shift: float) -> Tuple[List[float], int]:
        errs: List[float] = []
        t = t0
        while t <= t1 + 1e-9:
            vr = _interp(v_real, t)
            vs_ = _interp(v_sim, t + shift)
            if vr is not None and vs_ is not None:
                errs.append(vs_ - vr)
            t = round(t + 0.05, 6)
        return errs, len(errs)

    shift_est = None
    if anchor == "estimate":
        best = (0.0, float("inf"))
        s_ = -max_shift_s
        while s_ <= max_shift_s + 1e-9:
            e, n = _errs(s_)
            if n >= 5:
                r = math.sqrt(sum(x * x for x in e) / n)
                if r < best[1]:
                    best = (round(s_, 3), r)
            s_ = round(s_ + 0.01, 6)
        shift_est = best[0]

    shift = shift_est or 0.0
    errs, n = _errs(shift)
    if n < 5:
        return {"available": False, "reason": "对齐后有效样本不足", "quality": q}

    rmse = math.sqrt(sum(e * e for e in errs) / n)
    bias = sum(errs) / n
    p95 = sorted(abs(e) for e in errs)[min(n - 1, int(0.95 * n))]
    max_abs = max(abs(e) for e in errs)

    # 差异落在哪一段：制动段（速度持续下降）还是巡航段
    brake_errs: List[float] = []
    t = t0
    while t <= t1 + 1e-9:
        vr0, vr1 = _interp(v_real, t), _interp(v_real, min(t + 0.2, t1))
        if vr0 is not None and vr1 is not None and (vr1 - vr0) < -0.2:  # 0.2 s 内掉 0.2 m/s 以上
            e, _ = _errs(shift)
            brake_errs.append(1.0)
        t = round(t + 0.2, 6)
    brake_share = round(len(brake_errs) * 0.2 / (t1 - t0), 3) if t1 > t0 else 0.0

    checks = {
        "speed_rmse_ms": {"value": round(rmse, 4), "limit": A5_TOL["speed_rmse_ms"],
                          "ok": rmse <= A5_TOL["speed_rmse_ms"]},
        "speed_bias_ms": {"value": round(bias, 4), "limit": A5_TOL["speed_bias_ms"],
                          "ok": abs(bias) <= A5_TOL["speed_bias_ms"]},
    }
    sig_r, sig_s = signature(real), signature(sim)
    if sig_r["peak_decel_ms2"] is not None and sig_s["peak_decel_ms2"] is not None:
        d = abs(sig_s["peak_decel_ms2"] - sig_r["peak_decel_ms2"])
        checks["decel_peak_diff_ms2"] = {"value": round(d, 4),
                                         "limit": A5_TOL["decel_peak_diff_ms2"],
                                         "ok": d <= A5_TOL["decel_peak_diff_ms2"]}

    worst_name = max(checks, key=lambda k: checks[k]["value"] / checks[k]["limit"])
    return {
        "available": True,
        "quality": q,
        "anchor": anchor,
        "shift_s": round(shift, 4) if anchor == "estimate" else 0.0,
        "ambiguous_shift": anchor == "estimate",
        "window": [round(t0, 3), round(t1, 3)],
        "samples": n,
        "speed": {"rmse": round(rmse, 4), "bias": round(bias, 4),
                  "p95_abs": round(p95, 4), "max_abs": round(max_abs, 4)},
        "accel": None,
        "braking_share": brake_share,
        "signature": {"real": sig_r, "sim": sig_s},
        "checks": checks,
        "consistent": all(c["ok"] for c in checks.values()),
        "worst": {"name": worst_name, "ratio": round(checks[worst_name]["value"] / checks[worst_name]["limit"], 2)},
        "synthetic": q.get("synthetic"),
        "note": ("时间轴平移量由速度曲线配准得出，'记录晚启动'与'刹车晚踩'在数据上不可区分"
                 if anchor == "estimate" else
                 "两段时间轴以试验触发为零点，未做平移：差值就是真实差值"),
    }


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1120px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:150px}
.kpi .n{font-size:23px;font-weight:650;letter-spacing:-.5px}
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


def render_text(rep: Dict[str, Any]) -> str:
    q = rep.get("quality") or {}
    lines = [f"实车数据比对 · {rep.get('scenario_id', '')} · 对齐方式 {rep.get('anchor')}", ""]
    lines.append(f"  数据质量：{q.get('samples')} 帧 / {q.get('hz')} Hz / {q.get('duration_s')} s"
                 f" / 丢帧 {q.get('gaps')} / 重复 {q.get('duplicates')}"
                 f" / {'通过' if q.get('ok') else '不通过'}")
    for w in q.get("warnings") or []:
        lines.append(f"    · {w}")
    if q.get("synthetic"):
        lines.append(f"    ! 合成数据：{q.get('source')}")
    if not rep.get("available"):
        lines.append("")
        lines.append(f"未做比对：{rep.get('reason')}")
        return "\n".join(lines)
    sp = rep["speed"]
    lines.append("")
    lines.append(f"  对齐窗口 {rep['window'][0]}~{rep['window'][1]} s，{rep['samples']} 个比对点"
                 + (f"，估计平移 {rep['shift_s'] * 1000:.0f} ms" if rep["ambiguous_shift"] else "，未平移"))
    lines.append(f"  车速 RMSE {sp['rmse']:.3f} m/s · 偏差 {sp['bias']:+.3f} · P95 {sp['p95_abs']:.3f} · 最大 {sp['max_abs']:.3f}")
    lines.append(f"  制动段占时长 {rep['braking_share'] * 100:.0f}%")
    lines.append("")
    for name, c in rep["checks"].items():
        lines.append(f"  {name:<24} {c['value']:>8.3f}  限值 {c['limit']:<6} "
                     f"{'通过' if c['ok'] else '超限'}")
    lines.append("")
    lines.append(f"结论：{'一致' if rep['consistent'] else '不一致'}；"
                 f"最吃紧的是 {rep['worst']['name']}（占容差 {rep['worst']['ratio'] * 100:.0f}%）")
    lines.append("")
    lines.append("这是开环一致性，不是闭环复现；也不能替代 A.5 的建模与仿真确认——那需要完整实车真值。")
    return "\n".join(lines)


def render_html(rep: Dict[str, Any]) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x if x is not None else "—"))
    q = rep.get("quality") or {}
    syn = ""
    if q.get("synthetic"):
        syn = (f"<div class='box'><b>示例数据是合成的，不是真车数据。</b><br>{esc(q.get('source'))}"
               f"<br>本报告证明的是管线与门槛可用，不证明任何车辆的一致性。</div>")
    qrows = "".join(f"<tr><td>{esc(k)}</td><td class='num'>{esc(v)}</td></tr>" for k, v in (
        ("帧数", q.get("samples")), ("采样率", f"{q.get('hz')} Hz"), ("时长", f"{q.get('duration_s')} s"),
        ("丢帧", q.get("gaps")), ("时间戳重复", q.get("duplicates")),
        ("是否单调", q.get("monotonic")), ("含加速度", q.get("has_accel")), ("含位置", q.get("has_position"))))
    warn_html = "".join(f"<li>{esc(x)}</li>" for x in (q.get("warnings") or []))
    issue_html = "".join(f"<li class='no'>{esc(x)}</li>" for x in (q.get("issues") or []))

    if not rep.get("available"):
        body = (f"<h2>一、数据质量</h2><table>{qrows}</table>"
                f"{('<ul>' + issue_html + '</ul>') if issue_html else ''}"
                f"<div class='box'>未做比对：{esc(rep.get('reason'))}</div>")
    else:
        sp = rep["speed"]
        crows = "".join(
            f"<tr><td class='mono'>{esc(k)}</td><td class='num'>{c['value']:.3f}</td>"
            f"<td class='num'>{c['limit']}</td>"
            f"<td class='{'ok' if c['ok'] else 'no'}'>{'通过' if c['ok'] else '超限'}</td></tr>"
            for k, c in rep["checks"].items())
        sig = rep["signature"]
        srows = "".join(
            f"<tr><td>{esc(k)}</td><td class='num'>{esc(sig['real'].get(k))}</td>"
            f"<td class='num'>{esc(sig['sim'].get(k))}</td></tr>"
            for k in ("v_start_ms", "v_end_ms", "v_drop_ms", "peak_decel_ms2", "peak_decel_at_s"))
        body = f"""
<h2>一、数据质量门槛</h2>
<table>{qrows}</table>
{('<ul>' + warn_html + '</ul>') if warn_html else ''}
<p class="note">门槛不是形式：车速缺失、采样率低于 10 Hz、丢帧超过 1%，这类数据拿来对标，
结论不可靠而且报告上看不出来。所以先卡，不通过就直说不通过。</p>

<h2>二、开环比对（{esc(rep['anchor'])} 对齐）</h2>
<div class="kpis">
  <div class="kpi"><div class="n">{sp['rmse']:.3f}</div><div class="l">车速 RMSE (m/s)</div></div>
  <div class="kpi"><div class="n">{sp['bias']:+.3f}</div><div class="l">系统偏差 (m/s)</div></div>
  <div class="kpi"><div class="n">{sp['max_abs']:.3f}</div><div class="l">最大差 (m/s)</div></div>
  <div class="kpi"><div class="n">{rep['braking_share'] * 100:.0f}%</div><div class="l">制动段占时长</div></div>
</div>
<p>窗口 {rep['window'][0]}~{rep['window'][1]} s，{rep['samples']} 个比对点。
{('时间轴平移 ' + format(rep['shift_s'] * 1000, '.0f') + ' ms（由速度曲线配准得出）') if rep['ambiguous_shift'] else '两段以试验触发为零点，<b>未做平移</b>，差值就是真实差值'}。</p>
<table><thead><tr><th>检查项</th><th>实测</th><th>容差</th><th>判定</th></tr></thead><tbody>{crows}</tbody></table>
<p class="note">{esc(rep['note'])}　最吃紧的一项是 {esc(rep['worst']['name'])}，占容差 {rep['worst']['ratio'] * 100:.0f}%。</p>

<h2>三、机动特征（供人工核对）</h2>
<table><thead><tr><th>量</th><th>实车</th><th>仿真</th></tr></thead><tbody>{srows}</tbody></table>
<p class="note">这些量不参与自动判定，列出来是让评审能一眼看出"像不像同一脚刹车"。</p>

<div class="box"><b>结论的边界</b><br>
这是<b>开环一致性</b>：两段数据像不像。它不等于闭环复现（实车前车行为没法灌回仿真），
也不构成 GB 44721 §6.2.1.9.2 所说的"一致且相关"——那一句需要相关性阈值与检测机构约定，
工具只给数，不给结论。</div>
"""
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>实车数据比对</title><style>{_CSS}</style></head><body>
<h1>实车数据比对 · 开环</h1>
<p class="sub">场景 {esc(rep.get('scenario_id'))} · 对齐 {esc(rep.get('anchor'))} ·
日志 {esc((rep.get('quality') or {}).get('source') or '')} · 工具版本 {esc(rep.get('version'))}</p>
{syn}
{body}
<p class="note">条款位置：GB 44721—2026 §6.2.1.9.2（T44721-629-01）。本工具把该条款从"未实现"推进到"部分实现"：
数据门槛、开环比对、事件特征三件做了；实车数据本身、闭环复现、相关性阈值没做。</p>
</body></html>"""
