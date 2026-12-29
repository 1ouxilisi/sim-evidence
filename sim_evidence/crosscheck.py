"""跨实现交叉验证：同一批用例，两个引擎（或同一引擎两种数值配置）各跑一遍，比轨迹、比 KPI、比结论。

为什么要单开一层：
    `verify` 证明"同一个引擎重跑能得到同样的数"（确定性），
    这里证明"换一个实现，结论还站不站得住"（等价性）。
    前者防篡改，后者防"模型写错了但一直跑得很稳"。

定位必须说清楚：这是**实现间交叉验证**，属于 GB/T 47025 附录 A.4 的范畴。
它不是 A.5 的"建模与仿真确认"——那一项要拿实车数据比，工具侧做不了，只能预留接口。
CARLA 接上之后，同一个 compare() 换一个 adapter 就是 A.5 的脚手架，所以现在先把口径和判据钉死。

一个刻意的取舍：结论翻转（A 判通过、B 判不通过）比数值偏差重要得多。
数值差 1% 能解释成数值误差，结论翻转不能——它意味着客户拿到的"通过"取决于用了哪个实现。
"""
from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import evidence
from .generator import generate_cases
from .judge import judge, load_thresholds, overall
from .models import Case, Scenario
from .scenario import load_library
from . import timesync

# 轨迹对齐的公共时间网格。两套实现的步长可能不同（0.05 / 0.1），
# 必须先插值到同一批时刻，否则比的是采样点而不是物理量。
GRID_DT = 0.10

# 判据（默认值）。这只是工程默认，真正的阈值必须由制造商与检测机构约定——
# 报告里每次都把这句话印出来，避免被当成"标准规定的容差"。
#
# 位置类不许用固定米数：步长减半带来的截断误差是 O(dt) 的累积误差，
# 跑 300 m 差 1 m 是 0.3%，跑 30 m 差 1 m 就是 3%。所以按"行程比例"判，留绝对下限兜底。
TRAJ_REL_TOL = 0.005        # 位置/车距：0.5% 行程
TRAJ_ABS_FLOOR_M = 0.10     # 绝对下限，米（短行程时生效）
TRAJ_V_REL_TOL = 0.02       # 车速：2% 平均车速（≈ 一阶欧拉 |a|·dt 的量级）
TRAJ_V_FLOOR_MS = 0.05      # 车速绝对下限，m/s
TRAJ_A_REL_TOL = 0.10       # 加速度：10% 峰值减速度
TRAJ_A_FLOOR_MS2 = 0.30     # 加速度绝对下限
# 判据看 P95 而不是最大值：离散事件（切入在某一帧被判进/判出本车道）会让个别时刻
# 出现一帧的 bang-bang，最大值只记录不改判，否则等于要求两套步长在跳变点上完全同步。
KPI_REL_TOL = 0.05          # KPI 相对偏差上限，5%
# 偏差分两级：P95 在 1~3 倍容差内记为"偏大"（记录、需解释），超 3 倍才判失败。
# 一条检查永远红着等于没有检查；但把 3 倍以上的发散也说成"在容差内"就是自欺。
GROSS_RATIO = 3.0
# 近零量与"控制导数类"指标用绝对容差兜底：它们是采样敏感量，短暂尖峰不代表模型不一致
KPI_ABS_TOL = {"max_jerk": 1.0, "ttc_min": 0.10, "max_decel": 0.6}

TRAJ_FIELDS: Tuple[Tuple[str, str, str], ...] = (
    ("ego_s", "纵向位置", "m"),
    ("ego_v", "车速", "m/s"),
    ("gap", "车距", "m"),
    ("a", "加速度", "m/s²"),
)
KPI_FIELDS: Tuple[str, ...] = ("min_gap", "ttc_min", "max_decel", "max_jerk", "distance")

MODES = {
    "steps": ("步长交叉（dt × 1 vs × 0.5）", {"dt": None}, {"dt": "half"}),
    "perception": ("感知交叉（真值感知 vs 能力包络）", {"truth_only": True}, {}),
}


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _pct(values: Sequence[float], q: float) -> Optional[float]:
    xs = sorted(float(v) for v in values if _finite(v))
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _interp(frames: Sequence[Dict[str, Any]], t: float, key: str) -> Optional[float]:
    """线性插值取某时刻的某字段；目标缺失或越界返回 None。

    帧是等步长的，但两套实现步长不同，所以不假设索引对应，只按 t 找相邻两帧。
    """
    prev = None
    for f in frames:
        ft = f.get("t")
        if ft is None:
            continue
        if ft == t:
            return float(f[key]) if _finite(f.get(key)) else None
        if ft > t:
            if prev is None:
                return None
            v0, v1 = prev.get(key), f.get(key)
            if not (_finite(v0) and _finite(v1)):
                return None
            span = ft - prev["t"]
            if span <= 0:
                return float(v0)
            k = (t - prev["t"]) / span
            return float(v0) + (float(v1) - float(v0)) * k
        prev = f
    return None


def align(frames_a: Sequence[Dict[str, Any]], frames_b: Sequence[Dict[str, Any]],
          grid_dt: float = GRID_DT) -> List[Dict[str, Any]]:
    """把两条轨迹插值到同一个时间网格，返回可直接相减的样本。"""
    if not frames_a or not frames_b:
        return []
    t_end = min(float(frames_a[-1]["t"]), float(frames_b[-1]["t"]))
    out: List[Dict[str, Any]] = []
    k = 0
    while True:
        t = round(k * grid_dt, 6)
        if t > t_end + 1e-9:
            break
        row: Dict[str, Any] = {"t": t}
        for key, _, _ in TRAJ_FIELDS:
            va = _interp(frames_a, t, key)
            vb = _interp(frames_b, t, key)
            row[key] = None if (va is None or vb is None) else (vb - va)
        out.append(row)
        k += 1
    return out


def compare_case(sc: Scenario, case: Case, adapter_a, adapter_b,
                 thresholds: Dict[str, Any], grid_dt: float = GRID_DT,
                 auto_lag: bool = False) -> Dict[str, Any]:
    """一条用例在两套实现上的对照结果。"""
    ra = adapter_a.run(sc, case)
    rb = adapter_b.run(sc, case)
    passed_a = overall(judge(ra["metrics"], sc.tags, thresholds))
    passed_b = overall(judge(rb["metrics"], sc.tags, thresholds))

    # 时间对齐：先看 B 相对 A 有没有相位差。真实引擎上这一步不做，
    # 比出来的偏差里就混着"两边 tick 不同步"，会被误读成模型不一致。
    lag_info = None
    fb = rb["frames"]
    if auto_lag:
        lag_info = timesync.estimate_lag(ra["frames"], rb["frames"], key="ego_s", grid_dt=grid_dt)
        lag = lag_info.get("lag_s") or 0.0
        if abs(lag) > 1e-6:
            fb = [dict(f, t=round(float(f["t"]) - lag, 6)) for f in rb["frames"]]
    rows = align(ra["frames"], fb, grid_dt)
    # 每字段的容差按这条用例自己的量级算，避免"跑得越远越容易超标"的假告警
    dist = abs(float(ra["metrics"].get("distance") or rb["metrics"].get("distance") or 0.0))
    speeds = [abs(float(f["ego_v"])) for f in ra["frames"] if _finite(f.get("ego_v"))]
    v_ref = (sum(speeds) / len(speeds)) if speeds else 0.0
    tol_of = {
        "ego_s": max(TRAJ_ABS_FLOOR_M, TRAJ_REL_TOL * dist),
        "gap": max(TRAJ_ABS_FLOOR_M, TRAJ_REL_TOL * dist),
        "ego_v": max(TRAJ_V_FLOOR_MS, TRAJ_V_REL_TOL * v_ref),
        "a": max(TRAJ_A_FLOOR_MS2, TRAJ_A_REL_TOL * max(
            [abs(float(f.get("a"))) for f in ra["frames"] if _finite(f.get("a"))] or [0.0])),
    }
    traj: Dict[str, Dict[str, Any]] = {}
    for key, label, unit in TRAJ_FIELDS:
        ds = [r[key] for r in rows if r.get(key) is not None]
        if not ds:
            traj[key] = {"label": label, "unit": unit, "n": 0, "rmse": None,
                         "max_abs": None, "p95": None, "tol": tol_of[key], "ratio": None}
            continue
        rmse = math.sqrt(sum(d * d for d in ds) / len(ds))
        p95 = _pct([abs(d) for d in ds], 0.95) or 0.0
        traj[key] = {
            "label": label,
            "unit": unit,
            "n": len(ds),
            "rmse": round(rmse, 6),
            "max_abs": round(max(abs(d) for d in ds), 6),
            "p95": round(p95, 6),
            "tol": round(tol_of[key], 6),
            "ratio": round(p95 / tol_of[key], 4) if tol_of[key] > 0 else None,
            "max_ratio": round(max(abs(d) for d in ds) / tol_of[key], 4) if tol_of[key] > 0 else None,
        }

    kpi: Dict[str, Dict[str, Any]] = {}
    for key in KPI_FIELDS:
        va = ra["metrics"].get(key)
        vb = rb["metrics"].get(key)
        rel = abs_ = None
        if _finite(va) and _finite(vb):
            abs_ = abs(float(vb) - float(va))
            denom = max(abs(float(va)), abs(float(vb)))
            rel = (abs_ / denom) if denom > 1e-9 else 0.0
        kpi[key] = {"a": va, "b": vb,
                    "abs": None if abs_ is None else round(abs_, 6),
                    "rel": None if rel is None else round(rel, 6),
                    "ok": kpi_ok(key, rel, abs_)}

    return {
        "case_id": case.case_id,
        "scenario_id": sc.id,
        "scenario_class": sc.scenario_class,
        "passed_a": passed_a,
        "passed_b": passed_b,
        "flip": passed_a != passed_b,
        "flip_to": None if passed_a == passed_b else ("fail" if passed_a else "pass"),
        "traj": traj,
        "kpi": kpi,
        "lag": lag_info,
        "a_metrics": ra["metrics"],
        "b_metrics": rb["metrics"],
    }


def kpi_ok(key: str, rel: Optional[float], abs_: Optional[float]) -> Optional[bool]:
    if rel is None:
        return None
    if rel <= KPI_REL_TOL:
        return True
    limit = KPI_ABS_TOL.get(key)
    # 近零量（jerk、TTC）用相对差没意义：0.02 和 0.03 差了 50%，但都在噪声里
    if limit is not None and abs_ is not None and abs_ <= limit:
        return True
    return False


def run_crosscheck(lib: Dict[str, Scenario], n_per_scenario: int, seed: int,
                   mode: str = "steps", adapter_a=None, adapter_b=None,
                   thresholds: Optional[Dict[str, Any]] = None,
                   grid_dt: float = GRID_DT, auto_lag: bool = False,
                   extra_a: Optional[Dict[str, Any]] = None,
                   extra_b: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from .adapters import registry

    if mode not in MODES:
        raise ValueError(f"未知模式：{mode}（可选 {', '.join(MODES)}）")
    label, opts_a, opts_b = MODES[mode]
    opts_a = {**{k: v for k, v in opts_a.items() if v}, **(extra_a or {})}
    opts_b = {**(extra_b or {})}

    if adapter_a is None:
        # 注意：A 侧也要吃 opts_a。漏了这一句，perception 模式就变成"mock 比 mock"，
        # 跑出来 0 翻转，看起来像"感知不影响结论"，其实根本没关感知。
        adapter_a = registry.create("mock", opts_a)
    if adapter_b is None:
        if MODES[mode][2].get("dt") == "half":
            adapter_b = None  # 逐场景构造
        else:
            adapter_b = registry.create("mock", opts_b)
    if thresholds is None:
        thresholds = load_thresholds(Path(__file__).resolve().parent.parent / "rules" / "thresholds.json")

    results: List[Dict[str, Any]] = []
    for sid in sorted(lib):
        sc = lib[sid]
        cases = generate_cases(sc, n=n_per_scenario, seed=seed)
        b = adapter_b
        if b is None:
            b = registry.create("mock", {"dt": round(sc.dt / 2, 6), **opts_b})
        for case in cases:
            results.append(compare_case(sc, case, adapter_a, b, thresholds, grid_dt, auto_lag))

    flips = [r for r in results if r["flip"]]
    traj_stats: Dict[str, Dict[str, Any]] = {}
    for key, labelf, unit in TRAJ_FIELDS:
        rmses = [r["traj"][key]["rmse"] for r in results if r["traj"][key]["rmse"] is not None]
        ratios = [r["traj"][key]["ratio"] for r in results if r["traj"][key]["ratio"] is not None]
        over = [r["case_id"] for r in results
                if r["traj"][key]["ratio"] is not None and r["traj"][key]["ratio"] > 1.0]
        traj_stats[key] = {
            "label": labelf, "unit": unit,
            "rmse_median": round(_pct(rmses, 0.5) or 0.0, 6) if rmses else None,
            "rmse_p95": round(_pct(rmses, 0.95) or 0.0, 6) if rmses else None,
            "rmse_max": round(max(rmses), 6) if rmses else None,
            "worst_ratio": round(max(ratios), 4) if ratios else None,
            "worst_max_ratio": round(max([r["traj"][key]["max_ratio"] for r in results
                                          if r["traj"][key]["max_ratio"] is not None] or [0.0]), 4),
            "over_cases": over,
            "over_count": len(over),
            "tol_desc": ("max(0.10 m, 0.5%×行程)" if key in ("ego_s", "gap")
                         else ("max(0.05 m/s, 2%×均速)" if key == "ego_v" else "max(0.30, 10%×峰值)")),
        }
    kpi_stats: Dict[str, Dict[str, Optional[float]]] = {}
    for key in KPI_FIELDS:
        rels = [r["kpi"][key]["rel"] for r in results if r["kpi"][key]["rel"] is not None]
        kpi_stats[key] = {
            "median_rel": round(_pct(rels, 0.5) or 0.0, 6) if rels else None,
            "max_rel": round(max(rels), 6) if rels else None,
        }
    lags = [abs(r["lag"]["lag_s"]) for r in results if r.get("lag")]
    lag_stats = {
        "median_ms": round((_pct(lags, 0.5) or 0.0) * 1000, 1) if lags else None,
        "max_ms": round(max(lags) * 1000, 1) if lags else None,
        "over_20ms": sum(1 for x in lags if x > 0.02),
        "applied": bool(auto_lag),
    }
    by_class: Dict[str, Dict[str, int]] = {}
    for r in results:
        b = by_class.setdefault(r["scenario_class"], {"total": 0, "flip": 0})
        b["total"] += 1
        b["flip"] += 1 if r["flip"] else 0

    # 只对"状态量"（位置/车速/车距）判红，不对加速度判红：
    # 加速度是控制量的瞬时值，离散控制律在两种采样率下本来就不是同一个序列，
    # 它的短时尖峰不说明模型不一致。加速度仍照常列出，只是不参与判定。
    gross = {k: [c for c in v["over_cases"]
                 if k in ("ego_s", "ego_v", "gap")
                 and any(r["case_id"] == c and (r["traj"][k]["ratio"] or 0) > GROSS_RATIO for r in results)]
             for k, v in traj_stats.items()}
    gross = {k: v for k, v in gross.items() if v}
    bad_traj = list(gross)
    bad_kpi = [k for k in KPI_FIELDS
               if any(r["kpi"][k]["ok"] is False for r in results)]
    expected = mode == "perception"
    if expected:
        verdict = (f"感知退化让 {len(flips)} 条用例改变结论；轨迹/KPI 的偏差是能力差异，不是实现缺陷。"
                   "这一组不比“等价”，比的是“感知受限时结论会怎么变”。")
    else:
        if not flips and not bad_traj and not bad_kpi:
            verdict = "两套实现在这批用例上结论一致，且轨迹/KPI 偏差在工程阈值内"
        elif flips:
            verdict = f"结论翻转 {len(flips)} 条，另有轨迹/KPI 偏差超阈——先看翻转，它是判定口径问题，不是数值误差"
        else:
            verdict = "结论没有翻转，但有轨迹/KPI 偏差超过 3 倍容差——需要逐条解释成因"
    return {
        "mode": mode,
        "expected_divergence": expected,
        "label": label,
        "tool_version": evidence.VERSION,
        "cases": len(results),
        "n_per_scenario": n_per_scenario,
        "seed": seed,
        "grid_dt": grid_dt,
        "flips": flips,
        "flip_count": len(flips),
        "flip_rate": round(len(flips) / max(1, len(results)), 4),
        "by_class": by_class,
        "lag_stats": lag_stats,
        "traj": traj_stats,
        "kpi": kpi_stats,
        "bad_traj": bad_traj,
        "gross": gross,
        "bad_kpi": bad_kpi,
        "consistent": (not flips) and (not bad_traj) and (not bad_kpi),
        "results": results,
        "verdict": verdict,
        "disclaimer": ("这是实现间交叉验证（附录 A.4 范畴），不是建模与仿真确认（A.5）："
                       "A.5 必须与实车数据比对。判据阈值为工程默认值，实际取值需制造商与检测机构约定。"),
    }


# ---------- 渲染 ----------

def render_text(rep: Dict[str, Any]) -> str:
    lines = [
        f"跨实现交叉验证 · {rep['label']}",
        f"工具版本 {rep['tool_version']} · 用例 {rep['cases']}（每场景 {rep['n_per_scenario']}）· "
        f"对齐网格 {rep['grid_dt']:.2f} s",
        "",
        f"结论一致 {rep['cases'] - rep['flip_count']}/{rep['cases']}"
        f"（翻转 {rep['flip_count']} 条，{rep['flip_rate']*100:.1f}%）",
    ]
    for cls, b in sorted(rep["by_class"].items()):
        lines.append(f"  {cls:12s} {b['total'] - b['flip']}/{b['total']} 一致")
    lines.append("")
    ls = rep.get("lag_stats") or {}
    if ls.get("applied"):
        lines.append(f"时间对齐：B 相对 A 的相位差 中位 {ls['median_ms']:.1f} ms、最大 {ls['max_ms']:.1f} ms"
                     f"（超 20 ms 的 {ls['over_20ms']} 条，已校正后再比）")
        lines.append("")
    lines.append("轨迹偏差（插值到公共网格后逐点相减）")
    for key, s in rep["traj"].items():
        if s["rmse_median"] is None:
            continue
        flag = (f"偏差偏大 {s['over_count']} 条" if rep.get("expected_divergence")
                else (f"超阈 {s['over_count']} 条" if s["over_count"] else "ok"))
        lines.append(f"  {key:6s} {s['label']:6s} RMSE 中位 {s['rmse_median']:.4f} / P95 {s['rmse_p95']:.4f} "
                     f"/ 最大 {s['rmse_max']:.4f} {s['unit']}  容差 {s['tol_desc']}  最差比值 "
                     f"{s['worst_ratio']:.2f}×  [{flag}]")
    if rep.get("gross"):
        lines.append("")
        lines.append(f"偏差超过 {GROSS_RATIO:.0f} 倍容差（需逐条解释，不一定是模型错）")
        for k, cases in rep["gross"].items():
            shown = "、".join(cases[:4]) + ("…" if len(cases) > 4 else "")
            lines.append(f"  {k:6s} {len(cases)} 条：{shown}")
    lines.append("")
    lines.append("KPI 偏差" + ("（感知差异，不是缺陷）" if rep.get("expected_divergence") else ""))
    for key, s in rep["kpi"].items():
        if s["median_rel"] is None:
            continue
        lines.append(f"  {key:10s} 相对差 中位 {s['median_rel']*100:.2f}% · 最大 {s['max_rel']*100:.2f}%")
    if rep["flips"]:
        lines.append("")
        lines.append("结论翻转（最需要关注：同一用例换个实现就改判）")
        for f in rep["flips"][:15]:
            lines.append(f"  {f['case_id']:28s} A={'通过' if f['passed_a'] else '不通过'} "
                         f"B={'通过' if f['passed_b'] else '不通过'}  min_gap "
                         f"{f['kpi']['min_gap']['a']} vs {f['kpi']['min_gap']['b']}")
        if len(rep["flips"]) > 15:
            lines.append(f"  …… 另有 {len(rep['flips']) - 15} 条，见 HTML")
    lines.append("")
    lines.append(f"结论：{rep['verdict']}")
    lines.append(rep["disclaimer"])
    return "\n".join(lines)


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e;--bg:#fff}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:var(--bg);color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1180px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:36px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:132px}
.kpi .n{font-size:24px;font-weight:650;letter-spacing:-.5px}
.kpi .l{color:var(--muted);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12.5px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.ok{color:var(--ok);font-weight:600}
.no{color:var(--no);font-weight:600}
.warn{color:var(--warn);font-weight:600}
.note{color:var(--muted);font-size:12.5px;margin-top:8px}
.box{border:1px solid var(--line);border-left:3px solid var(--wo,var(--warn));border-radius:8px;
 padding:14px 16px;margin-top:18px;font-size:13.5px;background:#fffbeb}
"""


def _esc(x: Any) -> str:
    return html.escape(str(x if x is not None else "—"))


def _lag_block(rep: Dict[str, Any]) -> str:
    ls = rep.get("lag_stats") or {}
    if not ls.get("applied"):
        return ""
    return (f"<h2>〇、时间对齐</h2><table><thead><tr><th>项目</th><th>结果</th></tr></thead><tbody>"
            f"<tr><td>B 相对 A 的相位差（中位 / 最大）</td><td class='num'>{ls['median_ms']:.1f} ms / "
            f"{ls['max_ms']:.1f} ms</td></tr>"
            f"<tr><td>超过 20 ms 的用例</td><td class='num'>{ls['over_20ms']} 条</td></tr>"
            f"</tbody></table><p class='note'>相位差按首帧时间戳之差估出（不做数值搜索：两套实现的物理差异会把搜索值带偏 30~50 ms），比对前整体平移 B 的时间轴。"
            f"不做这一步，偏差里会混进“两边 tick 不同步”，被误读成模型差异。</p>")


def render_html(rep: Dict[str, Any]) -> str:
    traj_rows = []
    for key, s in rep["traj"].items():
        if s["rmse_median"] is None:
            continue
        over = s["over_count"] and not rep.get("expected_divergence")
        # 3.10 兼容：嵌套的条件串先算好，再拼进 f-string
        if key == "a":
            verdict_cell = "仅记录"
        elif rep.get("expected_divergence") and s["over_count"]:
            verdict_cell = "%s 条偏大" % s["over_count"]
        else:
            verdict_cell = "超阈" if over else "通过"
        cls_cell = 'no' if over else ('note' if key == 'a' else ('warn' if s['over_count'] else 'ok'))
        traj_rows.append(
            f"<tr><td class='mono'>{key}</td><td>{s['label']}</td>"
            f"<td class='num'>{s['rmse_median']:.4f}</td><td class='num'>{s['rmse_p95']:.4f}</td>"
            f"<td class='num'>{s['rmse_max']:.4f} {s['unit']}</td>"
            f"<td class='num'>{s['tol_desc']}</td>"
            f"<td class='num'>{s['worst_ratio']:.2f}×（{s['worst_max_ratio']:.2f}×）</td>"
            f"<td class='{cls_cell}'>{verdict_cell}</td></tr>"
        )
    kpi_rows = []
    for key, s in rep["kpi"].items():
        if s["median_rel"] is None:
            continue
        bad = any(r["kpi"][key]["ok"] is False for r in rep["results"]) and not rep.get("expected_divergence")
        kpi_rows.append(
            f"<tr><td class='mono'>{key}</td><td class='num'>{s['median_rel']*100:.2f}%</td>"
            f"<td class='num'>{s['max_rel']*100:.2f}%</td>"
            f"<td class='{'no' if bad else 'ok'}'>{'超阈' if bad else '通过'}</td></tr>"
        )
    flip_rows = "".join(
        f"<tr><td class='mono'>{_esc(f['case_id'])}</td><td>{_esc(f['scenario_id'])}</td>"
        f"<td class='{'ok' if f['passed_a'] else 'no'}'>{'通过' if f['passed_a'] else '不通过'}</td>"
        f"<td class='{'ok' if f['passed_b'] else 'no'}'>{'通过' if f['passed_b'] else '不通过'}</td>"
        f"<td class='num'>{_esc(f['kpi']['min_gap']['a'])}</td>"
        f"<td class='num'>{_esc(f['kpi']['min_gap']['b'])}</td></tr>"
        for f in rep["flips"]
    ) or "<tr><td colspan='6' class='note'>没有结论翻转</td></tr>"

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>跨实现交叉验证</title><style>{_CSS}</style></head><body>
<h1>跨实现交叉验证</h1>
<div class="sub">{_esc(rep['label'])} · 工具版本 {_esc(rep['tool_version'])} · 用例 {rep['cases']}
 · 对齐网格 {rep['grid_dt']:.2f} s · 每场景 {rep['n_per_scenario']} 条</div>
<div class="kpis">
 <div class="kpi"><div class="n">{rep['cases'] - rep['flip_count']}/{rep['cases']}</div><div class="l">{'结论未变' if rep.get('expected_divergence') else '结论一致'}</div></div>
 <div class="kpi"><div class="n">{rep['flip_count']}</div><div class="l">{'感知改变结论' if rep.get('expected_divergence') else '结论翻转'}</div></div>
 <div class="kpi"><div class="n">{rep['flip_rate']*100:.1f}%</div><div class="l">{'改判率' if rep.get('expected_divergence') else '翻转率'}</div></div>
 <div class="kpi"><div class="n">{('影响有限' if rep['flip_rate'] <= 0.05 else '影响显著') if rep.get('expected_divergence') else ('一致' if rep['consistent'] else '有差异')}</div><div class="l">总体判定</div></div>
</div>

<div class="box"><b>{_esc(rep['verdict'])}</b><br>{_esc(rep['disclaimer'])}</div>

{_lag_block(rep)}
<h2>一、轨迹偏差（插值到公共网格后逐点相减）</h2>
<table><thead><tr><th>字段</th><th>含义</th><th>RMSE 中位</th><th>RMSE P95</th><th>RMSE 最大</th><th>容差</th><th>P95 最差倍数</th><th>{'偏差程度' if rep.get('expected_divergence') else '判定'}</th></tr></thead>
<tbody>{''.join(traj_rows)}</tbody></table>
<p class="note">位置/车距容差 max({TRAJ_ABS_FLOOR_M} m, {TRAJ_REL_TOL*100:.1f}%×行程)，速度 max({TRAJ_V_FLOOR_MS} m/s, {TRAJ_V_REL_TOL*100:.0f}%×均速)，加速度 max({TRAJ_A_FLOOR_MS2}, {TRAJ_A_REL_TOL*100:.0f}%×峰值)。判据看 P95，括号内为瞬时最大值——离散事件（切入在某一帧被判进/判出车道）会造成单帧跳变，那是截断误差不是模型差异，但不能藏起来。</p>

<h2>二、KPI 偏差</h2>
<table><thead><tr><th>指标</th><th>相对差 中位</th><th>相对差 最大</th><th>{'偏差（感知差异）' if rep.get('expected_divergence') else f'判定（≤{int(KPI_REL_TOL*100)}%）'}</th></tr></thead>
<tbody>{''.join(kpi_rows)}</tbody></table>
<p class="note">近零量（max_jerk、ttc_min）另设绝对容差 {{'max_jerk': {KPI_ABS_TOL['max_jerk']}, 'ttc_min': {KPI_ABS_TOL['ttc_min']}}}，否则 0.02 与 0.03 会被算成 50% 的偏差。</p>

<h2>三、结论翻转</h2>
<table><thead><tr><th>用例</th><th>场景</th><th>A 判定</th><th>B 判定</th><th>A 最小车距</th><th>B 最小车距</th></tr></thead>
<tbody>{flip_rows}</tbody></table>
<p class="note">结论翻转比数值偏差严重：它意味着“通过”取决于用了哪个实现。这类用例必须逐条人工看。</p>
</body></html>"""


def write(rep: Dict[str, Any], html_path: str, json_path: Optional[str] = None) -> Dict[str, str]:
    hp = Path(html_path)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(render_html(rep), encoding="utf-8")
    out = {"html": str(hp)}
    if json_path:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in rep.items() if k != "results"}
        slim["results"] = [
            {k: v for k, v in r.items() if k not in ("a_metrics", "b_metrics")} for r in rep["results"]
        ]
        jp.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
        out["json"] = str(jp)
    return out
