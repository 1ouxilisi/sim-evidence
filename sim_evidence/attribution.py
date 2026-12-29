"""失败归因层：用反事实重跑回答"这条为什么没通过、该改到多少"。

判定只告诉你哪条规则没过，不告诉你该改什么。"制动超标"可能是感知慢了半拍、
可能是车本身刹不住、也可能是这组参数压根超出合理包线——三者的整改方向完全不同。

三层递进，一层不够就上下一层：

1. **单因子**：每次只改一个变量重跑，能翻盘的那个就是主因。
2. **因子组合**：单因子都不翻盘时，两两组合再试。真实瓶颈常是耦合的（感知慢 100 ms
   ＋ 规划贴边 0.3 s），单因子搜不出来不等于无解。
3. **建议值**：找到主因后，沿该因子的可调量做二分搜索，给出"改到多少才过"的临界值。
   报告里给"时距需 ≥ 1.83 s"，比给"规划太贴"有用得多。

| 因子 | 反事实改动 | 可调量 | 若通过说明 |
| --- | --- | --- | --- |
| `perception` | 传感器时延置 0 | 时延上限 | 瓶颈在感知链路 |
| `control` | a_max、b_comfort ×1.5 | 能力倍数 | 顶到车辆执行边界 |
| `planning` | 跟车时距 +0.5 s、最小间距 +1.0 m | 最小可行时距 | 纵向策略贴边 |
| `scenario_severity` | 切入提前 1 s / 前车减速度 ×0.6 | 切入时刻上限 | 场景比常规交通狠 |

四因子都不翻盘且不成对翻盘时：只挂 R3、未接触、间距充足 → `comfort_boundary`
（避撞已完成，是阈值口径问题）；其余 → `scenario_limit`。

成本：mock 单次约 1.5 ms。单因子 4 次、组合 6 次、二分 10 次，一条失败最坏 20 次，
24 条失败合计不到 1 s。CARLA 每次闭环数秒，默认关，`--attribute` 显式打开。
"""
from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import judge as judge_mod
from .models import Case, Scenario

FACTOR_ORDER: Tuple[str, ...] = ("perception", "control", "planning", "scenario_severity")

FACTOR_LABEL = {
    "perception": "感知时延",
    "control": "执行能力",
    "planning": "规划策略",
    "scenario_severity": "场景激进度",
    "combination": "多因子耦合",
    "comfort_boundary": "舒适阈值口径",
    "scenario_limit": "场景/阈值极限",
}

Runner = Callable[[Scenario, Case], Dict[str, Any]]

# 归因时要知道"这个场景到底有没有开感知退化"，由 attribute() 在入口写一次。
# 用模块级变量是因为 _patch_case 的签名被测试和 CLI 共用，不想为此改参数表。
_PERCEPTION_ON: Dict[str, bool] = {"v": False}


# ---------- 因子落地：把"因子"翻译成具体的参数改动 ----------

def _patch_case(params: Dict[str, Any], factor: str) -> Tuple[Dict[str, Any], bool]:
    """返回 (新参数, 是否适用)。不适用的因子不参与归因，避免造假证据。"""
    p = dict(params)
    if factor == "perception":
        # 两个旋钮一起关：时延归零 + 关掉感知退化。只关时延的话，
        # 漏检/噪声造成的失败会被错记成"规划不行"，整改方向直接跑偏。
        p["sensor_delay"] = 0.0
        p["perception_off"] = True
        return p, ("sensor_delay" in params) or bool(_PERCEPTION_ON.get("v"))
    if factor == "scenario_severity":
        if "cutin_time" in params:
            # 方向：同一 s0 下切入越晚，留给自车的反应时间越少，是更狠而不是更轻
            p["cutin_time"] = round(max(0.5, float(params["cutin_time"]) - 1.0), 3)
            return p, True
        if "lead_decel" in params:
            p["lead_decel"] = round(float(params["lead_decel"]) * 0.6, 3)
            return p, True
        return p, False
    return p, True


def _patch_scenario(sc: Scenario, factor: str, scale: float = 1.5, gap: float = 0.5) -> Scenario:
    ego = dict(sc.ego or {})
    if factor == "control":
        ego["a_max"] = float(ego.get("a_max", 2.8)) * scale
        ego["b_comfort"] = float(ego.get("b_comfort", 3.0)) * scale
    elif factor == "planning":
        ego["time_gap"] = float(ego.get("time_gap", 1.4)) + gap
        ego["min_gap"] = float(ego.get("min_gap", 1.8)) + 1.0
    return replace(sc, ego=ego)


def _failed_rules(verdicts: List[Dict[str, Any]]) -> List[str]:
    return [v["rule"] for v in verdicts if not v.get("passed")]


def _run(
    scenario: Scenario,
    case: Case,
    thresholds: Dict[str, Any],
    runner: Runner,
    factor: Optional[str] = None,
):
    params, _ = _patch_case(case.params, factor) if factor else (dict(case.params), True)
    sc = _patch_scenario(scenario, factor) if factor else scenario
    out = runner(sc, Case(case.case_id, case.scenario_id, params, case.seed))
    vs = judge_mod.judge(out["metrics"], sc.tags, thresholds)
    return out, [v.to_dict() for v in vs], judge_mod.overall(vs)


# ---------- 建议值：沿可调量二分 ----------

def _bisect(
    scenario: Scenario,
    case: Case,
    thresholds: Dict[str, Any],
    runner: Runner,
    apply,
    lo: float,
    hi: float,
    feasible_low: bool,
    iters: int = 10,
) -> Optional[float]:
    """在 [lo, hi] 上找临界点。feasible_low=True 表示 lo 端可行，往 hi 逼近边界。"""
    # 先确认"可行的那一端"真的可行，否则二分没有意义
    if feasible_low:
        if not apply(lo):
            return None
    else:
        if not apply(hi):
            return None
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        ok = apply(mid)
        if ok == feasible_low:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def suggest_fix(
    scenario: Scenario,
    case: Case,
    thresholds: Dict[str, Any],
    runner: Runner,
    factor: str,
    base_params: Optional[Dict[str, Any]] = None,
    base_scenario: Optional[Scenario] = None,
) -> Optional[Dict[str, Any]]:
    """给出该因子的临界建议值。base_* 用于"先把别的因子钉住"的场景（组合归因）。"""
    params0 = dict(base_params or case.params)
    scenario = base_scenario or scenario

    def probe(value: float) -> bool:
        params = dict(params0)
        sc = scenario
        if factor == "perception":
            params["sensor_delay"] = round(value, 4)
        elif factor == "planning":
            ego = dict(sc.ego or {})
            ego["time_gap"] = round(value, 4)
            sc = replace(sc, ego=ego)
        elif factor == "control":
            sc = _patch_scenario(sc, "control", scale=value)
        elif factor == "scenario_severity":
            if "cutin_time" in params:
                params["cutin_time"] = round(value, 4)
            elif "lead_decel" in params:
                params["lead_decel"] = round(value, 4)
            else:
                return False
        else:
            return False
        try:
            out, _, passed = _run(sc, Case(case.case_id, case.scenario_id, params, case.seed), thresholds, runner)
            return bool(passed)
        except Exception:
            return False

    if factor == "perception":
        hi = float(params0.get("sensor_delay", 0.2))
        if hi <= 0:
            return None
        v = _bisect(scenario, case, thresholds, runner, probe, 0.0, hi, feasible_low=True)
        if v is None:
            return None
        return {"factor": factor, "knob": "sensor_delay", "unit": "s", "op": "≤", "value": round(v, 3),
                "text": f"感知时延 ≤ {round(v, 2)} s"}

    if factor == "planning":
        base = float((scenario.ego or {}).get("time_gap", 1.4))
        v = _bisect(scenario, case, thresholds, runner, probe, base, base + 1.5, feasible_low=False)
        if v is None:
            return None
        return {"factor": factor, "knob": "time_gap", "unit": "s", "op": "≥", "value": round(v, 3),
                "text": f"跟车时距 ≥ {round(v, 2)} s"}

    if factor == "control":
        v = _bisect(scenario, case, thresholds, runner, probe, 1.0, 2.5, feasible_low=False)
        if v is None:
            return None
        a_max = float((scenario.ego or {}).get("a_max", 2.8)) * v
        return {"factor": factor, "knob": "a_max", "unit": "m/s²", "op": "≥", "value": round(a_max, 2),
                "text": f"驱动/制动能力 ≥ {a_max:.1f} m/s²（当前 {float((scenario.ego or {}).get('a_max', 2.8)):.1f}）"}

    if factor == "scenario_severity":
        if "cutin_time" in params0:
            cur = float(params0["cutin_time"])
            v = _bisect(scenario, case, thresholds, runner, probe, max(0.5, cur - 2.0), cur, feasible_low=True)
            if v is None:
                return None
            return {"factor": factor, "knob": "cutin_time", "unit": "s", "op": "≤", "value": round(v, 3),
                    "text": f"切入时刻 ≤ {round(v, 2)} s（更早给反应时间）"}
        if "lead_decel" in params0:
            cur = float(params0["lead_decel"])
            v = _bisect(scenario, case, thresholds, runner, probe, 0.5, cur, feasible_low=True)
            if v is None:
                return None
            return {"factor": factor, "knob": "lead_decel", "unit": "m/s²", "op": "≤", "value": round(v, 3),
                    "text": f"前车减速度 ≤ {round(v, 2)} m/s²"}
    return None


# ---------- 主入口 ----------

def attribute(
    scenario: Scenario,
    case: Case,
    baseline: Dict[str, Any],
    thresholds: Dict[str, Any],
    runner: Runner,
    factors: Tuple[str, ...] = FACTOR_ORDER,
    try_combinations: bool = True,
    with_fix: bool = True,
) -> Dict[str, Any]:
    """对一条失败用例做归因。baseline 为原始执行结果（需含 metrics / verdicts）。"""
    _PERCEPTION_ON["v"] = bool(getattr(scenario, "perception", None))
    metrics = baseline.get("metrics") or {}
    base_gap = metrics.get("min_gap")
    failed = _failed_rules(baseline.get("verdicts", []))
    trials: List[Dict[str, Any]] = []

    # ---- 第一层：单因子 ----
    for factor in factors:
        params, applicable = _patch_case(case.params, factor)
        if not applicable:
            trials.append({"factor": factor, "skipped": True, "reason": "该场景没有对应参数"})
            continue
        try:
            out, verdicts, passed = _run(scenario, Case(case.case_id, case.scenario_id, params, case.seed),
                                         thresholds, runner, factor)
            gap = out["metrics"].get("min_gap")
            trials.append({
                "factor": factor,
                "passed": bool(passed),
                "failed_rules": _failed_rules(verdicts),
                "min_gap": gap,
                "min_gap_delta": None if (gap is None or base_gap is None) else round(gap - base_gap, 3),
            })
        except Exception as exc:  # 反事实跑挂了不能反过来污染主结论
            trials.append({"factor": factor, "error": type(exc).__name__, "passed": None})

    flippers = [t["factor"] for t in trials if t.get("passed") is True]
    errors = [t["factor"] for t in trials if t.get("error")]

    # ---- 第二层：两两组合 ----
    pair_trials: List[Dict[str, Any]] = []
    pair_hit: Optional[Tuple[str, str]] = None
    if not flippers and try_combinations:
        usable = [f for f in factors if not any(t.get("skipped") for t in trials if t["factor"] == f)]
        for a, b in itertools.combinations(usable, 2):
            try:
                params, _ = _patch_case(case.params, a)
                sc = _patch_scenario(scenario, a)
                params, _ = _patch_case(params, b)
                sc = _patch_scenario(sc, b)
                vs = judge_mod.judge(runner(sc, Case(case.case_id, case.scenario_id, params, case.seed))["metrics"],
                                     sc.tags, thresholds)
                ok = judge_mod.overall(vs)
                pair_trials.append({"pair": f"{a}+{b}", "passed": bool(ok)})
                if ok and pair_hit is None:
                    pair_hit = (a, b)
            except Exception as exc:
                pair_trials.append({"pair": f"{a}+{b}", "error": type(exc).__name__, "passed": None})

    # ---- 定主因 ----
    fix = None
    if flippers:
        primary = flippers[0]
        confidence = "high" if len(flippers) == 1 else "medium"
        if with_fix:
            fix = suggest_fix(scenario, case, thresholds, runner, primary)
    elif pair_hit:
        primary = "combination"
        confidence = "high"
        if with_fix:
            # 组合里取"更像可调项"的那个给建议值，其余因子钉在反事实取值上
            # 优先拿"场景侧"的因子给建议值（跟车时距这类），感知/场景侧都能给
            anchor = "planning" if "planning" in pair_hit else pair_hit[0]
            other = pair_hit[1] if anchor == pair_hit[0] else pair_hit[0]
            params_anchor, _ = _patch_case(case.params, other)
            sc_anchor = _patch_scenario(scenario, other)
            fix = suggest_fix(scenario, case, thresholds, runner, anchor,
                              base_params=params_anchor, base_scenario=sc_anchor)
            if fix:
                fix["text"] += f"（前提：{FACTOR_LABEL[other]}按反事实值调整）"
    elif failed == ["R3_decel_limit"] and not metrics.get("collision"):
        primary, confidence = "comfort_boundary", "medium"
        dec = metrics.get("max_decel")
        cur = float(thresholds.get("max_decel_ms2", 6.5))
        if with_fix and isinstance(dec, (int, float)) and dec > cur:
            fix = {"factor": primary, "knob": "max_decel_ms2", "unit": "m/s²", "op": "≥", "value": round(float(dec), 2),
                   "text": f"R3 阈值需 ≥ {float(dec):.2f} m/s²（当前 {cur:g}），或把避撞工况单列极限规则"}
    else:
        primary, confidence = "scenario_limit", "low" if errors else "medium"

    return {
        "primary": primary,
        "primary_label": FACTOR_LABEL[primary],
        "confidence": confidence,
        "flipped_by": flippers or (list(pair_hit) if pair_hit else []),
        "failed_rules": failed,
        "trials": trials,
        "pair_trials": pair_trials,
        "fix": fix,
        "note": _note(primary, metrics, trials, fix, pair_hit),
    }


def _note(primary: str, metrics: Dict[str, Any], trials: List[Dict[str, Any]],
          fix: Optional[Dict[str, Any]], pair_hit: Optional[Tuple[str, str]]) -> str:
    tip = f" 建议：{fix['text']}。" if fix else ""
    if primary == "perception":
        return "传感器时延置 0 即通过：瓶颈在感知链路，先查时延与融合滞后，别去改规划参数。" + tip
    if primary == "control":
        return "能力上限抬高后通过：已顶到车辆执行边界，属底盘/制动能力约束，不是算法 bug。" + tip
    if primary == "planning":
        return "放宽跟车时距后通过：纵向策略贴边，属标定问题。" + tip
    if primary == "scenario_severity":
        return "把切入提前或降低前车减速度后通过：这组参数比常规交通更激进，应校核场景分布而不是改代码。" + tip
    if primary == "combination":
        names = "、".join(FACTOR_LABEL[x] for x in (pair_hit or ()))
        return f"单因子都不翻盘，{names}同时改才通过：典型耦合瓶颈，整改要按组合做，单独调一项看不出效果。" + tip
    if primary == "comfort_boundary":
        return "只挂 R3 且未接触、间距充足：避撞已完成，只是减速度越过舒适边界。建议把 R3 拆成舒适/极限两条规则，别用一个数同时管两件事。"
    gap = metrics.get("min_gap")
    best = max((t for t in trials if isinstance(t.get("min_gap_delta"), (int, float))),
               key=lambda t: t["min_gap_delta"], default=None)
    tail = (f"单项最好只把最小间距抬高 {best['min_gap_delta']} m"
            if best and best["min_gap_delta"] > 0 else "四项均无实质改善")
    hit = "且已发生接触" if metrics.get("collision") else ""
    return f"四项反事实与两两组合均未翻盘{hit}（{tail}）：这组参数在当前阈值下就是过不了，要动的是场景分布或阈值。"
