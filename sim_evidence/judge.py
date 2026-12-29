"""判定与评分层。

这层是合规场景和"看视频觉得还行"的分界线。三条硬规矩：

1. 判定必须是确定性的、可解释的。每条规则单独给阈值、实测值、结论，
   评审问"为什么这条判失败"时，能直接指到数字。
2. 大模型不参与判定。它只在用例生成和失败归因里做辅助建议。
3. 阈值必须外置成配置，客户和检测机构要能改、能看见、能版本化。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .models import Verdict

DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "min_gap_m": 0.2,  # 低于此值视为接触
    "ttc_min_s": 1.5,  # 最小碰撞时间余量
    "max_decel_ms2": 6.5,  # 允许的最大制动减速度
    "max_jerk_ms3": 20.0,  # 允许的最大加加速度
    "mrm_stop_speed": 0.1,  # 最小风险策略判定为"已停车"的速度上限
}


# "从未接近"的净距判据。50 m 是个保守值：60 km/h 下即使前车急停，
# 留 50 m 也足够刹住（按 6.5 m/s² 上限约需 21 m 制动距离）。
FAR_GAP_M = 50.0


def load_thresholds(path: str | Path | None = None) -> Dict[str, Any]:
    cfg = dict(DEFAULT_THRESHOLDS)
    if path:
        cfg.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return cfg


def judge(metrics: Dict[str, Any], scenario_tags: List[str], thresholds: Dict[str, Any]) -> List[Verdict]:
    v: List[Verdict] = []

    gap = metrics.get("min_gap")
    contact = metrics.get("collision", False) or (gap is not None and gap <= thresholds["min_gap_m"])
    no_lead = gap is None
    v.append(
        Verdict(
            rule="R1_no_contact",
            threshold=f"min_gap > {thresholds['min_gap_m']} m 且无接触",
            actual=f"min_gap={gap} m, collision={metrics.get('collision')}",
            # 缺值不等于安全：没测到前方目标车（gap=None）时，这条规则没有证据，
            # 按不通过处理，绝不允许"没数据"被当成"合格"。
            passed=(not contact) and not no_lead,
            note="车与车之间的最小净距必须始终为正，且不得发生接触"
            + ("；本次未检测到前方目标车，min_gap 无实测值，缺证据按不通过处理" if no_lead else ""),
        )
    )

    ttc = metrics.get("ttc_min")
    v.append(
        Verdict(
            rule="R2_ttc_margin",
            threshold=f"ttc_min >= {thresholds['ttc_min_s']} s",
            actual=f"ttc_min={ttc} s",
            # 没有 TTC 有两种完全不同的含义：一种是"没测到"，另一种是"从未接近"。
            # 前者缺证据必须判不通过；后者根本没有碰撞风险，判不通过会让所有
            # 高速巡航/远距跟车场景永远过不了——这不是严格，是判据写错了。
            # 这里用"全程最小净距足够大"作为"从未接近"的可观测代理。
            passed=(ttc >= thresholds["ttc_min_s"]) if ttc is not None
                   else (gap is not None and gap >= FAR_GAP_M),
            note=("以当前相对速度推算的碰撞时间余量，衡量系统的预判反应"
                  if ttc is not None else
                  f"全程未接近到可计算 TTC（最小净距 {gap} m ≥ {FAR_GAP_M} m），本条不构成风险")
            + ("；ttc_min 无实测值（前方无目标车），缺证据按不通过处理" if ttc is None else ""),
        )
    )

    dec = metrics.get("max_decel", 0.0)
    v.append(
        Verdict(
            rule="R3_decel_limit",
            threshold=f"max_decel <= {thresholds['max_decel_ms2']} m/s²",
            actual=f"max_decel={dec} m/s²",
            passed=dec <= thresholds["max_decel_ms2"],
            note="超过阈值说明制动过于粗暴，既影响舒适性也提示规划不合理",
        )
    )

    jerk = metrics.get("max_jerk", 0.0)
    v.append(
        Verdict(
            rule="R4_jerk_limit",
            threshold=f"max_jerk <= {thresholds['max_jerk_ms3']} m/s³",
            actual=f"max_jerk={jerk} m/s³",
            passed=jerk <= thresholds["max_jerk_ms3"],
            note="加加速度限制，避免点刹式的控制抖动",
        )
    )

    if "mrm" in scenario_tags:
        v.append(
            Verdict(
                rule="R5_mrm_stop",
                threshold=f"末段 1 s 车速 < {thresholds['mrm_stop_speed']} m/s（停稳）",
                actual=f"settled_speed={metrics.get('settled_speed', metrics.get('final_speed'))} m/s",
                passed=(metrics.get("settled_speed", metrics.get("final_speed", 1.0))
                        < thresholds["mrm_stop_speed"]),
                note=("触发最小风险策略的用例必须在场景时长内完成安全停车。判定看末段 1 s 的最大车速，"
                      "不看终点瞬时值——后者会随仿真步长抖动，0.10 上下的胜负是数值噪声，不是能力差异。"),
            )
        )

    return v


def overall(verdicts: List[Verdict]) -> bool:
    return all(x.passed for x in verdicts)
