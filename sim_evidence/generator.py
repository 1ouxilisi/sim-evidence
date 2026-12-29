"""用例生成层：参数化 + 域随机化。

一个场景只跑一次说明不了任何问题。真正要证明覆盖度，必须让场景在
"合理边界内"滚动起来：车速、附着系数、切入时刻、传感器延迟、前车减速度，
每个维度取一个区间，组合出成百上千条用例。

随机化必须是可复现的：同 seed + 同场景 = 同用例集合。
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

from .models import Case, Scenario

# 每个参数的取值区间。可以用场景里的 ego.param_space 覆盖。
DEFAULT_SPACE: Dict[str, tuple] = {
    "ego_speed_ratio": (0.85, 1.10),  # 相对限速的比例
    "sensor_delay": (0.0, 0.20),  # 秒
    "friction": (0.55, 0.95),  # 路面附着系数
    "lead_decel": (2.0, 6.5),  # m/s^2
    "cutin_time": (1.0, 3.5),  # 秒
    # 横移时长：只作为默认区间存在，不默认参与采样（见 _needs）。
    # 放进默认采样会改变所有含切入场景的用例集合签名，已交付证据的 run_id
    # 就再也复算不出来了——那比多覆盖一个维度贵得多。
    "cutin_duration": (2.0, 6.0),  # 秒
}


def _needs(sc: Scenario) -> List[str]:
    """按场景结构决定要采样哪些参数，没用的参数不进 manifest。"""
    keys = ["ego_speed_ratio", "sensor_delay", "friction"]
    if any(a.decel_at is not None for a in sc.actors):
        keys.append("lead_decel")
    if any(a.lane_change_at is not None for a in sc.actors):
        keys.append("cutin_time")
        # 只在场景显式声明要扫时长时才加。没声明就不采，保证老场景的
        # 用例集合与 run_id 一个字节都不变。
        if "cutin_duration" in ((sc.ego or {}).get("param_space") or {}):
            keys.append("cutin_duration")
    return keys


def _space_for(sc: Scenario) -> Dict[str, tuple]:
    space = dict(DEFAULT_SPACE)
    override = (sc.ego or {}).get("param_space") or {}
    for k, v in override.items():
        if v is None:
            # 显式置空 = 该场景下这个参数不影响结果，不要采样。
            # 采样了却不影响结果，等于伪造覆盖度——这是比"参数少"更糟的错。
            space.pop(k, None)
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            space[k] = (float(v[0]), float(v[1]))
    # 场景自带天气时，摩擦系数的上界不超过该天气的默认值
    friction_hint = (sc.weather or {}).get("friction")
    if friction_hint is not None and "friction" in space:
        lo, hi = space["friction"]
        space["friction"] = (lo, min(hi, float(friction_hint)))
    return space


def generate_cases(sc: Scenario, n: int = 20, seed: int = 0) -> List[Case]:
    rng = random.Random(seed)
    space = _space_for(sc)
    keys = _needs(sc)
    cases: List[Case] = []
    for i in range(n):
        params: Dict[str, Any] = {}
        for k in keys:
            if k not in space:
                continue
            lo, hi = space[k]
            params[k] = round(rng.uniform(lo, hi), 4)
        # 保证边界被摸到：前两条分别取区间下界与上界
        active = [k for k in keys if k in space]
        if i == 0:
            for k in active:
                params[k] = round(space[k][0], 4)
        elif i == 1:
            for k in active:
                params[k] = round(space[k][1], 4)
        cases.append(
            Case(
                case_id=f"{sc.id}-{i:03d}",
                scenario_id=sc.id,
                params=params,
                seed=seed * 1000 + i,
            )
        )
    return cases
