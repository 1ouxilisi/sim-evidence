"""感知能力包络：把"真值感知"降级成"有边界的感知"。

背景：GB/T 47025 §4.2.5 要求工具链具备传感器原始信号级能力或接入传感器硬件。
本工具没有传感器模型，也不可能在没有 GPU 的机器上跑识别网络。但我们能回答一个
更窄、也更真的问题：**当感知只能看到这么多、这么晚、这么准时，规划控制还撑不撑得住？**

这一层刻意不叫"传感器模型"，叫"能力包络"（envelope）：

- 它不产生原始信号，只给出"这一帧有没有探到、探到的位置偏了多少"；
- 它的参数是**上限**语义：探测距离、水平视场、端到端时延、位置噪声、单帧漏检率；
- 它不能替代 4.2.5，只能把"感知"从完全没法评，变成"能评感知退化下的鲁棒性"。

能见度用的是 Koschmieder 的工程近似：能见度 V 是人眼"勉强辨认"的距离，
机器要提前发现才有制动余量，所以有效探测距离取 0.8V 与设备自身量程的较小值。
这是近似，不是物理模型——写在这里，免得以后有人把它当成标定过的传感器模型。
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class SensorProfile:
    """单路前向感知的能力上限。字段名即语义，全部为上限值。"""

    name: str = "front_camera"
    range_m: float = 120.0          # 设备自身探测距离上限
    hfov_deg: float = 60.0          # 水平视场
    latency_s: float = 0.0          # 端到端时延（感知+融合），叠加在场景 sensor_delay 上
    position_noise_m: float = 0.0   # 位置测量噪声（1σ）
    miss_rate_per_frame: float = 0.0  # 单帧漏检概率
    visibility_floor_m: float = 30.0  # 能见度再差也不至于完全失明

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> Optional["SensorProfile"]:
        if not d or d.get("enabled") is False:
            return None
        fields = {k: v for k, v in d.items() if k in cls.__annotations__}
        return cls(**fields)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def effective_range(profile: SensorProfile, visibility_m: Optional[float]) -> float:
    """有效探测距离：设备量程与能见度共同决定。"""
    if not visibility_m:
        return profile.range_m
    return min(profile.range_m, max(profile.visibility_floor_m, 0.8 * float(visibility_m)))


def visibility_penalty(distance: float, eff_range: float) -> float:
    """接近量程边缘时探测概率下降：一半量程内基本满血，边缘线性衰减到 0.5。"""
    if eff_range <= 0:
        return 0.0
    r = max(0.0, min(1.0, distance / eff_range))
    return 1.0 - 0.5 * max(0.0, r - 0.5) / 0.5


def can_see(profile: SensorProfile, distance_m: float, lateral_m: float,
            visibility_m: Optional[float]) -> bool:
    """几何与量程判断：距离、方位是否在包络内。"""
    eff = effective_range(profile, visibility_m)
    if distance_m > eff:
        return False
    bearing = math.degrees(math.atan2(lateral_m, max(distance_m, 1e-6)))
    return abs(bearing) <= profile.hfov_deg / 2.0


def detect(profile: SensorProfile, distance_m: float, lateral_m: float,
           visibility_m: Optional[float], rng: random.Random) -> bool:
    """单帧探测。先过几何，再过概率（漏检率 + 边缘衰减）。"""
    if not can_see(profile, distance_m, lateral_m, visibility_m):
        return False
    eff = effective_range(profile, visibility_m)
    p = (1.0 - profile.miss_rate_per_frame) * visibility_penalty(distance_m, eff)
    return rng.random() < max(0.0, min(1.0, p))


def measure(true_value: float, profile: SensorProfile, rng: random.Random) -> float:
    if profile.position_noise_m <= 0:
        return true_value
    return true_value + rng.gauss(0.0, profile.position_noise_m)


def describe(profile: Optional[SensorProfile], visibility_m: Optional[float]) -> str:
    if profile is None:
        return "真值感知（无感知退化）"
    eff = effective_range(profile, visibility_m)
    tail = f"，能见度 {visibility_m:.0f} m 下有效距离 {eff:.0f} m" if visibility_m else ""
    return (f"{profile.name}：量程 {profile.range_m:.0f} m，视场 ±{profile.hfov_deg/2:.0f}°，"
            f"时延 {profile.latency_s:.2f} s，噪声 {profile.position_noise_m:.2f} m，"
            f"单帧漏检 {profile.miss_rate_per_frame*100:.1f}%{tail}")
