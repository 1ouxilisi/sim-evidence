"""执行适配器注册表。

调度层只认名字，不认识具体引擎。加一个引擎就是在这里注册一行，
worker 进程按名字在本地创建实例，避免把连接对象跨进程序列化。
"""
from __future__ import annotations

import math
from typing import Any, Dict

from .mock_sim import run as mock_run


class _MockAdapter:
    """内置运动学引擎。

    可以挂两个"变体开关"，专门用于跨实现交叉验证：
      dt          —— 覆盖仿真步长，用来验证数值实现（步长减半结论变不变）
      truth_only  —— 强制关掉感知退化，等价于真值感知
    默认两个开关都关，就是原来的 mock。
    """

    name = "mock"
    deterministic = True  # 纯运动学计算，可做帧级哈希比对

    def __init__(self, dt: float | None = None, truth_only: bool = False, t_shift: float = 0.0,
                 pose_yaw: float = 0.0, pose_dx: float = 0.0, pose_dy: float = 0.0):
        self.dt = float(dt) if dt else None
        self.truth_only = bool(truth_only)
        # 时间戳整体平移，用来模拟"两个引擎 tick 相位不同"——只有时间轴动，物理不动
        self.t_shift = float(t_shift)
        # 出生位姿整体偏移，用来模拟"两套实现的 spawn 点差半米、航向差一度"。
        # 注意这是刚体变换：所有位置一起转、一起移，动力学一点没变。
        self.pose_yaw = float(pose_yaw)
        self.pose_dx = float(pose_dx)
        self.pose_dy = float(pose_dy)

    def run(self, scenario, case):
        if self.dt:
            from dataclasses import replace

            scenario = replace(scenario, dt=self.dt)
        if self.truth_only:
            from dataclasses import replace

            params = dict(case.params)
            params["perception_off"] = True
            case = replace(case, params=params)
        out = mock_run(scenario, case)
        if self.t_shift or self.pose_yaw or self.pose_dx or self.pose_dy:
            out = dict(out)
            out["frames"] = [self._shift(f) for f in out["frames"]]
        return out

    def _shift(self, f):
        g = dict(f)
        if self.t_shift:
            g["t"] = round(float(g["t"]) + self.t_shift, 6)
        if self.pose_yaw or self.pose_dx or self.pose_dy:
            r = math.radians(self.pose_yaw)
            c, s = math.cos(r), math.sin(r)
            for p in ("ego", "lead"):
                x, y = g.get(f"{p}_x"), g.get(f"{p}_y")
                if x is None or y is None:
                    continue
                g[f"{p}_x"] = round(c * float(x) - s * float(y) + self.pose_dx, 4)
                g[f"{p}_y"] = round(s * float(x) + c * float(y) + self.pose_dy, 4)
            if g.get("ego_yaw") is not None:
                g["ego_yaw"] = round(float(g["ego_yaw"]) + self.pose_yaw, 4)
        return g


class _SlowMockAdapter:
    """压测专用：在运动学模型上叠加固定耗时，模拟真实引擎的单条成本。

    只用于容量评估，不参与业务判定。真实场景下用它算出"多少 worker 能压到多少小时"。
    """

    name = "slowmock"
    deterministic = True

    def __init__(self, delay: float = 0.05):
        self.delay = float(delay)

    def run(self, scenario, case):
        import time

        time.sleep(self.delay)
        return mock_run(scenario, case)


class _SilAdapter:
    """软件在环：激光雷达 + AEB/ACC + 运动学，替代"自车全知"的 IDM。

    与 mock 的差别只有被测系统那一侧：场景、判定、证据链一律不动。
    所以两边跑同一条用例，得到的就是"开环 vs 闭环"的干净对照。
    """

    name = "sil"
    deterministic = True   # 随机数由 case.seed 定种子，同种子同轨迹

    def __init__(self, dt: float | None = None):
        self.dt = float(dt) if dt else None

    def run(self, scenario, case):
        from .. import sil as sil_mod

        if self.dt:
            from dataclasses import replace

            scenario = replace(scenario, dt=self.dt)
        return sil_mod.run(scenario, case)


def create(name: str, options: Dict[str, Any] | None = None):
    options = options or {}
    if name == "mock":
        return _MockAdapter(dt=options.get("dt"), truth_only=bool(options.get("truth_only", False)),
                            t_shift=float(options.get("t_shift", 0.0)),
                            pose_yaw=float(options.get("pose_yaw", 0.0)),
                            pose_dx=float(options.get("pose_dx", 0.0)),
                            pose_dy=float(options.get("pose_dy", 0.0)))
    if name == "sil":
        return _SilAdapter(dt=options.get("dt"))
    if name == "slowmock":
        return _SlowMockAdapter(float(options.get("delay", 0.05)))
    if name == "carla":
        from .carla_adapter import CarlaAdapter

        return CarlaAdapter(
            host=options.get("host", "127.0.0.1"),
            port=int(options.get("port", 2000)),
            timeout=float(options.get("timeout", 20.0)),
            default_map=options.get("map", "Town05"),
            use_tm=bool(options.get("use_tm", True)),
            tm_port=int(options.get("tm_port", 8000)),
            spawn_index=int(options.get("spawn", 0)),
            ads_host=options.get("ads_host"),
            ads_port=int(options.get("ads_port", 9009)),
            ads_timeout=float(options.get("ads_timeout", 0.10)),
        )
    raise ValueError(f"未知的执行引擎：{name}")
