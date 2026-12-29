"""仿真执行适配层：统一接口。

上层（用例生成、判定、证据、报告）只依赖这个接口，不关心底下是
内置运动学模型、CARLA，还是客户的商业仿真器。换引擎不改上层。
"""
from __future__ import annotations

from typing import Any, Dict, Protocol

from ..models import Case, Scenario


class SimulatorAdapter(Protocol):
    name: str

    def run(self, scenario: Scenario, case: Case) -> Dict[str, Any]:
        """执行一条用例，返回 {frames: [...], metrics: {...}}。必须是确定性的。"""
        ...
