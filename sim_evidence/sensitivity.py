"""参数敏感性自检：采样出来的参数，必须真的影响结果。

这条检查是血换来的：`cutin_time` 被生成进了 16 条口岸场景用例、写进了 manifest、
算进了覆盖度，但引擎从来没读过它——那 16 条用例的轨迹其实只由别的参数区分。
这种"假参数"比参数少更危险：报告上的覆盖度是注水的，而没人看得出来。

所以把"参数敏感性"做成可执行的自检，而不是文档里的一句约定：

    python -m sim_evidence.cli audit
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List

from .adapters import registry
from .evidence import frames_digest
from .generator import generate_cases
from .models import Scenario


def _perturb(value: Any) -> Any:
    if isinstance(value, (int, float)):
        v = float(value)
        return round(v * 0.7, 4) if abs(v) > 1e-6 else 0.5
    return value


def audit_scenario(sc: Scenario, adapter, seed: int = 11) -> List[Dict[str, Any]]:
    case = generate_cases(sc, n=1, seed=seed)[0]
    base = frames_digest(adapter.run(sc, case)["frames"])
    rows: List[Dict[str, Any]] = []
    for key, value in case.params.items():
        variant = replace(case, params=dict(case.params, **{key: _perturb(value)}))
        try:
            digest = frames_digest(adapter.run(sc, variant)["frames"])
            sensitive = digest != base
        except Exception as exc:
            rows.append({"param": key, "sensitive": False, "error": type(exc).__name__})
            continue
        rows.append({"param": key, "value": value, "perturbed": _perturb(value), "sensitive": sensitive})
    return rows


def audit(lib: Dict[str, Scenario], adapter_name: str = "mock", adapter_opts: Dict[str, Any] | None = None) -> Dict[str, Any]:
    adapter = registry.create(adapter_name, adapter_opts or {})
    report: Dict[str, Any] = {"adapter": adapter_name, "scenarios": {}, "dead": []}
    for sid in sorted(lib):
        rows = audit_scenario(lib[sid], adapter)
        report["scenarios"][sid] = rows
        for r in rows:
            if not r.get("sensitive"):
                report["dead"].append({"scenario": sid, "param": r["param"]})
    report["ok"] = not report["dead"]
    return report
