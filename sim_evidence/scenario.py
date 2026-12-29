"""场景资产层：加载、校验、哈希、索引。

场景是资产，不是配置。所以每个场景都必须带上：
- 来源（source）：事故、接管、路测、人工构造 —— 来源本身就是证据；
- 标签（tags）：道路类型、天气、参与者、交互意图，用于覆盖度统计；
- 标准条款（standards）：这个场景服务于哪几条法规要求。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

from .models import Scenario


class ScenarioError(ValueError):
    pass


# GB/T 47025 §5.3.4：搭建具体试验场景时，能见度应设置为良好。
# 标准没给"良好"的数值。这里取气象上的口径（10 km 以上为良好）再保守一档，
# 低于 1 km 一律不算标准具体场景——宁可把标准集做小，也不把自造场景混进去。
STANDARD_MIN_VISIBILITY_M = 1000.0
CLASSES = ("standard", "generalized")


def classify(sc: Scenario, min_visibility: float = STANDARD_MIN_VISIBILITY_M) -> tuple[str, str]:
    """判定场景能不能计入表 1 的具体场景覆盖。

    类别由能见度**算**出来，不采信作者声明：声明成 standard 但能见度 60 m 的场景，
    是报告里最危险的东西——它看起来合规，跑出来的数还很好看。
    """
    vis = (sc.weather or {}).get("visibility_m")
    declared = sc.scenario_class
    if vis is None:
        computed, reason = "generalized", "未声明能见度，无法证明满足 5.3.4，按泛化场景处理"
    elif float(vis) >= min_visibility:
        computed, reason = "standard", f"能见度 {float(vis):.0f} m ≥ {min_visibility:.0f} m，符合 5.3.4"
    else:
        computed, reason = "generalized", (
            f"能见度 {float(vis):.0f} m < {min_visibility:.0f} m，不满足 5.3.4，"
            "只能作为 5.2.2 允许的泛化场景")
    if declared and declared != computed:
        reason += f"（场景文件声明为 {declared}，已按标准降级）"
    return computed, reason


def load_scenario(path: str | Path) -> Scenario:
    p = Path(path)
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    sc = Scenario.from_dict(data)

    if not sc.actors:
        raise ScenarioError(f"{p.name}: 场景必须至少包含一个交通参与者")
    if not sc.ego:
        raise ScenarioError(f"{p.name}: 缺少 ego 参数")
    if sc.duration <= 0 or sc.dt <= 0:
        raise ScenarioError(f"{p.name}: duration / dt 必须为正数")
    if sc.dt > 0.2:
        raise ScenarioError(f"{p.name}: dt 过大（>0.2s），判定精度不足，建议 0.02—0.1s")

    sc.scenario_class, sc.class_reason = classify(sc)
    if sc.perception:
        from .perception import SensorProfile

        SensorProfile.from_dict(sc.perception)  # 早失败：参数写错别等到跑一半才发现

    # 把文件哈希挂到场景对象上，供证据链使用
    sc.source.setdefault("file", p.name)
    sc.source["sha256"] = hashlib.sha256(raw).hexdigest()
    return sc


def load_library(root: str | Path) -> Dict[str, Scenario]:
    """加载场景库，返回 id -> Scenario。

    root 可以是目录（加载其中所有 *.json），也可以是单个场景文件。
    传单个文件是自然用法——跑一条条款、复现一个用例时都会这么做；
    早先只处理目录，传文件会静默得到空库，然后在"场景不存在"上绕远路（docs/63）。
    """
    lib: Dict[str, Scenario] = {}
    root = Path(root)
    paths = [root] if root.is_file() else sorted(root.glob("*.json"))
    for path in paths:
        if path.name.startswith("."):
            continue
        sc = load_scenario(path)
        if sc.id in lib:
            raise ScenarioError(f"场景 id 重复：{sc.id}")
        lib[sc.id] = sc
    return lib


def describe_coverage(lib: Dict[str, Scenario]) -> Dict[str, List[str]]:
    """按标签统计覆盖度，报告里用来回答"到底覆盖了什么"。"""
    cov: Dict[str, List[str]] = {}
    for sc in lib.values():
        for tag in sc.tags:
            cov.setdefault(tag, []).append(sc.id)
    return {k: sorted(v) for k, v in sorted(cov.items())}
