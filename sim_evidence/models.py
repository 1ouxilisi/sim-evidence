"""数据模型：场景、用例、执行结果、证据快照。

设计原则：
1. 场景描述尽量贴近 OpenSCENARIO 的语义（Road / Weather / Actors / Storyboard），
   但用纯 JSON 表达，便于在没有第三方库的环境里直接加载、diff、哈���。
2. 所有会影响结果的输入（场景、参数、代码版本、随机种子、运行环境）
   都必须能被序列化，这是"可复算"的前提。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class Actor:
    """交通参与者。坐标系为 Frenet：s 为沿道路纵向距离（米），lane 为车道序号。"""

    id: str
    role: str = "lead"  # lead | cutin | cross | ego
    s0: float = 60.0
    v0: float = 16.0  # m/s
    length: float = 4.6
    width: float = 1.85
    lane: int = 0  # 0 表示自车所在车道，正数为左侧车道
    lane_change_at: Optional[float] = None  # 秒；到达该时刻开始向自车车道切入
    lane_change_duration: float = 1.2
    decel_at: Optional[float] = None  # 秒；到达该时刻开始以 decel 减速
    decel: float = 0.0  # m/s^2，正值表示减速

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Actor":
        return cls(**{k: v for k, v in d.items() if k in cls.__annotations__})


@dataclass
class Scenario:
    id: str
    name: str
    description: str
    road: Dict[str, Any] = field(default_factory=dict)
    weather: Dict[str, Any] = field(default_factory=dict)
    actors: List[Actor] = field(default_factory=list)
    # 静态道路基础设施（护栏、锥桶、标志杆、隧道壁）。与 actors 分开是刻意的：
    # actors 是"会动的交通参与者"，参与感知与跟车；props 是"不会动的障碍"，
    # 只用于 6.2 d) 不与基础设施碰撞 与 4.3 f) 外轮廓最小距离。
    # 混在一起会让跟车逻辑把一根锥桶当成前车。
    props: List[Dict[str, Any]] = field(default_factory=list)
    ego: Dict[str, Any] = field(default_factory=dict)
    duration: float = 12.0
    dt: float = 0.05
    tags: List[str] = field(default_factory=list)
    source: Dict[str, Any] = field(default_factory=dict)
    standards: List[str] = field(default_factory=list)
    # 场景类别由标准能见度要求推导，不由作者自封，见 scenario.classify
    scenario_class: str = ""
    class_reason: str = ""
    perception: Dict[str, Any] = field(default_factory=dict)
    # 导向标线几何（6.2 c)）。CARLA 的 OpenDRIVE 没有箭头语义，只能用人工标注，
    # 所以这里同时存 source，报告里要显示"几何是人标的"。
    markings: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Scenario":
        actors = [Actor.from_dict(a) for a in d.get("actors", [])]
        return cls(
            id=d["id"],
            name=d.get("name", d["id"]),
            description=d.get("description", ""),
            road=d.get("road", {}),
            weather=d.get("weather", {}),
            actors=actors,
            props=list(d.get("props", []) or []),
            ego=d.get("ego", {}),
            duration=float(d.get("duration", 12.0)),
            dt=float(d.get("dt", 0.05)),
            tags=list(d.get("tags", [])),
            source=d.get("source", {}),
            standards=list(d.get("standards", [])),
            scenario_class=str(d.get("scenario_class", d.get("class", ""))),
            perception=d.get("perception", {}),
            markings=d.get("markings", {}) or {},
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class Case:
    """一条可执行用例：场景 + 一组具体参数。

    参数是场景的"实例化变量"，也是覆盖度的载体：
    同一场景通过参数化 + 域随机化，可以批量生成成百上千条用例。
    """

    case_id: str
    scenario_id: str
    params: Dict[str, Any]
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Case":
        return cls(
            case_id=d["case_id"],
            scenario_id=d["scenario_id"],
            params=dict(d.get("params", {})),
            seed=int(d.get("seed", 0)),
        )


@dataclass
class Verdict:
    """单条用例的判定结果。每条规则独立给出结论，便于评审逐条追问。"""

    rule: str
    threshold: Any
    actual: Any
    passed: bool
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
