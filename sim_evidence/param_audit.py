"""参数有效性表：场景里的参数，在哪个适配器下真的起作用。

为什么需要这个模块：`friction` 曾经"存在但无效"——场景里有这个字段、
mock 引擎读它、报告里也印了它，而 CARLA 适配器只拿它换算内置 IDM 的减速度上限，
一个字节都没传给轮胎。于是"参数敏感性分析"在真机上是对着空气做回归。

这类问题靠读代码很难发现，因为它不是 bug，是**语义漂移**：同一个字段名，
在两个引擎里指的不是同一件事。所以把它显式化成一张表，三处都用：

1. 报告里印出来，评审一眼能看到"这个参数在本适配器下意味着什么"
2. 敏感性分析遇到 `ignored` 的参数直接拒绝出结论，而不是算出个像样的数
3. 测试守着——新增参数必须在这里登记，否则 test 失败

登记一项的判据是：**它有没有改变仿真器里的物理状态或被测系统的输入**。
只进报告的、只进统计的，一律算 `ignored`。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

EFFECTIVE = "effective"      # 真的改变了仿真或被测系统输入
PARTIAL = "partial"          # 只在部分模式/部分量上生效
IGNORED = "ignored"          # 只被读进报告，不影响任何东西

LABEL = {
    EFFECTIVE: "生效",
    PARTIAL: "部分生效",
    IGNORED: "不生效",
}


# 每个参数 × 每个适配器：状态 + 一句话说明"它是怎么生效的"
PARAMS: Dict[str, Dict[str, Any]] = {
    "friction": {
        "label": "路面附着系数",
        "mock": (EFFECTIVE, "进运动学模型的附着极限，直接决定最大可用减速度"),
        "carla": (EFFECTIVE, "写入四个车轮的 tire_friction（×4.0 线性映射，可按 deploy/calibrate-friction.py 实测替换）"),
    },
    "sensor_delay": {
        "label": "感知延迟",
        "mock": (EFFECTIVE, "观测整体滞后，控制基于旧状态"),
        "carla": (EFFECTIVE, "在环链路把观测缓冲 N 帧再发给被测 ADS（N=round(delay/dt)），控制因此滞后"),
    },
    "ego_speed_ratio": {
        "label": "自车期望速度比例",
        "mock": (EFFECTIVE, "乘到期望速度上，改变巡航速度"),
        "carla": (EFFECTIVE, "同时进 v_des 与握手的 ego.v0——只进前者的话，被测 ADS 拿到的初速还是原始值"),
    },
    "cutin_time": {
        "label": "切入触发时刻",
        "mock": (EFFECTIVE, "改变目标车开始横移的时刻"),
        "carla": (EFFECTIVE, "覆盖 actor.lane_change_at，改变目标车开始横移的时刻"),
    },
    "cutin_duration": {
        "label": "切入持续时长",
        "mock": (EFFECTIVE, "覆盖 actor.lane_change_duration，改变横移时长与横向速度"),
        "carla": (EFFECTIVE, "覆盖 actor.lane_change_duration，改变横移速率与所需横向加速度"),
    },
}

# 参数生效了，不等于它的物理路径就是对的。这一段是必须跟着参数表一起读的。
KNOWN_LIMIT = (
    "横移仍由位置/速度驱动，不产生轮胎侧偏力与车身侧倾："
    "cutin_duration 改变的是横移速率（因而改变所需横向加速度），"
    "而不是通过转向产生横向加速度。这一条影响「目标车轨迹有多真」，不影响「参数是否被忽略」。"
)

# 已知的、非参数的空间（放在这里是为了让读者知道"还有别的东西会变"）
NON_PARAM_NOTE = (
    "场景本身的结构量（初速 v0、初始距离 s0、限速、时长）不属于参数空间，"
    "它们每次跑都按场景文件原样生效，不受参数扫描影响。"
)


def rows(adapter: str) -> List[Dict[str, str]]:
    """按适配器列出每个参数的有效性。未登记的参数 adapter 会拿到 ignored。"""
    key = "carla" if adapter == "carla" else "mock"
    out: List[Dict[str, str]] = []
    for name, spec in PARAMS.items():
        state, note = spec.get(key, (IGNORED, "该适配器没有实现这个参数"))
        out.append({
            "param": name,
            "label": spec["label"],
            "state": state,
            "state_label": LABEL.get(state, state),
            "note": note,
        })
    return out


def state_of(param: str, adapter: str) -> str:
    key = "carla" if adapter == "carla" else "mock"
    spec = PARAMS.get(param)
    if not spec:
        return IGNORED
    return spec.get(key, (IGNORED, ""))[0]


def ignored_params(params: Optional[Dict[str, Any]], adapter: str) -> List[str]:
    """这次跑批里真正被传了、但在本适配器下不生效的参数。"""
    if not params:
        return []
    return [k for k, v in params.items()
            if v is not None and state_of(k, adapter) == IGNORED]


def html(adapter: str, params: Optional[Dict[str, Any]] = None, num: str = "六") -> str:
    """报告里的一节。有失效参数时顶到最前面，因为那会改变结论的解释方式。"""
    rs = rows(adapter)
    ignored = ignored_params(params, adapter)
    color = {EFFECTIVE: "#065f46", PARTIAL: "#92400e", IGNORED: "#b91c1c"}
    body = "".join(
        f"<tr><td class='mono'>{r['param']}</td><td>{r['label']}</td>"
        f"<td style='color:{color[r['state']]};font-weight:600'>{r['state_label']}</td>"
        f"<td class='muted'>{r['note']}</td></tr>"
        for r in rs
    )
    warn = ""
    if ignored:
        warn = (
            "<p class='note' style='border-left:3px solid #b91c1c;padding-left:9px'>"
            f"<b>本次跑批里有 {len(ignored)} 个参数在本适配器下不生效："
            f"{'、'.join(ignored)}</b>。它们没有改变仿真，也没有改变被测系统的输入，"
            "只出现在记录里。任何基于这些参数的敏感性结论、建议值都不成立。</p>"
        )
    return (
        f"<h2>{num}、参数有效性</h2>"
        "<p class='note'>同一个字段名在两个引擎里可能不是一回事，所以逐条登记它<em>怎么</em>生效，"
        "而不是只写“支持”。判据是：有没有改变仿真器的物理状态或被测系统的输入。</p>"
        f"{warn}<table><thead><tr><th>参数</th><th>含义</th><th>本适配器</th><th>如何生效</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
        f"<p class='note' style='border-left:3px solid #92400e;padding-left:9px'>"
        f"<b>生效 ≠ 物理路径对。</b>{KNOWN_LIMIT}</p>"
        f"<p class='note'>{NON_PARAM_NOTE}</p>"
    )
