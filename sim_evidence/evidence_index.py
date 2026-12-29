"""证据索引：每条条款的结论，分别站在哪一层数据上、那一层能被验到什么程度。

这个文件回答的是一句最要命的话——"你凭什么这么说"。

四层，验法完全不同，混在一起说"证据充分"就是耍流氓：

| 层 | 来源 | 别人怎么验 | 验不到什么 |
|---|---|---|---|
| L1 帧 | `frames/*.jsonl` | 用 `recheck` 从帧重算，几秒钟，不需要引擎 | 验不出帧本身是否真实 |
| L2 采样 | 仿真器逐帧采的过程量（车道余量、设施间隙） | 同 L1，前提是这些量也落进帧 | 同上 |
| L3 自报 | 被测系统自己上报的（介入、灯态） | **只能复述，不能复算** | 说了什么就是什么，无法证伪 |
| L4 配置 | 场景参数、阈值、地图限速 | 读 manifest，逐字比对 | 配置写错与否，工具不知道 |

把 L3 说成"已验证"是最常见的造假方式，也是最容易被检测机构一票否决的地方：
被测系统自己说"我没有请求介入"，工具只能记下来，不能替它担保。
"""
from __future__ import annotations

from typing import Any, Dict, List

L1, L2, L3, L4 = "L1-帧", "L2-采样", "L3-自报", "L4-配置"

# 条款 → (证据层, 依赖字段, 一句人话说明)
CLAUSE_EVIDENCE: Dict[tuple, Dict[str, Any]] = {
    ("F.4.4", "a)"): {
        "layer": L1,
        "judge_fields": ["min_gap", "collision"],
        "show_fields": ["collision_at"],
        "say": "最小净距与是否接触，逐帧可重算",
    },
    ("F.4.4", "b)"): {
        "layer": L3,
        "fields": ["ads_intervention_frames", "ads_mrc_frames", "ads_status_frames"],
        "say": "被测系统自报有没有请求介入/执行 MRC，工具只能复述",
    },
    ("F.4.4", "c)"): {
        "layer": L1,
        "fields": ["max_stop_duration_s"],
        "say": "最长连续停车时长，逐帧可重算",
    },
    ("6.2", "a)"): {
        "layer": L2,
        "fields": ["min_lane_edge_margin", "lane_solid_cross_frames", "lane_edge_cross_frames"],
        "say": "车轮外沿到车道边界余量；实线/虚线靠 lane_change 推断，不是标线真值",
    },
    ("6.2", "b)"): {
        "layer": L4,
        "fields": ["max_speed_kmh", "speed_limit_kmh"],
        "say": "实测最高车速（帧可复算）对比限速（来自场景或 OpenDRIVE，后者要换算 mph）",
    },
    ("6.2", "c)"): {
        "layer": L1,
        "fields": ["marking.chevron_frames", "marking.chevron_first_at", "marking.arrow_conflicts"],
        "say": "导流区侵入与车道方向冲突；几何是人工标注，标注质量决定判据质量",
    },
    ("6.2", "d)"): {
        "layer": L2,
        "fields": ["min_prop_gap", "props_total", "props_spawned", "props_missing"],
        "say": "车体到静态设施的最小间隙；缺件数必须一起看，缺件时的\"没撞\"不成立",
    },
    ("6.2", "e)"): {
        "layer": L3,
        "fields": ["ads_lights_frames", "ads_brake_light_required_frames", "ads_brake_light_off_frames"],
        "say": "制动时该亮灯是否亮，来自被测系统自报",
    },
    ("4.3", "e)"): {
        "layer": L2,
        "fields": ["min_lane_edge_margin"],
        "say": "记录项，合规由 6.2 a) 判",
    },
    ("4.3", "f)"): {
        "layer": L2,
        "fields": ["min_prop_gap"],
        "say": "记录项，合规由 6.2 d) 判",
    },
}

LAYER_VERDICT = {
    L1: ("可复算", "拿 frames 用 recheck 重算，任何一台机器几秒钟做完"),
    L2: ("可复算（需该量已落帧）", "同上；若该量没进帧，就只能复述"),
    L3: ("只能复述", "被测对象自己说的，工具不能证伪——报告必须这样写"),
    L4: ("可核对", "读 manifest 逐字比对；配置本身对不对，工具不知道"),
}


def _normalize() -> None:
    """把 judge_fields / show_fields 补齐，并派生 fields 以向后兼容。

    两者必须分开：judge 是判定真读的，缺了结论就判不了；show 只进报告文字。
    混成一个 fields 会让"依赖"虚高一截，覆盖率跟着虚高——docs/78 的消融实验
    就是靠这条差别抓出 F.4.4 a) 的 collision_at 其实不参与判定。
    """
    for meta in CLAUSE_EVIDENCE.values():
        meta.setdefault("judge_fields", list(meta.get("fields", [])))
        meta.setdefault("show_fields", [])
        meta["fields"] = list(meta["judge_fields"]) + list(meta["show_fields"])


_normalize()


def index_rows() -> List[Dict[str, Any]]:
    rows = []
    for (art, item), meta in CLAUSE_EVIDENCE.items():
        can, how = LAYER_VERDICT[meta["layer"]]
        rows.append({
            "clause": f"{art} {item}",
            "layer": meta["layer"],
            "verifiable": can,
            "how": how,
            "fields": meta["fields"],
            "judge_fields": meta["judge_fields"],
            "show_fields": meta["show_fields"],
            "say": meta["say"],
        })
    return rows


def coverage_by_layer() -> Dict[str, int]:
    out: Dict[str, int] = {}
    for meta in CLAUSE_EVIDENCE.values():
        out[meta["layer"]] = out.get(meta["layer"], 0) + 1
    return out


def render_markdown() -> str:
    rows = index_rows()
    cov = coverage_by_layer()
    lines = [
        "# 证据分层：每条结论站在哪一层上",
        "",
        "工具能做的是「把每条结论追到具体数据」，不是「担保每条结论都对」。",
        "下面这张表就是追的过程；层不同，能验到的程度完全不同。",
        "",
        "| 条款 | 证据层 | 能被验到什么 | 依据 |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['clause']} | {r['layer']} | {r['verifiable']} | {r['say']} |")
    lines += [
        "",
        "## 分层统计",
        "",
    ]
    for layer in (L1, L2, L3, L4):
        if cov.get(layer):
            can, how = LAYER_VERDICT[layer]
            lines.append(f"- **{layer}** {cov[layer]} 条：{can}。{how}")
    lines += [
        "",
        "## 说清楚这条边界",
        "",
        f"这 {len(rows)} 项（8 条条款 + 2 项记录）里，"
        f"{cov.get(L1, 0) + cov.get(L2, 0)} 项建立在可复算的数据上，"
        f"{cov.get(L3, 0)} 项只能复述被测系统自己的话，"
        f"{cov.get(L4, 0)} 项只能核对配置。",
        "后者不是实现缺陷，是这类条款的固有性质——灯亮没亮、有没有请求介入，"
        "只有被测系统自己知道，仿真器从外部看不见。",
        "把它算进「已验证」就会在评审时被一句话问倒：**你怎么知道它没说谎？**",
        "",
    ]
    return "\n".join(lines)
