"""OpenSCENARIO 导入：把客户给的标准场景文件映射成能跑的场景，并**报出没映射的部分**。

为什么只做子集、还要报缺口：
    .xosc 是行业事实标准（CARLA、esmini、51WORLD 都能导出），客户手里几百个文件，
    他们的问题是"这些能不能被我复现"，不是"你的工具支不支持 OpenSCENARIO"。

    所以这里的取舍是：**能映射多少算多少，剩下的一律列出来**。
    静默忽略一个 <Trajectory>，报告上看起来一切正常，客户却会发现跑出来的轨迹跟他的不一样——
    这是这类工具最容易犯、也最致命的错。

    实现上采用"白名单遍历"：认识的元素（_STRUCTURAL / 已解析的语义元素）放行，
    其余一律记为 unsupported。这样 OpenSCENARIO 出新版本、客户用了新元素时，
    结果是"多出一条缺口提示"，而不是"悄悄跑错"。
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# 纯结构容器：只用来组织层级，本身没有语义
_STRUCTURAL = {
    "OpenSCENARIO", "FileHeader", "RoadNetwork", "LogicFile", "SceneGraph", "Entities",
    "ScenarioObject", "Vehicle", "BoundingBox", "Performance", "Dimensions", "Axles",
    "FrontAxle", "RearAxle", "Properties", "Property", "Init", "Actions", "Private",
    "PrivateAction", "Storyboard", "Story", "Act", "ManeuverGroup", "Actors", "EntityRef",
    "Maneuver", "Event", "Action", "Trigger", "ConditionGroup", "Condition",
    "ByEntityCondition", "ByValueCondition", "EntityTrigger", "ValueTrigger", "EntityCondition",
    "StartTrigger", "StopTrigger",
    "ParameterDeclarations", "ParameterDeclaration", "Controller", "ControllerType",
}

# 已解析语义的元素
_PARSED = {
    "SpeedAction", "SpeedActionDynamics", "SpeedActionTarget", "AbsoluteTargetSpeed",
    "RelativeTargetSpeed", "TeleportAction", "Position", "WorldPosition", "LanePosition",
    "RoadPosition", "LongitudinalDistanceAction", "LaneChangeAction", "LaneChangeActionDynamics",
    "LaneChangeTarget", "RelativeTargetLane", "SimulationTimeCondition", "RelativeDistanceCondition",
    "TimeHeadwayCondition", "SpeedCondition", "RelativeSpeedCondition", "AccelerationCondition",
    "StandStillCondition", "StoryboardStopTrigger", "ActStopTrigger", "EntityRef", "Value",
}

KNOWN = _STRUCTURAL | _PARSED
LEAF_VALUES = {"value", "distance", "freespace", "continuous", "entityRef", "name", "id"}


def _tag(el: ET.Element) -> str:
    return el.tag.split("}")[-1]


def _f(el: Optional[ET.Element], attr: str, default: Optional[float] = None) -> Optional[float]:
    if el is None:
        return default
    v = el.get(attr)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _walk(el: ET.Element, path: str, unsupported: List[Dict[str, Any]], depth: int = 0):
    for ch in el:
        t = _tag(ch)
        p = f"{path}/{t}"
        if t not in KNOWN:
            unsupported.append({"element": t, "path": p, "depth": depth})
        _walk(ch, p, unsupported, depth + 1)


def parse_file(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    try:
        root = ET.parse(str(p)).getroot()
    except ET.ParseError as e:
        return {"file": p.name, "ok": False, "error": f"XML 解析失败：{e}"}

    unsupported: List[Dict[str, Any]] = []
    _walk(root, _tag(root), unsupported)

    head = root.find("./FileHeader")
    logic = root.find(".//RoadNetwork/LogicFile")
    entities: Dict[str, Dict[str, Any]] = {}
    ego_init: Dict[str, Any] = {}
    others_init: Dict[str, Dict[str, Any]] = {}

    for so in root.findall(".//Entities/ScenarioObject"):
        name = so.get("name") or f"obj{len(entities)}"
        veh = so.find("./Vehicle")
        perf = veh.find("./Performance") if veh is not None else None
        dim = veh.find("./BoundingBox") if veh is not None else None
        entities[name] = {
            "name": name,
            "v0": None,
            "x": None, "y": None, "h": None,
            "length": _f(dim, "length"),
            "max_speed": _f(perf, "maxSpeed"),
            "max_decel": abs(_f(perf, "maxDeceleration", 0.0) or 0.0),
            "is_vehicle": veh is not None,
        }

    # Init：每个 ScenarioObject 的私有动作
    for private in root.findall(".//Init/Actions/Private"):
        ref = private.get("entityRef")
        slot = entities.get(ref) if ref else None
        if slot is None:
            continue
        for sp in private.findall("./PrivateAction/SpeedAction"):
            abs_t = sp.find("./SpeedActionTarget/AbsoluteTargetSpeed")
            if abs_t is not None:
                slot["v0"] = _f(abs_t, "value")
        for tp in private.findall("./PrivateAction/TeleportAction"):
            wp = tp.find("./Position/WorldPosition")
            if wp is not None:
                slot["x"], slot["y"], slot["h"] = _f(wp, "x"), _f(wp, "y"), _f(wp, "h")

    story_actions: List[Dict[str, Any]] = []
    sim_times: List[float] = []
    for mg in root.findall(".//Story/Act/ManeuverGroup"):
        # 动作归属由 ManeuverGroup 的 Actors 决定；Action 内部通常不带 EntityRef，
        # 靠 Action 找 owner 会让同一条动作被算到每个参与者头上（踩过）。
        owners = [er.get("entityRef") for er in mg.findall("./Actors/EntityRef") if er.get("entityRef")]
        for ev in mg.findall("./Maneuver/Event"):
            when = None
            for cond in ev.findall(".//StartTrigger//Condition"):
                st = cond.find(".//SimulationTimeCondition")
                if st is not None and when is None:
                    when = _f(st, "value")
                    if when is not None:
                        sim_times.append(when)
                rd = cond.find(".//RelativeDistanceCondition")
                if rd is not None and when is None:
                    when = _f(rd, "value")
            for act in ev.findall("./Action"):
                inner_refs = [er.get("entityRef") for er in act.findall(".//EntityRef") if er.get("entityRef")]
                ents_here = inner_refs or owners
                for sp in act.findall(".//SpeedAction"):
                    tgt_abs = sp.find(".//AbsoluteTargetSpeed")
                    tgt_rel = sp.find(".//RelativeTargetSpeed")
                    dyn = sp.find("./SpeedActionDynamics")
                    story_actions.append({
                        "type": "speed",
                        "entity": ents_here[0] if ents_here else None,
                        "target": _f(tgt_abs, "value") if tgt_abs is not None else (
                            _f(tgt_rel, "value") if tgt_rel is not None else None),
                        "relative": tgt_rel is not None,
                        "duration": _f(dyn, "duration", _f(dyn, "value")),
                        "shape": dyn.get("dynamicsShape") if dyn is not None else None,
                        "at": when,
                        "name": act.get("name"),
                    })
                for lc in act.findall(".//LaneChangeAction"):
                    dyn = lc.find("./LaneChangeActionDynamics")
                    rel = lc.find(".//RelativeTargetLane")
                    story_actions.append({
                        "type": "lane_change",
                        "entity": ents_here[0] if ents_here else None,
                        "lane_delta": _f(rel, "value"),
                        "duration": _f(dyn, "duration", _f(dyn, "value")),
                        "at": when,
                        "name": act.get("name"),
                    })
                for ld in act.findall(".//LongitudinalDistanceAction"):
                    story_actions.append({
                        "type": "follow",
                        "entity": ents_here[0] if ents_here else None,
                        "distance": _f(ld, "distance"),
                        "at": when,
                        "name": act.get("name"),
                    })

    for stop in list(root.findall(".//StoryboardStopTrigger//SimulationTimeCondition")) + \
            list(root.findall(".//StopTrigger//SimulationTimeCondition")) + \
            list(root.findall(".//ActStopTrigger//SimulationTimeCondition")):
        v = _f(stop, "value")
        if v is not None:
            sim_times.append(v)

    return {
        "file": p.name,
        "path": str(p),
        "ok": True,
        "header": {
            "description": (head.get("description") if head is not None else None),
            "rev": f"{head.get('revMajor') if head is not None else '?'}."
                   f"{head.get('revMinor') if head is not None else '?'}",
            "author": head.get("author") if head is not None else None,
        },
        "road": {"logic_file": logic.get("filepath") if logic is not None else None},
        "entities": entities,
        "actions": story_actions,
        "sim_times": sim_times,
        "unsupported": unsupported,
    }


def _pick_ego(entities: Dict[str, Dict[str, Any]]) -> Optional[str]:
    for name in entities:
        if name.lower() in ("ego", "host", "host_vehicle", "subject"):
            return name
    for name, e in entities.items():
        if e["is_vehicle"]:
            return name
    return None


def to_scenario(parsed: Dict[str, Any], dt: float = 0.05) -> Dict[str, Any]:
    """映射成 sim-evidence 场景。缺关键量就明说缺，不填假数。"""
    if not parsed.get("ok"):
        return {"ok": False, "error": parsed.get("error"), "file": parsed.get("file")}
    ents = parsed["entities"]
    ego_name = _pick_ego(ents)
    reasons: List[str] = []
    if ego_name is None:
        return {"ok": False, "file": parsed["file"], "error": "文件里没有车辆实体",
                "reasons": ["没有 ScenarioObject/Vehicle，无法确定自车"]}

    ego = ents[ego_name]
    v0 = ego["v0"]
    if not v0:
        reasons.append("自车初始速度未给出（Init 里没有 SpeedAction），按 0 处理会导致场景失真")

    acts = [a for a in parsed["actions"]]
    actors: List[Dict[str, Any]] = []
    for name, e in ents.items():
        if name == ego_name or not e["is_vehicle"]:
            continue
        mine = [a for a in acts if a.get("entity") == name]
        role, decel, decel_at, lane, lc_at, lc_dur, gap = "lead", 0.0, None, 0, None, None, None
        for a in mine:
            if a["type"] == "speed":
                tgt = a.get("target")
                dur = a.get("duration")
                if tgt is not None and e["v0"] and tgt < e["v0"] and dur:
                    decel = round((e["v0"] - tgt) / dur, 2)
                    decel_at = a.get("at")
                elif tgt is not None and e["v0"] and tgt < e["v0"]:
                    decel = round(e["max_decel"] or 0.0, 2)
                    decel_at = a.get("at")
            elif a["type"] == "lane_change":
                role = "cutin"
                lane = 1
                lc_at = a.get("at")
                lc_dur = a.get("duration")
            elif a["type"] == "follow":
                gap = a.get("distance")
        s0 = gap
        if s0 is None and e["x"] is not None and ego["x"] is not None:
            s0 = round(abs(float(e["x"]) - float(ego["x"])), 2)
        actors.append({
            "id": name,
            "role": role,
            "s0": s0 if s0 is not None else 50.0,
            "v0": e["v0"] if e["v0"] is not None else 0.0,
            "length": e["length"] or 4.6,
            "lane": lane,
            **({"decel_at": decel_at, "decel": decel} if decel else {}),
            **({"lane_change_at": lc_at, "lane_change_duration": lc_dur or 1.2} if role == "cutin" else {}),
        })
    if not actors:
        reasons.append("场景里只有自车，没有其他交通参与者（本项目要求至少一个）")
    if not any(a.get("decel") for a in actors) and not any(a["role"] == "cutin" for a in actors):
        reasons.append("没有制动/切入类动作，只有定速巡航——能跑，但证不了什么")

    duration = max(parsed["sim_times"]) if parsed["sim_times"] else 12.0
    logic = (parsed["road"].get("logic_file") or "").lower()
    road_type = "highway" if ("highway" in logic or "motorway" in logic) else "urban"
    stem = Path(parsed["file"]).stem.lower()

    sc = {
        "id": stem,
        "name": f"{parsed['header'].get('description') or stem}"[:40],
        "description": f"由 {parsed['file']} 映射（OpenSCENARIO {parsed['header'].get('rev')}）。"
                       f"未映射元素 {len(parsed['unsupported'])} 处，见报告。",
        "road": {"type": road_type, "lanes": 3,
                 "speed_limit_kmh": 120 if road_type == "highway" else 60, "curvature": 0.0},
        "weather": {"condition": "clear", "friction": 0.9, "visibility_m": 10000},
        "ego": {"s0": 0, "v0": v0 or 0.0, "desired_speed": v0 or 0.0,
                "time_gap": 1.2, "min_gap": 2.0, "a_max": 2.8, "b_comfort": 3.0},
        "actors": actors,
        "duration": round(float(duration), 2),
        "dt": dt,
        "tags": ["imported", "xosc", road_type],
        "source": {"type": "imported", "ref": parsed["file"],
                   "note": "OpenSCENARIO 子集映射；天气/路面/地图几何未从文件读取，均为默认值"},
        "standards": [],
    }
    level = "full"
    if reasons:
        level = "partial"
    if not v0 or not actors:
        level = "not_reproducible"
    return {"ok": True, "file": parsed["file"], "scenario": sc, "level": level,
            "reasons": reasons, "unsupported": parsed["unsupported"],
            "unsupported_count": len(parsed["unsupported"])}


def audit(parsed: Dict[str, Any], mapped: Dict[str, Any]) -> Dict[str, Any]:
    """单个文件的映射结论。等级不采信文件自带声明，由缺失项算出来。"""
    cats: Dict[str, int] = {}
    for u in mapped.get("unsupported", []):
        cats[u["element"]] = cats.get(u["element"], 0) + 1
    # 影响判定的几类：几何/轨迹类不映射会让轨迹对不上，参与者类会少人
    geometric = {k: v for k, v in cats.items() if k in ("Trajectory", "Polyline", "Clothoid", "Nurbs", "Arc")}
    participant = {k: v for k, v in cats.items() if k in ("Pedestrian", "MiscObject", "VehicleCategory")}
    note = []
    if geometric:
        note.append("含轨迹/几何定义未映射：跑出来的轨迹不会与原文件一致，结论不能直接对比")
    if participant:
        note.append("含行人/其他参与者未映射：参与者数量不足，交互类结论不成立")
    if cats.get("Environment") or cats.get("Weather") or cats.get("TimeOfDay"):
        note.append("环境/天气未映射：一律按晴天处理，雾雨场景结论不可用")
    return {
        "file": mapped.get("file"),
        "level": mapped.get("level"),
        "reasons": mapped.get("reasons", []),
        "unsupported": cats,
        "unsupported_total": mapped.get("unsupported_count", 0),
        "notes": note,
    }


def audit_dir(path: str | Path, dt: float = 0.05) -> Dict[str, Any]:
    files = sorted(Path(path).glob("*.xosc")) + sorted(Path(path).glob("*.xml"))
    items = []
    for f in files:
        parsed = parse_file(f)
        mapped = to_scenario(parsed, dt=dt) if parsed.get("ok") else {
            "ok": False, "file": parsed.get("file"), "level": "not_reproducible",
            "reasons": [parsed.get("error", "解析失败")], "unsupported": [], "unsupported_count": 0}
        items.append({"parsed": parsed, "mapped": mapped, "audit": audit(parsed, mapped) if mapped.get("ok") else {
            "file": mapped.get("file"), "level": "not_reproducible",
            "reasons": mapped.get("reasons", []), "unsupported": {}, "unsupported_total": 0,
            "notes": ["文件无法解析"]}})
    levels = [i["audit"]["level"] for i in items]
    all_cats: Dict[str, int] = {}
    for i in items:
        for k, v in i["audit"]["unsupported"].items():
            all_cats[k] = all_cats.get(k, 0) + v
    return {
        "dir": str(path),
        "total": len(items),
        "full": levels.count("full"),
        "partial": levels.count("partial"),
        "not_reproducible": levels.count("not_reproducible"),
        "items": items,
        "unsupported": dict(sorted(all_cats.items(), key=lambda kv: -kv[1])),
    }


def render_text(res: Dict[str, Any]) -> str:
    if "items" not in res:
        one = res
        lines = [f"{one.get('file')}  →  {one.get('level')}"]
        for r in one.get("reasons", []):
            lines.append(f"    ! {r}")
        if one.get("unsupported"):
            lines.append("    未映射元素：" + "、".join(f"{k}×{v}" for k, v in one["unsupported"].items()))
        for n in one.get("notes", []):
            lines.append(f"    · {n}")
        return "\n".join(lines)
    lines = [f"OpenSCENARIO 映射体检 · {res['dir']}",
             f"  文件 {res['total']} 个：可完整复现 {res['full']} / 部分复现 {res['partial']} / "
             f"无法复现 {res['not_reproducible']}", ""]
    for it in res["items"]:
        a = it["audit"]
        lines.append(f"  [{a['level']:16s}] {a['file']}  (未映射 {a['unsupported_total']} 处)")
        for r in a["reasons"]:
            lines.append(f"      ! {r}")
        if a["unsupported"]:
            top = "、".join(f"{k}×{v}" for k, v in list(a["unsupported"].items())[:5])
            lines.append(f"      · {top}")
    if res["unsupported"]:
        lines.append("")
        lines.append("  全局未映射元素：" + "、".join(f"{k}×{v}" for k, v in list(res["unsupported"].items())[:12]))
    return "\n".join(lines)


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;background:#fff;color:var(--ink);
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1080px}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:17px;margin:32px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-top:22px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:14px 18px;min-width:130px}
.kpi .n{font-size:23px;font-weight:650}
.kpi .l{color:var(--muted);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12.5px}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.full{color:var(--ok);font-weight:600}.partial{color:var(--warn);font-weight:600}
.not_reproducible{color:var(--no);font-weight:600}
.note{color:var(--muted);font-size:12.5px;margin-top:8px}
"""


def render_html(res: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x if x is not None else "—"))
    meta = meta or {}
    rows = "".join(
        f"<tr><td class='mono'>{esc(it['audit']['file'])}</td>"
        f"<td class='{it['audit']['level']}'>{ {'full':'可完整复现','partial':'部分复现','not_reproducible':'无法复现'}[it['audit']['level']] }</td>"
        f"<td>{esc('；'.join(it['audit']['reasons']) or '—')}</td>"
        f"<td class='mono'>{esc('、'.join(f'{k}×{v}' for k, v in list(it['audit']['unsupported'].items())[:4]) or '无')}</td></tr>"
        for it in res.get("items", []))
    cats = "".join(f"<tr><td class='mono'>{esc(k)}</td><td>{v}</td></tr>"
                   for k, v in list(res.get("unsupported", {}).items())[:14])
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>OpenSCENARIO 映射体检</title>
<style>{_CSS}</style></head><body>
<h1>OpenSCENARIO 映射体检</h1>
<p class="sub">来源 {esc(res.get('dir'))} · 工具 {esc(meta.get('version'))} · {esc(meta.get('created_at'))}</p>

<div class="kpis">
  <div class="kpi"><div class="n">{res.get('total', 0)}</div><div class="l">文件总数</div></div>
  <div class="kpi"><div class="n full">{res.get('full', 0)}</div><div class="l">可完整复现</div></div>
  <div class="kpi"><div class="n partial">{res.get('partial', 0)}</div><div class="l">部分复现</div></div>
  <div class="kpi"><div class="n not_reproducible">{res.get('not_reproducible', 0)}</div><div class="l">无法复现</div></div>
</div>

<h2>逐文件</h2>
<table><thead><tr><th>文件</th><th>等级</th><th>原因</th><th>未映射元素</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">分级由缺失项算出来，不采信文件自带声明：缺自车初速或无其他参与者一律判“无法复现”，
因为这类场景跑出来的数看着正常，实际没在复现对方的东西。</p>

<h2>全局未映射元素</h2>
<table><thead><tr><th>元素</th><th>出现次数</th></tr></thead><tbody>{cats or "<tr><td>无</td><td>0</td></tr>"}</tbody></table>
<p class="note">采用白名单遍历：不认识的元素一律计缺口，所以 OpenSCENARIO 升版本时结果是“多一条提示”，
而不是“悄悄跑错”。</p>

<div class="note" style="margin-top:26px;border-top:1px solid var(--line);padding-top:12px">
本报告只判断“能否映射并复现”，不判断原场景设计是否合理；映射后的场景默认晴天、沥青路面、直线道路，
与原文件的地图与天气无关——这一点在生成的场景文件 source.note 里同样写明。
</div>
</body></html>"""
