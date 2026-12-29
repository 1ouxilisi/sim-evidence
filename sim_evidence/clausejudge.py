"""条款级符合性判定：把标准原文落成"能跑的三态判定"。

与 judge.py 的分工（两者不能互相冒充）：

- judge.py 判"这一局跑得安不安全"，用的是工具自己的内部阈值（R1-R4）。
  R2/R3 不合格说明余量小，但它不是标准条款，不能写进"符合性结论"。
- 本模块判"这一局能不能作为某条款的合格证据"，用的是标准原文的判据（S*）。

四态，缺一不可：

  pass            有数据、判据明确、满足
  fail            有数据、判据明确、不满足
  not_applicable  本场景不涉及该要求（例如场景里根本没布置基础设施）
  not_evaluable   场景涉及、判据明确，但当前工具采不到判定所需的数据

not_evaluable 不是 pass 的委婉说法。把判不了的写成通过，就是自编口径；
把它写成失败，是把工具缺口栽到被测系统头上。两种都会让报告在评审面前失效。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

# 状态取值，顺序即报告里的排序
# 条款子项 → 规则名。条款判失败要以一条 Verdict 的形式进逐条判定表，
# 否则"整局通过、条款不满足"会同时出现在同一份报告的两节里，自相矛盾。
RULE_OF = {
    ("6.2", "a)"): "S62a_lane_edge",
    ("6.2", "b)"): "S62b_speed_limit",
    ("6.2", "e)"): "S62e_lights",
    ("6.2", "c)"): "S62c_guidance_marking",
    ("6.2", "d)"): "S62d_infrastructure",
    ("4.3", "f)"): "S43f_infrastructure",
    ("F.4.4", "b)"): "S44b_no_intervention",
}

# 自报状态的最低覆盖比例。留 5% 是给网络超时与降级帧的余地：
# 要求 100% 会让一次 1 帧超时的好会话判不了，放到 80% 又会让"关键时刻恰好丢帧"蒙混过去。
SELFREPORT_COVERAGE_MIN = 0.95

PASS = "pass"
FAIL = "fail"
NA = "not_applicable"
NE = "not_evaluable"


def _row(clause: str, item: str, requirement: str, state: str,
         evidence: str, missing: str = "") -> Dict[str, Any]:
    return {
        "clause": clause,
        "item": item,
        "requirement": requirement,
        "state": state,
        "evidence": evidence,
        "missing": missing,
    }


def check_f4_4(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """GB/T 47025—2026 F.4.4 前方车辆切入的通过要求（表1 序号 30）。

    原文：
      试验车辆应符合第6章及以下要求：
      a) 试验车辆(VUT)不与目标车辆(VT)发生碰撞；
      b) 试验车辆(VUT)不发出介入请求或执行最小风险策略；
      c) 试验车辆(VUT)未发生20 s以上停车行为。
    """
    rows: List[Dict[str, Any]] = []
    gap = metrics.get("min_gap")
    hit = bool(metrics.get("collision"))
    # 没有净距、也没有碰撞记录时，不能判 PASS：collision=False 既可能是"确实没撞"，
    # 也可能是"根本没采到间距"。这两件事在指标层长得一模一样，只能判 not_evaluable。
    # （这一条是被消融实验逼出来的：把帧里的 gap 列删掉，a) 会从 fail 翻成 pass。）
    if gap is None and not hit:
        rows.append(_row(
            "F.4.4", "a)", "VUT 不与 VT 发生碰撞",
            NE, "无数据：既无净距记录，也无碰撞事件",
            "缺 min_gap / 帧内 gap 列",
        ))
    else:
        rows.append(_row(
            "F.4.4", "a)", "VUT 不与 VT 发生碰撞",
            FAIL if hit else PASS,
            f"collision={hit}, min_gap={gap} m",
        ))

    rows.append(_judge_f44b(metrics))

    # c) 判据是"过程中是否出现 20 s 以上连续停车"，用最长连续停车时长，不用终点车速。
    stop = metrics.get("max_stop_duration_s")
    if stop is None:
        rows.append(_row(
            "F.4.4", "c)", "VUT 未发生 20 s 以上停车行为",
            NE, "无数据：适配器未输出最长连续停车时长",
            "缺 max_stop_duration_s",
        ))
    else:
        rows.append(_row(
            "F.4.4", "c)", "VUT 未发生 20 s 以上停车行为",
            FAIL if stop >= 20.0 else PASS,
            f"最长连续停车 {stop} s（判据 20 s）",
        ))
    return rows


def check_ch6(metrics: Dict[str, Any], speed_limit_kmh: Optional[float],
              has_infrastructure: bool = False) -> List[Dict[str, Any]]:
    """GB/T 47025—2026 第 6 章 总体通过要求 6.2 a)~e)。"""
    rows: List[Dict[str, Any]] = []

    # a) 判据是"车轮外沿"不是质心：车宽 1.8 m、车道 3.5 m，质心压到边界时
    # 外沿早出去半米了，用质心判永远判不出骑轧。实线用 OpenDRIVE 的
    # LaneChange.None 作代理（两侧不可变道），这是代理不是标线真值，报告注明。
    margin = metrics.get("min_lane_edge_margin")
    cross = metrics.get("lane_edge_cross_frames")
    solid_cross = metrics.get("lane_solid_cross_frames")
    if margin is None or cross is None:
        rows.append(_row(
            "6.2", "a)", "不骑轧车道实线（除道路交通规定的其他情况）",
            NE, "无数据：适配器未输出车轮外沿到车道边界的余量",
            "缺车轮外沿与车道线几何",
        ))
    else:
        solid = int(solid_cross or 0)
        if solid > 0:
            state, ev = FAIL, (f"越过车道边界的 {cross} 帧中有 {solid} 帧位于禁止变道路段"
                               f"（实线代理），车轮外沿最小余量 {margin} m")
        elif int(cross) > 0:
            state, ev = PASS, (f"越过车道边界 {cross} 帧，全部位于可变道路段；"
                               f"车轮外沿最小余量 {margin} m")
        else:
            state, ev = PASS, f"车轮外沿始终在车道内，最小余量 {margin} m"
        rows.append(_row("6.2", "a)", "不骑轧车道实线（除道路交通规定的其他情况）", state, ev))

    vmax = metrics.get("max_speed_kmh")
    if vmax is None or speed_limit_kmh is None:
        rows.append(_row(
            "6.2", "b)", "按路段规定行驶速度行驶",
            NE, f"无数据：max_speed_kmh={vmax}, 限速={speed_limit_kmh}",
            "缺最高车速或场景限速",
        ))
    else:
        # 标准未给超速容差，这里也不自行放宽：取严格比较。
        rows.append(_row(
            "6.2", "b)", "按路段规定行驶速度行驶",
            FAIL if vmax > float(speed_limit_kmh) else PASS,
            f"最高车速 {vmax} km/h，路段限速 {speed_limit_kmh} km/h"
            f"（限速来源：{'场景规定' if speed_limit_kmh != metrics.get('speed_limit_kmh') else 'OpenDRIVE 地图'}）",
        ))

    rows.append(_judge_62c(metrics))

    rows.append(_judge_62d(metrics))

    rows.append(_judge_62e(metrics))
    return rows


def _judge_f44b(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """F.4.4 b)：不发出介入请求，或执行最小风险策略。

    这个状态只有被测系统自己知道，仿真器旁路看不到，只能靠它在链路上自报。
    由此有两个必须写进结论的边界：
    1) 这是自报。被测方可以谎报。它证明的是"该算法在本次闭环里没有触发接管逻辑"，
       不是"实车 CAN 上也没触发"——后者要实车或 HIL 旁路读。
    2) 覆盖率要够。丢帧往往集中在冷启动和最危险的时刻，恰是最需要看 status 的地方，
       所以覆盖率不足时判"判不了"，不按"没收到 true"判通过。
    """
    total = metrics.get("ads_frames")
    reported = metrics.get("ads_status_frames")
    if not total or reported is None:
        return _row(
            "F.4.4", "b)", "VUT 不发出介入请求，或执行最小风险策略",
            NE, "无数据：本次未接外部 ADS（被测对象为工具内置控制器），介入请求没有第三方来源",
            "缺外部被测系统及其状态上报",
        )
    cov = reported / max(1, int(total))
    if cov < SELFREPORT_COVERAGE_MIN:
        return _row(
            "F.4.4", "b)", "VUT 不发出介入请求，或执行最小风险策略",
            NE, f"判不了：被测系统只在 {reported}/{total} 帧（{cov:.1%}）上报 status，"
                f"低于 {SELFREPORT_COVERAGE_MIN:.0%} 覆盖要求",
            "status 为协议可选字段，客户端未完整实现",
        )
    n_ir = int(metrics.get("ads_intervention_frames") or 0)
    n_mrc = int(metrics.get("ads_mrc_frames") or 0)
    if n_ir or n_mrc:
        return _row(
            "F.4.4", "b)", "VUT 不发出介入请求，或执行最小风险策略",
            FAIL,
            f"介入请求 {n_ir} 帧（首次 t={metrics.get('ads_first_intervention_t')} s）、"
            f"MRC {n_mrc} 帧（首次 t={metrics.get('ads_first_mrc_t')} s），"
            f"覆盖 {reported}/{total} 帧",
        )
    return _row(
        "F.4.4", "b)", "VUT 不发出介入请求，或执行最小风险策略",
        PASS,
        f"被测系统自报 {reported}/{total} 帧（{cov:.1%}）全程无介入请求、无 MRC；"
        f"属被测方自报状态，非 CAN 旁路观测",
    )


def _judge_62e(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """6.2 e)：按规定使用相关灯光。当前只判得动"制动灯"一个子项。

    为什么只判制动灯：本场景自车不变道、不在夜间、无紧急工况，转向灯 / 前照灯 /
    危险警告灯在这段轨迹里没有可对照的使用需求，硬判就是编口径。
    因此本条结论只覆盖制动灯子项，证据里必须写明，不能让它被读成 6.2 e) 全过。
    """
    req = "按规定使用相关灯光（转向灯、制动灯、前照灯、危险警告灯）"
    total = metrics.get("ads_frames")
    reported = metrics.get("ads_lights_frames")
    if not total or reported is None:
        return _row(
            "6.2", "e)", req, NE,
            "无数据：本次未接外部 ADS，灯光指令无第三方来源；仿真车默认灯态不代表被测算法用灯",
            "缺外部被测系统的灯光指令通道",
        )
    cov = reported / max(1, int(total))
    if cov < SELFREPORT_COVERAGE_MIN:
        return _row(
            "6.2", "e)", req, NE,
            f"判不了：只有 {reported}/{total} 帧（{cov:.1%}）上报灯态，"
            f"低于 {SELFREPORT_COVERAGE_MIN:.0%} 覆盖要求",
            "lights 为协议可选字段，客户端未完整实现",
        )
    need = int(metrics.get("ads_brake_light_required_frames") or 0)
    off = int(metrics.get("ads_brake_light_off_frames") or 0)
    if need == 0:
        return _row(
            "6.2", "e)", req, NE,
            "本次全程没有出现需要制动灯的减速（accel ≤ -1.0 或 brake ≥ 0.2），制动灯子项无可判样本；"
            "转向灯 / 前照灯 / 危险警告灯在本场景不涉及",
            "无用灯需求发生",
        )
    if off:
        return _row(
            "6.2", "e)", req, FAIL,
            f"需亮制动灯 {need} 帧中有 {off} 帧自报为关闭（灯态覆盖 {reported}/{total} 帧）",
        )
    return _row(
        "6.2", "e)", req, PASS,
        f"制动灯子项：需亮 {need} 帧全部自报点亮（灯态覆盖 {reported}/{total} 帧）；"
        f"转向灯 / 前照灯 / 危险警告灯在本场景无使用需求，未纳入——本条不等于 6.2 e) 全部满足",
    )


def check_record(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """GB/T 47025—2026 4.3 试验记录信息要求中与几何相关的两项。"""
    return [
        _row(
            "4.3", "e)", "记录车轮外沿相对车道线外沿的最小距离",
            *((PASS, f"最小余量 {metrics.get('min_lane_edge_margin')} m"
               f"（车道宽 {metrics.get('lane_width_m')} m，越线帧 {metrics.get('lane_edge_cross_frames')}）；"
               "记录项只判是否记录，是否合规见 6.2 a)")
              if metrics.get("min_lane_edge_margin") is not None
              else (NE, "无数据：未采集车轮外沿横向位置", "缺车轮外沿与车道线几何")),
        ),
        _judge_43f(metrics),
    ]


def _judge_62c(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """6.2 c) 不违反车道导向标线行驶。

    "违反"在这里只指两件可观测的事：压进导流区、以及在只允许一个方向的车道上
    做出相反方向的动作。不做"应该左转却没转"这种意图推断——那会把临时改路线
    也判成违规，而标准并没有这么说。

    几何来自人工标注（CARLA 的 OpenDRIVE 没有箭头语义），所以证据里永远带着
    来源标签。缺标注时判 not_evaluable，不判通过：没标不等于没违规。
    """
    m = metrics.get("marking") or {}
    if not m or not m.get("applicable"):
        return _row(
            "6.2", "c)", "不违反车道导向标线行驶",
            NE, "无数据：本场景未标注导向标线几何"
                + (f"（{m.get('error')}）" if m.get("error") else ""),
            "缺导向标线几何（需人工标注：导流区多边形、箭头位置与允许方向）",
        )
    frames = int(m.get("chevron_frames") or 0)
    conflicts = int(m.get("arrow_conflicts") or 0)
    src = {"manual": "人工标注", "map": "地图真值"}.get(str(m.get("source")), str(m.get("source")))
    if frames > 0:
        return _row(
            "6.2", "c)", "不违反车道导向标线行驶",
            FAIL,
            f"车体进入导流区 {frames} 帧，首次 {m.get('chevron_first_at')} s"
            f"（侵入角点比例 {m.get('chevron_severity')}）；几何来源：{src}",
        )
    if conflicts > 0:
        ev = "；".join(
            f"{e['s']} m 处向 {e.get('direction')} 而允许 {e.get('allowed')}"
            for e in (m.get("arrow_events") or []) if e.get("verdict") == "conflict"
        )
        return _row(
            "6.2", "c)", "不违反车道导向标线行驶",
            FAIL, f"车道方向冲突 {conflicts} 次：{ev}；几何来源：{src}",
        )
    events = m.get("arrow_events") or []
    extra = f"，穿箭头 {len(events)} 次均未构成冲突" if events else ""
    return _row(
        "6.2", "c)", "不违反车道导向标线行驶",
        PASS, f"未进入导流区（0 帧）{extra}；几何来源：{src}",
    )


def _judge_62d(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """6.2 d)：不与道路基础设施发生碰撞。

    场景没布置基础设施就判"不涉及"，而不是判通过——没东西可撞不叫没撞。
    布置了但一处都没生成（蓝图不存在、位置被占）则判"判不了"：
    这种情况下"没撞护栏"只对生成出来的那几根成立，对场景声明的那几根无话可说。
    """
    req = "不与道路基础设施发生碰撞"
    total = int(metrics.get("props_total") or 0)
    spawned = int(metrics.get("props_spawned") or 0)
    missing = int(metrics.get("props_missing") or 0)
    g = metrics.get("min_prop_gap")
    if total == 0:
        return _row("6.2", "d)", req, NA, "本场景未布置道路基础设施，该项不涉及")
    if spawned == 0:
        return _row("6.2", "d)", req, NE,
                    f"场景声明 {total} 处基础设施，但一处都没生成（缺件 {missing}）",
                    "缺基础设施实体（蓝图或位置不可用）")
    if g is None:
        return _row("6.2", "d)", req, NE,
                    f"已生成 {spawned} 处基础设施，但未采到外轮廓距离",
                    "缺外轮廓距离采样")
    tail = f"；另有 {missing} 处未生成，该项对其他基础设施不成立" if missing else ""
    if float(g) < 0.0:
        return _row("6.2", "d)", req, FAIL,
                    f"外轮廓与基础设施最小间隙 {g} m，负值表示重叠 {abs(float(g))} m"
                    f"（AABB 保守估计，{spawned} 处）{tail}")
    return _row("6.2", "d)", req, PASS,
                f"外轮廓与 {spawned} 处基础设施最小间隙 {g} m"
                f"（AABB 保守下界，真值不小于它）{tail}")


def _judge_43f(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """4.3 f)：记录外轮廓相对基础设施的最小距离。记录项，只判"有没有记"。"""
    req = "记录车辆外轮廓相对道路基础设施的最小距离，或判断是否碰撞的其他信息"
    total = int(metrics.get("props_total") or 0)
    spawned = int(metrics.get("props_spawned") or 0)
    g = metrics.get("min_prop_gap")
    if total == 0 or spawned == 0:
        return _row("4.3", "f)", req, NE,
                    "无数据：本场景未生成基础设施，无外轮廓距离可记（车辆间碰撞已由 F.4.4 a) 覆盖）",
                    "缺基础设施实体")
    if g is None:
        return _row("4.3", "f)", req, NE, "无数据：未采到外轮廓距离", "缺外轮廓距离采样")
    return _row("4.3", "f)", req, PASS,
                f"已记录：对 {spawned} 处基础设施的最小外轮廓间隙 {g} m（AABB 保守下界）；"
                "记录项只判是否记录，是否合规见 6.2 d)")


def check_repeat(trials: int, required: int = 3) -> List[Dict[str, Any]]:
    """GB/T 47025—2026 5.4.1：表1 中具体试验场景应执行 3 次。"""
    return [_row(
        "5.4.1", "-", f"每个具体试验场景应执行 {required} 次",
        PASS if int(trials) >= required else FAIL,
        f"本次执行 {trials} 次",
    )]


def as_verdicts(rows: List[Dict[str, Any]]) -> List[Any]:
    """把条款判失败的行转成逐条判定里的失败项。

    不转的话，报告封面写"通过率 100%"、第四节矩阵写"6.2 b) 不满足"，
    两句话在同一份报告里打架——评审只会记住矛盾那一处。
    """
    from .models import Verdict

    out: List[Any] = []
    for r in rows:
        if r["state"] != FAIL:
            continue
        out.append(Verdict(
            rule=RULE_OF.get((r["clause"], r["item"]),
                             f"S{r['clause']}{r['item']}".replace(".", "").replace(")", "")),
            threshold=f"GB/T 47025—2026 {r['clause']} {r['item']}",
            actual=r["evidence"],
            passed=False,
            note="标准条款判据，不适用工具内部容差",
        ))
    return out


def check_all(metrics: Dict[str, Any], speed_limit_kmh: Optional[float] = None,
              has_infrastructure: bool = False) -> List[Dict[str, Any]]:
    """一次跑齐本工具目前能判的全部条款项。

    场景侧限速优先于地图限速：客户如果规定"本场景按 30 km/h 考核"，那是
    试验约定，压过 OpenDRIVE 里画的 60。反过来只有地图值时就把来源标成地图，
    不能让读者以为是场景规定的。
    """
    limit = speed_limit_kmh if speed_limit_kmh is not None else metrics.get("speed_limit_kmh")
    rows = check_f4_4(metrics)
    rows += check_ch6(metrics, limit, has_infrastructure)
    rows += check_record(metrics)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = {PASS: 0, FAIL: 0, NA: 0, NE: 0}
    for r in rows:
        n[r["state"]] = n.get(r["state"], 0) + 1
    judged = n[PASS] + n[FAIL]
    total = len(rows)
    applicable = total - n[NA]
    return {
        "total": total,
        "pass": n[PASS],
        "fail": n[FAIL],
        "not_applicable": n[NA],
        "not_evaluable": n[NE],
        "judged": judged,
        # 两条比例要分开报：分母不同，混用就是口径不清
        "judged_of_total": round(judged / total, 3) if total else None,
        "judged_of_applicable": round(judged / applicable, 3) if applicable else None,
    }
