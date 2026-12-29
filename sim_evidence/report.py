"""报告层：把一次执行变成能交出去的文件。

报告不是给工程师看的日志，是给评审、检测机构和甲方安全部门看的交付物。
所以它必须包含三样东西：逐条判定（可追到数字）、条款覆盖矩阵（回答"够不够"）、
证据块（回答"凭什么信"）。
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Optional, Any, Dict, List

CSS = """
:root{--ink:#1a1a1a;--muted:#6b7280;--line:#e5e7eb;--bg:#ffffff;--ok:#0f766e;--bad:#b91c1c;--soft:#f7f7f8;}
*{box-sizing:border-box}
body{margin:0;padding:40px 32px 64px;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
color:var(--ink);background:var(--bg);line-height:1.65;font-size:14px;max-width:1080px;margin:0 auto}
h1{font-size:24px;margin:0 0 6px;letter-spacing:-.2px}
h2{font-size:16px;margin:36px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin:0 0 24px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0 8px}
.kpi{flex:1 1 120px;max-width:210px;border:1px solid var(--line);border-radius:8px;padding:14px 16px;background:var(--soft)}
.kpi .n{font-size:22px;font-weight:600;letter-spacing:-.3px}
.kpi .l{color:var(--muted);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;margin:10px 0 4px;font-size:13px}
table th{white-space:nowrap}
table.att{table-layout:fixed;font-size:12.5px}
table.att col.c-case{width:23%}table.att col.c-rule{width:19%}table.att col.c-cause{width:12%}
table.att col.c-conf{width:8%}table.att col.c-flip{width:11%}
table.att td.rules{white-space:normal;word-break:break-word}
table.att td.mono{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#fafafa;font-weight:600;color:#374151;font-size:12px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.mono{white-space:nowrap}
td.rules{white-space:nowrap}
.pass{color:var(--ok);font-weight:600}
.warn{color:#92400e;font-weight:600}
.fail{color:var(--bad);font-weight:600}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#374151}
.rules span{display:inline-block;margin-right:5px;font-family:ui-monospace,Menlo,monospace;font-size:12px}
.evidence{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-top:12px}
.evidence div{margin:3px 0}
.note{color:var(--muted);font-size:12px;margin-top:6px}
"""


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _pct(a: int, b: int) -> str:
    return f"{(100.0 * a / b):.1f}%" if b else "—"


def _cls(ok: bool) -> str:
    return "pass" if ok else "fail"


def _label(ok: bool) -> str:
    return "通过" if ok else "失败"


def _engine_note(adapter: str, npc_model: Optional[str] = None) -> str:
    """引擎说明必须和 metrics 里的 npc_model 一致。

    旧文案写死"NPC 由 Traffic Manager 接管"，而真机实际是 kinematic 运动学回放——
    报告副标题与自己的 metrics 互相打架，评审一眼就能看出。
    """
    if adapter == "mock":
        return "（运动学基线，曲率按单段恒定值积分；结论不可替代 carla 实测）"
    if adapter == "carla":
        if npc_model:
            desc = {
                "kinematic": "目标车按运动学轨迹回放，无侧倾无侧滑，工况难度低于真实交通",
                "physics": "目标车由 VehicleControl 物理驱动（前视点跟踪 + PI 控速，转向按附着极限限幅），会加油会刹会侧倾",
                "scripted": "目标车按脚本轨迹行驶",
                "autopilot": "目标车由 Traffic Manager 接管，会跟车",
            }.get(npc_model, f"目标车模式 {npc_model}")
            return f"（路线投影生效；{desc}）"
        return "（路线投影生效；目标车模式未记录）"
    return ""


def _npc_block(rows: List[Dict[str, Any]], num: str = "四") -> str:
    """目标车物理自证：没有这三块数，"物理车"就只是一句自述。

    运动学版每帧 set_transform，单帧位移恒等于 v·dt、横向误差恒为 0，表格里
    这些数会整齐得可疑；物理版的每个数都不为 0，且量级合理，才说明车是按
    轮胎和油门在走。评审只要看 npc_pos_jump_max 与 v·dt 的比值就能判真假。
    """
    m = next((r.get("metrics") or {} for r in rows
              if (r.get("metrics") or {}).get("npc_model") == "physics"), None)
    if not m:
        return ""
    try:
        emax = float(m.get("npc_track_err_max"))
        erms = float(m.get("npc_track_err_rms"))
        jump = float(m.get("npc_pos_jump_max"))
        vmin = float(m.get("npc_speed_min"))
        vmax = float(m.get("npc_speed_max"))
    except (TypeError, ValueError):
        return ""
    return (
        f"<h2>{num}、目标车物理自证</h2>"
        '<table><thead><tr><th>指标</th><th class="num">实测</th><th>判据</th></tr></thead><tbody>'
        f'<tr><td>横向跟踪误差（最大 / 均方根）</td><td class="num">{emax:.2f} / {erms:.2f} m</td>'
        "<td>目标车偏离标准几何的量，越小越贴近规定轨迹</td></tr>"
        f'<tr><td>单帧位移（最大）</td><td class="num">{jump:.3f} m</td>'
        "<td>正常不超过 v·dt 的 1.5 倍；远大于它说明目标车被瞬移，是动画不是物理车</td></tr>"
        f'<tr><td>车速区间</td><td class="num">{vmin:.2f} – {vmax:.2f} m/s</td>'
        "<td>证明目标车真的会加油、会刹，不是匀速滑行</td></tr>"
        "</tbody></table>"
        '<p class="note">这三项是本版与运动学回放的分界。运动学版每帧摆位姿，单帧位移恒等于 速度×步长、横向误差恒为 0；'
        "物理版两个数都不为 0 且量级合理，正好说明目标车在按轮胎、油门和转向走。"
        "超过 1 m 的横向误差不是缺陷而是结论：物理车的换道本来就比运动学规定更慢，这个偏差必须被量出来而不是藏起来。</p>"
    )


def _cn_num(n: int) -> str:
    return {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七"}.get(n, str(n))


def _ads_block(rows: List[Dict[str, Any]], num: str = "五",
               manifest: Optional[Dict[str, Any]] = None) -> str:
    """被测对象是谁，必须出现在报告第一屏能翻到的地方。

    这一版最大的变化是把"工具自带的 IDM"换成"外部进程里的客户算法"。
    如果报告不写清被测对象、不写它抖了多少帧，那么这份"通过"跟上一版
    没有任何区别——评审无从判断测的是客户的东西还是我们自己的东西。
    """
    m = next((r.get("metrics") or {} for r in rows
              if int((r.get("metrics") or {}).get("ads_frames") or 0) > 0), None)
    if not m:
        return ""
    ident = bool(m.get("ads_identified"))
    name = m.get("ads_name") or "（未自报身份）"
    ver = m.get("ads_version") or "—"
    vendor = m.get("ads_vendor") or "—"
    frames = int(m.get("ads_frames") or 0)
    to = int(m.get("ads_timeout_frames") or 0)
    bad = int(m.get("ads_invalid_frames") or 0)
    clamp = int(m.get("ads_clamped_frames") or 0)
    mism = int(m.get("ads_seq_mismatch") or 0)
    disc = bool(m.get("ads_disconnected"))
    rtt_max = float(m.get("ads_rtt_ms_max") or 0.0)
    rtt_mean = float(m.get("ads_rtt_ms_mean") or 0.0)
    warn = ""
    declared = (manifest or {}).get("ads_id")
    decl_note = ("已进 run 签名，不同 ADS 会得到不同 run_id" if declared
                 else "未进签名，本次 run_id 不区分被测对象")
    if not ident:
        warn = ('<p class="note"><b>被测对象未自报身份。</b>本次结论无法证明“测的是客户算法”，'
                "不能作为客户的验收依据。</p>")
    elif not declared:
        # 实测撞出来的：同场景同参数跑两个不同 ADS，签名只记 adapter=carla，
        # 会拿到同一个 run_id 而结论相反。声明后才进签名，但声明必须在跑之前。
        warn = (f'<p class="note"><b>本次 run_id 不区分被测对象。</b>没有声明 --ads-id，'
                f'签名里只有引擎名（carla），不含 ADS 身份。实测中两组行为不同的 ADS '
                f"拿到过同一个 run_id。引用这份结论时必须同时给 run_id、"
                f"<code>{_esc(name)}</code> 和 <code>{_esc(ver)}</code>，"
                "或者带 --ads-id 重跑一次。</p>")
    elif to or bad or mism or disc:
        warn = (f'<p class="note"><b>在环链路上出现过异常：</b>超时 {to} 帧、非法控制量 {bad} 帧、'
                f"序号错位 {mism} 帧{'、中途断线' if disc else ''}。"
                "这些帧上的降级行为（保持上一条指令 / 连续超时后全力制动）会计入自车轨迹，"
                "结论需要按“是否由链路造成”分开读。</p>")
    return (
        f"<h2>{num}、被测对象（客户 ADS 在环）</h2>"
        '<table><thead><tr><th>项</th><th>值</th><th>说明</th></tr></thead><tbody>'
        f'<tr><td>名称</td><td class="mono">{_esc(name)}</td><td>服务端握手时自报</td></tr>'
        f'<tr><td>声明标识（--ads-id）</td><td class="mono">{_esc(declared) if declared else "未声明"}</td>'
        f'<td>{decl_note}</td></tr>'
        f'<tr><td>版本 / 厂商</td><td class="mono">{_esc(ver)} / {_esc(vendor)}</td><td>用于复现同一份算法</td></tr>'
        f'<tr><td>参与帧数</td><td class="num">{frames}</td><td>每一帧都由外部进程算，不是内置 IDM</td></tr>'
        f'<tr><td>应答延迟（均值 / 最大）</td><td class="num">{rtt_mean:.2f} / {rtt_max:.2f} ms</td>'
        "<td>同步一问一答的真实往返，含客户算法自身的计算时间</td></tr>"
        f'<tr><td>超时 / 非法值 / 序号错位</td><td class="num">{to} / {bad} / {mism}</td>'
        "<td>超时先保持上一条指令，连续超时后按安全策略全力制动</td></tr>"
        f'<tr><td>越界夹取</td><td class="num">{clamp}</td>'
        "<td>客户算法输出超过协议上限，夹到边界后照方向执行，不丢弃——"
        "丢弃等于这一帧把控制权还给上一条指令，方向可能正好相反</td></tr>"
        f'<tr><td>中途断线</td><td class="num">{"是" if disc else "否"}</td><td>断线即判定本用例不具备验收效力</td></tr>'
        "</tbody></table>" + warn
    )


def _class_kpi(summary: Dict[str, Any], key: str, label: str) -> str:
    b = (summary.get("by_class") or {}).get(key) or {}
    if not b:
        return ""
    return (f'<div class="kpi"><div class="n">{b.get("passed", 0)}/{b.get("total", 0)}</div>'
            f'<div class="l">{label} · {_pct(b.get("passed", 0), b.get("total", 0))}</div></div>')


def _cov_label(hit: bool) -> str:
    return '<span class="pass">已覆盖</span>' if hit else '<span class="fail">未覆盖</span>'


def _param_brief(params: Dict[str, Any]) -> str:
    return " ".join(f"{k}={v}" for k, v in params.items())


def build_html(
    run_id: str,
    manifest: Dict[str, Any],
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
    clauses: Dict[str, Any] | None = None,
    title: str = "仿真试验合规证据报告",
) -> str:
    total = len(results)
    ok_rows = [r for r in results if r.get("status", "ok") == "ok"]
    passed = sum(1 for r in ok_rows if r["passed"])
    errors = total - len(ok_rows)
    repeat = int(manifest.get("repeat", 1) or 1)
    rep_th = '<th class="num">重复</th>' if repeat > 1 else ""
    unstable = sum(1 for r in results if r.get("stable") is False)

    # 条款判定读了哪些字段：直接取声明表，不在这里另写一份，避免两处跑偏。
    # 用循环拼而不是嵌套 f-string：Python 3.10 不允许 f-string 表达式里出现反斜杠，
    # 本机的 3.12 能过、部署镜像的 3.10 会 SyntaxError（tests/test_m6 抓过这一条）。
    from .evidence_index import CLAUSE_EVIDENCE

    _rows = []
    for (art, item), meta in CLAUSE_EVIDENCE.items():
        jf = "、".join('<span class="mono">' + _esc(f) + "</span>" for f in meta["judge_fields"])
        sf = "、".join(meta.get("show_fields") or []) or "—"
        _rows.append(
            f'<tr><td>{_esc(art)} {_esc(item)}</td><td>{jf}</td>'
            f'<td class="note">{_esc(sf)}</td></tr>'
        )
    judge_field_rows = "".join(_rows)

    rows = []
    for r in results:
        status = r.get("status", "ok")
        verdict_cells = "".join(
            f'<span class="{_cls(v["passed"])}" title="{_esc(v["note"])}">{_esc(v["rule"].split("_")[0])}</span>'
            for v in r["verdicts"]
        )
        fails = [v for v in r["verdicts"] if not v["passed"]]
        if status != "ok":
            detail = f"执行异常：{_esc(r.get('error', status))}"
            verdict, cls = "异常", "fail"
        else:
            detail = "；".join(f'{v["rule"]}：实测 {_esc(v["actual"])}，要求 {_esc(v["threshold"])}' for v in fails) or "—"
            verdict, cls = _label(r["passed"]), _cls(r["passed"])
        m = r["metrics"]
        rep_td = ""
        if repeat > 1:
            tp, tr = r.get("trial_passed", repeat), r.get("trial_runs", repeat)
            mark = "" if r.get("stable", True) else " ?"
            rep_td = f'<td class="num {"pass" if tp == tr else "fail"}">{tp}/{tr}{mark}</td>'
        rows.append(
            "<tr>"
            f'<td class="mono">{_esc(r["case_id"])}</td>'
            f'<td class="mono">{_esc(_param_brief(r["params"]))}</td>'
            f'<td class="num">{_esc(m.get("min_gap"))}</td>'
            f'<td class="num">{_esc(m.get("ttc_min"))}</td>'
            f'<td class="num">{_esc(m.get("max_decel"))}</td>'
            f"{rep_td}"
            f'<td class="rules">{verdict_cells or "—"}</td>'
            f'<td class="rules {cls}">{verdict}</td>'
            f'<td class="note">{detail}</td>'
            "</tr>"
        )

    cov_rows = []
    gap_count = 0
    SCEN_CLASS = manifest.get("scenario_class", {}) or {}
    if clauses:
        for c in clauses.get("clauses", []):
            ids = list(c.get("scenarios", []))
            cstatus = c.get("status", "scene")
            hit = [r for r in results if r["scenario_id"] in ids]
            ok = sum(1 for r in hit if r.get("status", "ok") == "ok" and r["passed"])
            # 条款自己那一项的结论，优先于"整局过没过"。
            # 一局里 R1-R4 全过、但车速超了 4 km/h，整局看着是"通过"，
            # 而 6.2 b) 实际不满足——矩阵若只看整局，等于把这条条款藏了。
            ref = c.get("judge_ref") or {}
            sub = []
            if ref:
                sub = [row for r in hit for row in (r.get("clause_rows") or [])
                       if row.get("clause") == ref.get("clause")
                       and row.get("item") == ref.get("item")]
            if cstatus == "gap":
                gap_count += 1
                state = '<span class="fail">未实现</span>'
            elif cstatus == "partial":
                state = '<span class="warn">部分实现</span>'
            elif cstatus == "process":
                state = '<span class="note">流程类（不靠用例证明）</span>'
            else:
                # 只有泛化场景支撑的条款不能说“已覆盖”：标准要求的是良好能见度下的具体场景
                standard_hit = [r for r in hit if SCEN_CLASS.get(r["scenario_id"]) == "standard"]
                state = _cov_label(bool(hit)) if standard_hit else (
                    '<span class="warn">仅泛化场景</span>' if hit else _cov_label(False))
            art = c.get("article") or ""
            # 非场景类条款不靠用例证明，用例数与通过率一律留空：
            # 否则一条"未实现"的要求后面挂着 20 条 100% 通过的用例，是自相矛盾的画面。
            cnt = str(len(hit)) if cstatus == "scene" else "—"
            if ref and sub:
                _p = sum(1 for x in sub if x["state"] == "pass")
                _f = sum(1 for x in sub if x["state"] == "fail")
                _n = sum(1 for x in sub if x["state"] == "not_evaluable")
                if _f:
                    state = f'<span class="fail">不满足（{_f}/{len(sub)}）</span>'
                elif _n and not _p:
                    state = '<span class="warn">判不了（无数据）</span>'
                elif _p == len(sub):
                    state = _cov_label(bool(standard_hit)) if standard_hit else (
                        '<span class="warn">仅泛化场景</span>' if hit else _cov_label(False))
                else:
                    state = '<span class="warn">部分可判</span>'
                rate = _pct(_p, _p + _f) if (_p + _f) else "—"
            else:
                rate = (_pct(ok, len(hit)) if hit else "—") if cstatus == "scene" else "—"
            cov_rows.append(
                "<tr>"
                f'<td class="mono">{_esc(c.get("id"))}</td>'
                f"<td>{_esc(c.get('title'))}</td>"
                f'<td class="mono">{_esc(c.get("standard") or c.get("std"))}{" " + _esc(art) if art else ""}</td>'
                f'<td class="num">{cnt}</td>'
                f'<td class="num">{rate}</td>'
                f"<td>{state}</td>"
                "</tr>"
            )

    # ---- 失败归因 ----
    att = summary.get("attribution") or {}
    att_rows = []
    if att.get("counts"):
        for key, n in att["counts"].items():
            sample = next((r for r in ok_rows if not r["passed"] and r.get("attribution", {}).get("primary") == key), None)
            note = sample["attribution"]["note"] if sample else ""
            att_rows.append(
                "<tr>"
                f"<td>{_esc(att['labels'].get(key, key))}</td>"
                f'<td class="num">{n}</td>'
                f'<td class="num">{_pct(n, att.get("total", 1))}</td>'
                f'<td class="note">{_esc(note)}</td>'
                "</tr>"
            )
    att_detail = []
    for r in ok_rows:
        a = r.get("attribution")
        if not a or r["passed"]:
            continue
        flipped = "、".join(a.get("flipped_by") or []) or "无"
        att_detail.append(
            "<tr>"
            f'<td class="mono">{_esc(r["case_id"])}</td>'
            f'<td class="rules">{_esc(" ".join(a.get("failed_rules", [])))}</td>'
            f"<td>{_esc(a.get('primary_label'))}</td>"
            f'<td class="mono">{_esc(a.get("confidence"))}</td>'
            f'<td class="note">{_esc(flipped)}</td>'
            f'<td class="note">{_esc((a.get("fix") or {}).get("text") or "—")}</td>'
            "</tr>"
        )

    _sec = 4
    npc_html = _npc_block(ok_rows, _cn_num(_sec))
    if npc_html:
        _sec += 1
    ads_html = _ads_block(ok_rows, _cn_num(_sec), manifest)
    if ads_html:
        _sec += 1
    adapter = manifest.get("adapter", "mock")
    # 参数有效性：放在被测对象之后、证据块之前。理由是它决定"这份报告里的
    # 敏感性结论能不能信"，比证据块的细节更靠前。
    _p_params: Dict[str, Any] = {}
    for _r in ok_rows:
        _p = _r.get("params") or {}
        for _k, _v in _p.items():
            if _v is not None:
                _p_params[_k] = _v
    try:
        from . import param_audit as _pa
        param_html = _pa.html(adapter, _p_params, _cn_num(_sec))
    except Exception:  # noqa: BLE001
        param_html = ""
    if param_html:
        _sec += 1
    ev_num = _cn_num(_sec)
    mode = "frames（帧级哈希一致）" if all(r.get("frames_digest") for r in ok_rows) else "metrics（指标容差比对）"
    _npc = next((r["metrics"].get("npc_model") for r in ok_rows if r.get("metrics", {}).get("npc_model")), None)

    body = f"""
<h1>{_esc(title)}</h1>
<p class="sub">用例集 {_esc(summary.get("suite", "default"))} · 生成时间 {_esc(manifest.get("created_at"))} · 执行引擎 {_esc(adapter)}{_engine_note(adapter, _npc)}</p>
<div class="kpis">
  <div class="kpi"><div class="n">{total}</div><div class="l">执行用例数</div></div>
  <div class="kpi"><div class="n">{passed}</div><div class="l">通过</div></div>
  <div class="kpi"><div class="n">{len(ok_rows) - passed}</div><div class="l">失败</div></div>
  <div class="kpi"><div class="n">{errors}</div><div class="l">执行异常</div></div>
  <div class="kpi"><div class="n">{_pct(passed, len(ok_rows))}</div><div class="l">通过率</div></div>
  <div class="kpi"><div class="n">{_esc(summary.get("scenarios", 0))}</div><div class="l">涉及场景</div></div>
  {f'<div class="kpi"><div class="n">{repeat}×</div><div class="l">每例重复（不一致 {unstable} 条）</div></div>' if repeat > 1 else ''}
  {_class_kpi(summary, "standard", "标准场景（符合 5.3.4）")}
  {_class_kpi(summary, "generalized", "泛化场景（低能见度等）")}
</div>

<h2>一、条款覆盖矩阵</h2>
<table>
<thead><tr><th>条款</th><th>要求摘要</th><th>依据条文</th><th class="num">用例数</th><th class="num">通过率</th><th>状态</th></tr></thead>
<tbody>{''.join(cov_rows) or '<tr><td colspan="6" class="note">未配置条款映射</td></tr>'}</tbody>
</table>
<p class="note">覆盖状态只说明"有没有用例跑过"，不构成对标准符合性的结论。标为“未实现”的 {gap_count} 条是标准有要求、本工具尚未具备的能力，它们不出现在通过率里——把它们从表里删掉会让报告好看，也会让评审失去判断依据。</p>

<h2>二、逐用例判定</h2>
<table>
<thead><tr><th>用例</th><th>参数</th><th class="num">最小车距(m)</th><th class="num">TTC(s)</th><th class="num">最大减速度(m/s²)</th>{rep_th}<th>规则</th><th>结论</th><th>失败原因</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
{f'<p class="note">重复列显示“通过次数/执行次数”，问号表示各次结论不一致。GB/T 47025 5.4.1 要求每场景执行 3 次，本报告按“3 次全过才计通过”统计。</p>' if repeat > 1 else ''}

<h2>三、失败归因</h2>
<table>
<thead><tr><th>主因</th><th class="num">条数</th><th class="num">占失败</th><th>建议</th></tr></thead>
<tbody>{''.join(att_rows) or '<tr><td colspan="4" class="note">本次未产生失败用例，或未开启归因</td></tr>'}</tbody>
</table>
<p class="note">归因来自反事实重跑：每次只改一个因子（感知时延、执行能力、规划裕度、场景激进度），能把失败翻成通过的那个因子即为主因；单因子都不翻盘时再试两两组合。建议值是在该因子上二分搜索出的临界点——超过它就会失败。</p>
<table class="att">
<colgroup><col class="c-case"><col class="c-rule"><col class="c-cause"><col class="c-conf"><col class="c-flip"><col></colgroup>
<thead><tr><th>用例</th><th>失败规则</th><th>主因</th><th>置信度</th><th>翻盘因子</th><th>建议值</th></tr></thead>
<tbody>{''.join(att_detail) or '<tr><td colspan="6" class="note">—</td></tr>'}</tbody>
</table>

{npc_html}
{ads_html}
{param_html}
<h2>{ev_num}、证据块</h2>
<div class="evidence">
  <div>run_id（内容哈希）：<span class="mono">{_esc(run_id)}</span></div>
  <div>用例集合签名：<span class="mono">{_esc(str(manifest.get("signature", ""))[:32])}…</span> · 用例数 <span class="mono">{_esc(manifest.get("cases_total"))}</span></div>
  <div>工具版本：<span class="mono">{_esc(manifest.get("tool_version"))}</span> · 运行时：<span class="mono">{_esc(manifest.get("env", {}).get("python"))}</span></div>
  <div>复算口径：<span class="mono">{_esc(mode)}</span></div>
  <div>判定阈值：<span class="mono">{_esc(json.dumps(manifest.get("thresholds", {}), ensure_ascii=False))}</span></div>
  <div>复算方式：<span class="mono">python -m sim_evidence.cli verify output/{_esc(run_id)} --adapter {_esc(adapter)}</span></div>
</div>
<p class="note">run_id 由用例集合、判定阈值、引擎与工具版本共同决定，与并发度无关。内置运动学模型要求帧级哈希一致；CARLA 等物理引擎按指标容差比对，两者不可混用同一验收口径。</p>

<h3>条款判定到底读了哪些字段</h3>
<table>
<thead><tr><th>条款</th><th>判定字段（缺了这条就判不了）</th><th>只进报告文字</th></tr></thead>
<tbody>{judge_field_rows}</tbody>
</table>
<p class="note">这张表不是人写的，是 <span class="mono">evidence_index.CLAUSE_EVIDENCE</span> 里 <span class="mono">judge_fields</span> 的原样输出，
并且被 <span class="mono">tools/evidence_necessity.py</span> 用消融实验核对过——把某一列从帧里删掉重算，看这条条款的状态会不会变。
这里列出的字段之外，报告里还有大量数据；那些<strong>不是给条款判定用的，是给复核用的</strong>。
够判不等于够验：只交这几列，结论能算出来，但别人重算不了。</p>
"""
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{_esc(title)}</title><style>{CSS}</style></head><body>{body}</body></html>'


def write_reports(out_dir: str | Path, run_id: str, manifest, results, summary, clauses=None) -> Dict[str, str]:
    d = Path(out_dir) / run_id
    d.mkdir(parents=True, exist_ok=True)
    html_path = d / "report.html"
    html_path.write_text(build_html(run_id, manifest, results, summary, clauses), encoding="utf-8")
    return {"html": str(html_path)}
