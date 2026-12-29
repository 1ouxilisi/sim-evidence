"""现场预检：到客户现场、正式跑之前，先花 30 秒确认这六件事。

为什么单开一个命令：
    现场最贵的错误不是"跑得慢"，是"跑了 3 小时发现步长没生效"或"晚上 8 点才发现
    8 个 worker 抢一个 TM 端口"。这些问题在开跑前都能用一次空跑查出来。

设计上刻意只做"检查"，不做"修复"：预检报告要能给客户看，
所以每一项都写明"查了什么、看到什么、意味着什么"，而不是替用户改配置。
"""
from __future__ import annotations

import html
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import evidence
from .adapters import registry
from .generator import generate_cases
from .scenario import load_library

PASS, WARN, FAIL = "pass", "warn", "fail"

LABEL = {PASS: "通过", WARN: "注意", FAIL: "不通过"}


def _check(cid: str, title: str, status: str, detail: str, hint: str = "") -> Dict[str, Any]:
    return {"id": cid, "title": title, "status": status, "detail": detail, "hint": hint}


def capacity(per_case_s: float, cases: int, hours: float, workers: int) -> Dict[str, Any]:
    """并发容量换算：这批用例在给定并发度下要跑多久，或者给定时间窗需要多少 worker。"""
    serial = per_case_s * cases
    wall = serial / max(1, workers)
    need = math.ceil(serial / max(0.01, hours * 3600))
    return {
        "per_case_s": round(per_case_s, 4),
        "cases": cases,
        "serial_s": round(serial, 1),
        "workers": workers,
        "wall_s": round(wall, 1),
        "required_workers": need,
        "fits": wall <= hours * 3600,
    }


def run_preflight(adapter_name: str = "mock", adapter_opts: Optional[Dict[str, Any]] = None,
                  scenario_root: Optional[str | Path] = None,
                  map_name: str = "Town05", cases: int = 160, hours: float = 8.0,
                  workers: int = 4, tool_version: str = "") -> Dict[str, Any]:
    opts = adapter_opts or {}
    root = Path(scenario_root) if scenario_root else Path(__file__).resolve().parent.parent / "scenarios"
    checks: List[Dict[str, Any]] = []

    # 1. 引擎能否创建（这一步就把"没装 carla / 端口写错"挡在门口）
    t0 = time.time()
    adapter = None
    try:
        adapter = registry.create(adapter_name, opts)
        checks.append(_check("engine", "引擎可创建", PASS,
                             f"{adapter_name} 实例创建成功（{time.time() - t0:.3f} s）"))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("engine", "引擎可创建", FAIL,
                             f"{type(exc).__name__}: {exc}",
                             "检查引擎是否安装、host/port 是否正确；CARLA 需要先起服务端"))

    # 2. 场景库可读、类别划分正确
    try:
        lib = load_library(root)
        std = [k for k, v in lib.items() if v.scenario_class == "standard"]
        gen = [k for k, v in lib.items() if v.scenario_class == "generalized"]
        status = PASS if std else FAIL
        checks.append(_check("scenarios", "场景库可读", status,
                             f"{len(lib)} 个场景：标准 {len(std)} / 泛化 {len(gen)}",
                             "" if std else "一个标准场景都没有，报告会无法证明 5.3.4 符合性"))
    except Exception as exc:  # noqa: BLE001
        lib = {}
        checks.append(_check("scenarios", "场景库可读", FAIL, f"{type(exc).__name__}: {exc}"))

    # 3. 空跑一条：真跑一次，才暴露得了"地图没有出生点""TM 端口被占"这类问题
    per_case = None
    if adapter is not None and lib:
        sc = lib.get("highway_lead_brake") or next(iter(lib.values()))
        case = generate_cases(sc, n=1, seed=1)[0]
        t0 = time.time()
        try:
            out = adapter.run(sc, case)
            per_case = time.time() - t0
            n = len(out.get("frames") or [])
            checks.append(_check("smoke", "空跑一条用例", PASS,
                                 f"{sc.id} 跑通，{n} 帧，耗时 {per_case * 1000:.1f} ms/条"))
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("smoke", "空跑一条用例", FAIL,
                                 f"{type(exc).__name__}: {exc}",
                                 "先看地图名是否存在于该 CARLA 版本；再看 TM 端口是否被占用"))

    # 4. CARLA 专属：地图与 NPC 接管方式
    if adapter_name == "carla":
        mode = getattr(adapter, "last_npc_mode", None)
        if mode == "tm":
            checks.append(_check("tm", "NPC 由 Traffic Manager 接管", PASS, f"TM 端口 {opts.get('tm_port', 8000)}"))
        elif mode == "scripted":
            checks.append(_check("tm", "NPC 由 Traffic Manager 接管", WARN,
                                 "TM 不可用，已回退脚本化 NPC",
                                 "反应式行为会变弱；报告里会留痕，评审时要能解释"))
        else:
            checks.append(_check("tm", "NPC 由 Traffic Manager 接管", WARN, "未执行，无法判断"))
        checks.append(_check("map", "地图", PASS if map_name else WARN, f"请求地图 {map_name or '（未指定）'}"))
    else:
        checks.append(_check("map", "地图", PASS, "内置引擎，无地图依赖（无外场验证能力）"))

    # 5. 容量换算
    if per_case:
        cap = capacity(per_case, cases, hours, workers)
        status = PASS if cap["fits"] else WARN
        def _dur(sec: float) -> str:
            return f"{sec:.1f} 秒" if sec < 90 else (f"{sec / 60:.1f} 分钟" if sec < 5400 else f"{sec / 3600:.1f} 小时")

        checks.append(_check("capacity", "容量换算", status,
                             f"{cases} 条 / {workers} worker ≈ {_dur(cap['wall_s'])}"
                             f"（串行 {_dur(cap['serial_s'])}）；"
                             f"{hours:g} 小时内跑完至少需要 {cap['required_workers']} 个 worker",
                             "" if cap["fits"] else f"按当前并发跑不完 {hours:g} 小时窗口，建议加 worker 或减用例"))
    else:
        cap = None
        checks.append(_check("capacity", "容量换算", WARN, "没有单条耗时，无法换算"))

    # 6. 引擎能力边界（诚实登记，不是缺陷）
    if adapter_name in ("mock", "slowmock"):
        checks.append(_check("scope", "结论适用范围", WARN,
                             "内置运动学引擎：验证的是工具链与判定逻辑，不能替代 CARLA 与外场实测",
                             "对外交付时报告首页已印该声明；不要把 mock 结果当准入证据"))
    else:
        checks.append(_check("scope", "结论适用范围", WARN,
                             "真值感知 + 运动学控制：不满足 GB/T 47025 4.2.5 传感器信号级",
                             "需要信号级感知时，必须接入相机/激光雷达与识别模型"))

    fails = [c for c in checks if c["status"] == FAIL]
    warns = [c for c in checks if c["status"] == WARN]
    verdict = ("可以开跑" if not fails else "先解决不通过项再跑") + (f"；{len(warns)} 项需在报告里说明" if warns else "")
    return {
        "adapter": adapter_name,
        "tool_version": tool_version or evidence.VERSION,
        "checks": checks,
        "fails": len(fails),
        "warns": len(warns),
        "verdict": verdict,
        "capacity": cap,
    }


def render_text(rep: Dict[str, Any]) -> str:
    lines = [f"现场预检 · 引擎 {rep['adapter']} · 工具版本 {rep['tool_version']}", ""]
    for c in rep["checks"]:
        lines.append(f"[{LABEL[c['status']]}] {c['title']}")
        lines.append(f"        {c['detail']}")
        if c["hint"]:
            lines.append(f"        → {c['hint']}")
    lines.append("")
    lines.append(f"结论：{rep['verdict']}")
    return "\n".join(lines)


_CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--ok:#047857;--no:#b91c1c;--warn:#92400e}
*{box-sizing:border-box}
body{margin:0;padding:40px 48px 64px;font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
 color:var(--ink);max-width:1000px}
h1{font-size:25px;margin:0 0 6px}
.sub{color:var(--muted);font-size:13px}
table{width:100%;border-collapse:collapse;margin-top:22px;font-size:14px}
th,td{text-align:left;padding:11px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:12.5px}
.ok{color:var(--ok);font-weight:600}
.no{color:var(--no);font-weight:600}
.warn{color:var(--warn);font-weight:600}
.hint{color:var(--muted);font-size:12.5px;margin-top:4px}
.box{border:1px solid var(--line);border-left:3px solid var(--warn);border-radius:8px;padding:14px 16px;
 margin-top:20px;font-size:14px;background:#fffbeb}
"""


def _row(c: Dict[str, Any]) -> str:
    cls = {"pass": "ok", "warn": "warn", "fail": "no"}[c["status"]]
    hint = f"<div class='hint'>→ {html.escape(c['hint'])}</div>" if c["hint"] else ""
    return (f"<tr><td class='{cls}'>{LABEL[c['status']]}</td>"
            f"<td><b>{html.escape(c['title'])}</b>"
            f"<div class='hint'>{html.escape(c['detail'])}</div>{hint}</td></tr>")


def render_html(rep: Dict[str, Any]) -> str:
    rows = "".join(_row(c) for c in rep["checks"])
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>现场预检</title>
<style>{_CSS}</style></head><body>
<h1>现场预检</h1>
<div class="sub">引擎 {html.escape(rep['adapter'])} · 工具版本 {html.escape(rep['tool_version'])} · 只检查，不改配置</div>
<table><thead><tr><th style="width:12%">结论</th><th>检查项</th></tr></thead><tbody>{rows}</tbody></table>
<div class="box"><b>{html.escape(rep['verdict'])}</b><br>
预检通过不代表结果可信：它只说明"能跑"，不说明"跑得对"。结果的可用性由可信度自查（credibility）与差距表共同说明。</div>
</body></html>"""


def write(rep: Dict[str, Any], html_path: str, json_path: Optional[str] = None) -> Dict[str, str]:
    hp = Path(html_path)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(render_html(rep), encoding="utf-8")
    out = {"html": str(hp)}
    if json_path:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        out["json"] = str(jp)
    return out
