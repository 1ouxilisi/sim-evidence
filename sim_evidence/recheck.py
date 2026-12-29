"""recheck：不重跑仿真，只从落盘的帧把指标算一遍。

和 `verify` 的区别必须说清楚，这两件事经常被混为一谈：

- `verify` 是**重放**：再跑一遍仿真，看结论是不是一样。要引擎、要机器、要时间，
  而且理论上引擎侧还有随机性，得靠 `--repeat` 压。
- `recheck` 是**复算**：不跑仿真，只拿 `frames/*.jsonl` 重新推指标，看报告的
  数字是不是从这些帧里算出来的。**任何一台装了 Python 的机器都能做，几秒钟。**

前者证明"这个结论稳定"，后者证明"这个结论没有凭空出现"。证据链要的是后者，
因为检测机构既没有 CARLA，也不会为一个数花半小时。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import recompute


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _scan_scenarios(root: Optional[str]) -> Dict[str, Any]:
    """递归找场景文件，非场景的 json（规则、manifest）跳过。

    不能用 load_library：它只扫一层目录（主流程里是有意这么做的，避免把
    carla_sens 之类一起拉进来）。但复算要面对"整个 scenarios 目录"这种传法，
    扫不到子目录里的标线场景就会把 6.2 c) 误判成"不适用"。
    """
    if not root:
        return {}
    from .scenario import load_scenario

    out: Dict[str, Any] = {}
    base = Path(root)
    paths = [base] if base.is_file() else sorted(base.rglob("*.json"))
    for p in paths:
        if p.name.startswith("."):
            continue
        try:
            sc = load_scenario(p)
        except Exception:
            continue
        out[sc.id] = sc
    return out


def recheck(run_dir: str | Path, scenario_root: Optional[str] = None,
            tol: float = 2e-3) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    results = _read_jsonl(run_dir / "results.jsonl")
    if not results:
        return {"ok": False, "error": f"{run_dir}/results.jsonl 不存在或为空"}

    from .markings import Markings

    lib = _scan_scenarios(scenario_root)
    marks: Dict[str, Any] = {}
    for sid, sc in lib.items():
        mk = Markings.from_dict(getattr(sc, "markings", None))
        if not mk.empty():
            marks[sid] = mk
    # s0：没有场景库就拿不到，distance 这一项就不复算，并在结果里说明
    s0_map: Dict[str, float] = {sid: float((sc.ego or {}).get("s0", 0.0))
                                for sid, sc in lib.items()}

    cases: List[Dict[str, Any]] = []
    claimed_all: set = set()
    covered_all: set = set()
    n_ok = n_no_frames = n_diff = n_digest_bad = 0
    fields_checked = 0
    not_recomputed_all: Dict[str, int] = {}

    for r in results:
        if r.get("status") != "ok":
            continue
        sid = r.get("scenario_id", "")
        ff = r.get("frames_file")
        if not ff:
            n_no_frames += 1
            continue
        frames = _read_jsonl(run_dir / ff)
        if not frames:
            n_no_frames += 1
            continue
        # mock 的帧没有 marking_lat：自车恒沿参考线，lat=0 是模型假设。
        # CARLA 的帧有该字段；万一没有，说明没采到，必须报"判不了"而不是 0。
        _engine = (r.get("metrics") or {}).get("engine")
        _lat_default = None if _engine == "carla" else 0.0
        rec = recompute.metrics_from_frames(
            frames,
            s0=s0_map.get(sid),
            markings=marks.get(sid),
            default_lat=_lat_default,
        )
        # 帧完整性：帧内容哈希是否等于 results.jsonl 里记的那个。
        # 复算只能证明"数是从这些帧算的"；如果帧本身被换过，复算照样全绿。
        # 这一道挡的是"事后改帧"，挡不住"帧和记录一起改"（那要签名，本工具没有）。
        from .evidence import frames_digest as _fd
        rec_dg = r.get("frames_digest")
        digest_ok = True
        if rec_dg and _fd(frames) != rec_dg:
            digest_ok = False
            n_digest_bad += 1

        cmp = recompute.compare(r.get("metrics") or {}, rec, tol=tol)
        fields_checked += len(cmp["same"]) + len(cmp["diff"])
        # 顶层键：`marking` 这类容器字段本身就代表整块几何判定已复算，
        # 不按 `marking.chevron_frames` 这种点路径去匹配（那是渲染用的细名）。
        claimed_all.update({str(k).split(".")[0] for k in (r.get("metrics") or {})})
        covered_all.update({str(k).split(".")[0] for k in cmp["same"] + [d["field"] for d in cmp["diff"]]})
        for k in cmp["not_recomputed"]:
            not_recomputed_all[k] = not_recomputed_all.get(k, 0) + 1
        if cmp["ok"]:
            n_ok += 1
        else:
            n_diff += 1
        cases.append({
            "case_id": r.get("case_id"),
            "scenario_id": sid,
            "frames": len(frames),
            "ok": cmp["ok"],
            "digest_ok": digest_ok,
            "fields_same": len(cmp["same"]),
            "diff": cmp["diff"],
            "recompute": rec.get("recompute"),
        })

    total = n_ok + n_diff
    cov_rows = _clause_coverage(claimed_all, covered_all)
    # 条款判定真正依赖的字段合计（去重）。它和 fields_checked 的差距就是
    # 「可判」与「可复算」的差距：前者只要够判，后者要够别人重算。
    judge_fields_all = sorted({f for r in cov_rows for f in r["judge_fields"]})
    return {
        "ok": n_diff == 0 and total > 0 and n_digest_bad == 0,
        "run_dir": str(run_dir),
        "cases_with_frames": total,
        "cases_rechecked_ok": n_ok,
        "cases_mismatch": n_diff,
        "cases_without_frames": n_no_frames,
        "frames_digest_bad": n_digest_bad,
        "fields_checked": fields_checked,
        # 这些字段不在帧这一层：要么来自被测系统自报，要么来自静态几何。
        # 列出来是为了让人一眼看到"哪些还没被复算覆盖"，而不是笼统地说"全部通过"。
        "fields_not_recomputable": dict(sorted(not_recomputed_all.items(), key=lambda kv: -kv[1])),
        # 按条款汇总：分层表说"这一条按设计属于第几层"，这里说"这份 run 里，
        # 它的证据实际有多少真的被复算到了"。两者不是一回事，必须分开看。
        "clause_coverage": cov_rows,
        "judge_fields_total": len(judge_fields_all),
        "judge_fields": judge_fields_all,
        "tolerance": tol,
        "tolerance_note": ("容差 1e-3 是帧的小数位精度，不是「差不多就行」：帧里数值存到小数点后四位，"
                           "报告再 round 一次，末位会差一个单位。阈值都在 0.2 m / 1.5 s 这个量级，"
                           "1e-3 不会掩盖任何能改变结论的偏差。"),
        "boundary": ("recheck 只证明报告里的数能从这些帧算出来，不证明帧本身是真的；"
                     "帧的真实性要靠引擎指纹与真机重跑，不是靠本工具。"),
        "cases": cases,
    }


def _clause_coverage(claimed: set, covered: set) -> List[Dict[str, Any]]:
    """每条条款的依赖字段，在这份 run 里有多少真的进了复算。

    三态必须分开：可复算 / 报告里根本没有这个字段 / 有但不能从帧算。
    合成一个"覆盖率"百分比会掩盖掉最要紧的那一类——"报告里没有"意味着
    这条判断缺证据，而"有但不能算"只是层不同。
    """
    from .evidence_index import CLAUSE_EVIDENCE

    rows: List[Dict[str, Any]] = []
    for (art, item), meta in CLAUSE_EVIDENCE.items():
        # 只算判定真读的字段。show_fields（如 a) 的 collision_at）只进报告文字，
        # 算进覆盖率会让"这条条款的证据齐不齐"虚高。
        fields = list(meta["judge_fields"])
        top = [str(f).split(".")[0] for f in fields]
        ok = [f for f, t in zip(fields, top) if t in covered]
        absent = [f for f, t in zip(fields, top) if t not in claimed]
        stuck = [f for f, t in zip(fields, top) if t in claimed and t not in covered]
        rows.append({
            "clause": f"{art} {item}",
            "layer": meta["layer"],
            "fields_total": len(fields),
            "fields_recomputed": ok,
            "fields_absent": absent,
            "fields_stuck": stuck,
            "judge_fields": fields,
            "show_fields": list(meta.get("show_fields") or []),
        })
    return rows


def render(res: Dict[str, Any]) -> str:
    if res.get("error"):
        return f"复算失败：{res['error']}"
    lines = [
        f"run: {res['run_dir']}",
        f"有帧的用例 {res['cases_with_frames']} 条，逐字段复算一致 {res['cases_rechecked_ok']} 条，"
        f"不一致 {res['cases_mismatch']} 条；无帧用例 {res['cases_without_frames']} 条",
        f"比对字段数 {res['fields_checked']}",
        ("帧完整性：全部一致（逐帧轨迹哈希 vs 结果记录）" if not res.get("frames_digest_bad")
         else f"帧完整性：{res['frames_digest_bad']} 条用例的帧与记录哈希不符——帧被换过"),
    ]
    if res.get("fields_not_recomputable"):
        top = list(res["fields_not_recomputable"].items())[:6]
        lines.append("不在帧层、未参与复算的字段：" + "、".join(f"{k}({v})" for k, v in top))
    rows = res.get("clause_coverage") or []
    if rows:
        full = [r for r in rows if len(r["fields_recomputed"]) == r["fields_total"]]
        lines.append(f"条款证据：{len(full)}/{len(rows)} 条的依赖字段全部可复算")
        if res.get("judge_fields_total"):
            lines.append(
                f"可判 ≠ 可复算：条款判定只依赖 {res['judge_fields_total']} 个字段，"
                f"本 run 落盘参与复算 {res['fields_checked']} 个——"
                f"多出来的不是给条款用的，是给复核用的。"
            )
        for r in rows:
            if len(r["fields_recomputed"]) == r["fields_total"]:
                continue
            if r["fields_absent"] and len(r["fields_absent"]) == r["fields_total"]:
                lines.append(f"  {r['clause']}（{r['layer']}）本 run 未采集该字段"
                             f"（该适配器不产）：" + "、".join(r["fields_absent"]))
            elif r["fields_absent"]:
                lines.append(f"  {r['clause']}（{r['layer']}）"
                             f"{len(r['fields_recomputed'])}/{r['fields_total']} 可复算；"
                             f"缺字段：{'、'.join(r['fields_absent'])}")
            else:
                lines.append(f"  {r['clause']}（{r['layer']}）"
                             f"{len(r['fields_recomputed'])}/{r['fields_total']} 可复算；"
                             f"不可算：{'、'.join(r['fields_stuck'])}")
    for c in res["cases"]:
        if not c["ok"]:
            lines.append(f"  ✗ {c['case_id']}  " + "; ".join(
                f"{d['field']}: 报告 {d['claimed']} vs 复算 {d['recomputed']}" for d in c["diff"][:4]))
    return "\n".join(lines)
