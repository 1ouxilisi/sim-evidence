"""流水线：把六层串成一条可执行链路，并负责并发、断点续跑与产物落盘。

    场景库 → 用例生成 → 调度执行 → 判定 → 证据 → 报告

run_id 由"用例集合 + 阈值 + 引擎 + 工具版本"决定，**不含并发度、不含时间**。
这样同一个 run 用 1 个 worker 和 16 个 worker 跑出来是同一个 id，
结果文件逐字节一致，证据链才立得住。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import attribution as attr_mod
from . import evidence, judge, report, scheduler
from .generator import generate_cases
from .models import Case, Scenario
from .scenario import describe_coverage, load_library


def build_cases(lib: Dict[str, Scenario], n_per_scenario: int, seed: int) -> List[Case]:
    cases: List[Case] = []
    for sc in sorted(lib.values(), key=lambda s: s.id):
        cases.extend(generate_cases(sc, n=n_per_scenario, seed=seed))
    return cases


def build_payloads(
    lib: Dict[str, Scenario],
    cases: List[Case],
    thresholds: Dict[str, Any],
    repeat: int = 1,
) -> List[Dict[str, Any]]:
    """一条用例展开成 repeat 个执行单元。

    GB/T 47025 5.4.1 要求"每个具体试验场景执行 3 次"。三次不是取平均，而是
    三次全过才算通过——物理引擎有抖动，跑一次就宣称通过等于把随机性藏进结论里。
    """
    out: List[Dict[str, Any]] = []
    for c in cases:
        for t in range(max(1, repeat)):
            payload_case = c.to_dict()
            payload_case["case_id"] = c.case_id if repeat == 1 else f"{c.case_id}~{t + 1}"
            out.append({"scenario": lib[c.scenario_id].to_dict(), "case": payload_case,
                        "thresholds": thresholds})
    return out


NUMERIC_SPREAD = ("min_gap", "ttc_min", "max_decel", "max_jerk")

# 同一用例多次执行之间，指标极差超过这个相对值才算"离散"。
# 依据：CARLA 同步模式下同一场景三次的实测差异在 0.01% 量级（16.1637 / 16.164 / 16.1623），
# 而冷启动那次差 4.8%（16.9396 vs 16.165）—— 两者必须能被区分开。
SPREAD_REL_TOL = 0.001


def merge_trials(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把同一用例的多次执行合并成一条结论。

    - 结论：全部成功且全部通过才算通过；
    - 指标：保留第一次的明细用于报告，另给 min/max 离散度；
    - 稳定：三次判定结论完全一致才算稳定，否则标记 unstable。
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        groups.setdefault(str(r["case_id"]).split("~")[0], []).append(r)

    merged: List[Dict[str, Any]] = []
    for cid, rs in groups.items():
        rs = sorted(rs, key=lambda x: str(x["case_id"]))
        base = dict(rs[0])
        base["case_id"] = cid
        trials = len(rs)
        oks = [r for r in rs if r.get("status") == "ok"]
        base["trials"] = trials
        base["trial_passed"] = sum(1 for r in oks if r["passed"])
        base["trial_runs"] = len(oks)
        base["passed"] = trials == len(oks) and base["trial_passed"] == trials
        if len(oks) != trials:
            base["status"] = "error"
            base["error"] = next((r.get("error") for r in rs if r.get("error")), "部分重复执行异常")
        spread: Dict[str, Dict[str, float]] = {}
        # 缺值必须单独记：CARLA 真机上出现过"3 次里 1 次前方根本没车"，
        # min_gap / ttc_min 是 None。旧逻辑把 None 直接过滤掉，于是 spread 只剩
        # 另外两次数值的差别，结论还被标成 stable —— "一次没测到"被静默吞了。
        missing: Dict[str, int] = {}
        for key in NUMERIC_SPREAD:
            raw = [r["metrics"].get(key) for r in oks]
            vals = [v for v in raw if isinstance(v, (int, float))]
            if len(vals) < len(raw):
                missing[key] = len(raw) - len(vals)
            # 只有极差超过容差才算"离散"。旧逻辑用 `max != min`，CARLA 浮点并行下
            # 16.1637 与 16.164 也进 spread，summary 于是常年在报"指标有离散"——
            # 报警一多就没人看了，真离散（冷启动那次 gap 差 0.77 m）反而淹没在里面。
            # 容差取 0.1%：同步模式下同一场景三次的差异实测在 0.01% 量级。
            if len(vals) >= 2:
                lo, hi = min(vals), max(vals)
                _m = max(abs(lo), abs(hi), 1e-9)
                rel = (hi - lo) / _m
                if rel > SPREAD_REL_TOL:
                    spread[key] = {"min": round(lo, 4), "max": round(hi, 4), "n": len(vals),
                                   "rel": round(rel, 5)}
        base["spread"] = spread
        base["missing_metrics"] = missing
        base["complete"] = not missing
        base["stable"] = (trials == 1 or len({bool(r["passed"]) for r in oks}) == 1) and not missing
        merged.append(base)
    return sorted(merged, key=lambda r: r["case_id"])


def case_meta(lib: Dict[str, Scenario], cases: List[Case]) -> List[Dict[str, Any]]:
    return [
        {
            "case_id": c.case_id,
            "scenario_id": c.scenario_id,
            "scenario_sha256": lib[c.scenario_id].source.get("sha256"),
            "params": c.params,
            "seed": c.seed,
        }
        for c in cases
    ]


def _summarize(results: List[Dict[str, Any]], lib: Dict[str, Scenario]) -> Dict[str, Any]:
    ok = [r for r in results if r.get("status") == "ok"]
    by_sc: Dict[str, Dict[str, int]] = {}
    by_class: Dict[str, Dict[str, int]] = {}
    for r in results:
        b = by_sc.setdefault(r["scenario_id"], {"total": 0, "passed": 0, "error": 0})
        b["total"] += 1
        if r.get("status") != "ok":
            b["error"] += 1
        elif r["passed"]:
            b["passed"] += 1
        sc = lib.get(r["scenario_id"])
        cls = getattr(sc, "scenario_class", "") or "standard"
        cb = by_class.setdefault(cls, {"total": 0, "passed": 0, "scenarios": 0})
        cb["total"] += 1
        if r.get("status") == "ok" and r["passed"]:
            cb["passed"] += 1
    for sid, b in by_sc.items():
        sc = lib.get(sid)
        cls = getattr(sc, "scenario_class", "") or "standard"
        if b["total"] and sid:
            by_class[cls]["scenarios"] = len({x for x in by_sc if (getattr(lib.get(x), "scenario_class", "") or "standard") == cls})
    return {
        "total": len(results),
        "ok": len(ok),
        "passed": sum(1 for r in ok if r["passed"]),
        "failed": sum(1 for r in ok if not r["passed"]),
        "errors": len(results) - len(ok),
        "scenarios": len(by_sc),
        "by_scenario": by_sc,
        "coverage": describe_coverage(lib),
        "by_class": by_class,
        "unstable": sum(1 for r in results if r.get("stable") is False),
        "spread_cases": sum(1 for r in results if r.get("spread")),
    }


def run_suite(
    scenario_root: str | Path,
    n_per_scenario: int = 20,
    seed: int = 20261204,
    out_dir: str | Path = "output",
    thresholds_path: str | Path | None = None,
    clauses_path: str | Path | None = None,
    suite_name: str = "full",
    workers: int = 1,
    retries: int = 1,
    timeout: float = 300.0,
    adapter_name: str = "mock",
    adapter_opts: Optional[Dict[str, Any]] = None,
    resume: Optional[str] = None,
    attribute_failures: Optional[bool] = None,
    repeat: int = 1,
    ads_id: str = "",
    keep_frames: bool = False,
) -> Dict[str, Any]:
    lib = load_library(scenario_root)
    thresholds = judge.load_thresholds(thresholds_path)
    repeat = max(1, int(repeat))
    if clauses_path:
        from . import clauses as clause_mod

        _doc = clause_mod.load_book(clauses_path)
        _issues = clause_mod.validate(_doc, list(lib))
        if clause_mod.has_errors(_issues):
            raise ValueError("条款映射有错误，先修掉再跑：\n" + clause_mod.render_issues(_issues))
    cases = build_cases(lib, n_per_scenario, seed)

    ads_id = (ads_id or "").strip()
    signature = evidence.run_signature(case_meta(lib, cases), thresholds, adapter_name, ads_id)
    signature = dict(signature, repeat=repeat)  # 重复次数改变证据口径，必须进哈希
    run_id = evidence.sha256_obj(signature)[:16]
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifests").mkdir(exist_ok=True)

    run_manifest = {
        "tool_version": evidence.VERSION,
        "code_fingerprint": evidence.code_fingerprint(),
        "adapter": adapter_name,
        "suite": suite_name,
        "seed": seed,
        "n_per_scenario": n_per_scenario,
        "repeat": repeat,
        # 被测对象：声明了才进签名；没声明就在 manifest 里留空，
        # 报告据此提示"本次 run_id 不区分 ADS"。
        "ads_id": ads_id or None,
        "thresholds": thresholds,
        # 场景类别与感知配置进 manifest：评审要能看到“这条用例是在什么前提下跑的”
        "scenario_class": {sid: sc.scenario_class for sid, sc in lib.items()},
        "class_reason": {sid: sc.class_reason for sid, sc in lib.items()},
        "perception": {sid: sc.perception for sid, sc in lib.items() if sc.perception},
        "cases_total": len(cases),
        "signature": evidence.sha256_obj(signature),
        "created_at": evidence.now(),
        "env": evidence.env_info(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 断点续跑 ----------
    previous: List[Dict[str, Any]] = []
    if resume:
        prev_dir = Path(resume)
        if (prev_dir / "results.jsonl").exists():
            previous = [json.loads(x) for x in (prev_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            previous = [r for r in previous if r.get("status") == "ok"]
    done_ids = {r["case_id"] for r in previous}
    todo = [c for c in cases if c.case_id not in done_ids]
    if previous:
        print(f"续跑：已完成 {len(done_ids)} 条，本次执行 {len(todo)} 条", flush=True)

    payloads = build_payloads(lib, todo, thresholds, repeat)
    if keep_frames:
        # 逐帧落盘。默认关：证据包要能发出去，不能一发就是几个 G。
        # 但对"要给别人复算"的那次 run，必须开——不然别人只能信数字。
        _fd = run_dir / "frames"
        _fd.mkdir(parents=True, exist_ok=True)
        for _p in payloads:
            _p["_frames_dir"] = str(_fd)
    partial = (run_dir / "results.partial.jsonl").open("w", encoding="utf-8")
    ckpt = run_dir / "checkpoint.tsv"

    def on_result(r: Dict[str, Any]) -> None:
        partial.write(json.dumps(r, ensure_ascii=False) + "\n")
        partial.flush()
        with ckpt.open("a", encoding="utf-8") as fh:
            fh.write(str(r["case_id"]).split("~")[0] + "\t" + str(r["case_id"]) + "\n")

    try:
        ok, bad = scheduler.run_batch(
            payloads,
            adapter_name=adapter_name,
            adapter_opts=adapter_opts or {},
            workers=workers,
            retries=retries,
            timeout=timeout,
            on_result=on_result,
        )
    finally:
        partial.close()

    raw = ok + bad
    raw = [dict(r, case_id=str(r["case_id"]).split("~")[0], trial=str(r["case_id"]).split("~")[1] if "~" in str(r["case_id"]) else 1) for r in raw]
    with (run_dir / "trials.jsonl").open("w", encoding="utf-8") as fh:
        for r in sorted(raw, key=lambda x: (x["case_id"], int(x["trial"]))):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    results = merge_trials(previous + raw) if repeat > 1 else sorted(previous + raw, key=lambda r: r["case_id"])

    # ---------- 失败归因：反事实重跑，只跑失败用例 ----------
    if attribute_failures is None:
        # CARLA 每条失败要多跑三次闭环，默认不开；mock 毫秒级，默认开
        attribute_failures = adapter_name != "carla"
    attribution_summary: Dict[str, Any] = {}
    if attribute_failures:
        attribution_summary = _attribute(results, lib, thresholds, adapter_name, adapter_opts or {})

    # ---------- 证据落盘：每条用例一份 manifest ----------
    by_id = {c.case_id: c for c in cases}
    for r in results:
        case = by_id.get(r["case_id"])
        if case is None:
            continue
        m = evidence.build_manifest(lib[case.scenario_id], case, thresholds, adapter_name, {"run_id": run_id})
        (run_dir / "manifests" / f"{case.case_id}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = _summarize(results, lib)
    summary["suite"] = suite_name
    if attribution_summary:
        summary["attribution"] = attribution_summary
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    clauses = json.loads(Path(clauses_path).read_text(encoding="utf-8")) if clauses_path else None
    paths = report.write_reports(out_dir, run_id, run_manifest, results, summary, clauses)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "summary": summary,
        "report": paths["html"],
        "cases": len(results),
        "workers": workers,
        "adapter": adapter_name,
    }


def _attribute(
    results: List[Dict[str, Any]],
    lib: Dict[str, Scenario],
    thresholds: Dict[str, Any],
    adapter_name: str,
    adapter_opts: Dict[str, Any],
) -> Dict[str, Any]:
    """给每条失败用例算主因，并把结果写回 results（报告与证据文件都用得上）。"""
    from .adapters import registry
    from .models import Case as CaseModel

    failed = [r for r in results if r.get("status") == "ok" and not r.get("passed")]
    if not failed:
        return {}

    adapter = registry.create(adapter_name, adapter_opts)
    counts: Dict[str, int] = {}
    for r in failed:
        sc = lib[r["scenario_id"]]
        case = CaseModel(
            case_id=r["case_id"],
            scenario_id=r["scenario_id"],
            params=dict(r["params"]),
            seed=0,
        )
        a = attr_mod.attribute(sc, case, r, thresholds, lambda s, c: adapter.run(s, c))
        r["attribution"] = a
        counts[a["primary"]] = counts.get(a["primary"], 0) + 1

    order = ["perception", "control", "planning", "scenario_severity", "comfort_boundary", "scenario_limit"]
    return {
        "total": len(failed),
        "counts": {k: counts.get(k, 0) for k in order if counts.get(k)},
        "labels": {k: attr_mod.FACTOR_LABEL[k] for k in order if counts.get(k)},
        "low_confidence": sum(1 for r in failed if r["attribution"]["confidence"] == "low"),
    }


def runner_for(scenario_root: str | Path, adapter_name: str = "mock", adapter_opts: Optional[Dict[str, Any]] = None):
    """构造 verify 用的重放函数：只依赖 manifest 与原始场景，不读结果文件。"""
    lib = load_library(scenario_root)
    adapter = None

    def _runner(manifest: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal adapter
        if adapter is None:
            from .adapters import registry

            adapter = registry.create(adapter_name, adapter_opts or {})
        from .models import Case

        sc = lib[result["scenario_id"]]
        case = Case.from_dict(
            {
                "case_id": result["case_id"],
                "scenario_id": result["scenario_id"],
                "params": result["params"],
                # 种子必须从记录里取：感知噪声按种子生成，写死 0 会让复算对不上
                "seed": result.get("seed", 0),
            }
        )
        return adapter.run(sc, case)

    return _runner
