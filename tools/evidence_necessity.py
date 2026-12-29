#!/usr/bin/env python3
"""证据必要性分析：把「条款依赖哪些字段」从声明变成实证。

背景：所有合规工具都有一张追溯矩阵，写着"条款 X 依赖字段 a/b/c"。这张表是
**人填的**，从来没有人验证过它——声明依赖的字段可能根本没被读，真正决定结论
的字段可能压根没写进去。矩阵一旦和代码脱节，它就从证据变成了装饰。

这个工具做三件事：

  1. 指标层消融：逐个把指标置空，重判全部条款，看哪条真的从 pass/fail 掉成
     not_evaluable。得到的是**实证依赖矩阵**。
  2. 与 `sim_evidence/evidence_index.py` 里声明的依赖表逐条对比，分出三类：
     声明且实证（可信）、声明但实证无影响（过度声明）、实证有影响但没声明（漏声明）。
  3. 帧字段层消融：逐个删掉帧里的一个字段，重算指标再重判，得到"从原始帧到
     条款结论"的真实因果；并反向求出一个**最小充分字段集**——保留这些字段，
     全部条款结论一个字都不变，其余字段是证据冗余。

不改动 sim_evidence 包，只调用它的公开函数，因此不影响代码指纹。

用法：
    python3 tools/evidence_necessity.py samples/evidence_v1 --scenarios scenarios
    python3 tools/evidence_necessity.py samples/evidence_v1 --scenarios scenarios --md out.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_evidence import clausejudge, recompute  # noqa: E402
from sim_evidence.evidence_index import CLAUSE_EVIDENCE  # noqa: E402
from sim_evidence.markings import Markings  # noqa: E402
from sim_evidence.recheck import _scan_scenarios  # noqa: E402

Key = Tuple[str, str]


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _states(rows: List[Dict[str, Any]]) -> Dict[Key, str]:
    return {(r["clause"], r["item"]): r["state"] for r in rows}


def _judge(metrics: Dict[str, Any]) -> Dict[Key, str]:
    has_infra = metrics.get("props_total") is not None
    rows = clausejudge.check_all(metrics, metrics.get("speed_limit_kmh"), has_infra)
    return _states(rows)


class Case:
    def __init__(self, run_dir: Path, rec: Dict[str, Any], frames: List[Dict[str, Any]],
                 markings, s0: Optional[float], default_lat: Optional[float]):
        self.rec = rec
        self.frames = frames
        self.markings = markings
        self.s0 = s0
        self.default_lat = default_lat

    def metrics(self, frames: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        return recompute.metrics_from_frames(
            self.frames if frames is None else frames,
            s0=self.s0, markings=self.markings, default_lat=self.default_lat,
        )


def load_cases(run_dir: Path, scenario_root: Optional[str]) -> List[Case]:
    results = _read_jsonl(run_dir / "results.jsonl")
    lib = _scan_scenarios(scenario_root)
    marks = {}
    for sid, sc in lib.items():
        mk = Markings.from_dict(getattr(sc, "markings", None))
        if not mk.empty():
            marks[sid] = mk
    out = []
    for r in results:
        if r.get("status") != "ok" or not r.get("frames_file"):
            continue
        frames = _read_jsonl(run_dir / r["frames_file"])
        if not frames:
            continue
        sid = r.get("scenario_id", "")
        engine = (r.get("metrics") or {}).get("engine")
        out.append(Case(
            run_dir=run_dir,
            rec=r,
            frames=frames,
            markings=marks.get(sid),
            s0=float((lib.get(sid).ego or {}).get("s0", 0.0)) if sid in lib else None,
            default_lat=None if engine == "carla" else 0.0,
        ))
    return out


def ablate_metrics(cases: List[Case]) -> Tuple[Dict[str, Dict[Key, Tuple[str, str]]], set]:
    """指标名 -> 条款 -> (基线状态, 消融后状态)，只记发生变化的部分。

    同时返回「本样本里至少有一次可判（pass/fail）」的条款集合。
    **必须先有这个集合再谈过度声明**：若某条款在本样本里恒为 not_evaluable，
    消融前后都是 NE，等于什么都没测到，把它算成"声明无效"是假阳性——
    这正是本项目一直在骂的"把判不了写成通过"的镜像错误。
    """
    effect: Dict[str, Dict[Key, Tuple[str, str]]] = {}
    judgeable: set = set()
    for c in cases:
        base_m = c.metrics()
        base = _judge(base_m)
        for key, st in base.items():
            if st in (clausejudge.PASS, clausejudge.FAIL):
                judgeable.add(key)
        for k in base_m:
            m2 = dict(base_m)
            m2[k] = None
            after = _judge(m2)
            for key, st in base.items():
                if after.get(key) != st:
                    effect.setdefault(k, {})[key] = (st, after.get(key))
    return effect, judgeable


def ablate_frames(cases: List[Case]) -> Dict[str, Dict[Key, Tuple[str, str]]]:
    """帧字段名 -> 条款 -> (基线状态, 删字段后状态)。

    字段缺失时 recompute 会抛 KeyError（并未容错成 not_evaluable），这种情况
    记为 ("crash", 异常名)——它同样是一种"影响结论"的方式，而且是最坏的一种：
    工具不是拒绝判定，是直接倒下。
    """
    fields: set = set()
    for c in cases:
        for f in c.frames:
            fields.update(f.keys())
    effect: Dict[str, Dict[Key, Tuple[str, str]]] = {}
    for fld in sorted(fields):
        for c in cases:
            if fld not in c.frames[0]:
                continue
            base = _judge(c.metrics())
            stripped = [{kk: vv for kk, vv in f.items() if kk != fld} for f in c.frames]
            try:
                after = _judge(c.metrics(stripped))
            except Exception as e:  # noqa: BLE001
                effect.setdefault(fld, {})[("<crash>", "")] = ("ok", type(e).__name__)
                continue
            for key, st in base.items():
                if after.get(key) != st:
                    effect.setdefault(fld, {})[key] = (st, after.get(key))
    return effect


def minimal_frame_set(cases: List[Case]) -> Tuple[List[str], List[str]]:
    """反向消除求极小充分字段集：留下的字段足以让全部条款结论一字不变。"""
    all_fields = sorted({k for c in cases for f in c.frames for k in f})
    keep = list(all_fields)

    def unchanged(subset: List[str]) -> bool:
        for c in cases:
            base = _judge(c.metrics())
            stripped = [{k: v for k, v in f.items() if k in subset} for f in c.frames]
            try:
                if _judge(c.metrics(stripped)) != base:
                    return False
            except Exception:  # noqa: BLE001  缺字段就崩，视为不可省
                return False
        return True

    for fld in list(all_fields):
        trial = [x for x in keep if x != fld]
        if unchanged(trial):
            keep = trial
    return keep, [f for f in all_fields if f not in keep]


def compare_with_declared(metric_effect: Dict[str, Dict[Key, Tuple[str, str]]],
                          judgeable: set):
    """声明 vs 实证。只对「可判条款」下结论，可判不了的归类为「未测到」。"""
    declared = {(c, i): set(meta["fields"]) for (c, i), meta in CLAUSE_EVIDENCE.items()}
    trusted, over, untested, missing = [], [], [], []
    for key, fields in declared.items():
        for f in sorted(fields):
            hits = metric_effect.get(f, {})
            if key in hits:
                trusted.append((key, f, hits[key]))
            elif key in judgeable:
                over.append((key, f))
            else:
                untested.append((key, f))
    for f, hits in metric_effect.items():
        for key in hits:
            if f not in declared.get(key, set()):
                missing.append((key, f, hits[key]))
    return trusted, over, untested, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()

    rd = Path(a.run_dir)
    cases = load_cases(rd, a.scenarios)
    if not cases:
        print(f"没有可用用例：{rd}")
        return 1

    metric_effect, judgeable = ablate_metrics(cases)
    frame_effect = ablate_frames(cases)
    keep, dropped = minimal_frame_set(cases)
    trusted, over, untested, missing = compare_with_declared(metric_effect, judgeable)

    L = []
    L.append(f"# 证据必要性分析 · {rd.name}")
    L.append("")
    all_fields = sorted({k for c in cases for f in c.frames for k in f})
    L.append(f"用例 {len(cases)} 个，帧字段 {len(all_fields)} 个，被判条款 "
             f"{len(_judge(cases[0].metrics()))} 项。")
    L.append("")
    L.append("**本样本里至少被判定过一次（pass/fail）的条款**："
             + ("、".join(f"{c} {i}" for c, i in sorted(judgeable)) or "（无）"))
    L.append("")
    L.append("其余条款在本样本里恒为 not_evaluable / not_applicable：mock 适配器没有采"
             "车道余量、静态设施、灯光回读这些量。对这些条款做消融测不到任何东西，"
             "下文一律归入「未测到」，**不算**过度声明。")
    L.append("")
    L.append("## 一、声明与实证：指标层消融")
    L.append("")
    L.append(f"- 声明且实证有影响（可信）：**{len(trusted)}** 组")
    L.append(f"- 声明了、条款可判、但置空后结论不变（过度声明）：**{len(over)}** 组")
    L.append(f"- 声明了但本样本判不出来（未测到）：**{len(untested)}** 组")
    L.append(f"- 没声明但确实影响结论（漏声明）：**{len(missing)}** 组")
    L.append("")
    if over:
        L.append("### 过度声明")
        L.append("")
        L.append("| 条款 | 字段 | 说明 |")
        L.append("|---|---|---|")
        for (cl, it), f in over:
            L.append(f"| {cl} {it} | `{f}` | 置空后该条款状态未变 |")
        L.append("")
    if missing:
        L.append("### 漏声明")
        L.append("")
        L.append("| 条款 | 字段 | 变化 |")
        L.append("|---|---|---|")
        for (cl, it), f, (before, after) in missing:
            L.append(f"| {cl} {it} | `{f}` | {before} → {after} |")
        L.append("")
    L.append("## 二、从帧到条款：帧字段层消融")
    L.append("")
    L.append("| 帧字段 | 影响的条款 | 变化 |")
    L.append("|---|---|---|")
    for f in all_fields:
        hits = frame_effect.get(f)
        if not hits:
            L.append(f"| `{f}` | — | 删除后全部条款结论不变 |")
        else:
            desc = "；".join(f"{cl} {it} {b}→{af}" for (cl, it), (b, af) in sorted(hits.items()))
            L.append(f"| `{f}` | {len(hits)} 项 | {desc} |")
    L.append("")
    L.append("## 三、最小充分字段集")
    L.append("")
    L.append(f"保留 **{len(keep)}** 个字段即可让全部条款结论一字不变：")
    L.append("")
    L.append("`" + "`, `".join(keep) + "`")
    L.append("")
    L.append(f"其余 **{len(dropped)}** 个字段对条款判定无影响（证据冗余）：")
    L.append("")
    L.append("`" + "`, `".join(dropped) + "`" if dropped else "（无）")
    L.append("")

    text = "\n".join(L)
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8")
        print(f"\n已写入 {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
