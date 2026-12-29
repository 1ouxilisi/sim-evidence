#!/usr/bin/env python3
"""M1 主流程：文本 → 陈述 → 字段映射 → provided 判定 → 层级判定 → 报告。

用法：
    # 真调模型
    python3 pipeline.py --text report.txt --title "..." --backend openai:https://...:model --out runs/x.json
    # 离线复跑（读已抽好的陈述，只跑映射之后的流程）
    python3 pipeline.py --text report.txt --title "..." --claims-json runs/x.claims.json --out runs/x.json

判定规则与 审报告/audit_report_layers.py 完全一致，口径不新增。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import Claim, ExtractionResult, FieldDict, validate_claims  # noqa: E402
from doc import Doc, text_provided  # noqa: E402
import extract_rule  # noqa: E402
import prompts  # noqa: E402
from llm import extract_json, get_backend  # noqa: E402


# ---------- 1. 抽陈述 ----------

MAX_CHARS = 24000


def clip(text: str) -> str:
    """报告超长时不能简单截头——结论段在最后，配置项在最前。"""
    if len(text) <= MAX_CHARS:
        return text
    head, tail = 6000, MAX_CHARS - 6000
    return text[:head] + "\n……（中间省略）……\n" + text[-tail:]


def extract_claims(text: str, title: str, backend) -> tuple[list[Claim], list[dict]]:
    user = prompts.EXTRACT_USER.format(title=title, text=clip(text))
    raw = backend.complete(prompts.EXTRACT_SYSTEM, user)
    data = json.loads(extract_json(raw))
    claims = [
        Claim(
            id=c.get("id") or f"A{i+1:02d}",
            page=c.get("page"),
            quote=c.get("quote", ""),
            claim=c.get("claim", ""),
            confidence=float(c.get("confidence", 0.0)),
        )
        for i, c in enumerate(data.get("claims", []))
    ]
    return claims, data.get("skipped", [])


# ---------- 2. 映射字段 ----------

def map_fields(claims: list[Claim], fd: FieldDict, backend) -> list[str]:
    if not claims:
        return []
    payload = [
        {"id": c.id, "claim": c.claim, "quote": c.quote[:120]} for c in claims
    ]
    user = prompts.MAP_USER.format(claims_json=json.dumps(payload, ensure_ascii=False, indent=1))
    system = prompts.MAP_SYSTEM.format(
        field_dict=json.dumps(
            [{"key": f.key, "zh": f.zh, "kind": f.kind} for f in fd.fields],
            ensure_ascii=False, indent=1,
        )
    )
    raw = backend.complete(system, user)
    data = json.loads(extract_json(raw))
    warnings = []
    by_id = {c.id: c for c in claims}
    for m in data.get("mappings", []):
        c = by_id.get(m.get("id"))
        if not c:
            warnings.append(f"映射出现未知 id：{m.get('id')}")
            continue
        c.depends = list(m.get("depends") or [])
        c.confidence = min(c.confidence, float(m.get("confidence", c.confidence or 0.0)))
        note = (m.get("note") or "").strip()
        if note:
            c.notes.append(note)
        if not c.depends:
            c.status = "out_of_scope" if "out_of_scope" in note else "needs_review"
    return warnings


# ---------- 3. provided 判定（规则，不由模型） ----------

find_provided = text_provided  # 纯文本入口，pdf 走 Doc.find_provided


# ---------- 4. 层级判定（口径同 audit_report_layers.py） ----------

def judge_layer(depends: dict[str, str], provided: list[str]) -> dict:
    missing = [f for f in depends if f not in provided]
    total = len(depends)
    got = total - len(missing)
    coverage = got / total if total else 0.0
    kinds_hit = {depends[f] for f in depends}
    kinds_missing = {depends[f] for f in missing}

    if coverage == 1.0:
        layer = "L4" if kinds_hit == {"config"} else "L1"
    elif coverage > 0:
        layer = "L2"
    else:
        layer = "L3"

    return {
        "total": total,
        "got": got,
        "coverage": coverage,
        "layer": layer,
        "missing": missing,
        "missing_frame": sorted(k for k in missing if depends[k] == "frame"),
    }


# ---------- 5. 主流程 ----------

def run(doc, title: str, fd: FieldDict, backend=None,
        preset_claims: list[Claim] | None = None) -> tuple[ExtractionResult, dict, list[str]]:
    if isinstance(doc, str):
        doc = Doc(doc)
    text = doc.flat
    warnings: list[str] = []
    skipped: list[dict] = []

    if preset_claims is not None:
        claims = preset_claims
        if backend is not None and backend != "rule":
            warnings += map_fields(claims, fd, backend)
    elif backend == "rule" or backend is None:
        claims = extract_rule.extract(doc, fd)
    else:
        claims, skipped = extract_claims(text, title, backend)
        warnings += map_fields(claims, fd, backend)

    warnings += validate_claims(claims, fd)

    judged = []
    for c in claims:
        if c.status in ("out_of_scope",) or not c.depends:
            judged.append({"id": c.id, "layer": "-", "note": c.status})
            continue
        deps_kinds = fd.kinds_of(c.depends)
        c.provided, ev = doc.find_provided(c.depends, fd)
        j = judge_layer(deps_kinds, [fd.by_key[k].zh for k in c.provided])
        j["id"] = c.id
        j["evidence"] = ev
        judged.append(j)

    backend_name = getattr(backend, "name", None)
    if not backend_name:
        backend_name = "preset" if preset_claims is not None else "rule"

    result = ExtractionResult(
        report={"title": title, "source": doc.source or "text"},
        extractor={"backend": backend_name, "field_dict": fd.version},
        claims=claims, skipped=skipped,
    )
    summary = {
        "claims": len(claims),
        "in_scope": sum(1 for c in claims if c.depends),
        "layers": {},
        "missing_total": 0,
        "missing_frame_total": 0,
        "judged": judged,
    }
    for j in judged:
        if j.get("layer") in ("L1", "L2", "L3", "L4"):
            summary["layers"][j["layer"]] = summary["layers"].get(j["layer"], 0) + 1
            summary["missing_total"] += len(j.get("missing", []))
            summary["missing_frame_total"] += len(j.get("missing_frame", []))
    return result, summary, warnings


def render_md(result: ExtractionResult, summary: dict, fd: FieldDict) -> str:
    lines = [f"报告：{result.report['title']}", ""]
    lines.append("| 编号 | 页 | 陈述 | 依赖 | 给出 | 覆盖 | 层级 |")
    lines.append("|---|---|---|---|---|---|---|")
    judged = {j["id"]: j for j in summary["judged"]}
    for c in result.claims:
        if c.status == "out_of_scope":
            continue
        j = judged.get(c.id, {})
        text = c.claim.replace("|", "｜")
        if len(text) > 40:
            text = text[:39] + "…"
        lines.append(
            f"| {c.id} | {c.page if c.page is not None else '-'} | {text} | "
            f"{j.get('total', 0)} | {j.get('got', 0)} | "
            f"{j.get('coverage', 0):.0%} | {j.get('layer', '-')} |"
        )
    lines.append("")
    layers = summary["layers"]
    lines.append(
        "汇总：" + " / ".join(f"{k} {layers.get(k, 0)} 条" for k in ("L1", "L2", "L3", "L4"))
        + f"，共 {summary['in_scope']} 条在范围内。"
    )
    lines.append(f"缺字段合计 {summary['missing_total']} 项，其中帧级时序量 {summary['missing_frame_total']} 项。")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="")
    ap.add_argument("--pdf", default="")
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="")
    ap.add_argument("--claims-json", default="", help="预设陈述（跳过抽取，只跑映射之后）")
    args = ap.parse_args()

    if not (args.pdf or args.text):
        ap.error("要么 --pdf，要么 --text")
    doc = Doc.load(args.pdf or args.text)
    fd = FieldDict.load()

    backend = get_backend(args.backend) if args.backend else None
    preset = None
    if args.claims_json:
        raw = json.loads(Path(args.claims_json).read_text(encoding="utf-8"))
        preset = [
            Claim(
                id=c["id"], page=c.get("page"), quote=c.get("quote", ""),
                claim=c.get("claim", ""), depends=c.get("depends", []),
                confidence=float(c.get("confidence", 0.0)),
            )
            for c in raw["claims"]
        ]

    result, summary, warnings = run(doc, args.title, fd, backend=backend, preset_claims=preset)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    payload["judged"] = summary["judged"]
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render_md(result, summary, fd)
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")

    print(md)
    if warnings:
        print(f"\n告警 {len(warnings)} 条：")
        for w in warnings[:20]:
            print("  -", w)
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
