#!/usr/bin/env python3
"""simcheck — 仿真报告证据链核查（本地 CLI）

    python3 simcheck/cli.py report.pdf --title "某某车型"
    python3 simcheck/cli.py report.pdf --claims 已抽好的.json     # 离线复跑，零模型调用
    python3 simcheck/cli.py --licence              # 看本机机器码

默认不出网：不传 --backend 就走 replay/预设陈述，判定全部本地算。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from doc import Doc
from license import describe, machine_id, verify
from pipeline import run
from report import render
from schema import Claim, FieldDict

TOOL_VERSION = "0.1.0"


def load_claims(path: str) -> list[Claim]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Claim(
            id=c["id"], page=c.get("page"), quote=c.get("quote", ""),
            claim=c.get("claim", ""), depends=c.get("depends", []),
            confidence=float(c.get("confidence", 0.0)),
        )
        for c in raw["claims"]
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="simcheck", description="仿真报告证据链核查")
    ap.add_argument("file", nargs="?", help="报告文件（.pdf 或 .txt）")
    ap.add_argument("--title", default="", help="报告标题，缺省用文件名")
    ap.add_argument("--claims", default="", help="已抽好的陈述 JSON（跳过模型）")
    ap.add_argument("--backend", default="rule", help="rule（默认，零依赖）| ollama:模型 | openai:端点:模型")
    ap.add_argument("--out", default="", help="输出目录，默认 ./out")
    ap.add_argument("--license", dest="license_code", default="", help="授权码")
    ap.add_argument("--licence", action="store_true", help="显示本机机器码")
    args = ap.parse_args(argv)

    if args.licence:
        print(f"机器码：{machine_id()}")
        return 0

    if not args.file:
        ap.error("请给出报告文件")

    auth = verify(args.license_code)
    full = auth["ok"]

    path = Path(args.file)
    if not path.exists():
        print(f"找不到文件：{path}", file=sys.stderr)
        return 2

    doc = Doc.load(path)
    if len(doc.flat) < 500:
        print("文本过短，可能不是可解析的报告（扫描件需要先 OCR）", file=sys.stderr)
        return 2

    title = args.title or path.stem
    fd = FieldDict.load()

    preset = load_claims(args.claims) if args.claims else None
    backend = None
    if args.backend and args.backend != "rule":
        from llm import get_backend
        backend = get_backend(args.backend)
    elif args.backend == "rule":
        backend = "rule"

    result, summary, warnings = run(doc, title, fd, backend=backend, preset_claims=preset)

    out_dir = Path(args.out or "out")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    payload = result.to_dict()
    payload["judged"] = summary["judged"]
    payload["license"] = auth["edition"] if full else "free"
    (out_dir / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = render(result, summary, fd, doc, full=full, tool_version=TOOL_VERSION)
    (out_dir / f"{stem}.md").write_text(md + "\n", encoding="utf-8")

    print(md)
    if args.backend == "rule" and not args.claims:
        print()
        print("—— 规则模式：不调用模型，只按字面匹配字段，适合先看一眼。")
        print("   正式核查请用 --backend 接模型，或把本文件生成的 claims 校对后 --claims 复跑。")
    if not full:
        print()
        print("—— 免费版：只显示前 2 条与摘要。完整报告需授权码。")
        print(f"   本机机器码 {machine_id()}，凭此码购买授权。")
    if warnings:
        print(f"\n[内部告警 {len(warnings)} 条，交付前请复核]")
        for w in warnings[:10]:
            print("  -", w)
    print(f"\n已写入 {out_dir / stem}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
