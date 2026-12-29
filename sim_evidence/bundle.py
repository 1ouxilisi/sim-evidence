"""证据包：把散落一地的报告钉成一包，并且能验有没有被改过。

问题不是"有没有报告"，是**交出去之后没人能证明这包东西没被换过**。
`verify` 能证明"重跑得到同样的数"，但它需要环境；客户拿到的是一个压缩包，
他手上不该有 Python、不该有场景库、也不该被要求重跑一遍才能相信。

所以证据包做三件事：
  1. **收齐**：run 目录 + 各层报告 + 条款快照 + 口径文件，一份不缺（缺了就是缺了）。
  2. **钉死**：每个文件一个 SHA-256，全部汇总成一个根哈希写进 manifest。
     改任何一个字节、删任何一个文件，根哈希都对不上。
  3. **可复核**：`bundle verify` 不需要场景库、不需要跑仿真，只做哈希复算——
     这是"能把证据交给第三方"的最低条件。

必须说清的边界：哈希证明的是"这份文件自打包后没被动过"，**不证明文件内容的结论是对的**。
结论对不对靠 `verify`（可复算）和 `crosscheck`（换实现一致）；哈希只防篡改，不防错。
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import evidence

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_NAME = "BUNDLE.json"
INDEX_NAME = "INDEX.md"

# 交付包里"应当有"的报告。缺一份不致命，但要在清单里显式标出来——
# 悄悄少一个附件，比多报一个错误难查得多。
EXPECTED_REPORTS = {
    "report.html": "主报告（用例、判定、条款覆盖）",
    "compliance_gap.html": "标准差距表（17 条条款的四态）",
    "tolerance.html": "判据口径与结论脆弱性",
    "reliability.html": "可靠性样本量（跑够了吗）",
    "crosscheck_steps.html": "跨实现交叉验证（步长）",
    "crosscheck_perception.html": "跨实现交叉验证（感知）",
    "registration.html": "轨迹配准",
    "preflight.html": "现场预检",
    "credibility.html": "可信度自查（附录 A 可执行部分）",
    "clause_workbench.html": "条款映射工作台",
}

# 必须随包走的配置快照：口径、条款、版本。没有它们，报告里的数字无法被独立复核。
CONFIG_SNAPSHOT = [
    "rules/clauses.json",
    "rules/thresholds.json",
    "rules/tolerances/default.json",
    "rules/tolerances/strict.json",
    "rules/tolerances/relaxed.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def root_hash(entries: Sequence[Dict[str, Any]]) -> str:
    """根哈希：按路径排序后逐行 "路径:哈希" 再取一次 SHA-256。

    不用真正的 Merkle 树——这里只需要"任何一处改动都能被发现"，
    排序后的线性摘要足够，且第三方用 sha256sum 就能手算复核。
    """
    lines = [f"{e['path']}:{e['sha256']}" for e in sorted(entries, key=lambda x: x["path"])]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _walk(base: Path) -> Iterable[Path]:
    for p in sorted(base.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            yield p


def _rel(p: Path, base: Path, fallback_root: Optional[Path] = None) -> str:
    """包内路径：优先相对项目根（读起来像仓库结构）；
    不在根下时（比如临时目录里的 run）退化成 `run 名/相对路径`，绝不截成同名文件。"""
    try:
        return str(p.relative_to(base))
    except ValueError:
        pass
    if fallback_root is not None:
        try:
            return f"{fallback_root.name}/{p.relative_to(fallback_root)}"
        except ValueError:
            pass
    return p.name


def collect(run_dir: Path, extras: Sequence[Path] = (), base: Path = ROOT) -> List[Dict[str, Any]]:
    """收集要进包的文件。每个条目带上绝对来源 _src，打包时用；写进 manifest 前会去掉。"""
    entries: List[Dict[str, Any]] = []
    for p in _walk(run_dir):
        entries.append({"path": _rel(p, base, run_dir), "size": p.stat().st_size,
                        "sha256": sha256_file(p), "kind": "run", "_src": str(p)})
    for p in extras:
        p = Path(p)
        if not p.exists():
            entries.append({"path": _rel(p, base), "size": None, "sha256": None, "kind": "missing"})
            continue
        entries.append({"path": _rel(p, base), "size": p.stat().st_size, "sha256": sha256_file(p),
                        "kind": "report", "_src": str(p)})
    for rel in CONFIG_SNAPSHOT:
        p = base / rel
        if p.exists():
            entries.append({"path": rel, "size": p.stat().st_size, "sha256": sha256_file(p),
                            "kind": "config", "_src": str(p)})
    return entries


def build(run_dir: str | Path, out_zip: str | Path, extras: Sequence[str | Path] = (),
          note: str = "") -> Dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    base = ROOT
    extras_p = [Path(e).resolve() for e in extras]

    summary = {}
    sp = run_dir / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))

    entries = collect(run_dir, extras_p, base)
    missing_reports = [name for name in EXPECTED_REPORTS
                       if not any(Path(e["path"]).name == name for e in entries) and name != "report.html"]
    emitted = [e for e in entries if e["sha256"]]
    manifest = {
        "tool": "sim-evidence",
        "version": evidence.VERSION,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "run_dir": str(run_dir.relative_to(base)) if run_dir.is_relative_to(base) else run_dir.name,
        "note": note,
        "run_summary": {k: summary.get(k) for k in
                        ("total", "passed", "failed", "errors", "scenarios", "unstable", "by_class")
                        if k in summary},
        "files": sorted([{k: v for k, v in e.items() if k != "_src"} for e in entries],
                        key=lambda x: x["path"]),
        "file_count": len(emitted),
        "total_bytes": sum(e["size"] or 0 for e in emitted),
        "root_sha256": root_hash(emitted),
        "missing_expected_reports": missing_reports,
        "boundary": ("根哈希只能证明包内文件自打包后未被改动，不能证明结论正确；"
                     "结论可复算性靠 verify，实现间一致性靠 crosscheck。"),
    }

    manifest["files"] = sorted([{k: v for k, v in e.items() if k != "_src"} for e in entries],
                               key=lambda x: x["path"])
    index = _render_index(manifest)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for e in entries:
            if not e["sha256"] or not e.get("_src"):
                continue
            z.write(e["_src"], e["path"])
        z.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
        z.writestr(INDEX_NAME, index)
    manifest["zip"] = str(out_zip)
    manifest["zip_bytes"] = out_zip.stat().st_size
    return manifest


def _render_index(m: Dict[str, Any]) -> str:
    lines = [f"# 证据包 {m['version']} · {m['run_dir']}", ""]
    rs = m.get("run_summary") or {}
    if rs:
        lines.append(f"- 用例 {rs.get('total')} 条，通过 {rs.get('passed')}，失败 {rs.get('failed')}，"
                     f"异常 {rs.get('errors')}，场景 {rs.get('scenarios')} 个")
    lines.append(f"- 打包时间 {m['created_at']}")
    lines.append(f"- 文件 {m['file_count']} 个，合计 {m['total_bytes'] / 1024:.0f} KB")
    lines.append(f"- 根哈希 `{m['root_sha256']}`")
    if m.get("note"):
        lines.append(f"- 备注：{m['note']}")
    lines += ["", "## 有什么", "", "| 文件 | 大小 | SHA-256（前 16 位） |", "| --- | --- | --- |"]
    for e in m["files"]:
        if not e["sha256"]:
            lines.append(f"| {e['path']} | — | **缺失** |")
            continue
        lines.append(f"| {e['path']} | {e['size']} B | `{e['sha256'][:16]}` |")
    lines += ["", "## 怎么复核", "",
              "```bash", "sim-evidence bundle verify 证据包.zip", "```", "",
              "不用装场景库、不用重跑仿真：只做哈希复算。",
              "手算也行：把上表按路径排序，每行写成 `路径:sha256`，用换行连接后再取一次 SHA-256，"
              f"应当等于 `{m['root_sha256']}`。", "",
              "## 边界", "", m["boundary"]]
    if m.get("missing_expected_reports"):
        lines += ["", "## 缺的报告", ""] + [f"- {x}（{EXPECTED_REPORTS.get(x, '')}）"
                                          for x in m["missing_expected_reports"]]
    return "\n".join(lines) + "\n"


def verify(zip_path: str | Path) -> Dict[str, Any]:
    """只靠这个包本身复核：逐文件复算哈希，再对根哈希。不改、不跑、不联网。"""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        return {"ok": False, "reason": f"找不到证据包：{zip_path}"}
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        if MANIFEST_NAME not in names:
            return {"ok": False, "reason": f"包里没有 {MANIFEST_NAME}，不是有效的证据包"}
        m = json.loads(z.read(MANIFEST_NAME).decode("utf-8"))
        problems: List[Dict[str, str]] = []
        checked = 0
        entries: List[Dict[str, Any]] = []
        for e in m["files"]:
            if not e.get("sha256"):
                problems.append({"path": e["path"], "issue": "manifest 里登记为缺失"})
                continue
            if e["path"] not in names:
                problems.append({"path": e["path"], "issue": "包内找不到该文件"})
                continue
            h = hashlib.sha256(z.read(e["path"])).hexdigest()
            checked += 1
            entries.append({"path": e["path"], "sha256": h})
            if h != e["sha256"]:
                problems.append({"path": e["path"], "issue": "内容被改动（哈希不符）"})
        declared = {e["path"] for e in m["files"] if e.get("sha256")}
        # 目录条目（形如 output/）不算"多出来的文件"，否则清单噪音盖住真问题
        extra = sorted(x for x in names - declared - {MANIFEST_NAME, INDEX_NAME}
                       if not x.endswith("/"))
        recomputed = root_hash(entries)
        root_ok = recomputed == m["root_sha256"] and not problems
        return {
            "ok": root_ok,
            "checked": checked,
            "root_sha256": m["root_sha256"],
            "recomputed_root": recomputed,
            "problems": problems,
            "extra_files": extra,
            "version": m.get("version"),
            "run_dir": m.get("run_dir"),
            "boundary": m.get("boundary"),
        }


def render_text(rep: Dict[str, Any]) -> str:
    if "problems" not in rep:
        return f"证据包复核失败：{rep.get('reason')}"
    lines = [f"证据包复核 · {rep.get('checked')} 个文件 · 版本 {rep.get('version')}", ""]
    lines.append(f"  声明根哈希 {rep['root_sha256']}")
    lines.append(f"  复算根哈希 {rep['recomputed_root']}")
    lines.append(f"  结论：{'通过——包内文件自打包后未被改动' if rep['ok'] else '不通过'}")
    for p in rep["problems"]:
        lines.append(f"    ✗ {p['path']}：{p['issue']}")
    if rep.get("extra_files"):
        lines.append("  包内多出未登记文件（不影响完整性判定，但要问清来源）：")
        for x in rep["extra_files"][:10]:
            lines.append(f"    · {x}")
    lines.append("")
    lines.append("哈希只防篡改，不防错：结论对不对靠 verify（可复算）与 crosscheck（换实现一致）。")
    return "\n".join(lines)
