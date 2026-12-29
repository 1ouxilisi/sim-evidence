#!/usr/bin/env python3
"""仓库自检：一条命令，四项判定。

这个脚本站在访客的位置工作：不 import 项目任何代码，只用标准库和 subprocess。
它不证明项目"对"，只回答一个问题——你把仓库拿下来，跑出来的数，和作者报告的一致吗？

四项：
  1. 依赖       sim_evidence/ 顶层的 import 是否全部来自标准库
  2. 测试       pytest 全量（未安装 pytest 则跳过，不影响核心结论）
  3. 复算       recheck：落盘帧 -> 指标，是否与 results.jsonl 一致
  4. 独立校验   tools/independent_check.py：不 import 本项目，重算 6 指标 + 帧哈希

用法：
    python3 tools/selfcheck.py
    python3 tools/selfcheck.py --run-dir samples/evidence_v1
    python3 tools/selfcheck.py --require-tests     # 要求 pytest 必须存在

退出码：0 = 无 FAIL；1 = 至少一项 FAIL。
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DEFAULT = "samples/evidence_v1"

STDLIB = getattr(sys, "stdlib_module_names", None)


def run(cmd, cwd=ROOT):
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def is_std(name: str):
    """True/False；Python < 3.10 没有 stdlib_module_names，返回 None 表示无法判定。"""
    if STDLIB is None:
        return None
    return name in STDLIB or name in sys.builtin_module_names


def _top_names(node):
    """从 Import / ImportFrom 节点取顶层模块名；相对导入返回空。"""
    if isinstance(node, ast.Import):
        return [a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        if node.level or not node.module:
            return []
        return [node.module.split(".")[0]]
    return []


def _module_index(pkg):
    """文件 -> 模块名（sim_evidence.x.y）。"""
    idx = {}
    for f in pkg.rglob("*.py"):
        rel = f.relative_to(pkg)
        parts = list(rel.parts[:-1])
        if rel.stem != "__init__":
            parts.append(rel.stem)
        key = ".".join(["sim_evidence"] + parts) if parts else "sim_evidence"
        idx[key] = f
    return idx


def _resolve(cur, level, module, names):
    """把 ImportFrom 解析成绝对模块名列表（只用于本地相对导入）。"""
    if level == 0:
        return []
    parts = cur.split(".")
    keep = parts[:len(parts) - level] if level <= len(parts) else []
    if module:
        return [".".join(keep + module.split("."))]
    return [".".join(keep + [n]) for n in names]


def check_deps():
    """从入口出发做可达性分析，只有"走得到"的模块级导入才算必需依赖。

    为什么不直接扫全部文件：vla.py 模块级写着 import numpy，但入口从不 import 它，
    它只在用户显式调用 vla 子命令时才被加载。把这种算成必需依赖，会把
    "报告里的数不需要第三方库就能重算"这件事说错。
    """
    pkg = ROOT / "sim_evidence"
    idx = _module_index(pkg)
    entries = ["sim_evidence", "sim_evidence.cli"]
    files = sorted(pkg.rglob("*.py"))

    if STDLIB is None:
        return "SKIP", "当前 Python 无 stdlib_module_names，无法自动判定（需 3.10+）", {}

    required, deferred = {}, {}
    seen, queue = set(), list(entries)

    while queue:
        mod = queue.pop()
        if mod in seen or mod not in idx:
            continue
        seen.add(mod)
        f = idx[mod]
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue                      # 函数体内的导入视为延迟
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top == "sim_evidence":
                        queue.append(a.name)
                    elif is_std(top) is False:
                        required.setdefault(top, set()).add(str(f.relative_to(ROOT)))
            else:
                if node.level:
                    queue.extend(_resolve(mod, node.level, node.module, [a.name for a in node.names]))
                    continue
                top = (node.module or "").split(".")[0]
                if top == "sim_evidence":
                    queue.append(node.module)
                elif is_std(top) is False:
                    required.setdefault(top, set()).add(str(f.relative_to(ROOT)))

    # 不可达模块里的第三方导入：只是可选路径，列出来但不影响判定
    for mod, f in idx.items():
        if mod in seen:
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in tree.body:
            for t in _top_names(node):
                if t not in ("sim_evidence",) and is_std(t) is False:
                    deferred.setdefault(t, set()).add(str(f.relative_to(ROOT)))

    tail = ""
    if deferred:
        names = sorted(deferred)
        tail = (f"；另有 {len(names)} 个仅出现在入口不可达的模块中：{', '.join(names)}"
                f"（vla 子命令 / CARLA 适配器这类可选路径，默认不加载）")

    if not required:
        return ("PASS", f"0 个必需第三方依赖（从入口可达 {len(seen)} 个模块，"
                        f"共 {len(files)} 个文件）{tail}", {})
    return ("FAIL", f"入口可达路径上导入了 {len(required)} 个非标准库模块："
                    f"{', '.join(sorted(required))}{tail}", {k: sorted(v)[:3] for k, v in required.items()})


def check_tests(require):
    rc, out = run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"])
    if "No module named pytest" in out or rc == 4:
        if require:
            return "FAIL", "未安装 pytest（--require-tests 要求必须跑）", {}
        return "SKIP", "未安装 pytest；核心结论不依赖它，装后可重跑（pip install pytest）", {}
    tail = [ln for ln in out.strip().splitlines() if ln.strip()]
    summary = tail[-1] if tail else ""
    if " passed" not in summary and " error" not in summary and " failed" not in summary:
        summary = (tail[-2] if len(tail) > 1 else out.strip()[-160:])
    if rc == 0:
        return "PASS", summary, {}
    return "FAIL", summary or out.strip()[-400:], {}


def check_recheck(run_dir):
    cmd = [sys.executable, "-m", "sim_evidence.cli", "recheck", str(run_dir),
           "--scenarios", "scenarios", "--json"]
    rc, out = run(cmd)
    i, j = out.find("{"), out.rfind("}")
    if i < 0 or j < 0:
        return "FAIL", f"recheck 没有输出 JSON（退出码 {rc}）：{out.strip()[:300]}", {}
    try:
        d = json.loads(out[i:j + 1])
    except json.JSONDecodeError as e:
        return "FAIL", f"recheck 输出不是合法 JSON：{e}", {}
    if d.get("error"):
        return "FAIL", str(d["error"]), {}

    msg = (f"{d.get('cases_rechecked_ok', 0)}/{d.get('cases_with_frames', 0)} 条用例复算一致，"
           f"{d.get('fields_checked', 0)} 个字段，"
           f"不一致 {d.get('cases_mismatch', 0)} 条 / "
           f"帧哈希不符 {d.get('frames_digest_bad', 0)} 条")
    status = "PASS" if d.get("ok") and rc == 0 else "FAIL"
    return status, msg, {}


def check_independent(run_dir):
    rc, out = run([sys.executable, "tools/independent_check.py", str(run_dir)])
    line_cmp = next((ln.strip() for ln in out.splitlines() if ln.startswith("指标复算")), "")
    line_dg = next((ln.strip() for ln in out.splitlines() if ln.startswith("帧完整性")), "")
    if not line_cmp:
        return "FAIL", f"独立校验器没有输出预期结果（退出码 {rc}）：{out.strip()[:300]}", {}
    msg = "；".join(x for x in (line_dg, line_cmp) if x)
    return ("PASS" if rc == 0 else "FAIL"), msg, {}


MARK = {"PASS": "PASS", "FAIL": "FAIL", "SKIP": "SKIP"}


def main() -> int:
    ap = argparse.ArgumentParser(description="仓库自检：一条命令，四项判定")
    ap.add_argument("--run-dir", default=RUN_DEFAULT, help=f"证据 run 目录（默认 {RUN_DEFAULT}）")
    ap.add_argument("--require-tests", action="store_true", help="pytest 缺失视为 FAIL")
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    if not run_dir.exists():
        print(f"找不到 run 目录：{run_dir}")
        return 2

    print("sim-evidence 仓库自检 / selfcheck")
    print(f"仓库 {ROOT}")
    print(f"环境 Python {sys.version.split()[0]} / {sys.platform}")
    print(f"run  {run_dir.relative_to(ROOT) if str(run_dir).startswith(str(ROOT)) else run_dir}")
    print()

    steps = [
        ("依赖", lambda: check_deps()),
        ("测试", lambda: check_tests(a.require_tests)),
        ("复算", lambda: check_recheck(run_dir)),
        ("独立校验", lambda: check_independent(run_dir)),
    ]

    results = []
    for idx, (label, fn) in enumerate(steps, 1):
        print(f"[{idx}/4] {label} ……", flush=True)
        try:
            st, msg, extra = fn()
        except Exception as e:               # 自检脚本自己不能崩
            st, msg, extra = "FAIL", f"{type(e).__name__}: {e}", {}
        results.append((label, st, msg, extra))

    print()
    width = max(len(l) for l, *_ in results)
    for label, st, msg, _ in results:
        print(f"  [{MARK[st]:4s}] {label:<{width}}  {msg}")

    fails = [r for r in results if r[1] == "FAIL"]
    skips = [r for r in results if r[1] == "SKIP"]
    print()
    if not fails:
        print("结论：核心判定全部通过。你算出来的数，和作者报告的一致。")
        if skips:
            print(f"      跳过了 {len(skips)} 项（原因见上），不影响上面的判定。")
    else:
        print(f"结论：{len(fails)} 项未通过 —— {', '.join(f[0] for f in fails)}。")
        print("      这是本脚本希望被抓到的情况。请把完整输出贴到 issue：")
        print("      https://gitee.com/beyond-invincibility/sim-evidence/issues")
    print()
    print("本脚本不覆盖：条款判定口径、车道/导流区几何、感知统计。它只回答"
          "「报告里的数能不能从公开帧重算出来」。")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
