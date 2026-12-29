"""证据链层：让结论可复算、可审计。

客户在评审现场真正被问住的，从来不是"你们跑没跑仿真"，而是这三个问题：

- 这份报告里的结论，用什么版本的场景、什么版本的算法、什么参数跑出来的？
- 三个月后我重跑一遍，能不能得到同样的结果？
- 换个人来复核，他能不能独立复现？

做法很朴素：凡是影响结果的输入，全部序列化进 manifest；run 级用
"用例集合 + 阈值 + 引擎 + 版本"算 run_id（内容寻址），用例级各留一份
manifest，结果与哈希一起落盘。

复算校验分两种口径，不能混用：

- `frames` 口径：内置运动学模型是纯确定性计算，要求帧级哈希一致；
- `metrics` 口径：CARLA 服务端浮点并行，帧级不一致是常态，按指标容差比对。
  口径选择由结果里是否存在 frames_digest 决定，报告会写明用的是哪一种。
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# 包版本。必须和包名 vX.Y 对齐：报告里的"工具版本"取的就是这个值，
# 长期停在 6.1.0 而包名跑到 v7.5，读报告的人会以为拿错了版本。
VERSION = "7.13.0"


def sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def env_info() -> Dict[str, str]:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}


def build_manifest(
    scenario,
    case,
    thresholds: Dict[str, Any],
    adapter_name: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """用例级 manifest：一切影响这条结论的输入。"""
    manifest = {
        "tool_version": VERSION,
        "adapter": adapter_name,
        "scenario": {
            "id": scenario.id,
            "sha256": scenario.source.get("sha256"),
            "file": scenario.source.get("file"),
        },
        "case": {"case_id": case.case_id, "params": case.params, "seed": case.seed},
        "thresholds": thresholds,
        "env": env_info(),
        "created_at": now(),
    }
    if extra:
        manifest.update(extra)
    return manifest


def run_id_for(manifest: Dict[str, Any]) -> str:
    """对单份 manifest 取内容地址；created_at / env 不参与，避免无意义漂移。"""
    stable = {k: v for k, v in manifest.items() if k not in ("created_at", "env")}
    return sha256_obj(stable)[:16]


def run_signature(cases_meta: List[Dict[str, Any]], thresholds: Dict[str, Any],
                  adapter_name: str, ads_id: str = "") -> Dict[str, Any]:
    """run 级签名：用例集合 + 阈值 + 引擎 + 工具版本（+ 被测对象，若已声明）。

    刻意不含 workers / retries / 时间：并发度不能改变 run_id，
    否则"同一份输入"在 1 个和 16 个 worker 下会变成两个不同的 run。

    ads_id 是可选的，而且只在非空时才进哈希。原因很实际：
    同场景同参数跑两个不同的 ADS，adapter 名都叫 carla，签名一模一样，
    会拿到同一个 run_id 而结论相反——"同 id 同结论"这个引用前提直接废掉。
    实测撞过：两组故障注入共用 42c8ead00dfbe97c。

    但默认路径必须保持向后兼容：不声明被测对象时签名与历史完全一致，
    已有证据仍可按原 id 复现。要区分被测对象，跑之前就得声明（--ads-id），
    因为 run_id 在跑之前就要定（用来建目录），跑完再补已经来不及。
    """
    sig = {
        "tool_version": VERSION,
        "code": code_fingerprint(),
        "adapter": adapter_name,
        "thresholds": thresholds,
        "cases": sorted(cases_meta, key=lambda c: c["case_id"]),
    }
    # strip 放在这里而不是只放调用方：纯空白等于没声明，不该因为多打了几个空格
    # 就换出一个新 run_id。
    ads_id = (ads_id or "").strip()
    if ads_id:
        sig["ads"] = ads_id
    return sig


def code_fingerprint() -> str:
    """包内所有源码文件的内容哈希（前 12 位）。

    为什么不只靠 VERSION：两轮代码完全不同的 run，只要 VERSION 没改，就会拿到
    同一个 run_id——一份 run 目录同时代表两种行为，证据链在这一点上直接失效。
    版本号是人手动维护的意图，源码哈希是实际执行的代码，两者都要。

    只哈希 sim_evidence/ 下的 .py，跳过 __pycache__；路径也进哈希，
    这样"把 A 文件的函数挪到 B 文件"同样会改变指纹。
    """
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def frames_digest(frames: List[Dict[str, Any]]) -> str:
    """只对轨迹数值取哈希，用于验证"重跑结果一致"（frames 口径）。"""
    slim = [{k: f.get(k) for k in ("t", "ego_s", "ego_v", "lead_s", "lead_v", "a")} for f in frames]
    return sha256_obj(slim)


def metrics_close(a: Dict[str, Any], b: Dict[str, Any], tol: float = 0.05) -> bool:
    """指标容差比对（metrics 口径），用于 CARLA 这类非确定性引擎。"""
    if bool(a.get("collision")) != bool(b.get("collision")):
        return False
    for key in ("min_gap", "ttc_min", "max_decel", "max_jerk", "final_speed"):
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            if x is not y:
                return False
            continue
        scale = max(abs(float(x)), abs(float(y)), 1e-6)
        if abs(float(x) - float(y)) / scale > tol:
            return False
    return True


def load_run(d: str | Path) -> tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    d = Path(d)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    results = [json.loads(x) for x in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    return manifest, results, summary


def verify(d: str | Path, runner, tol: float = 0.05) -> Dict[str, Any]:
    """重放校验：拿 manifest 重跑，按结果类型选口径比对。

    runner(manifest, result) -> {"frames": [...], "metrics": {...}}
    """
    manifest, results, _ = load_run(d)
    mismatched: List[str] = []
    errored: List[str] = []
    modes = set()
    for r in results:
        if r.get("status") != "ok":
            errored.append(r["case_id"])
            continue
        try:
            out = runner(manifest, r)
        except Exception:
            errored.append(r["case_id"])
            continue
        if r.get("frames_digest"):
            modes.add("frames")
            if frames_digest(out["frames"]) != r["frames_digest"]:
                mismatched.append(r["case_id"])
        else:
            modes.add("metrics")
            if not metrics_close(out["metrics"], r["metrics"], tol):
                mismatched.append(r["case_id"])
    checked = len(results) - len(errored)
    return {
        "run_id": Path(d).name,
        "mode": "frames" if modes == {"frames"} else ("metrics" if modes == {"metrics"} else "mixed"),
        "cases": len(results),
        "checked": checked,
        "matched": checked - len(mismatched),
        "mismatched": mismatched,
        "not_ok": errored,
        "reproducible": not mismatched and not errored,
    }
