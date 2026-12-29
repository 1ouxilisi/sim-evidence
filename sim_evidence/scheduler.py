"""并发调度：把 N 条用例分给 W 个进程，失败重试、超时熔断、断点续跑。

三个设计约束，都是为了车厂内网这种恶劣环境：

1. **引擎连接不进跨进程边界。** CARLA 客户端不是进程安全的，每个 worker 在
   自己的进程里初始化一次适配器（`_worker_init`），主进程只传纯数据。
2. **单条卡死不能拖垮整批。** 某个用例超时，判定该 worker 池已不可信，
   整池废弃重建，未开始的任务重新排队——线索来自 checkpoint，不会丢结果。
3. **结果与进程数无关。** 无论 1 个还是 16 个 worker，最终都按 case_id 排序，
   同一份输入产出的结果文件必须逐字节一致，否则证据链失效。
"""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import clausejudge, evidence, judge
from .adapters import registry
from .models import Case, Scenario

_ADAPTER = None  # 每个 worker 进程内的单例


def _worker_init(adapter_name: str, adapter_opts: Dict[str, Any]) -> None:
    global _ADAPTER
    _ADAPTER = registry.create(adapter_name, adapter_opts)


def _worker_run(payload: Dict[str, Any]) -> Dict[str, Any]:
    """worker 内的执行单元：跑一条用例并判定。异常直接抛给主进程处理。"""
    sc = Scenario.from_dict(payload["scenario"])
    case = Case.from_dict(payload["case"])
    out = _ADAPTER.run(sc, case)
    verdicts = judge.judge(out["metrics"], sc.tags, payload["thresholds"])
    # 条款判定跟用例一起落盘：否则报告矩阵只能看"整局过没过"，
    # 而"整局过了但超速 4 km/h"这种结论根本显示不出来——那正是标准条款要抓的东西。
    _road = getattr(sc, "road", None) or {}
    _limit = _road.get("speed_limit_kmh")
    _infra = bool(_road.get("objects") or _road.get("infrastructure"))
    # 只有 F.4.4 族场景跑这套条款项：别的场景挂上 F.4.4 的行，
    # 读者会以为那场景也考了"前车切入"，是误导。
    # 触发条件原来是场景 id 前缀，等于把判据钉死在一个场景族上：新场景即使
    # 声明了自己考 GB/T 47025，也永远不会被这套条款判到。改成看场景声明。
    _declares = any("47025" in str(x) for x in (getattr(sc, "standards", None) or []))
    _cls = (clausejudge.check_all(out["metrics"], _limit, _infra)
            if (case.scenario_id.startswith("gb47025_f4_case04") or _declares) else [])
    # 条款判失败必须进逐条判定：否则报告封面写"通过率 100%"、
    # 第四节矩阵写"6.2 b) 不满足"，两句话在同一份报告里打架。
    verdicts.extend(clausejudge.as_verdicts(_cls))
    result = {
        "case_id": case.case_id,
        "scenario_id": case.scenario_id,
        "params": case.params,
        "seed": case.seed,
        "metrics": out["metrics"],
        "verdicts": [v.to_dict() for v in verdicts],
        "clause_rows": _cls,

        "passed": judge.overall(verdicts),
        "status": "ok",
        "deterministic": bool(getattr(_ADAPTER, "deterministic", False)),
        "frames_digest": evidence.frames_digest(out["frames"])
        if out.get("frames") and getattr(_ADAPTER, "deterministic", False)
        else None,
        "attempts": 1,
    }
    # 逐帧记录落盘：这是"结论可被第三方从原始数据复算"的唯一物质基础。
    # 只在 run 目录明确要求时写（payload 带 _frames_dir），否则不落——
    # 一局几万帧，默认全存会把证据包撑成几个 G。
    _fd = payload.get("_frames_dir")
    if _fd and out.get("frames"):
        import json as _json
        fp = Path(_fd) / f"{case.case_id}.jsonl"
        try:
            fp.parent.mkdir(parents=True, exist_ok=True)
            with fp.open("w", encoding="utf-8") as fh:
                for _f in out["frames"]:
                    fh.write(_json.dumps(_f, ensure_ascii=False) + "\n")
            result["frames_file"] = f"frames/{fp.name}"
            result["frames_count"] = len(out["frames"])
        except Exception as exc:  # noqa: BLE001
            # 写不下来必须让结论可见地降级，不能悄悄当"没要求过"
            result["frames_file"] = None
            result["frames_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _error_result(payload: Dict[str, Any], exc: BaseException, attempts: int, status: str) -> Dict[str, Any]:
    case = payload["case"]
    return {
        "case_id": case["case_id"],
        "scenario_id": case["scenario_id"],
        "params": case.get("params", {}),
        "metrics": {},
        "verdicts": [],
        "passed": False,
        "status": status,
        "error": f"{type(exc).__name__}: {exc}"[:400] if exc else status,
        "frames_digest": None,
        "attempts": attempts,
    }


def _make_pool(workers: int, adapter_name: str, adapter_opts: Dict[str, Any]) -> ProcessPoolExecutor:
    ctx = mp.get_context("spawn")
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(adapter_name, adapter_opts),
    )


def run_batch(
    payloads: List[Dict[str, Any]],
    adapter_name: str = "mock",
    adapter_opts: Optional[Dict[str, Any]] = None,
    workers: int = 1,
    retries: int = 1,
    timeout: float = 300.0,
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    progress_every: int = 50,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """执行一批用例，返回 (results, errors)。

    results 与 errors 都按 case_id 排序，保证与并发度无关。
    """
    adapter_opts = adapter_opts or {}
    workers = max(1, int(workers))

    if workers == 1:
        results = _run_serial(payloads, adapter_name, adapter_opts, retries, timeout, on_result, progress_every)
    else:
        results = _run_parallel(payloads, adapter_name, adapter_opts, workers, retries, timeout, on_result, progress_every)

    ok = sorted([r for r in results if r["status"] == "ok"], key=lambda r: r["case_id"])
    bad = sorted([r for r in results if r["status"] != "ok"], key=lambda r: r["case_id"])
    return ok, bad


def _run_serial(payloads, adapter_name, adapter_opts, retries, timeout, on_result, progress_every):
    global _ADAPTER
    _ADAPTER = registry.create(adapter_name, adapter_opts)
    out: List[Dict[str, Any]] = []
    try:
        for i, p in enumerate(payloads, 1):
            attempt = 0
            while True:
                attempt += 1
                t0 = time.time()
                try:
                    r = _worker_run(p)
                    r["attempts"] = attempt
                    if time.time() - t0 > timeout:
                        # 串行模式无法中断正在跑的任务，只能如实标记
                        r["status"] = "timeout"
                        r["error"] = f"单条执行耗时 {time.time()-t0:.1f}s 超过阈值 {timeout}s"
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt > retries:
                        r = _error_result(p, exc, attempt, "error")
                        break
                    time.sleep(min(2.0, 0.2 * attempt))
            out.append(r)
            if on_result:
                on_result(r)
            if progress_every and i % progress_every == 0:
                print(f"  [{i}/{len(payloads)}] 已完成", flush=True)
    finally:
        _ADAPTER = None
    return out


def _run_parallel(payloads, adapter_name, adapter_opts, workers, retries, timeout, on_result, progress_every):
    out: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = list(payloads)
    tries: Dict[str, int] = {}
    done = 0
    total = len(payloads)

    while pending:
        batch, pending = pending, []
        pool = _make_pool(workers, adapter_name, adapter_opts)
        futures = {pool.submit(_worker_run, p): p for p in batch}
        broken = False
        try:
            for fut, payload in futures.items():
                cid = payload["case"]["case_id"]
                tries[cid] = tries.get(cid, 0) + 1
                try:
                    r = fut.result(timeout=timeout)
                    r["attempts"] = tries[cid]
                except FuturesTimeoutError:
                    # 池内可能已卡死：整池废弃，未开始的任务重排
                    for f in futures:
                        f.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    broken = True
                    if tries[cid] > retries:
                        r = _error_result(payload, TimeoutError(f"单条超过 {timeout}s"), tries[cid], "timeout")
                        out.append(r)
                        done += 1
                        if on_result:
                            on_result(r)
                    else:
                        pending.append(payload)
                    for f, pl in futures.items():
                        if f is not fut and not f.done():
                            pending.append(pl)
                    break
                except Exception as exc:  # noqa: BLE001
                    if tries[cid] > retries:
                        r = _error_result(payload, exc, tries[cid], "error")
                    else:
                        pending.append(payload)
                        continue
                else:
                    done += 1
                out.append(r)
                if on_result:
                    on_result(r)
                if progress_every and done % progress_every == 0:
                    print(f"  [{done}/{total}] 已完成", flush=True)
        finally:
            if not broken:
                pool.shutdown(wait=True)

    return out
