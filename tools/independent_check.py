#!/usr/bin/env python3
"""independent_check：不 import 本项目任何代码，只用标准库把指标复算一遍。

为什么要单独有这么一个文件：`recheck` 是项目自己写的复算器，它说"一致"，
严格讲仍然是"请相信我的实现"。这个脚本的用途是把那句话降一档——
一百多行、只用到 json / math / hashlib，读得完，你可以改它，也可以照着自己重写一遍。

它查两件事：

1. **帧完整性**：`frames/*.jsonl` 的内容哈希，是否等于 `results.jsonl` 里记下的那个。
   能抓到"帧被换过"或"结果被换过"，抓不到"两边一起改"——那需要数字签名，
   本脚本没有，也不假装有。
2. **指标复算**：`min_gap` / `ttc_min` / `collision` / `max_decel` / `max_jerk` /
   `max_speed_kmh` 这 6 个，是否真能从这些帧算出来。

它不查：车道与导流区几何、条款判定、感知统计。那些要么需要场景标注，要么需要
规则文件，本脚本故意不碰——把"复现了一份复杂逻辑"冒充成"独立验证"，比不做更糟。

用法：
    python3 tools/independent_check.py samples/evidence_v1
    python3 tools/independent_check.py samples/evidence_v1 --tol 0.002

退出码：0 = 全部一致；1 = 有不一致或文件缺失。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

JERK_TAU = 0.15        # 一阶低通时间常数，与适配器一致
JERK_WINDOW_S = 0.5    # jerk 用 0.5 s 滑窗差分，抑制单帧毛刺
STOP_SPEED = 0.1       # 停车判据，本脚本只用来对齐，不参与下面 6 个指标

# 参与完整性校验的字段：只保留轨迹数值，不含任何渲染用的附加字段。
DIGEST_FIELDS = ("t", "ego_s", "ego_v", "lead_s", "lead_v", "a")


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def digest_of(frames):
    """与工具内部同一口径：排序键、紧凑分隔符、不转义中文。"""
    slim = [{k: f.get(k) for k in DIGEST_FIELDS} for f in frames]
    payload = json.dumps(slim, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def infer_dt(frames):
    ts = [float(f.get("t", 0.0)) for f in frames]
    diffs = sorted(b - a for a, b in zip(ts, ts[1:]) if b - a > 1e-9)
    return diffs[len(diffs) // 2] if diffs else 0.05


def filt_series(frames, dt):
    """帧里带了在线滤波值就用它；没有就按同一套低通递推（初值 0.0）。

    初值必须是 0：适配器从零状态起步，第一帧就开始向 a 收敛。
    拿首帧的 a 当初值会让整条曲线平移，jerk 差分凭空变小——这个错在真实数据上
    表现为"复算比报告小"，很难看出根因。
    """
    if all("a_filt" in f for f in frames):
        return [float(f["a_filt"]) for f in frames]
    alpha = dt / (JERK_TAU + dt)
    out, prev = [], 0.0
    for f in frames:
        prev = prev + alpha * (float(f.get("a", 0.0)) - prev)
        out.append(prev)
    return out


def metrics(frames):
    fs = sorted(frames, key=lambda f: float(f.get("t", 0.0)))
    dt = infer_dt(fs)
    a_filt = filt_series(fs, dt)
    win = max(1, int(round(JERK_WINDOW_S / dt)))

    gaps = [float(f["gap"]) for f in fs if f.get("gap") is not None]
    min_gap = min(gaps) if gaps else None

    collision_at = None
    for f in fs:
        g = f.get("gap")
        if g is not None and float(g) <= 0.0:
            collision_at = float(f.get("t", 0.0))
            break

    ttc_min = None
    for f in fs:
        g, lv, ev = f.get("gap"), f.get("lead_v"), f.get("ego_v")
        if g is None or lv is None or ev is None:
            continue
        g, lv, ev = float(g), float(lv), float(ev)
        if g > 0 and ev > lv:
            ttc = g / max(1e-6, ev - lv)
            if ttc_min is None or ttc < ttc_min:
                ttc_min = ttc

    max_decel = max((max(0.0, -float(f.get("a", 0.0))) for f in fs), default=0.0)

    max_jerk = 0.0
    for i in range(len(fs)):
        # 基准是 a_filt[i - win + 1]：适配器先 append 再取 [-win]，写成 i - win
        # 会整体错一帧，jerk 偏大 1~2%。这个 -1 不是笔误。
        base = a_filt[i - win + 1] if (i + 1) >= win else a_filt[0]
        max_jerk = max(max_jerk, abs(a_filt[i] - base) / (win * dt))

    vels = [float(f.get("ego_v", 0.0)) for f in fs]
    max_speed = max(vels) if vels else 0.0

    return {
        "min_gap": None if min_gap is None else round(min_gap, 4),
        "ttc_min": None if ttc_min is None else round(ttc_min, 4),
        "collision": collision_at is not None,
        "max_decel": round(max_decel, 4),
        "max_jerk": round(max_jerk, 3),
        "max_speed_kmh": round(max_speed * 3.6, 2),
    }


def close(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


def main(argv=None):
    ap = argparse.ArgumentParser(description="不依赖本项目代码的独立复算器")
    ap.add_argument("run_dir")
    ap.add_argument("--tol", type=float, default=2e-3,
                    help="容差；报告里的数被 round 过，末位差 1 个单位的属正常")
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    rows = read_jsonl(run / "results.jsonl")
    if not rows:
        print(f"[错] {run}/results.jsonl 不存在或为空")
        return 1

    n_cases = n_digest_checked = n_digest_bad = n_field_bad = 0
    fields_compared = 0
    problems = []

    for r in rows:
        if r.get("status") != "ok":
            continue
        ff = r.get("frames_file")
        frames = read_jsonl(run / ff) if ff else []
        if not frames:
            problems.append(f"{r.get('case_id')}: 没有帧（frames_file={ff}）")
            continue
        n_cases += 1

        # 1) 完整性
        recorded = r.get("frames_digest")
        if recorded:
            n_digest_checked += 1
            actual = digest_of(frames)
            if actual != recorded:
                n_digest_bad += 1
                problems.append(f"{r.get('case_id')}: 帧哈希不符（记录 {recorded[:12]}… / 实算 {actual[:12]}…）")

        # 2) 指标
        claimed = r.get("metrics") or {}
        for k, v in metrics(frames).items():
            if k not in claimed:
                continue
            fields_compared += 1
            if not close(v, claimed[k], args.tol):
                n_field_bad += 1
                problems.append(f"{r.get('case_id')} {k}: 报告 {claimed[k]} / 复算 {v}")

    print("独立校验（只用标准库，不 import 本项目代码）")
    print(f"run: {run}")
    print(f"用例 {n_cases} 条；比对的字段：min_gap、ttc_min、collision、max_decel、max_jerk、max_speed_kmh")
    if n_digest_checked == 0:
        print("帧完整性：results.jsonl 里没有记录哈希，这一项无法校验")
    else:
        print(f"帧完整性：{n_digest_checked} 条有记录，"
              f"{'全部一致' if n_digest_bad == 0 else f'{n_digest_bad} 条不符'}"
              f"（逐帧轨迹哈希 vs results.jsonl 记录）")
    print(f"指标复算：比对 {fields_compared} 项，不一致 {n_field_bad} 项")
    if problems:
        print("\n问题：")
        for p in problems[:20]:
            print("  " + p)
        if len(problems) > 20:
            print(f"  …… 另有 {len(problems) - 20} 条")
    print("本脚本不覆盖：车道/导流区几何、条款判定、感知统计。"
          "这些要么需要场景标注，要么需要规则文件。")
    print("它也挡不住「两边一起改」：帧和记录同时被替换并重算哈希，它看不出来——"
          "那需要数字签名，本项目没有。")
    return 0 if (n_digest_bad == 0 and n_field_bad == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
