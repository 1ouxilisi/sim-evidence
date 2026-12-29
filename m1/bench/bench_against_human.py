#!/usr/bin/env python3
"""M1 对照实验：模型抽取结果 vs 人工标注。

人工标注来自 审报告/结论字段映射.json（8 条，人工逐条通读全文标注）。
本脚本回答三个问题：
  1. 人工标的 8 条，模型抽到了几条（召回）
  2. 抽到的那些，字段映射和人工差多少（Jaccard）
  3. 层级判定是否一致（口径一致率）

用法：
    python3 bench_against_human.py <auto.json> <human.json>
"""

from __future__ import annotations

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

LAYERS = ("L1", "L2", "L3", "L4")


def norm(s: str) -> str:
    return "".join(ch for ch in s if ch.strip())


def text_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def match_claims(auto: list[dict], human: list[dict], threshold: float = 0.35):
    pairs, used = [], set()
    for h in human:
        best, best_score = None, 0.0
        for i, a in enumerate(auto):
            if i in used:
                continue
            s = max(text_sim(h["text"], a["claim"]), text_sim(h["text"], a.get("quote", "")))
            if s > best_score:
                best, best_score = i, s
        if best is not None and best_score >= threshold:
            pairs.append((h, auto[best], best_score))
            used.add(best)
    return pairs, used


def key_of(fd: dict, name: str) -> str:
    """人工写的是中文名，映射回 key 便于比较。"""
    for f in fd["fields"]:
        if f["zh"] == name or name in f.get("synonyms", []):
            return f["key"]
    return name


def layer_of(depends: dict[str, str], provided: list[str]) -> str:
    missing = [f for f in depends if f not in provided]
    total = len(depends)
    got = total - len(missing)
    cov = got / total if total else 0.0
    kinds = {depends[f] for f in depends}
    if cov == 1.0:
        return "L4" if kinds == {"config"} else "L1"
    return "L2" if cov > 0 else "L3"


def main():
    auto_path, human_path = Path(sys.argv[1]), Path(sys.argv[2])
    auto = json.loads(auto_path.read_text(encoding="utf-8"))
    human = json.loads(human_path.read_text(encoding="utf-8"))
    fd = json.loads((Path(__file__).resolve().parents[2] / "simcheck" / "field_dict.json").read_text(encoding="utf-8"))

    auto_claims = [c for c in auto["claims"] if c.get("depends")]
    human_claims = human["claims"]

    pairs, used = match_claims(auto_claims, human_claims)

    print(f"自动抽取 {len(auto_claims)} 条 / 人工标注 {len(human_claims)} 条")
    print(f"匹配上 {len(pairs)} 条，召回率 {len(pairs)/len(human_claims):.0%}\n")

    print("| 人工 | 自动 | 文本相似 | 人工字段 | 自动字段 | 字段 Jaccard | 人工层级 | 自动层级 | 一致 |")
    print("|---|---|---|---|---|---|---|---|---|")

    jaccards, layer_hits = [], 0
    for h, a, score in pairs:
        h_keys = {key_of(fd, k) for k in h["depends"].keys()}
        a_keys = set(a["depends"])
        inter = h_keys & a_keys
        union = h_keys | a_keys
        jac = len(inter) / len(union) if union else 0.0
        jaccards.append(jac)

        h_layer = layer_of(h["depends"], h.get("provided", []))
        a_layer = auto_layer(a["id"], auto)
        ok = h_layer == a_layer
        layer_hits += 1 if ok else 0
        print(
            f"| {h['id']} | {a['id']} | {score:.2f} | {len(h_keys)} | {len(a_keys)} | "
            f"{jac:.2f} | {h_layer} | {a_layer} | {'✓' if ok else '✗'} |"
        )

    extra = [a for i, a in enumerate(auto_claims) if i not in used]
    print(f"\n模型多抽 {len(extra)} 条（人工未标，需人工复核是否有价值）：")
    for a in extra:
        print(f"  {a['id']} [{auto_layer(a['id'], auto)}] {a['claim'][:60]}")

    if jaccards:
        print(f"\n字段映射 Jaccard：均值 {sum(jaccards)/len(jaccards):.2f}，最低 {min(jaccards):.2f}")
    if pairs:
        print(f"层级一致率：{layer_hits}/{len(pairs)} = {layer_hits/len(pairs):.0%}")


def auto_layer(cid: str, auto: dict) -> str:
    for j in auto.get("judged", []):
        if j["id"] == cid:
            return j.get("layer", "-")
    return "-"


if __name__ == "__main__":
    main()
