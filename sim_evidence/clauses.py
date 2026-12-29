"""条款映射层：把"覆盖了哪条要求"变成可编辑、可校验、可版本化的对象。

为什么要有这一层：条款映射是这套工具里唯一"没有标准答案"的部分。标准原文怎么理解、
一条要求在项目里拆成几条可测条款、每条条款挂哪些场景和规则——这些是客户和检测机构
说了算，不是代码说了算。所以它必须是**数据**，而且这份数据要能改、能查错、能回滚。

三件事：

1. **校验**：条款引用了不存在的场景、挂了不存在的规则、场景没有任何条款覆盖——
   这些错在报告里表现为"覆盖状态：未覆盖"，很容易被当成"没跑过"而放过。必须在改的时候拦住。
2. **版本**：每次保存留快照，带作者、说明、内容哈希。评审问"这条为什么改了"，
   能翻到具体那一次。
3. **差异**：不是文本 diff。改一个场景的顺序不该产生噪声，加一条场景要一眼看见。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RULE_IDS: Tuple[str, ...] = (
    "R1_no_contact",
    "R2_ttc_margin",
    "R3_decel_limit",
    "R4_jerk_limit",
    "R5_mrm_stop",
    # S 类是标准条款判据（clausejudge 实现），R 类是工具内部安全阈值（judge 实现）。
    # 前缀分开是刻意的：两者不能互相冒充，混用就是自编口径。
    "S62a_lane_edge",
    "S62b_speed_limit",
    "S62c_guidance_marking",
    "S62e_lights",
    "S62d_infrastructure",
    "S43f_infrastructure",
    "S44b_no_intervention",
)

ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{1,20}(-[A-Z0-9]{1,8}){1,3}$")

# 条款状态：决定这条要求能不能被"跑一遍"证明
#   scene   —— 场景类，必须挂场景 + 判定规则，能进覆盖矩阵
#   process —— 流程类（工具链管理、可信度评估），靠文档和审计证明，不挂场景
#   partial —— 部分实现：有能力但缺环节，必须写清缺哪一环
#   gap     —— 标准要求但本工具尚未实现，如实登记，不参与覆盖统计
STATUSES: Tuple[str, ...] = ("scene", "process", "partial", "gap")
LEVELS: Tuple[str, ...] = ("强制", "推荐", "内部")
VERIFIED: Tuple[str, ...] = ("原文", "条款号", "待核对")


@dataclass
class Clause:
    id: str
    title: str
    std: str = ""
    scenarios: List[str] = field(default_factory=list)
    rules: List[str] = field(default_factory=list)
    note: str = ""
    # ---- 标准溯源四件套：没有这四样，条款就只是"我理解的"，不是"标准说的" ----
    standard: str = ""   # 标准号，如 GB/T 47025—2026
    article: str = ""    # 条款号，如 F.4.4
    quote: str = ""      # 原文摘录（逐字，不改写）
    level: str = ""      # 强制 / 推荐 / 内部
    status: str = "scene"
    verified: str = ""   # 原文 / 原文（草案）/ 条款号 / 待核对
    # 依据文本的核对状态：confirmed / unconfirmed 两个清单。
    # 只有做过这一步，报告才敢写"依据正式版"；空着等于没说清楚（docs/64）。
    pending_review: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"id": self.id, "title": self.title, "std": self.std,
                             "scenarios": list(self.scenarios), "rules": list(self.rules),
                             "status": self.status}
        for k in ("standard", "article", "quote", "level", "verified", "note"):
            v = getattr(self, k)
            if v:
                d[k] = v
        if self.pending_review:
            d["pending_review"] = self.pending_review
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Clause":
        status = str(d.get("status", "scene"))
        return cls(
            id=str(d.get("id", "")),
            title=str(d.get("title", "")),
            std=str(d.get("std", "")),
            scenarios=[str(x) for x in d.get("scenarios", [])],
            rules=[str(x) for x in d.get("rules", [])],
            note=str(d.get("note", "")),
            standard=str(d.get("standard", "")),
            article=str(d.get("article", "")),
            quote=str(d.get("quote", "")),
            level=str(d.get("level", "")),
            status=status if status in STATUSES else "scene",
            verified=str(d.get("verified", "")),
            pending_review=dict(d.get("pending_review") or {}),
        )


# ---------- 读写 ----------

def load_book(path: str | Path) -> Dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    doc.setdefault("clauses", [])
    doc.setdefault("note", "")
    return doc


def save_book(doc: Dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clauses_of(doc: Dict[str, Any]) -> List[Clause]:
    return [Clause.from_dict(x) for x in doc.get("clauses", [])]


def put_clause(doc: Dict[str, Any], clause: Clause) -> Dict[str, Any]:
    items = [Clause.from_dict(x) for x in doc.get("clauses", [])]
    for i, c in enumerate(items):
        if c.id == clause.id:
            items[i] = clause
            break
    else:
        items.append(clause)
    doc["clauses"] = [c.to_dict() for c in sorted(items, key=lambda c: c.id)]
    return doc


def drop_clause(doc: Dict[str, Any], clause_id: str) -> bool:
    before = len(doc.get("clauses", []))
    doc["clauses"] = [c for c in doc.get("clauses", []) if c.get("id") != clause_id]
    return len(doc["clauses"]) != before


# ---------- 校验 ----------

def validate(doc: Dict[str, Any], scenario_ids: List[str]) -> List[Dict[str, str]]:
    """返回问题列表。level: error 会阻断保存/运行，warn 只提示。

    分级原则：能让报告说出"标准要求 X，我们做了/没做 Y"的问题才算 error；
    "这条要求我们还没实现"本身不是错误——它是缺口登记，判成 error 会逼人删掉它。
    """
    issues: List[Dict[str, str]] = []
    seen: Dict[str, int] = {}
    clauses = clauses_of(doc)
    known_scenarios = set(scenario_ids)
    covered = set()

    for c in clauses:
        seen[c.id] = seen.get(c.id, 0) + 1

        if not c.id or not ID_PATTERN.match(c.id):
            issues.append({"level": "error", "code": "ID_FORMAT", "clause": c.id,
                           "msg": f"条款编号 {c.id!r} 不符合“大写前缀-分组”，如 T47025-F4-01"})
        if not c.title.strip():
            issues.append({"level": "error", "code": "TITLE_EMPTY", "clause": c.id, "msg": "要求摘要为空"})
        elif len(c.title) < 8:
            issues.append({"level": "warn", "code": "TITLE_SHORT", "clause": c.id,
                           "msg": "要求摘要过短，评审时无法据此判断覆盖了什么"})
        if not c.std.strip() and not c.standard.strip():
            issues.append({"level": "warn", "code": "STD_EMPTY", "clause": c.id, "msg": "没有填依据文件"})

        # ---- 标准溯源 ----
        if c.standard and not c.article:
            issues.append({"level": "error", "code": "ARTICLE_EMPTY", "clause": c.id,
                           "msg": f"引用了 {c.standard} 却没填条款号，评审无法回查"})
        if c.article and not c.standard:
            issues.append({"level": "error", "code": "STANDARD_EMPTY", "clause": c.id,
                           "msg": f"填了条款号 {c.article} 却没填标准号"})
        if c.verified and c.verified not in VERIFIED:
            issues.append({"level": "error", "code": "VERIFIED_BAD", "clause": c.id,
                           "msg": f"核对状态 {c.verified!r} 只能是 {'/'.join(VERIFIED)}"})
        if c.verified == "原文" and not c.quote:
            issues.append({"level": "warn", "code": "QUOTE_MISSING", "clause": c.id,
                           "msg": "标了“已核对原文”却没有原文摘录"})
        if c.quote and c.verified != "原文":
            issues.append({"level": "warn", "code": "QUOTE_UNVERIFIED", "clause": c.id,
                           "msg": "有原文摘录但未标“原文”，摘录可能不是逐字引用"})
        if len(c.quote) > 400:
            issues.append({"level": "warn", "code": "QUOTE_TOO_LONG", "clause": c.id,
                           "msg": "原文摘录超过 400 字，建议只留判据相关的一句"})
        if c.level and c.level not in LEVELS:
            issues.append({"level": "warn", "code": "LEVEL_BAD", "clause": c.id,
                           "msg": f"效力等级 {c.level!r} 只能是 {'/'.join(LEVELS)}"})

        if c.status != "scene":
            # 流程类 / 缺口类允许不挂场景、不挂规则，但不能挂错场景
            for s in c.scenarios:
                if s not in known_scenarios:
                    issues.append({"level": "error", "code": "SCENARIO_UNKNOWN", "clause": c.id,
                                   "msg": f"引用了不存在的场景 {s}"})
                else:
                    covered.add(s)
            for r in c.rules:
                if r not in RULE_IDS:
                    issues.append({"level": "error", "code": "RULE_UNKNOWN", "clause": c.id,
                                   "msg": f"引用了不存在的规则 {r}"})
            if c.status in ("gap", "partial") and not c.note.strip():
                issues.append({"level": "warn", "code": "GAP_NO_REASON", "clause": c.id,
                               "msg": "登记为缺口但没写差在哪，评审只会当成“忘了做”"})
            continue

        if not c.scenarios:
            issues.append({"level": "error", "code": "NO_SCENARIO", "clause": c.id,
                           "msg": "场景类条款没有挂任何场景，覆盖矩阵里会永远是“未覆盖”"})
        for s in c.scenarios:
            if s not in known_scenarios:
                issues.append({"level": "error", "code": "SCENARIO_UNKNOWN", "clause": c.id,
                               "msg": f"引用了不存在的场景 {s}"})
            else:
                covered.add(s)

        if not c.rules:
            issues.append({"level": "error", "code": "NO_RULE", "clause": c.id,
                           "msg": "场景类条款没有挂判定规则，跑了也判不出结论"})
        for r in c.rules:
            if r not in RULE_IDS:
                issues.append({"level": "error", "code": "RULE_UNKNOWN", "clause": c.id,
                               "msg": f"引用了不存在的规则 {r}（可用：{', '.join(RULE_IDS)}）"})

    for cid, n in seen.items():
        if n > 1:
            issues.append({"level": "error", "code": "ID_DUP", "clause": cid, "msg": f"条款编号重复 {n} 次"})

    # 依据还是草案版时，必须自己喊出来。
    # 拿草案原文当正式版出报告，是这套工具最容易被一票否决的地方：
    # 条款号、参数表、通过项都可能在正式版里动过（docs/64）。
    for c in clauses_of(doc):
        pr = c.pending_review
        if not pr:
            continue
        unconfirmed = pr.get("unconfirmed") or []
        if unconfirmed:
            issues.append({
                "level": "warn", "code": "PENDING_REVIEW", "clause": c.id,
                "msg": f"依据为草案原文，尚有 {len(unconfirmed)} 项未与正式版核对：{unconfirmed[0]}",
            })

    for s in scenario_ids:
        if s not in covered:
            issues.append({"level": "warn", "code": "SCENARIO_ORPHAN", "clause": "-",
                           "msg": f"场景 {s} 没有对应任何条款：它跑了，但不进入任何覆盖结论"})

    return sorted(issues, key=lambda x: (x["level"] != "error", x["code"], x["clause"]))


def stats(doc: Dict[str, Any]) -> Dict[str, Any]:
    """条款集的结构化统计：哪些能跑、哪些只是流程、哪些是缺口。"""
    cs = clauses_of(doc)
    by_status: Dict[str, int] = {}
    by_level: Dict[str, int] = {}
    by_standard: Dict[str, int] = {}
    unverified = []
    for c in cs:
        by_status[c.status] = by_status.get(c.status, 0) + 1
        key = c.level or "未标注"
        by_level[key] = by_level.get(key, 0) + 1
        if c.standard:
            by_standard[c.standard] = by_standard.get(c.standard, 0) + 1
        if c.article and c.verified != "原文":
            unverified.append({"id": c.id, "standard": c.standard, "article": c.article,
                               "verified": c.verified or "未标注"})
    total = len(cs)
    scene = by_status.get("scene", 0)
    return {
        "total": total,
        "by_status": by_status,
        "by_level": by_level,
        "by_standard": by_standard,
        "scene_ratio": round(100.0 * scene / total, 1) if total else 0.0,
        "unverified": unverified,
    }


def has_errors(issues: List[Dict[str, str]]) -> bool:
    return any(i["level"] == "error" for i in issues)


def render_issues(issues: List[Dict[str, str]]) -> str:
    if not issues:
        return "校验通过：条款、场景、规则之间没有断链。"
    lines = []
    for i in issues:
        mark = "✗" if i["level"] == "error" else "!"
        lines.append(f"{mark} [{i['code']}] {i['clause']}: {i['msg']}")
    return "\n".join(lines)


# ---------- 语义差异 ----------

def diff(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """语义 diff：按条款 ID 对齐，比较标题、依据、场景集合、规则集合。"""
    ca = {c.id: c for c in clauses_of(a)}
    cb = {c.id: c for c in clauses_of(b)}
    out: Dict[str, Any] = {"added": [], "removed": [], "changed": []}

    for cid in sorted(set(cb) - set(ca)):
        out["added"].append(cid)
    for cid in sorted(set(ca) - set(cb)):
        out["removed"].append(cid)
    for cid in sorted(set(ca) & set(cb)):
        x, y = ca[cid], cb[cid]
        fields: Dict[str, Any] = {}
        for attr in ("title", "std", "standard", "article", "quote", "level", "status", "verified"):
            xv, yv = getattr(x, attr), getattr(y, attr)
            if xv != yv:
                fields[attr] = [xv, yv]
        sc_add = sorted(set(y.scenarios) - set(x.scenarios))
        sc_rm = sorted(set(x.scenarios) - set(y.scenarios))
        rl_add = sorted(set(y.rules) - set(x.rules))
        rl_rm = sorted(set(x.rules) - set(y.rules))
        if sc_add:
            fields["scenarios_added"] = sc_add
        if sc_rm:
            fields["scenarios_removed"] = sc_rm
        if rl_add:
            fields["rules_added"] = rl_add
        if rl_rm:
            fields["rules_removed"] = rl_rm
        if fields:
            out["changed"].append({"id": cid, "fields": fields})

    out["empty"] = not (out["added"] or out["removed"] or out["changed"])
    return out


def render_diff(d: Dict[str, Any]) -> str:
    if d["empty"]:
        return "两份条款集没有语义差异（顺序、缩进、注释的变化不算）。"
    lines = []
    for cid in d["added"]:
        lines.append(f"+ {cid} 新增")
    for cid in d["removed"]:
        lines.append(f"- {cid} 删除")
    for ch in d["changed"]:
        lines.append(f"~ {ch['id']}")
        for k, v in ch["fields"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                lines.append(f"    {k}: {v[0]} → {v[1]}")
            elif k.endswith("added"):
                lines.append(f"    {k}: +{', '.join(v)}")
            elif k.endswith("removed"):
                lines.append(f"    {k}: -{', '.join(v)}")
    return "\n".join(lines)


# ---------- 版本 ----------

def versions_dir(rules_dir: str | Path) -> Path:
    d = Path(rules_dir) / "versions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def snapshot(doc: Dict[str, Any], rules_dir: str | Path, note: str = "", author: str = "") -> Path:
    import hashlib

    payload = json.dumps(doc, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = versions_dir(rules_dir) / f"{stamp}-{digest}.json"
    record = {"saved_at": datetime.now().isoformat(timespec="seconds"), "author": author,
              "note": note, "digest": digest, "clauses": len(doc.get("clauses", []))}
    path.write_text(json.dumps({"meta": record, "book": doc}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def list_versions(rules_dir: str | Path) -> List[Dict[str, Any]]:
    rows = []
    for p in sorted(versions_dir(rules_dir).glob("*.json")):
        try:
            meta = json.loads(p.read_text(encoding="utf-8")).get("meta", {})
        except Exception:
            continue
        meta["file"] = p.name
        rows.append(meta)
    return rows


def load_version(rules_dir: str | Path, name: str) -> Dict[str, Any]:
    p = versions_dir(rules_dir) / name
    if not p.exists():
        p = versions_dir(rules_dir) / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")).get("book", {})
