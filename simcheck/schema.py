"""M1 数据结构与校验。

设计原则：
1. 模型只能输出这里定义的结构，多一个字段就拒收。
2. depends 必须是字段词典里的 key，造新词一律丢弃并记告警。
3. provided 由规则判定，不由模型自报——这是可信度的根。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

FIELD_DICT_PATH = Path(__file__).resolve().parent / "field_dict.json"


@dataclass
class FieldDef:
    key: str
    zh: str
    kind: str
    synonyms: list[str] = field(default_factory=list)
    probes: list[str] = field(default_factory=list)

    def all_names(self) -> list[str]:
        """探测词优先级：probes（贴近报告写法）> synonyms > 正式名。"""
        return [*self.probes, *self.synonyms, self.zh]


class FieldDict:
    def __init__(self, raw: dict):
        self.version: str = raw.get("version", "unknown")
        self.kinds: dict[str, str] = raw.get("kinds", {})
        self.fields: list[FieldDef] = [
            FieldDef(f["key"], f["zh"], f["kind"], f.get("synonyms", []), f.get("probes", []))
            for f in raw.get("fields", [])
        ]
        self.by_key = {f.key: f for f in self.fields}
        self.by_zh = {f.zh: f for f in self.fields}
        self._alias: dict[str, FieldDef] = {}
        for f in self.fields:
            for name in f.all_names():
                self._alias[name] = f

    @classmethod
    def load(cls, path: Path | None = None) -> "FieldDict":
        p = path or FIELD_DICT_PATH
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def resolve(self, name: str) -> FieldDef | None:
        if name in self.by_key:
            return self.by_key[name]
        return self._alias.get(name)

    def kinds_of(self, keys: list[str]) -> dict[str, str]:
        out = {}
        for k in keys:
            f = self.by_key.get(k)
            if f:
                out[f.zh] = f.kind
        return out


@dataclass
class Claim:
    id: str
    page: int | None
    quote: str
    claim: str
    depends: list[str] = field(default_factory=list)   # field keys
    provided: list[str] = field(default_factory=list)  # field keys, 由规则判定
    confidence: float = 0.0
    status: str = "ok"          # ok | needs_review | out_of_scope
    notes: list[str] = field(default_factory=list)

    def to_report_claim(self, fd: FieldDict) -> dict:
        """转成 audit_report_layers.py 能直接吃的格式（中文名 -> 类型）"""
        depends_zh = {}
        for k in self.depends:
            f = fd.by_key.get(k)
            if f:
                depends_zh[f.zh] = f.kind
        provided_zh = [fd.by_key[k].zh for k in self.provided if k in fd.by_key]
        return {
            "id": self.id,
            "page": self.page,
            "kind": "结论",
            "text": self.claim,
            "depends": depends_zh,
            "provided": provided_zh,
        }


@dataclass
class ExtractionResult:
    report: dict[str, Any]
    extractor: dict[str, Any]
    claims: list[Claim] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "report": self.report,
            "extractor": self.extractor,
            "claims": [asdict(c) for c in self.claims],
            "skipped": self.skipped,
        }


class ValidationError(Exception):
    pass


def validate_claims(claims: list[Claim], fd: FieldDict) -> list[str]:
    """返回告警列表；不抛异常，让流程能跑完并留下证据。"""
    warnings: list[str] = []
    seen_ids = set()
    for c in claims:
        if c.id in seen_ids:
            warnings.append(f"{c.id}: 编号重复")
        seen_ids.add(c.id)

        if not c.quote or len(c.quote.strip()) < 8:
            warnings.append(f"{c.id}: quote 过短，不可核对")
            c.status = "needs_review"

        if not c.depends:
            warnings.append(f"{c.id}: 未映射任何字段")
            c.status = "needs_review"

        cleaned = []
        for k in c.depends:
            f = fd.resolve(k)
            if f is None:
                warnings.append(f"{c.id}: 字段不在白名单内，已丢弃 -> {k}")
                continue
            if f.key not in cleaned:
                cleaned.append(f.key)
        if len(cleaned) != len(c.depends):
            c.status = "needs_review"
        c.depends = cleaned

        if len(c.depends) > 8:
            warnings.append(f"{c.id}: 依赖字段 {len(c.depends)} 个，超过 8 个上限")
            c.status = "needs_review"

        conf = c.confidence
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            warnings.append(f"{c.id}: confidence 非法 {conf!r}")
            c.confidence = 0.0
            c.status = "needs_review"
        elif conf < 0.6:
            c.status = "needs_review"

    return warnings
