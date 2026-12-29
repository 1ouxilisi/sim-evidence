"""文档层：把 PDF / TXT 变成「可判定」的对象。

比纯文本多一件事：保留每个词在页面上的坐标，让表格里的值能被认领回去。

PDF 表格的问题不是识别不出字，是**位置关系丢了**。问界 M6 第 8 页那张三支柱表，
表头「封闭场地 / 开放道路 / 模拟仿真」在 y=322，分数「100分 / 100分 / 9.0分」在 y=375，
任何按字符距离找值的办法都抓不到——但它们在同一列上。所以这里按列对齐。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

NUM = re.compile(r"\d")
VALUEFUL = re.compile(r"^\d+(?:\.\d+)?(?:分|points|%)?$")

# 列对齐的容差，单位是 PDF 点（1pt≈0.35mm）
COL_TOL = 60    # 表头中心与数值中心的横向偏差
ROW_MIN = 4     # 至少隔这么远才算下一行（同一行交给文本法）
ROW_SPAN = 180  # 表头往下找多少距离之内


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float
    page: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


class Doc:
    """一份报告。text 模式只有文本，pdf 模式额外带词坐标。"""

    def __init__(self, text: str, pages: list[list[Word]] | None = None, source: str = ""):
        self.raw = text
        self.flat = re.sub(r"\s+", " ", text)
        self.pages = pages or []
        self.source = source

    # ---------- 构造 ----------

    @classmethod
    def from_text(cls, path: str | Path) -> "Doc":
        p = Path(path)
        return cls(p.read_text(encoding="utf-8", errors="ignore"), source=str(p))

    @classmethod
    def from_pdf(cls, path: str | Path) -> "Doc":
        import pdfplumber

        pages: list[list[Word]] = []
        chunks: list[str] = []
        with pdfplumber.open(str(path)) as pdf:
            for i, pg in enumerate(pdf.pages):
                words = [
                    Word(w["text"], float(w["x0"]), float(w["x1"]), float(w["top"]), i)
                    for w in pg.extract_words()
                ]
                pages.append(words)
                # 按视觉行重排，避免 PDF 内部对象顺序把表格打散
                rows: dict[int, list[Word]] = {}
                for w in words:
                    rows.setdefault(round(w.top / 4), []).append(w)
                for k in sorted(rows):
                    chunks.append(" ".join(x.text for x in sorted(rows[k], key=lambda z: z.x0)))
                chunks.append("")
        return cls("\n".join(chunks), pages, source=str(path))

    @classmethod
    def load(cls, path: str | Path) -> "Doc":
        p = Path(path)
        if p.suffix.lower() == ".pdf":
            return cls.from_pdf(p)
        return cls.from_text(p)

    # ---------- 判定 ----------

    def find_provided(self, fields: list[str], fd) -> tuple[list[str], dict[str, str]]:
        """两道判定：先文本（同分句紧跟数字），再列对齐（表格里跨行认领）。

        返回 (provided_keys, evidence)。
        """
        provided, evidence = text_provided(self.flat, fields, fd)
        if not self.pages:
            return provided, evidence

        for key in fields:
            if key in provided:
                continue
            f = fd.by_key.get(key)
            if not f:
                continue
            hit = self._column_align(f)
            if hit:
                provided.append(key)
                evidence[key] = hit
        return provided, evidence

    def _column_align(self, f) -> str | None:
        """表头行 → 下方同列的数值格子。

        只认「孤立表头」：整行不超过 6 个词、不含数字。
        放宽到普通正文行会立刻变成假阳性机器——正文里到处是数字，
        随便什么词都能在下面认领一个。
        """
        for words in self.pages:
            rows: dict[int, list[Word]] = {}
            for w in words:
                rows.setdefault(round(w.top / 4), []).append(w)
            header_keys = {
                k for k, ws in rows.items()
                if len(ws) <= 6
                and not any(NUM.search(w.text) for w in ws)
                and any(any(name and name in w.text for name in f.all_names()) for w in ws)
            }
            if not header_keys:
                continue
            best = None
            for k in header_keys:
                for h in rows[k]:
                    if not any(name and name in h.text for name in f.all_names()):
                        continue
                    for k2, ws2 in rows.items():
                        dy = k2 * 4 - k * 4
                        if not (ROW_MIN <= dy <= ROW_SPAN):
                            continue
                        for v in ws2:
                            if not VALUEFUL.match(v.text):
                                continue
                            dx = abs(v.cx - h.cx)
                            if dx > COL_TOL:
                                continue
                            cand = (dy, dx, f"{h.text} ⟷ {v.text}")
                            if best is None or cand[:2] < best[:2]:
                                best = cand
            if best:
                return best[2]
        return None


# ---------- 文本法（不依赖坐标） ----------

WINDOW = 20
CLAUSE = re.compile(r"[，。；、：,;!?！？]")


def text_provided(text_flat: str, fields: list[str], fd) -> tuple[list[str], dict[str, str]]:
    """探测词命中 + 同一分句内紧随其后有数字。

    三次收紧，都是被假阳性逼出来的：
    1. 调用方先压平空白——PDF 表格里词与值常被几十个空格隔开；
    2. 只向后看——"100km/h 工况下减速度超限"，数字是条件不是结果；
    3. 截到分句结束——"减速度变化率超过限值"整句没有数值，不算给出。
    """
    provided, evidence = [], {}
    for key in fields:
        f = fd.by_key.get(key)
        if not f:
            continue
        hit = None
        for name in f.all_names():
            if not name:
                continue
            for m in re.finditer(re.escape(name), text_flat):
                tail = text_flat[m.end(): m.end() + WINDOW]
                clause = CLAUSE.split(tail)[0]
                if NUM.search(clause):
                    hit = (name + tail)[:90].strip()
                    break
            if hit:
                break
        if hit:
            provided.append(key)
            evidence[key] = hit
    return provided, evidence
