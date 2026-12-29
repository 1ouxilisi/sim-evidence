#!/usr/bin/env python3
"""把核查报告 Markdown 转成可直接打开/打印的 HTML。

不引外部资源，离线可看；A4 打印友好。
用法：python3 simcheck/md2html.py <in.md> <out.html>
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

CSS = """
:root{--ink:#1a1d21;--sub:#5f6670;--line:#e3e6ea;--bg:#fbfbfa;--accent:#b03a2e}
*{box-sizing:border-box}
body{margin:0;padding:48px 24px;background:var(--bg);color:var(--ink);
  font:15px/1.75 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif}
.page{max-width:880px;margin:0 auto;background:#fff;padding:56px 64px 64px;
  box-shadow:0 1px 3px rgba(0,0,0,.06),0 12px 40px rgba(0,0,0,.05)}
h1{font-size:26px;letter-spacing:.02em;margin:0 0 6px;font-weight:700}
h1:after{content:"";display:block;width:56px;height:3px;background:var(--accent);margin:14px 0 26px}
h2{font-size:17px;margin:38px 0 14px;padding-left:11px;border-left:3px solid var(--accent);
  font-weight:700;letter-spacing:.01em}
p{margin:10px 0}
strong{font-weight:700}
code{font:13px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:#f2f4f6;
  padding:1px 5px;border-radius:3px;color:#41474e}
table{width:100%;border-collapse:collapse;margin:16px 0;font-size:13.5px}
th,td{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top}
th{background:#f7f8f9;font-weight:600;color:#3c4249;font-size:12.5px;letter-spacing:.03em;
  border-bottom:1px solid #d7dbe0;white-space:nowrap}
td:nth-child(1),td:nth-child(2){white-space:nowrap}
tbody tr:hover{background:#fcfcfb}
hr{border:0;border-top:1px solid var(--line);margin:26px 0}
blockquote{margin:14px 0;padding:12px 18px;background:#fdf6f5;border-left:3px solid var(--accent);
  color:#4a3f3d;font-size:14px}
.meta{display:flex;flex-wrap:wrap;font-size:13px;color:var(--sub);margin:0 0 8px}
.meta>div{width:100%;margin:2px 0}
.meta b{color:var(--ink);font-weight:600}
.cards{display:flex;margin:22px 0 6px}
.card{flex:1;border:1px solid var(--line);border-radius:6px;padding:14px 16px;background:#fff;margin-right:10px}
.card:last-child{margin-right:0}
.card .n{font-size:30px;font-weight:700;line-height:1.1;letter-spacing:-.02em}
.card .t{font-size:12px;color:var(--sub);margin-top:5px}
.card.warn .n{color:var(--accent)}
ol,ul{padding-left:22px;margin:10px 0}
li{margin:5px 0}
@page{size:A4;margin:16mm 15mm}
@media print{body{background:#fff;padding:0}.page{box-shadow:none;padding:0;max-width:none}
  h2{page-break-after:avoid}table{page-break-inside:auto}tr{page-break-inside:avoid}}
"""


def inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    return s


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[1:] if not set("".join(r)) <= set("-: ")]
    h = "<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
    for r in body:
        h += "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
    return h + "</tbody></table>"


def convert(md: str) -> str:
    lines = md.splitlines()
    out, i = [], 0
    meta_rows, buf_meta = [], []

    while i < len(lines):
        ln = lines[i]

        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(table(rows))
            continue

        if ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.startswith("## "):
            out.append(f"<h2>{inline(ln[3:])}</h2>")
        elif ln.strip() == "---":
            out.append("<hr>")
        elif ln.startswith("> "):
            out.append(f"<blockquote>{inline(ln[2:])}</blockquote>")
        elif re.match(r"^\d+\.\s", ln):
            items: list[list[str]] = []
            while i < len(lines):
                cur = lines[i]
                if re.match(r"^\d+\.\s", cur):
                    items.append([re.sub(r"^\d+\.\s", "", cur)])
                elif cur.strip() and items and not cur.startswith(("#", "|", ">", "**")):
                    items[-1].append(cur)   # 续行并进上一条
                else:
                    break
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(' '.join(x))}</li>" for x in items) + "</ol>")
            continue
        elif ln.startswith("**") and "**：" in ln:
            buf_meta.append(ln)
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1

    if buf_meta:
        m = "".join(f"<div>{inline(x)}</div>" for x in buf_meta)
        out.insert(1, f'<div class="meta">{m}</div>')

    body = "\n".join(out)
    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>仿真报告证据链核查</title><style>{CSS}</style></head>"
            f"<body><div class=\"page\">{body}</div></body></html>")


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.write_text(convert(src.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
