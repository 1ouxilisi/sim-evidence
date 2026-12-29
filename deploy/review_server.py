"""审阅前端：一个只读的、零依赖的 Web 服务，给客户在内网看跑批结果。

设计约束（都是车厂内网的真实条件）：

1. **零第三方依赖**：只用标准库。内网镜像里多一个 pip 包，多一次安全审批。
2. **只读**：不提供任何写接口。审阅者可以看、可以下载报告，不能改结果——
   证据链产品最怕的就是"结论被人改过"。
3. **默认只听 127.0.0.1**：要给别人看，得显式指定 `--host 0.0.0.0` 并配 token。
4. **token 必填才可外露**：没有 token 时拒绝绑定非环回地址，避免"忘了配密码就上生产"。
5. **路径穿越防护**：静态文件只允许落在 output/<run_id>/ 之内，`..` 一律拒绝。

启动：

    python3 deploy/review_server.py --output output --host 127.0.0.1 --port 8080
    SIM_EVIDENCE_TOKEN=xxx python3 deploy/review_server.py --host 0.0.0.0
"""
from __future__ import annotations

import argparse
import hmac
import html
import json
import os
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent

CSS = """
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;color:#111827;background:#fff;font-size:14px}
.wrap{max-width:1080px;margin:0 auto;padding:28px 24px 60px}
h1{font-size:20px;margin:0 0 4px}
.sub{color:#6b7280;font-size:12.5px;margin:0 0 22px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #e5e7eb;vertical-align:top}
th{color:#6b7280;font-weight:500;font-size:12px}
td.num,th.num{text-align:right}
a{color:#0f766e;text-decoration:none}
a:hover{text-decoration:underline}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.kpis{display:flex;gap:10px;margin:16px 0 22px;flex-wrap:wrap}
.kpi{border:1px solid #e5e7eb;border-radius:8px;padding:10px 14px;background:#f8fafc;min-width:110px}
.kpi .n{font-size:19px;font-weight:600}
.kpi .l{font-size:11.5px;color:#6b7280}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;background:#ecfdf5;color:#065f46}
.bad{color:#b91c1c}
.muted{color:#6b7280}
code{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-size:12px}
"""


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def list_runs(output_dir: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if not output_dir.exists():
        return runs
    for d in output_dir.iterdir():
        if not d.is_dir():
            continue
        summary = d / "summary.json"
        manifest = d / "manifest.json"
        if not summary.exists():
            continue
        try:
            s = json.loads(summary.read_text(encoding="utf-8"))
            m = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        except Exception:
            continue
        ok = max(1, int(s.get("ok", 0)))
        runs.append({
            "run_id": d.name,
            "created_at": m.get("created_at", ""),
            "adapter": m.get("adapter", ""),
            "suite": s.get("suite", m.get("suite", "")),
            "tool_version": m.get("tool_version", ""),
            "total": int(s.get("total", 0)),
            "passed": int(s.get("passed", 0)),
            "failed": int(s.get("failed", 0)),
            "errors": int(s.get("errors", 0)),
            "pass_rate": round(100.0 * int(s.get("passed", 0)) / ok, 1),
            "attribution": (s.get("attribution") or {}).get("counts", {}),
            "labels": (s.get("attribution") or {}).get("labels", {}),
            "has_report": (d / "report.html").exists(),
        })
    runs.sort(key=lambda r: (r["created_at"], r["run_id"]), reverse=True)
    return runs


def run_detail(output_dir: Path, run_id: str) -> Optional[Dict[str, Any]]:
    d = (output_dir / run_id).resolve()
    try:
        d.relative_to(output_dir.resolve())
    except ValueError:
        return None
    if not d.is_dir() or not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8")) if (d / "manifest.json").exists() else {}
    results = []
    rp = d / "results.jsonl"
    if rp.exists():
        for line in rp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                results.append(json.loads(line))
            except Exception:
                continue
    failed = [r for r in results if r.get("status") == "ok" and not r.get("passed")]
    return {"run_id": run_id, "summary": s, "manifest": m, "failed": failed, "results": results}


def _index_html(runs: List[Dict[str, Any]]) -> str:
    rows = []
    for r in runs:
        att = " · ".join(f"{r['labels'].get(k, k)} {v}" for k, v in r["attribution"].items()) or "—"
        rows.append(
            "<tr>"
            f'<td><a class="mono" href="/run/{_esc(r["run_id"])}">{_esc(r["run_id"])}</a></td>'
            f'<td class="mono muted">{_esc(r["created_at"])}</td>'
            f'<td>{_esc(r["adapter"])}</td>'
            f'<td class="num">{r["total"]}</td>'
            f'<td class="num">{r["pass_rate"]}%</td>'
            f'<td class="num {"" if r["failed"] == 0 else "bad"}">{r["failed"]}</td>'
            f'<td class="num">{r["errors"]}</td>'
            f'<td class="muted">{_esc(att)}</td>'
            "</tr>"
        )
    body = "".join(rows) or '<tr><td colspan="8" class="muted">还没有运行记录。先跑一次 sim-evidence run。</td></tr>'
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>仿真证据审阅</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>仿真试验证据 · 审阅台</h1>
<p class="sub">只读视图。结论与证据文件原样展示，本服务不提供任何修改入口。共 {len(runs)} 次运行。</p>
<table><thead><tr><th>run_id</th><th>生成时间</th><th>引擎</th><th class="num">用例</th><th class="num">通过率</th><th class="num">失败</th><th class="num">异常</th><th>失败归因</th></tr></thead>
<tbody>{body}</tbody></table>
</div></body></html>"""


def _detail_html(detail: Dict[str, Any]) -> str:
    s = detail["summary"]
    m = detail["manifest"]
    ok = max(1, int(s.get("ok", 0)))
    rate = round(100.0 * int(s.get("passed", 0)) / ok, 1)
    att = (s.get("attribution") or {})
    att_rows = "".join(
        f"<tr><td>{_esc(att['labels'].get(k, k))}</td><td class='num'>{v}</td></tr>"
        for k, v in (att.get("counts") or {}).items()
    ) or "<tr><td colspan='2' class='muted'>本次未开启归因或没有失败</td></tr>"
    fails = []
    for r in detail["failed"]:
        a = r.get("attribution") or {}
        fix = (a.get("fix") or {}).get("text") or "—"
        fails.append(
            "<tr>"
            f'<td class="mono">{_esc(r["case_id"])}</td>'
            f'<td class="mono">{_esc(" ".join(a.get("failed_rules", [])))}</td>'
            f'<td>{_esc(a.get("primary_label", "—"))}</td>'
            f'<td class="mono">{_esc(a.get("confidence", ""))}</td>'
            f'<td class="muted">{_esc(fix)}</td>'
            "</tr>"
        )
    fail_rows = "".join(fails[:200]) or '<tr><td colspan="5" class="muted">没有失败用例。</td></tr>'
    more = "" if len(fails) <= 200 else f'<p class="muted">仅显示前 200 条，完整清单见 <a href="/files/{_esc(detail["run_id"])}/results.jsonl">results.jsonl</a>。</p>'
    report_link = (f'<a href="/files/{_esc(detail["run_id"])}/report.html">打开完整报告 ↗</a>'
                   if m.get("adapter") is not None and detail.get("run_id") else "")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{_esc(detail["run_id"])}</title>
<style>{CSS}</style></head><body><div class="wrap">
<p class="sub"><a href="/">← 返回运行列表</a></p>
<h1>运行 <span class="mono">{_esc(detail["run_id"])}</span></h1>
<p class="sub">{_esc(m.get("created_at", ""))} · 引擎 {_esc(m.get("adapter", ""))} · 工具版本 {_esc(m.get("tool_version", ""))} · {report_link}</p>
<div class="kpis">
  <div class="kpi"><div class="n">{int(s.get("total", 0))}</div><div class="l">执行用例</div></div>
  <div class="kpi"><div class="n">{int(s.get("passed", 0))}</div><div class="l">通过</div></div>
  <div class="kpi"><div class="n bad">{int(s.get("failed", 0))}</div><div class="l">失败</div></div>
  <div class="kpi"><div class="n">{int(s.get("errors", 0))}</div><div class="l">异常</div></div>
  <div class="kpi"><div class="n">{rate}%</div><div class="l">通过率</div></div>
</div>
<h3>失败归因</h3>
<table><thead><tr><th>主因</th><th class="num">条数</th></tr></thead><tbody>{att_rows}</tbody></table>
<h3 style="margin-top:26px">失败清单与建议值</h3>
<table><thead><tr><th>用例</th><th>失败规则</th><th>主因</th><th>置信度</th><th>建议值</th></tr></thead><tbody>{fail_rows}</tbody></table>
{more}
<p class="sub" style="margin-top:26px">本页只读。证据文件（manifest / results / report）可在 <code>output/{_esc(detail["run_id"])}/</code> 下核对，或用 <code>sim-evidence verify</code> 重放复算。</p>
</div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "sim-evidence-review/1.0"
    output_dir: Path = Path("output")
    token: Optional[str] = None

    def log_message(self, fmt: str, *args: Any) -> None:  # 审计用：打到 stdout
        sys.stdout.write("%s %s\n" % (datetime.now().isoformat(timespec="seconds"), fmt % args))
        sys.stdout.flush()

    # ---------- 鉴权 ----------
    def _authorized(self, query: Dict[str, List[str]]) -> bool:
        if not self.token:
            return True
        supplied = ""
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        if not supplied:
            supplied = (query.get("token") or [""])[0]
        if not supplied:
            supplied = self.headers.get("X-Auth-Token", "")
        return hmac.compare_digest(supplied, self.token)

    def _send(self, code: int, body: bytes, ctype: str = "text/html; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, payload: Dict[str, Any]) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
                   "application/json; charset=utf-8")

    # ---------- 静态文件（带穿越防护） ----------
    def _serve_file(self, run_id: str, rel: str) -> None:
        base = (self.output_dir / run_id).resolve()
        try:
            base.relative_to(self.output_dir.resolve())
        except ValueError:
            self._send(403, b"forbidden")
            return
        target = (base / rel).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            self._send(403, b"forbidden")
            return
        if not target.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".jsonl": "application/x-ndjson; charset=utf-8",
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".css": "text/css; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
        }.get(target.suffix, "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    # ---------- 路由 ----------
    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if path == "/healthz":
            runs = list_runs(self.output_dir)
            self._json(200, {"ok": True, "runs": len(runs), "root": str(self.output_dir)})
            return

        if not self._authorized(query):
            self._send(401, "<h1>401</h1><p>需要 token：Authorization: Bearer &lt;token&gt; 或 ?token=</p>".encode("utf-8"))
            return

        if path == "/":
            self._send(200, _index_html(list_runs(self.output_dir)).encode("utf-8"))
            return

        if path == "/api/runs":
            self._json(200, {"runs": list_runs(self.output_dir)})
            return

        if path.startswith("/api/run/"):
            rid = path[len("/api/run/"):]
            detail = run_detail(self.output_dir, rid)
            if not detail:
                self._json(404, {"error": "run not found"})
                return
            self._json(200, {"run_id": detail["run_id"], "summary": detail["summary"],
                             "manifest": detail["manifest"], "failed": detail["failed"]})
            return

        if path.startswith("/run/"):
            rid = path[len("/run/"):]
            detail = run_detail(self.output_dir, rid)
            if not detail:
                self._send(404, b"<h1>404</h1><p>run not found</p>")
                return
            self._send(200, _detail_html(detail).encode("utf-8"))
            return

        if path.startswith("/files/"):
            rest = path[len("/files/"):]
            if "/" not in rest:
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            rid, rel = rest.split("/", 1)
            self._serve_file(rid, rel)
            return

        self._send(404, b"<h1>404</h1>")


def make_server(output_dir: Path, host: str = "127.0.0.1", port: int = 8080,
                token: Optional[str] = None) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise SystemExit("拒绝在非环回地址上无 token 启动：先设置 SIM_EVIDENCE_TOKEN 或 --token")
    handler = type("BoundHandler", (Handler,), {"output_dir": output_dir, "token": token})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="仿真试验证据审阅台（只读，零依赖）")
    ap.add_argument("--output", default=str(ROOT / "output"), help="跑批输出根目录")
    ap.add_argument("--host", default="127.0.0.1", help="默认只听本机；对外暴露必须配 token")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default=os.environ.get("SIM_EVIDENCE_TOKEN") or None)
    args = ap.parse_args(argv)

    srv = make_server(Path(args.output).resolve(), args.host, args.port, args.token)
    host, port = srv.server_address[0], srv.server_address[1]
    print(f"审阅台已启动：http://{host}:{port}/  （根目录 {args.output}，鉴权 {'开' if args.token else '关'}）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
