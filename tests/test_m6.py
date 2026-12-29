"""M6 测试：私有化部署（审阅台、健康检查、镜像与编排文件）。

    python -m unittest tests.test_m6 -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deploy"))

import review_server  # noqa: E402


def _fake_run(root: Path, run_id: str = "abc123") -> Path:
    d = root / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({
        "total": 2, "ok": 2, "passed": 1, "failed": 1, "errors": 0, "scenarios": 1, "suite": "smoke",
        "attribution": {"counts": {"planning": 1}, "labels": {"planning": "规划策略"}, "total": 1},
    }, ensure_ascii=False))
    (d / "manifest.json").write_text(json.dumps({"created_at": "2026-12-04T12:00:00", "adapter": "mock",
                                                 "tool_version": "0.8.0"}))
    rows = [
        {"case_id": "a-000", "scenario_id": "s", "params": {}, "passed": True, "status": "ok", "verdicts": []},
        {"case_id": "a-001", "scenario_id": "s", "params": {}, "passed": False, "status": "ok",
         "verdicts": [{"rule": "R2_ttc_margin", "passed": False}],
         "attribution": {"primary": "planning", "primary_label": "规划策略", "confidence": "high",
                         "failed_rules": ["R2_ttc_margin"], "fix": {"text": "跟车时距 ≥ 1.9 s"}}},
    ]
    (d / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    (d / "report.html").write_text("<html><body>report</body></html>")
    return d


class ServerCase(unittest.TestCase):
    token = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "output"
        cls.out.mkdir()
        _fake_run(cls.out)
        cls.srv = review_server.make_server(cls.out, "127.0.0.1", 0, cls.token)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.tmp.cleanup()

    def get(self, path: str, token: str | None = None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        return urllib.request.urlopen(req, timeout=3)


class TestPublicEndpoints(ServerCase):
    def test_healthz(self):
        body = json.loads(self.get("/healthz").read())
        self.assertTrue(body["ok"])
        self.assertGreaterEqual(body["runs"], 1)

    def test_index_lists_run(self):
        text = self.get("/").read().decode()
        self.assertIn("abc123", text)
        self.assertIn("80", text)  # 通过率

    def test_api_runs_shape(self):
        body = json.loads(self.get("/api/runs").read())
        run = body["runs"][0]
        for key in ("run_id", "total", "passed", "failed", "pass_rate", "attribution"):
            self.assertIn(key, run)

    def test_detail_page_shows_suggestion(self):
        text = self.get("/run/abc123").read().decode()
        self.assertIn("跟车时距 ≥ 1.9 s", text)
        self.assertIn("规划策略", text)

    def test_static_report_served(self):
        self.assertEqual(self.get("/files/abc123/report.html").status, 200)

    def test_missing_run_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/run/nope")
        self.assertEqual(ctx.exception.code, 404)

    def test_path_traversal_blocked(self):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=3)
        conn.request("GET", "/files/abc123/../../manifest.json")
        resp = conn.getresponse()
        resp.read()
        self.assertIn(resp.status, (403, 404), "不允许跳出 run 目录读文件")
        conn.close()

    def test_second_traversal_variant(self):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=3)
        conn.request("GET", "/files/../../etc/passwd")
        resp = conn.getresponse()
        resp.read()
        self.assertIn(resp.status, (403, 404))
        conn.close()


class TestTokenAuth(ServerCase):
    token = "s3cret"

    def test_requires_token(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/runs")
        self.assertEqual(ctx.exception.code, 401)

    def test_header_token_ok(self):
        self.assertEqual(self.get("/api/runs", token="s3cret").status, 200)

    def test_query_token_ok(self):
        self.assertEqual(self.get("/api/runs?token=s3cret").status, 200)

    def test_health_stays_open(self):
        """健康检查不能被鉴权挡住，否则编排层以为容器挂了，一直重启。"""
        self.assertEqual(self.get("/healthz").status, 200)


class TestBindGuard(unittest.TestCase):
    def test_refuses_public_bind_without_token(self):
        with self.assertRaises(SystemExit):
            review_server.make_server(Path("/tmp"), "0.0.0.0", 0, None)


class TestDeployFiles(unittest.TestCase):
    def read(self, name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_dockerfile_runs_non_root_and_has_healthcheck(self):
        df = self.read("Dockerfile")
        self.assertIn("USER 10001:10001", df)
        self.assertIn("HEALTHCHECK", df)
        self.assertIn("/healthz", df)
        # 注释里提到 pip 可以，但绝不能真的有安装层
        self.assertNotIn("RUN pip", df, "工具零第三方依赖，镜像里不该有 pip 安装步骤")
        self.assertNotIn("RUN python -m pip", df)

    def test_compose_hardening(self):
        y = self.read("docker-compose.yml")
        for needle in ("read_only: true", "cap_drop", "no-new-privileges", "127.0.0.1:"):
            self.assertIn(needle, y)
        self.assertIn("healthcheck", y)

    def test_entrypoint_modes(self):
        sh = self.read("deploy/entrypoint.sh")
        for mode in ("run)", "verify)", "review)", "selfcheck)", "clause)"):
            self.assertIn(mode, sh)

    def test_offline_install_checks_checksum(self):
        sh = self.read("deploy/offline-install.sh")
        self.assertIn("sha256sum -c", sh)
        self.assertIn("docker save", sh)
        self.assertIn("docker load", sh)

    def test_env_example_has_token_placeholder(self):
        env = self.read("deploy/config.env.example")
        self.assertIn("SIM_EVIDENCE_TOKEN=", env)

    def test_selfcheck_runs_end_to_end(self):
        """容器自检脚本必须能在本机跑通：条款校核、敏感性自检、一次跑批 + 复算。"""
        with TemporaryDirectory() as d:
            env = {"SIM_EVIDENCE_DATA": d, "PATH": "/usr/bin:/bin:/usr/local/bin"}
            import os

            r = subprocess.run(["sh", str(ROOT / "deploy" / "entrypoint.sh"), "selfcheck"],
                               cwd=ROOT, env={**os.environ, **env}, capture_output=True, text=True, timeout=180)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertIn("selfcheck ok", r.stdout)


class TestHealthcheckScript(unittest.TestCase):
    def test_healthcheck_against_live_server(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "output"
            out.mkdir()
            _fake_run(out)
            srv = review_server.make_server(out, "127.0.0.1", 0, None)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                r = subprocess.run([sys.executable, str(ROOT / "deploy" / "healthcheck.py"),
                                    "--url", f"http://127.0.0.1:{port}/healthz"],
                                   capture_output=True, text=True, timeout=30)
                self.assertEqual(r.returncode, 0, r.stderr)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_healthcheck_fails_when_down(self):
        r = subprocess.run([sys.executable, str(ROOT / "deploy" / "healthcheck.py"),
                            "--url", "http://127.0.0.1:1/healthz", "--timeout", "0.5"],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
