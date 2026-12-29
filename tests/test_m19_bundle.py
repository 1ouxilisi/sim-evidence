"""M19：证据包。

交出去的东西要能被第三方独立复核，而且**不需要装这套工具**。
所以这一层只有三件事：收齐、钉死、能复核。

测试的重点是"篡改必须被发现、缺件必须被说出来"——
一个查不出改动的哈希机制，比没有哈希更糟：它给了虚假的保证。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from sim_evidence import bundle as bd

ROOT = Path(__file__).resolve().parent.parent


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "run1"
        (self.run / "manifests").mkdir(parents=True)
        (self.run / "results.jsonl").write_text('{"case_id":"a-000","passed":true}\n', encoding="utf-8")
        (self.run / "summary.json").write_text(json.dumps(
            {"total": 1, "passed": 1, "failed": 0, "errors": 0, "scenarios": 1}), encoding="utf-8")
        (self.run / "report.html").write_text("<html>报告</html>", encoding="utf-8")
        (self.run / "manifests" / "a-000.json").write_text('{"seed":1}', encoding="utf-8")
        self.rep = self.tmp / "tolerance.html"
        self.rep.write_text("<html>口径</html>", encoding="utf-8")
        self.zip = self.tmp / "bundle.zip"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class BuildTest(Fixture):
    def test_build_writes_manifest_and_index(self):
        m = bd.build(self.run, self.zip, extras=[self.rep])
        self.assertTrue(self.zip.exists())
        with zipfile.ZipFile(self.zip) as z:
            self.assertIn(bd.MANIFEST_NAME, z.namelist())
            self.assertIn(bd.INDEX_NAME, z.namelist())
            idx = z.read(bd.INDEX_NAME).decode("utf-8")
        self.assertIn(m["root_sha256"], idx)
        self.assertIn("怎么复核", idx)

    def test_manifest_lists_each_file_with_hash(self):
        m = bd.build(self.run, self.zip)
        paths = {e["path"] for e in m["files"]}
        self.assertTrue(any(p.endswith("results.jsonl") for p in paths))
        self.assertTrue(any(p.endswith("manifests/a-000.json") for p in paths))
        for e in m["files"]:
            if e["sha256"]:
                self.assertEqual(64, len(e["sha256"]))

    def test_root_hash_is_stable_and_order_independent(self):
        m1 = bd.build(self.run, self.tmp / "a.zip")
        ents = list(reversed([e for e in m1["files"] if e["sha256"]]))
        self.assertEqual(m1["root_sha256"], bd.root_hash(ents))

    def test_root_changes_when_content_changes(self):
        m1 = bd.build(self.run, self.tmp / "a.zip")
        (self.run / "results.jsonl").write_text('{"case_id":"a-000","passed":false}\n', encoding="utf-8")
        m2 = bd.build(self.run, self.tmp / "b.zip")
        self.assertNotEqual(m1["root_sha256"], m2["root_sha256"])

    def test_missing_report_is_declared(self):
        m = bd.build(self.run, self.zip, extras=[self.rep])
        self.assertIn("crosscheck_steps.html", m["missing_expected_reports"])
        self.assertNotIn("report.html", m["missing_expected_reports"])

    def test_config_snapshot_included(self):
        m = bd.build(self.run, self.zip)
        paths = {e["path"] for e in m["files"]}
        self.assertIn("rules/clauses.json", paths)
        self.assertIn("rules/tolerances/default.json", paths)

    def test_run_summary_carried_into_manifest(self):
        m = bd.build(self.run, self.zip)
        self.assertEqual(1, m["run_summary"]["total"])


class VerifyTest(Fixture):
    def test_clean_bundle_passes(self):
        m = bd.build(self.run, self.zip, extras=[self.rep])
        r = bd.verify(self.zip)
        self.assertTrue(r["ok"], r)
        self.assertEqual(m["root_sha256"], r["recomputed_root"])
        self.assertEqual([], r["problems"])

    def test_tampered_byte_is_caught(self):
        m = bd.build(self.run, self.zip)
        # 解包 → 改一个字节 → 重新打包，manifest 原样保留
        work = self.tmp / "x"
        with zipfile.ZipFile(self.zip) as z:
            z.extractall(work)
        target = next(work.rglob("report.html"))
        target.write_text("<html>报告（已被改）</html>", encoding="utf-8")
        tampered = self.tmp / "tampered.zip"
        with zipfile.ZipFile(tampered, "w") as z:
            for p in work.rglob("*"):
                if p.is_file():
                    z.write(p, str(p.relative_to(work)))
        r = bd.verify(tampered)
        self.assertFalse(r["ok"])
        self.assertTrue(any("哈希不符" in p["issue"] for p in r["problems"]))
        self.assertNotEqual(m["root_sha256"], r["recomputed_root"])

    def test_missing_file_is_caught(self):
        bd.build(self.run, self.zip)
        work = self.tmp / "y"
        with zipfile.ZipFile(self.zip) as z:
            z.extractall(work)
        next(work.rglob("manifests/a-000.json")).unlink()
        broken = self.tmp / "broken.zip"
        with zipfile.ZipFile(broken, "w") as z:
            for p in work.rglob("*"):
                if p.is_file():
                    z.write(p, str(p.relative_to(work)))
        r = bd.verify(broken)
        self.assertFalse(r["ok"])
        self.assertTrue(any("找不到" in p["issue"] for p in r["problems"]))

    def test_extra_file_is_reported_but_not_fatal(self):
        bd.build(self.run, self.zip)
        work = self.tmp / "z"
        with zipfile.ZipFile(self.zip) as z:
            z.extractall(work)
        (work / "多出来的.txt").write_text("谁放的", encoding="utf-8")
        z2 = self.tmp / "extra.zip"
        with zipfile.ZipFile(z2, "w") as z:
            for p in work.rglob("*"):
                if p.is_file():
                    z.write(p, str(p.relative_to(work)))
        r = bd.verify(z2)
        self.assertTrue(r["ok"])          # 多文件不改动其他文件的完整性
        self.assertIn("多出来的.txt", r["extra_files"])

    def test_not_a_bundle_is_rejected(self):
        junk = self.tmp / "junk.zip"
        with zipfile.ZipFile(junk, "w") as z:
            z.writestr("hello.txt", "hi")
        r = bd.verify(junk)
        self.assertFalse(r["ok"])
        self.assertIn("不是有效的证据包", r["reason"])

    def test_verify_does_not_need_scenarios_or_rerun(self):
        """复核只做哈希：即使把 run 目录删掉，包本身仍能验。"""
        bd.build(self.run, self.zip)
        shutil.rmtree(self.run)
        self.assertTrue(bd.verify(self.zip)["ok"])


if __name__ == "__main__":
    unittest.main()
