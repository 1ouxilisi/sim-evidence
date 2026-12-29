"""M5 测试：条款映射工作台（校验 / 差异 / 版本 / 页面导出）。

    python -m unittest tests.test_m5 -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import clause_ui, clauses, pipeline
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
CLAUSES = ROOT / "rules" / "clauses.json"


class TestValidate(unittest.TestCase):
    def setUp(self):
        self.lib = load_library(ROOT / "scenarios")
        self.ids = list(self.lib)
        self.doc = clauses.load_book(CLAUSES)

    def codes(self, doc):
        return [i["code"] for i in clauses.validate(doc, self.ids)]

    def test_baseline_is_clean(self):
        # 基线要求"无 error"：有 error 时 run 会被拦下。
        # warn 是提示（如 PENDING_REVIEW：依据仍是草案），不该让示例跑不起来，
        # 但必须看得见——所以在下面单独断言它存在（docs/64）。
        errs = [i["code"] for i in clauses.validate(self.doc, self.ids) if i["level"] == "error"]
        self.assertEqual(errs, [], "初始条款集不得有 error，否则示例运行会被拦住")

    def test_draft_basis_must_be_flagged(self):
        # 拿草案原文当正式版出报告，是最容易被一票否决的地方。
        # 这里的断言是：只要条款还带着未核项，校验就必须报 PENDING_REVIEW。
        pending = [c for c in clauses.clauses_of(self.doc)
                   if (c.pending_review or {}).get("unconfirmed")]
        self.assertTrue(pending, "条款集里应有标注待核项的条款")
        self.assertIn("PENDING_REVIEW", self.codes(self.doc))

    def test_unknown_scenario_and_rule(self):
        c = clauses.clauses_of(self.doc)[0]
        c.scenarios.append("no_such_scene")
        c.rules.append("R9_magic")
        clauses.put_clause(self.doc, c)
        self.assertIn("SCENARIO_UNKNOWN", self.codes(self.doc))
        self.assertIn("RULE_UNKNOWN", self.codes(self.doc))

    def test_empty_lists_are_errors(self):
        c = clauses.clauses_of(self.doc)[0]
        c.scenarios, c.rules = [], []
        clauses.put_clause(self.doc, c)
        self.assertIn("NO_SCENARIO", self.codes(self.doc))
        self.assertIn("NO_RULE", self.codes(self.doc))

    def test_orphan_scenario_is_warning(self):
        doc = {"clauses": [c.to_dict() for c in clauses.clauses_of(self.doc)[:1]]}
        issues = clauses.validate(doc, self.ids)
        self.assertTrue(any(i["code"] == "SCENARIO_ORPHAN" and i["level"] == "warn" for i in issues))
        self.assertFalse(clauses.has_errors(issues), "场景没人挂是提醒，不是错误——不该拦住保存")

    def test_duplicate_and_bad_id(self):
        c = clauses.clauses_of(self.doc)[0]
        doc = dict(self.doc)
        doc["clauses"] = [c.to_dict(), dict(c.to_dict())]
        self.assertIn("ID_DUP", self.codes(doc))
        c2 = clauses.Clause(id="cutin-1", title="编号写错了的条款", scenarios=["urban_cutin_rain"], rules=["R1_no_contact"])
        doc2 = {"clauses": [c2.to_dict()]}
        self.assertIn("ID_FORMAT", self.codes(doc2))


class TestDiff(unittest.TestCase):
    def setUp(self):
        self.a = clauses.load_book(CLAUSES)

    def test_reorder_is_not_a_change(self):
        b = {"clauses": list(reversed(self.a["clauses"]))}
        self.assertTrue(clauses.diff(self.a, b)["empty"], "顺序变化不该产生噪声")

    def test_add_scenario_and_remove_rule(self):
        b = json.loads(json.dumps(self.a))
        b["clauses"][0]["scenarios"].append("port_truck_cutin")
        b["clauses"][0]["rules"].remove("R3_decel_limit")
        d = clauses.diff(self.a, b)
        ch = d["changed"][0]
        self.assertEqual(ch["fields"]["scenarios_added"], ["port_truck_cutin"])
        self.assertEqual(ch["fields"]["rules_removed"], ["R3_decel_limit"])
        text = clauses.render_diff(d)
        self.assertIn("scenarios_added", text)

    def test_add_and_remove_clause(self):
        b = {"clauses": self.a["clauses"][1:] + [{"id": "LANE-01", "title": "车道保持", "std": "x",
                                                   "scenarios": ["urban_follow_autopilot"], "rules": ["R1_no_contact"]}]}
        d = clauses.diff(self.a, b)
        self.assertEqual(d["added"], ["LANE-01"])
        self.assertEqual(d["removed"], [clauses.clauses_of(self.a)[0].id])


class TestVersions(unittest.TestCase):
    def test_snapshot_roundtrip(self):
        doc = clauses.load_book(CLAUSES)
        with tempfile.TemporaryDirectory() as d:
            p = clauses.snapshot(doc, d, note="单元测试", author="test")
            self.assertTrue(p.exists())
            rows = clauses.list_versions(d)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["note"], "单元测试")
            back = clauses.load_version(d, p.name)
            self.assertEqual(len(back["clauses"]), len(doc["clauses"]))


class TestWorkbench(unittest.TestCase):
    def test_html_contains_data_and_no_placeholder(self):
        lib = load_library(ROOT / "scenarios")
        doc = clauses.load_book(CLAUSES)
        with tempfile.TemporaryDirectory() as d:
            out = clause_ui.build_workbench(doc, lib, run_dir=None, out_path=Path(d) / "wb.html")
            html = out.read_text(encoding="utf-8")
        self.assertNotIn("__DATA__", html)
        self.assertIn("条款映射工作台", html)
        self.assertIn("urban_cutin_rain", html)
        for c in clauses.clauses_of(doc):
            self.assertIn(f'"{c.id}"', html, "每条条款都要进页面数据")
        self.assertGreater(len(html), 8000)

    def test_coverage_numbers_embedded(self):
        lib = load_library(ROOT / "scenarios")
        doc = clauses.load_book(CLAUSES)
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "run"
            run.mkdir()
            (run / "summary.json").write_text(json.dumps({"by_scenario": {"urban_cutin_rain": {"total": 20, "passed": 12}}}))
            out = clause_ui.build_workbench(doc, lib, run_dir=run, out_path=Path(d) / "wb.html")
            html = out.read_text(encoding="utf-8")
        self.assertIn("12", html)
        self.assertIn("20", html)


class TestPipelineGuard(unittest.TestCase):
    def test_run_refuses_broken_clauses(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "clauses.json"
            bad.write_text(json.dumps({"clauses": [{"id": "BAD-01", "title": "引用了不存在的场景",
                                                    "std": "", "scenarios": ["nope"], "rules": ["R1_no_contact"]}]}))
            with self.assertRaises(ValueError) as ctx:
                pipeline.run_suite(
                    scenario_root=ROOT / "scenarios",
                    n_per_scenario=1,
                    out_dir=Path(d) / "out",
                    thresholds_path=ROOT / "rules" / "thresholds.json",
                    clauses_path=bad,
                    workers=1,
                )
            self.assertIn("SCENARIO_UNKNOWN", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
