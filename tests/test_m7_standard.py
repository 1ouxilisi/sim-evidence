"""M7 测试：标准原文对照、差距登记、三次重复执行。

    python -m unittest tests.test_m7_standard -v

这一组测试守的是三件容易悄悄退化的事：
1. 条款必须带标准号 + 条款号（没有出处的"要求"等于自说自话）；
2. 缺口必须被算成缺口，不能被算成"已覆盖 0 条"而悄悄消失；
3. 三次重复必须是"三次全过"，不能退化成"取最后一次"或"取平均"。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim_evidence import clauses, gaps, pipeline, report  # noqa: E402

BOOK = ROOT / "rules" / "clauses.json"
SCENARIOS = ROOT / "scenarios"


def _scenario_ids():
    return sorted(p.stem for p in Path(SCENARIOS).glob("*.json"))


class ClauseProvenanceTest(unittest.TestCase):
    def test_book_validates_clean(self):
        doc = clauses.load_book(BOOK)
        issues = clauses.validate(doc, _scenario_ids())
        errs = [i for i in issues if i["level"] == "error"]
        self.assertEqual([], errs, clauses.render_issues(issues))

    def test_every_clause_has_article(self):
        for c in clauses.clauses_of(clauses.load_book(BOOK)):
            self.assertTrue(c.standard, f"{c.id} 没有标准号")
            self.assertTrue(c.article, f"{c.id} 没有条款号")

    def test_article_without_standard_is_error(self):
        doc = {"clauses": [{"id": "T47025-X1-01", "title": "某条要求写得够长",
                            "article": "F.1.1", "status": "process"}]}
        codes = {i["code"] for i in clauses.validate(doc, []) if i["level"] == "error"}
        self.assertIn("STANDARD_EMPTY", codes)

    def test_standard_without_article_is_error(self):
        doc = {"clauses": [{"id": "T47025-X2-01", "title": "某条要求写得够长",
                            "standard": "GB/T 47025—2026", "status": "process"}]}
        codes = {i["code"] for i in clauses.validate(doc, []) if i["level"] == "error"}
        self.assertIn("ARTICLE_EMPTY", codes)

    def test_quote_marked_original_needs_quote(self):
        doc = {"clauses": [{"id": "T47025-X3-01", "title": "某条要求写得够长",
                            "standard": "GB/T 47025—2026", "article": "5.4.1",
                            "verified": "原文", "status": "process"}]}
        codes = {i["code"] for i in clauses.validate(doc, []) if i["level"] == "warn"}
        self.assertIn("QUOTE_MISSING", codes)

    def test_gap_without_reason_warns(self):
        doc = {"clauses": [{"id": "T47025-X4-01", "title": "某条要求写得够长",
                            "standard": "GB/T 47025—2026", "article": "4.2.5", "status": "gap"}]}
        codes = {i["code"] for i in clauses.validate(doc, []) if i["level"] == "warn"}
        self.assertIn("GAP_NO_REASON", codes)

    def test_process_clause_may_have_no_scenario(self):
        doc = {"clauses": [{"id": "T47025-X5-01", "title": "流程类要求可以不挂场景",
                            "standard": "GB/T 47025—2026", "article": "5.4.1",
                            "status": "process", "note": "流程类"}]}
        codes = {i["code"] for i in clauses.validate(doc, []) if i["level"] == "error"}
        self.assertNotIn("NO_SCENARIO", codes)

    def test_scene_clause_still_requires_scenario(self):
        doc = {"clauses": [{"id": "T47025-X6-01", "title": "场景类要求必须挂场景",
                            "standard": "GB/T 47025—2026", "article": "F.4.4", "status": "scene"}]}
        codes = {i["code"] for i in clauses.validate(doc, []) if i["level"] == "error"}
        self.assertIn("NO_SCENARIO", codes)


class GapAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.rep = gaps.analyse(clauses.load_book(BOOK))

    def test_counts(self):
        # v6.0：F.4.4 拆成"具体场景"(F4-01) 与"5.2.2 泛化"(F4-02)，故 scene 5→6、total 17→18
        self.assertEqual(18, self.rep["total"])
        self.assertEqual(6, self.rep["counts"]["scene"])
        self.assertEqual(3, self.rep["counts"]["process"])
        # v1.9：T44721-629-01 从 gap 迁到 partial（实车数据接口），故 partial 4 / gap 5
        self.assertEqual(4, self.rep["counts"]["partial"])
        self.assertEqual(5, self.rep["counts"]["gap"])

    def test_partial_must_explain_what_is_missing(self):
        self.assertEqual(4, len(self.rep["partial"]))
        for c in self.rep["partial"]:
            self.assertGreater(len(c.note.strip()), 20, f"{c.id} 必须写清还缺哪一环")

    def test_counts_add_up(self):
        self.assertEqual(self.rep["total"], sum(self.rep["counts"].values()))

    def test_mandatory_gaps_are_named(self):
        ids = {g["id"] for g in self.rep["mandatory_gap"]}
        # 与实车一致性那条 v1.9 升为 partial，但**仍留在强制缺口清单里**：
        # 部分实现不等于关闭，强制条款只做了一半照样要报给客户。
        self.assertIn("T44721-629-01", ids)
        self.assertIn("T44721-621-01", ids)  # 不确定性量化，工具侧只做到敏感性
        self.assertTrue(self.rep["mandatory_gap"])

    def test_gap_rows_are_ordered_mandatory_first(self):
        levels = [g.level for g in self.rep["gap"]]
        self.assertEqual("强制", levels[0])

    def test_text_lists_every_gap(self):
        txt = gaps.render_text(self.rep)
        for g in self.rep["gap"]:
            self.assertIn(g.id, txt)

    def test_html_escapes_and_renders(self):
        html = gaps.render_html(self.rep)
        self.assertIn("标准符合性差距报告", html)
        self.assertIn("未实现的要求", html)
        self.assertIn("T47025-AP-01", html)

    def test_html_escapes_quote(self):
        rep = gaps.analyse({"clauses": [{
            "id": "T47025-X7-01", "title": "标题里放<script>", "standard": "S", "article": "1",
            "status": "gap", "level": "强制", "quote": "<b>x</b>", "note": "n"}]})
        html = gaps.render_html(rep)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)


def _res(cid, passed, gap=10.0, status="ok"):
    return {
        "case_id": cid, "scenario_id": "s", "params": {}, "passed": passed, "status": status,
        "metrics": {"min_gap": gap, "ttc_min": 2.0, "max_decel": 3.0, "max_jerk": 5.0},
        "verdicts": [{"rule": "R1_no_contact", "threshold": ">0.2", "actual": gap,
                      "passed": passed, "note": ""}],
        "deterministic": True, "frames_digest": "x", "attempts": 1,
    }


class RepeatTest(unittest.TestCase):
    def test_payload_expansion(self):
        lib = pipeline.load_library(SCENARIOS)
        cases = pipeline.build_cases(lib, 2, 1)
        p1 = pipeline.build_payloads(lib, cases, {}, repeat=1)
        p3 = pipeline.build_payloads(lib, cases, {}, repeat=3)
        self.assertEqual(len(cases), len(p1))
        self.assertEqual(len(cases) * 3, len(p3))
        self.assertEqual(f"{cases[0].case_id}~1", p3[0]["case"]["case_id"])

    def test_all_pass_is_pass(self):
        rows = [_res("a-000~1", True), _res("a-000~2", True), _res("a-000~3", True)]
        m = pipeline.merge_trials(rows)
        self.assertEqual(1, len(m))
        self.assertTrue(m[0]["passed"])
        self.assertEqual(3, m[0]["trials"])
        self.assertEqual(3, m[0]["trial_passed"])

    def test_two_of_three_is_fail(self):
        rows = [_res("a-000~1", True), _res("a-000~2", False), _res("a-000~3", True)]
        m = pipeline.merge_trials(rows)[0]
        self.assertFalse(m["passed"], "三次里失败一次就必须判失败——取多数会把抖动藏在结论里")
        self.assertEqual(2, m["trial_passed"])
        self.assertFalse(m["stable"], "结论不一致要标记出来")

    def test_spread_recorded(self):
        rows = [_res("b-000~1", True, gap=5.0), _res("b-000~2", True, gap=6.2)]
        m = pipeline.merge_trials(rows)[0]
        self.assertIn("min_gap", m["spread"])
        self.assertAlmostEqual(5.0, m["spread"]["min_gap"]["min"])
        self.assertAlmostEqual(6.2, m["spread"]["min_gap"]["max"])

    def test_error_trial_fails_case(self):
        rows = [_res("c-000~1", True), _res("c-000~2", False, status="timeout")]
        m = pipeline.merge_trials(rows)[0]
        self.assertFalse(m["passed"])
        self.assertEqual("error", m["status"])

    def test_groups_do_not_leak(self):
        rows = [_res("a-000~1", True), _res("b-000~1", False)]
        m = pipeline.merge_trials(rows)
        self.assertEqual(["a-000", "b-000"], [x["case_id"] for x in m])


class RepeatRunTest(unittest.TestCase):
    """跑通整条链路，确认重复次数进了哈希、进了报告。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.one = pipeline.run_suite(scenario_root=SCENARIOS, n_per_scenario=2, out_dir=cls.tmp.name,
                                     thresholds_path=ROOT / "rules" / "thresholds.json",
                                     clauses_path=BOOK, repeat=1, attribute_failures=False)
        cls.three = pipeline.run_suite(scenario_root=SCENARIOS, n_per_scenario=2, out_dir=cls.tmp.name,
                                      thresholds_path=ROOT / "rules" / "thresholds.json",
                                      clauses_path=BOOK, repeat=3, attribute_failures=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_run_id_differs(self):
        self.assertNotEqual(self.one["run_id"], self.three["run_id"],
                            "重复次数不同却是同一个 run_id，等于两种证据口径共用一个身份")

    def test_trials_file_written(self):
        d = Path(self.three["run_dir"])
        rows = [json.loads(x) for x in (d / "trials.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual(self.three["cases"] * 3, len(rows))

    def test_results_carry_trial_counts(self):
        d = Path(self.three["run_dir"])
        rows = [json.loads(x) for x in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertTrue(rows)
        self.assertEqual(3, rows[0]["trials"])
        self.assertEqual(3, rows[0]["trial_runs"])

    def test_manifest_records_repeat(self):
        d = Path(self.three["run_dir"])
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(3, man["repeat"])

    def test_report_shows_repeat_and_source(self):
        d = Path(self.three["run_dir"])
        html = (d / "report.html").read_text(encoding="utf-8")
        self.assertIn("每例重复", html)
        self.assertIn("3/3", html)
        self.assertIn("依据条文", html)
        self.assertIn("GB/T 47025—2026", html)

    def test_report_marks_unimplemented(self):
        d = Path(self.three["run_dir"])
        html = (d / "report.html").read_text(encoding="utf-8")
        self.assertIn("未实现", html)


class CoverageTableTest(unittest.TestCase):
    """直接用 report.build_html 验证：非场景类条款不能显示用例数与通过率。"""

    def _html(self):
        doc = clauses.load_book(BOOK)
        manifest = {"adapter": "mock", "repeat": 1, "created_at": "t", "tool_version": "0.9.0",
                    "thresholds": {}, "cases_total": 1, "env": {}}
        results = [{"case_id": "x-000", "scenario_id": "urban_cutin_rain", "params": {}, "metrics": {},
                    "verdicts": [], "passed": True, "status": "ok"}]
        return report.build_html("r" * 16, manifest, results,
                                 {"passed": 1, "suite": "s", "scenarios": 1}, doc)

    def test_partial_row_is_labelled_partial(self):
        html = self._html()
        row = next(line for line in html.split("<tr>") if "T47025-AP-01" in line)
        self.assertIn("部分实现", row)
        self.assertNotIn("%", row, "未完全实现的要求不该出现通过率")




if __name__ == "__main__":
    unittest.main()
