"""M20：外部数据体检。

做第三方体检，第一道坎是"对方给的东西能不能用"。
这一层的价值不在算得多准，而在**敢说不能证明什么**——
所以测试重点是分级与"不能证明"清单，而不是漂亮数字。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import intake as it
from sim_evidence import reliability as rel


def write(rows, suffix=".csv"):
    d = Path(tempfile.mkdtemp())
    p = d / f"data{suffix}"
    if suffix == ".jsonl":
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    else:
        head = list(rows[0])
        body = "\n".join(",".join(str(r[k]) for k in head) for r in rows)
        p.write_text(",".join(head) + "\n" + body, encoding="utf-8")
    return p


def base_rows(n=30, pass_ratio=0.7):
    rows = []
    for i in range(n):
        ok = i < int(n * pass_ratio)
        rows.append({"case_id": f"c{i:03d}", "scenario": "s1", "passed": bool(ok),
                     "min_gap": 5.0 if ok else 0.5, "ttc_min": 3.0 if ok else 1.0})
    return rows


class LoadTest(unittest.TestCase):
    def test_csv_chinese_headers(self):
        p = write([{"用例": "a-000", "场景": "s1", "结论": "通过", "min_gap": 3.2}])
        rep = it.audit(it.load_table(p))
        self.assertTrue(rep["available"])
        self.assertEqual(1, rep["passed"])

    def test_jsonl(self):
        p = write(base_rows(10), suffix=".jsonl")
        self.assertTrue(it.audit(it.load_table(p))["available"])

    def test_bool_variants(self):
        p = write([{"case_id": "a", "scenario": "s", "passed": "合格"},
                   {"case_id": "b", "scenario": "s", "passed": "0"}])
        rep = it.audit(it.load_table(p))
        self.assertEqual(1, rep["passed"])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            it.load_table("/tmp/definitely_not_here.csv")


class GradeTest(unittest.TestCase):
    def test_c_when_required_missing(self):
        p = write([{"foo": "1", "bar": "2"}])
        rep = it.audit(it.load_table(p))
        self.assertEqual("C", rep["grade"]["level"])

    def test_b_without_trajectory(self):
        rep = it.audit(it.load_table(write(base_rows())))
        self.assertEqual("B", rep["grade"]["level"])
        self.assertTrue(any("轨迹" in x or "配准" in x for x in rep["cannot_prove"]))

    def test_a_with_trajectory(self):
        rows = [dict(r, t=0.0, v=10.0, x=0.0, y=0.0) for r in base_rows()]
        rep = it.audit(it.load_table(write(rows)))
        self.assertEqual("A", rep["grade"]["level"])

    def test_grade_mentions_sample_shortfall(self):
        rep = it.audit(it.load_table(write(base_rows(30))))
        self.assertIn("368", rep["grade"]["why"])


class ContentTest(unittest.TestCase):
    def test_missing_seed_kills_reproducibility_claim(self):
        rep = it.audit(it.load_table(write(base_rows())))
        self.assertTrue(any("可复算" in x for x in rep["cannot_prove"]))
        self.assertFalse(rep["fields"]["recommended"]["seed"])

    def test_thresholds_declared_toggles_claim(self):
        a = it.audit(it.load_table(write(base_rows())), thresholds_declared=False)
        b = it.audit(it.load_table(write(base_rows())), thresholds_declared=True)
        self.assertTrue(any("口径" in x for x in a["cannot_prove"]))
        self.assertFalse(any("口径合规性" in x for x in b["cannot_prove"]))

    def test_duplicate_ids_and_blank_ids_counted(self):
        rows = base_rows(6)
        rows[1]["case_id"] = rows[0]["case_id"]
        rows[2]["case_id"] = ""
        rep = it.audit(it.load_table(write(rows)))
        self.assertEqual(1, rep["duplicate_ids"])
        self.assertEqual(1, rep["blank_ids"])

    def test_ci_matches_reliability(self):
        rows = base_rows(40, 0.6)
        rep = it.audit(it.load_table(write(rows)))
        lo, hi = rel.clopper_pearson(24, 40, 0.95)
        self.assertAlmostEqual(lo, rep["ci"][0], places=4)
        self.assertAlmostEqual(hi, rep["ci"][1], places=4)

    def test_unparsed_verdicts_counted(self):
        p = write([{"case_id": "a", "scenario": "s", "passed": "未知"}])
        rep = it.audit(it.load_table(p))
        self.assertEqual(1, rep["unparsed_verdicts"])

    def test_html_states_boundary(self):
        rep = it.audit(it.load_table(write(base_rows())))
        html = it.render_html(rep, {"version": "test"})
        for token in ("证据体检", "不能证明什么", "要补什么", "不构成合规结论"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
