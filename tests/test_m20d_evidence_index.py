"""证据索引的字段拆分：判定读的（judge）与只写进报告文字的（show）必须分开。

混在一起的后果不是崩溃，是**夸大**：报告的覆盖率会把没参与判定的字段也算进去，
读者看到的"这条条款的证据齐了"就虚高一截。docs/78 的消融实验就是这么发现
F.4.4 a) 的 collision_at 根本不参与判定的。
"""
from __future__ import annotations

import unittest

from sim_evidence.evidence_index import CLAUSE_EVIDENCE, index_rows


class SplitTest(unittest.TestCase):
    def test_every_clause_has_both_lists(self):
        for key, meta in CLAUSE_EVIDENCE.items():
            self.assertIn("judge_fields", meta, key)
            self.assertIn("show_fields", meta, key)
            self.assertTrue(meta["judge_fields"], f"{key} 没有判定字段")

    def test_fields_is_union(self):
        for key, meta in CLAUSE_EVIDENCE.items():
            self.assertEqual(
                list(meta["fields"]),
                list(meta["judge_fields"]) + list(meta["show_fields"]),
                key,
            )

    def test_show_and_judge_do_not_overlap(self):
        for key, meta in CLAUSE_EVIDENCE.items():
            overlap = set(meta["judge_fields"]) & set(meta["show_fields"])
            self.assertFalse(overlap, f"{key} 的字段同时出现在两组：{overlap}")

    def test_collision_at_is_show_only(self):
        meta = CLAUSE_EVIDENCE[("F.4.4", "a)")]
        self.assertIn("min_gap", meta["judge_fields"])
        self.assertIn("collision_at", meta["show_fields"])
        self.assertNotIn("collision_at", meta["judge_fields"])

    def test_index_rows_carry_split(self):
        row = next(r for r in index_rows() if r["clause"] == "F.4.4 a)")
        self.assertIn("judge_fields", row)
        self.assertIn("show_fields", row)


if __name__ == "__main__":
    unittest.main()
