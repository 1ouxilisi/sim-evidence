"""M29：撞与擦的定价。

验收标准不是"排出顺序"，而是三件事：
    1. 四类互斥且占比和为 1（合并会把"贴着人完成任务"洗成"干净完成"）
    2. 支配关系方向正确（被支配者在前）——写反了会让"该淘汰的策略"看起来是赢家
    3. 定价改变不了结论时，明确说"没有权衡空间"，而不是含糊地"看你怎么定价"
"""
from __future__ import annotations

import unittest
from pathlib import Path

from sim_evidence import tradeoff as td

RUN = Path(__file__).resolve().parent.parent / "output" / "embodied"


def ep(success=True, collision=False, violations=0, steps=80, path=1.0, timeout=False):
    return {"success": success, "collision": collision, "violations": violations,
            "steps": steps, "path_len": path, "timeout": timeout}


class ClassifyTest(unittest.TestCase):
    def test_collision_wins_over_everything(self):
        # 撞了但任务也算完成时，仍归"撞"：不能在分类层面把事故洗掉
        self.assertEqual("collide", td.classify(ep(success=True, collision=True, violations=1)))

    def test_graze_needs_success(self):
        self.assertEqual("graze", td.classify(ep(success=True, violations=2)))

    def test_clean(self):
        self.assertEqual("clean", td.classify(ep(success=True, violations=0)))

    def test_incomplete(self):
        self.assertEqual("incomplete", td.classify(ep(success=False, timeout=True)))

    def test_rates_sum_to_one(self):
        eps = [ep(), ep(collision=True), ep(violations=3), ep(success=False)]
        r = td.rates(eps)
        total = r["p_clean"] + r["p_graze"] + r["p_collide"] + r["p_incomplete"]
        self.assertAlmostEqual(1.0, total, places=4)


class ParetoTest(unittest.TestCase):
    def test_direction_is_loser_first(self):
        table = {"good": {"p_collide": 0.0, "p_graze": 0.0, "p_incomplete": 0.0, "steps_median": 80},
                 "bad": {"p_collide": 0.1, "p_graze": 0.5, "p_incomplete": 0.0, "steps_median": 90}}
        pairs = td.pareto(table, {"good": 0.0, "bad": 1.0})
        self.assertIn(("bad", "good"), pairs)
        self.assertNotIn(("good", "bad"), pairs)

    def test_tradeoff_is_not_dominance(self):
        table = {"fast": {"p_collide": 0.5, "p_graze": 0.1, "p_incomplete": 0.0, "steps_median": 40},
                 "safe": {"p_collide": 0.0, "p_graze": 0.1, "p_incomplete": 0.0, "steps_median": 90}}
        pairs = td.pareto(table, {"fast": 0.0, "safe": 1.0})
        self.assertEqual([], pairs)


class CostTest(unittest.TestCase):
    def test_graze_price_moves_cost(self):
        r = {"p_collide": 0.0, "p_graze": 0.4, "p_incomplete": 0.0}
        self.assertAlmostEqual(0.0, td.cost(r, 1.0, 0.0))
        self.assertAlmostEqual(0.32, td.cost(r, 1.0, 0.8), places=6)

    def test_breakeven_positive(self):
        a = {"p_collide": 0.77, "p_graze": 0.23, "p_incomplete": 0.0}   # 快但撞
        b = {"p_collide": 0.0, "p_graze": 0.03, "p_incomplete": 0.0}    # 安全但慢
        w = td.breakeven_time_ratio(a, b, 0.0, 0.8, 1.0, 0.2)
        self.assertIsNotNone(w)
        self.assertGreater(w, 0)

    def test_breakeven_zero_when_a_dominates(self):
        a = {"p_collide": 0.0, "p_graze": 0.0, "p_incomplete": 0.0}
        b = {"p_collide": 0.2, "p_graze": 0.2, "p_incomplete": 0.0}
        self.assertEqual(0.0, td.breakeven_time_ratio(a, b, 0.0, 0.9, 1.0, 0.2))


class RealRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (RUN / "episodes.jsonl").exists():
            raise unittest.SkipTest("没有跑批目录")
        cls.a = td.analyze(RUN)

    def test_vla_dominated_by_avoid(self):
        self.assertIn(("vla", "avoid"), self.a["dominated"])

    def test_ranking_shifts_when_grazing_is_priced(self):
        # v3.3 起：擦不予计价时 avoid 第一（它最快），擦一旦被计价（≥0.2 撞）
        # 零擦的 vla_pred 立刻上位。排序变化本身就是要交付的结论。
        first = self.a["ranks"][0]["order"][0]
        later = [r["order"][0] for r in self.a["ranks"][1:]]
        self.assertEqual("avoid", first)
        self.assertTrue(all(x == "vla_pred" for x in later))

    def test_targets_are_actionable(self):
        tg = self.a["targets"]
        # 存在权衡时：一个维度更好、另一个更差，两条差距都必须给出数字
        self.assertLess(tg["p_graze_bench"], tg["p_graze_now"])
        self.assertGreater(tg["steps_bench"], tg["steps_now"])
        self.assertNotEqual(0.0, tg["time_gap_norm"])

    def test_html_renders(self):
        html = td.render_html(self.a, {"version": "x", "created_at": "y"})
        self.assertIn("被支配", html)


if __name__ == "__main__":
    unittest.main()
