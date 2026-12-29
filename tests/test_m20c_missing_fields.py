"""缺字段时的行为：判 not_evaluable，不许崩，更不许判成通过。

这两条是被消融实验逼出来的（见 docs/78）：

  删掉帧里的 `ego_v`，recompute 抛 KeyError——工具不是拒绝判定，是直接倒下。
  删掉帧里的 `gap`，F.4.4 a) 从 fail 翻成 pass——把"没采到"读成"没撞"。

两条都属于同一类错误：缺口被沉默地填上了。前一条填的是崩溃，后一条填的是"通过"。
"""
from __future__ import annotations

import unittest

from sim_evidence.clausejudge import FAIL, NE, PASS, check_f4_4
from sim_evidence.recompute import metrics_from_frames


def _frame(i, dt=0.1, with_v=True, gap=None):
    f = {"t": round(i * dt, 6), "a": 0.0, "ego_s": i * dt * 10.0}
    if with_v:
        f["ego_v"] = 10.0
    if gap is not None:
        f["gap"] = gap
        f["lead_v"] = 10.0
    return f


class MissingFieldTest(unittest.TestCase):
    def test_no_ego_v_does_not_raise(self):
        fs = [_frame(i, with_v=False, gap=5.0) for i in range(10)]
        m = metrics_from_frames(fs)          # 不许抛 KeyError
        self.assertIsNone(m["max_speed"])
        self.assertIsNone(m["final_speed"])
        self.assertIsNone(m["stopped"])
        self.assertIsNone(m["settled_speed"])
        self.assertIsNone(m["max_stop_duration_s"])

    def test_gap_still_computed_without_ego_v(self):
        fs = [_frame(i, with_v=False, gap=g) for i, g in enumerate([9.0, 6.0, 3.0])]
        m = metrics_from_frames(fs)
        self.assertAlmostEqual(m["min_gap"], 3.0)

    def test_f44a_no_data_is_not_evaluable_not_pass(self):
        rows = check_f4_4({"min_gap": None, "collision": False})
        a = next(r for r in rows if r["item"] == "a)")
        self.assertEqual(a["state"], NE)

    def test_f44a_with_gap_is_pass(self):
        rows = check_f4_4({"min_gap": 1.2, "collision": False})
        a = next(r for r in rows if r["item"] == "a)")
        self.assertEqual(a["state"], PASS)

    def test_f44a_collision_is_fail(self):
        rows = check_f4_4({"min_gap": -0.3, "collision": True})
        a = next(r for r in rows if r["item"] == "a)")
        self.assertEqual(a["state"], FAIL)

    def test_f44c_missing_stop_duration_is_ne(self):
        rows = check_f4_4({"min_gap": 1.0, "max_stop_duration_s": None})
        c = next(r for r in rows if r["item"] == "c)")
        self.assertEqual(c["state"], NE)


if __name__ == "__main__":
    unittest.main()
