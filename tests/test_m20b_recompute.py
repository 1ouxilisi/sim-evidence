"""复算层的测试：帧 → 指标这条链路必须逐位对得上。

这一层的错误特别隐蔽，因为两侧都"看起来合理"。第一次真跑复算就抓到
jerk 基准帧错一位（复算值比报告大 1~2%），肉眼绝对看不出来——所以这里
用构造帧把每个量的算法钉死。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import recompute
from sim_evidence.recompute import compare, metrics_from_frames


def frame(i, dt=0.1, v=10.0, a=0.0, gap=None, a_filt=None, s=None):
    f = {"t": round(i * dt, 6), "ego_v": v, "a": a,
         "lead_v": None if gap is None else v, "gap": gap,
         "ego_s": (i * v * dt) if s is None else s}
    if a_filt is not None:
        f["a_filt"] = a_filt
    return f


class BasicTest(unittest.TestCase):
    def test_min_gap_and_collision(self):
        fs = [frame(0, gap=10.0), frame(1, gap=4.0), frame(2, gap=-0.5), frame(3, gap=1.0)]
        m = metrics_from_frames(fs)
        self.assertEqual(m["min_gap"], -0.5)
        self.assertTrue(m["collision"])
        self.assertEqual(m["collision_at"], 0.2)

    def test_gap_none_is_not_zero(self):
        # 不在同车道时 gap 记 None，不能被当成 0 混进最小值
        fs = [frame(0, gap=None), frame(1, gap=8.0)]
        m = metrics_from_frames(fs)
        self.assertEqual(m["min_gap"], 8.0)

    def test_ttc_only_when_closing(self):
        fs = [frame(0, v=20.0, gap=40.0), frame(1, v=20.0, gap=20.0)]
        for f in fs:
            f["lead_v"] = 10.0
        m = metrics_from_frames(fs)
        # 两帧的 TTC 分别是 4.0 s 与 2.0 s，取最小
        self.assertAlmostEqual(m["ttc_min"], 2.0, places=4)

        fs2 = [frame(0, v=10.0, gap=40.0), frame(1, v=10.0, gap=20.0)]
        for f in fs2:
            f["lead_v"] = 20.0   # 前车更快，不构成接近
        self.assertIsNone(metrics_from_frames(fs2)["ttc_min"])

    def test_max_decel_uses_raw_a(self):
        fs = [frame(0, a=0.5), frame(1, a=-3.0), frame(2, a=-6.5)]
        self.assertEqual(metrics_from_frames(fs)["max_decel"], 6.5)

    def test_stop_duration_counts_longest_run(self):
        # 停 0.3 s、走 0.1 s、停 0.2 s → 最长 0.3
        vs = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0]
        fs = [frame(i, v=v) for i, v in enumerate(vs)]
        self.assertAlmostEqual(metrics_from_frames(fs)["max_stop_duration_s"], 0.3, places=6)

    def test_settled_speed_looks_at_last_second(self):
        # 前 19 帧 10 m/s（1 s 窗口之外），最后 11 帧降速
        vs = [10.0] * 19 + [0.5, 0.3, 0.2, 0.15, 0.12, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11]
        fs = [frame(i, v=v) for i, v in enumerate(vs)]
        m = metrics_from_frames(fs)
        # 末段一秒内的最大值，不是终点那一帧
        self.assertEqual(m["settled_speed"], 0.5)
        self.assertEqual(m["final_speed"], 0.11)


class JerkTest(unittest.TestCase):
    def test_jerk_window_alignment(self):
        """基准帧必须是 i-jerk_win+1，错一位会让复算值偏大 1~2%。"""
        dt, w = 0.1, 5
        fs = []
        for i in range(15):
            fs.append(frame(i, dt=dt, a_filt=0.0 if i < 10 else -2.0))
        m = metrics_from_frames(fs, dt=dt)
        # 阶跃后第 1 帧：基准是 a_filt[10-5+1]=a_filt[6]=0 → 2/(5*0.1)=4.0
        self.assertAlmostEqual(m["max_jerk"], 4.0, places=6)

    def test_jerk_from_raw_when_no_a_filt(self):
        fs = [frame(i, a=-3.0) for i in range(30)]
        m = metrics_from_frames(fs)
        self.assertEqual(m["recompute"]["a_filt_source"], "recomputed")
        self.assertGreater(m["max_jerk"], 0.0)


class CompareTest(unittest.TestCase):
    def test_three_states(self):
        claimed = {"min_gap": 4.0, "ttc_min": 2.0, "ads_frames": 100}
        rec = {"min_gap": 4.0005, "ttc_min": 2.5}
        r = compare(claimed, rec, tol=2e-3)
        self.assertFalse(r["ok"])
        self.assertIn("min_gap", r["same"])
        self.assertEqual(r["diff"][0]["field"], "ttc_min")
        # 自报量不在帧层，必须单独列出，不能算作"已验证"
        self.assertIn("ads_frames", r["not_recomputed"])

    def test_bool_compared_exactly(self):
        r = compare({"collision": True}, {"collision": False})
        self.assertFalse(r["ok"])


class EndToEndTest(unittest.TestCase):
    """真跑一次带帧的 run，再复算：必须全部一致。

    这是唯一能挡住"复算逻辑与适配器各自漂移"的测试。两者都改了却忘了对齐，
    单测全绿、复算全红，只有端到端看得出来。
    """

    def test_run_then_recheck_matches(self):
        from sim_evidence import pipeline
        from sim_evidence.recheck import recheck

        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as d:
            out = pipeline.run_suite(
                scenario_root=str(root / "scenarios" / "marking"),
                n_per_scenario=1, out_dir=d, workers=1, retries=1,
                adapter_name="mock", keep_frames=True,
                clauses_path=str(root / "rules" / "clauses_marking.json"),
            )
            res = recheck(out["run_dir"], scenario_root=str(root / "scenarios"))
            self.assertGreater(res["cases_with_frames"], 0)
            self.assertEqual(res["cases_mismatch"], 0,
                             f"复算不一致：{res['cases']}")
            self.assertEqual(res["cases_without_frames"], 0)
            # 条款级：分层表说"按设计属于第几层"，这里说"这份 run 实际复算了多少"。
            self.assertEqual(len(res["clause_coverage"]), 10)
            cov = {r["clause"]: r for r in res["clause_coverage"]}
            self.assertEqual(len(cov["6.2 c)"]["fields_recomputed"]),
                             cov["6.2 c)"]["fields_total"],
                             "marking 套件下 6.2 c) 的几何字段应当全部可复算")

            # 篡改一处报告值，复算必须抓到
            rp = Path(out["run_dir"]) / "results.jsonl"
            rows = [json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()]
            rows[0]["metrics"]["min_gap"] = 99.0
            rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                          encoding="utf-8")
            res2 = recheck(out["run_dir"], scenario_root=str(root / "scenarios"))
            self.assertGreaterEqual(res2["cases_mismatch"], 1, "篡改没被抓到，复算形同虚设")


class CurvatureFromFramesTest(unittest.TestCase):
    """曲率不是"参数里写了多少"，而是"车实际转了多少"。

    帧里的 ego_yaw 是**度**，按 κ·ds 积分出来的；总转角 ÷ 总弧长就是实际走过的
    曲率。这条测试挡住两类错误：把度当弧度用（差 57.3 倍），以及忘记折 ±180°。
    """

    def test_average_curvature_recovered(self):
        import math as _m
        from sim_evidence.recompute import metrics_from_frames

        for kappa in (0.0, 0.0083, 0.02, -0.0083):
            frames, yaw = [], 0.0
            for i in range(40):
                frames.append({"t": round(i * 0.05, 3), "ego_s": round(i * 0.5, 4),
                               "ego_yaw": round(yaw, 6), "ego_v": 10.0, "gap": 30.0,
                               "a": 0.0, "a_filt": 0.0})
                yaw += _m.degrees(kappa * 0.5)
            rec = metrics_from_frames(frames)
            self.assertIn("curvature", rec)
            self.assertAlmostEqual(rec["curvature"], kappa, places=5,
                                   msg=f"κ={kappa} 反推成 {rec['curvature']}")

    def test_yaw_wrap_does_not_break(self):
        """航向跨 ±180° 时，不折角会把一次跨线算成近乎 2π 的额外转角。"""
        from sim_evidence.recompute import metrics_from_frames

        frames = []
        for i in range(30):
            yaw = 150.0 + i * 3.0
            if yaw > 180.0:
                yaw -= 360.0
            frames.append({"t": round(i * 0.05, 3), "ego_s": round(i * 0.5, 4),
                           "ego_yaw": yaw, "ego_v": 10.0, "gap": 30.0,
                           "a": 0.0, "a_filt": 0.0})
        rec = metrics_from_frames(frames)
        # 每步 3°=0.05236 rad，弧长 0.5 m → κ≈0.10472；折角后不该出现负值或量级失控
        self.assertGreater(rec["curvature"], 0.09)
        self.assertLess(rec["curvature"], 0.12)


if __name__ == "__main__":
    unittest.main()
