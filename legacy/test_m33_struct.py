"""M33：结构改造（选边 + 转向 + 两段让开）。"""
import json
import math
import unittest
from pathlib import Path

from sim_evidence import embodied as em
from sim_evidence import structure as st
from sim_evidence import vla

ROOT = Path(__file__).resolve().parent
BEST = {"margin": 0.10, "stage": 1.1, "topup": 1.0}


class TeacherStructTest(unittest.TestCase):
    def test_speed_is_full_far_from_hand(self):
        env = em.TableEnv(seed=3)
        obs = env.reset()
        a = vla.expert_action2({**obs, "human": [0.95, 0.95]}, margin=0.10)
        sp = math.hypot(a["vx"], a["vy"])
        self.assertAlmostEqual(sp, em.V_MAX, places=2)

    def test_no_nan_and_grip_present(self):
        env = em.TableEnv(seed=5)
        obs = env.reset()
        a = vla.expert_action2(obs, margin=0.10)
        for k in ("vx", "vy", "grip"):
            self.assertIn(k, a)
            self.assertFalse(math.isnan(a[k]))

    def test_picks_when_at_object(self):
        env = em.TableEnv(seed=7)
        obs = env.reset()
        o = {**obs, "ee": list(obs["obj"])}
        self.assertEqual(vla.expert_action2(o, margin=0.10)["grip"], 1.0)

    def test_slow_flag_caps_speed(self):
        env = em.TableEnv(seed=11)
        obs = env.reset()
        a = vla.expert_action2(obs, margin=0.10, slow=True)
        self.assertLessEqual(math.hypot(a["vx"], a["vy"]), em.V_MAX + 1e-9)

    def test_teacher_fn_rejects_unknown_rule(self):
        with self.assertRaises(ValueError):
            vla.teacher_fn("radiall")


class StructurePipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sw = st.sweep_config(margins=(0.10, 0.14), stages=(1.0, 1.2),
                                 topups=(1.0,), n=6)

    def test_sweep_shape(self):
        self.assertEqual(self.sw["total"], 4)
        self.assertEqual(len(self.sw["rows"]), 4)
        for r in self.sw["rows"]:
            for k in ("margin", "stage", "topup", "graze", "collide",
                      "steps_median", "n"):
                self.assertIn(k, r)

    def test_best_is_cleanest_fastest(self):
        if self.sw["clean"]:
            self.assertEqual(self.sw["best"]["steps_median"],
                             min(r["steps_median"] for r in self.sw["clean"]))
        else:
            self.assertIsNone(self.sw["best"])

    def test_verify_and_envelope(self):
        best = self.sw["best"] or BEST
        v = st.verify(best, ns=(4,))
        self.assertEqual(v["points"][0]["n"], 4)
        e = st.envelope(best, speeds=(1.0,), n=4)
        self.assertEqual(e["rows"][0]["speed"], 1.0)

    def test_price_table_has_baselines(self):
        best = self.sw["best"] or BEST
        kw = {k: best[k] for k in ("margin", "stage", "topup")}
        kw["n"] = 4
        tea = st.run_teacher_eps(**kw)
        pr = st.price(best, tea, tea, run_dir=ROOT / "output" / "embodied")
        for k in ("两段·老师", "两段·学生"):
            self.assertIn(k, pr["table"])
        self.assertEqual(len(pr["wins"]), 3)

    def test_deterministic(self):
        a = st.run_teacher_eps(**BEST, n=4)
        b = st.run_teacher_eps(**BEST, n=4)
        self.assertEqual([e["steps"] for e in a], [e["steps"] for e in b])


class DeliveredReportTest(unittest.TestCase):
    def test_report(self):
        p = ROOT / "output" / "structure" / "structure.json"
        if not p.exists():
            self.skipTest("尚未生成报告")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertIn("best", d)
        self.assertEqual(d["best"]["graze"], 0)
        self.assertLess(d["best"]["steps_median"], 60)
        self.assertTrue((ROOT / "output" / "structure" / "structure.html").exists())


if __name__ == "__main__":
    unittest.main()
