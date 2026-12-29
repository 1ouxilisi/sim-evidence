"""M40：版本对比——差值必须带区间，饱和区测不出就承认测不出。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import structure as st
from sim_evidence import vla

ROOT = Path(__file__).resolve().parent
V38 = ROOT / "output" / "coverage" / "vla_policy_v38.json"
V39 = ROOT / "output" / "continuous" / "vla_policy_v39.json"
V40 = ROOT / "output" / "acceptance" / "vla_policy_v40.json"


class FingerprintTest(unittest.TestCase):
    def setUp(self):
        self.m = {"W": [[1.0, 2.0], [3.0, 4.0]], "b": [0.5, 0.6], "mse": 0.001}

    def test_stable(self):
        self.assertEqual(st.policy_fingerprint(self.m), st.policy_fingerprint(dict(self.m)))

    def test_detects_change(self):
        m2 = {"W": [[1.0, 2.0], [3.0, 4.1]], "b": [0.5, 0.6], "mse": 0.001}
        self.assertNotEqual(st.policy_fingerprint(self.m), st.policy_fingerprint(m2))

    def test_ignores_meta_and_mse(self):
        m2 = dict(self.m)
        m2["meta"] = {"note": "随便写"}
        m2["mse"] = 0.9
        self.assertEqual(st.policy_fingerprint(self.m), st.policy_fingerprint(m2))


class BootDeltaTest(unittest.TestCase):
    def _rates(self, succ):
        return {1.0: {"success": succ, "collide": 0.0, "graze": 0.0, "steps": 50.0},
                2.0: {"success": succ, "collide": 0.0, "graze": 0.0, "steps": 60.0}}

    def test_identical_is_noise(self):
        w = st._weights([1.0, 2.0])
        d = st.boot_delta(self._rates(1.0), self._rates(1.0), w, "success", reps=300)
        self.assertEqual(d["delta"], 0.0)
        self.assertEqual(d["verdict"], "noise")

    def test_clear_gain_is_up(self):
        w = st._weights([1.0, 2.0])
        d = st.boot_delta(self._rates(0.5), self._rates(1.0), w, "success", reps=300)
        self.assertGreater(d["delta"], 0.4)
        self.assertEqual(d["verdict"], "up")

    def test_clear_loss_is_down(self):
        w = st._weights([1.0, 2.0])
        d = st.boot_delta(self._rates(1.0), self._rates(0.5), w, "success", reps=300)
        self.assertEqual(d["verdict"], "down")

    def test_steps_better_is_down(self):
        w = st._weights([1.0, 2.0])
        fast = {1.0: {"success": 1.0, "collide": 0.0, "graze": 0.0, "steps": 40.0},
                2.0: {"success": 1.0, "collide": 0.0, "graze": 0.0, "steps": 45.0}}
        d = st.boot_delta(self._rates(1.0), fast, w, "steps", reps=300)
        self.assertEqual(d["verdict"], "down")


class McNemarTest(unittest.TestCase):
    def _eps(self, flags, speed=1.0):
        return [{"speed": speed, "seed": 100 + i, "success": f, "collision": 0,
                 "timeout": 0} for i, f in enumerate(flags)]

    def test_identical(self):
        a = self._eps([True, True, False])
        r = st.mcnemar_exact(a, a)
        self.assertEqual(r["p"], 1.0)
        self.assertEqual(r["a_only"] + r["b_only"], 0)

    def test_all_flip_is_significant(self):
        a = self._eps([False] * 6)
        b = self._eps([True] * 6)
        r = st.mcnemar_exact(a, b)
        self.assertEqual(r["b_only"], 6)
        self.assertLess(r["p"], 0.05)

    def test_pairs_require_same_key(self):
        a = self._eps([True, True])
        b = self._eps([True, True], speed=2.0)
        r = st.mcnemar_exact(a, b)
        self.assertEqual(r["n_pairs"], 0)


class CompareRunTest(unittest.TestCase):
    def test_end_to_end_small(self):
        if not V39.exists():
            self.skipTest("缺 v3.9 权重")
        with tempfile.TemporaryDirectory() as td:
            arms = [{"name": "A", "path": str(V39)},
                    {"name": "老师", "teacher": True,
                     "best": {"margin": 0.10, "stage": 1.1, "topup": 1.0}}]
            grids = (("小网格", [1.0, 2.0], None),)
            r = st.compare_grids(td, n=4, arms=arms, grids=grids,
                                 train_weighted=False)
            self.assertEqual(len(r["grids"]), 1)
            pair = r["grids"][0]["pairs"][0]
            for k in ("success", "collide", "graze", "steps"):
                m = pair["metrics"][k]
                self.assertLessEqual(m["lo"], m["hi"])
                self.assertIn(m["verdict"], ("up", "down", "noise"))
            self.assertTrue((Path(td) / "compare.html").exists())
            self.assertTrue((Path(td) / "compare.json").exists())
            html = (Path(td) / "compare.html").read_text(encoding="utf-8")
            self.assertIn("区间跨 0", html)
            self.assertIn("McNemar", html)

    def test_duplicate_weights_flagged(self):
        if not (V39.exists() and V40.exists()):
            self.skipTest("缺权重")
        a = vla.load(V39)
        b = vla.load(V40)
        if st.policy_fingerprint(a) != st.policy_fingerprint(b):
            self.skipTest("两份权重本来就不同")
        with tempfile.TemporaryDirectory() as td:
            arms = [{"name": "x", "path": str(V39)}, {"name": "y", "path": str(V40)}]
            r = st.compare_grids(td, n=2, arms=arms,
                                 grids=(("小", [1.0], None),), train_weighted=False)
            self.assertTrue(r["integrity"])
            self.assertIn("版本号", r["integrity"][0]["msg"])


class DeliveredCompareTest(unittest.TestCase):
    def test_report_exists(self):
        d = ROOT / "output" / "compare"
        if not (d / "compare.json").exists():
            self.skipTest("尚未生成")
        r = json.loads((d / "compare.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(r["grids"]), 2)
        sat, bnd = r["grids"][0], r["grids"][1]
        self.assertGreater(sat["points"], bnd["points"])
        self.assertTrue(all(isinstance(g["pairs"], list) and g["pairs"] for g in (sat, bnd)))


if __name__ == "__main__":
    unittest.main()
