"""M43：速度分区验收——哪一段能签字，哪一段已经不合格。"""
import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import rare as rr
from sim_evidence import zone as zn

ROOT = Path(__file__).resolve().parent


def curve(ks, n=300, start=0.7, step=0.1):
    out = []
    for i, k in enumerate(ks):
        v = round(start + step * i, 2)
        out.append({"speed": v, "n": n, "collide": k, "graze": 0,
                    "pm": 1000.0 * k / n, "hi": rr.claim_upper(k, n),
                    "rate": k / n})
    return out


class JudgeTest(unittest.TestCase):
    def test_zero_events_certified(self):
        j = zn.judge(0, 4200, 0.005)
        self.assertEqual(j["status"], "certified")
        self.assertLess(j["ci_hi"], 0.005)

    def test_high_rate_failed(self):
        j = zn.judge(119, 4800, 0.005)
        self.assertEqual(j["status"], "failed")
        self.assertGreater(j["ci_lo"], 0.005)

    def test_pending_gives_need(self):
        j = zn.judge(42, 2700, 0.02)
        self.assertEqual(j["status"], "pending")
        self.assertIsNotNone(j["need_n"])
        self.assertGreater(j["need_n"], 2700)

    def test_need_actually_reaches_theta(self):
        j = zn.judge(42, 2700, 0.02)
        n2 = j["need_n"]
        k2 = int(round(42 * n2 / 2700))
        self.assertLessEqual(rr.claim_upper(k2, n2), 0.02)


class NeedNTest(unittest.TestCase):
    def test_zero_events_matches_rule(self):
        n = zn.need_n_exact(0, 300, 0.002)
        self.assertLessEqual(rr.claim_upper(0, n), 0.002)

    def test_impossible_when_rate_above_theta(self):
        self.assertIsNone(zn.need_n_exact(300, 1000, 0.005))

    def test_monotone_shrinks_with_theta(self):
        a = zn.need_n_exact(42, 2700, 0.02)
        b = zn.need_n_exact(42, 2700, 0.03)
        self.assertGreater(a, b)


class SplitTest(unittest.TestCase):
    def test_no_double_count(self):
        c = curve([0] * 14 + [2, 5, 4, 6, 5, 2, 4, 7, 7, 12] + [11, 12, 10, 9, 12, 11])
        zs = zn.zones(c, 2.1, 0.005)
        self.assertEqual(sum(z["n"] for z in zs), 30 * 300)
        self.assertEqual(sum(z["k"] for z in zs), sum(p["collide"] for p in c))

    def test_boundaries_contiguous(self):
        c = curve([0] * 14 + [2] * 10 + [9] * 6)
        zs = zn.zones(c, 2.1, 0.005)
        for a, b in zip(zs, zs[1:]):
            self.assertAlmostEqual(a["hi"], b["lo"], places=6)

    def test_no_knee_single_zone(self):
        zs = zn.zones(curve([0] * 30), None, 0.005)
        self.assertEqual(len(zs), 1)


class BuildTest(unittest.TestCase):
    def test_build_from_knee_json(self):
        c = curve([0] * 14 + [2, 5, 4, 6, 5, 2, 4, 7, 7, 12] + [11, 12, 10, 9, 12, 11])
        knee = {"n_per_point": 300,
                "arms": [{"name": "t", "curve": c,
                          "knee": {"speed": 2.1, "pm": 15.0, "n": 2700,
                                   "collide": 42, "lo": 0.01, "base_hi": 0.001,
                                   "margin": 10.0},
                          "base": {"upto": 2.0, "collide": 0, "n": 4200, "pm": 0,
                                   "hi": 0.001},
                          "plateau": None}]}
        with tempfile.TemporaryDirectory() as td:
            kp = Path(td) / "knee.json"
            kp.write_text(json.dumps(knee), encoding="utf-8")
            r = zn.build(td, theta=0.005, knee_path=kp)
            self.assertEqual(r["theta"], 0.005)
            self.assertEqual(len(r["zones"]), 3)
            self.assertEqual(r["verdict"]["state"], "fail")
            h = (Path(td) / "zone.html").read_text(encoding="utf-8")
            self.assertIn("能签字", h)
            self.assertIn("θ", h)


class DeliveredZoneTest(unittest.TestCase):
    def test_report_exists(self):
        p = ROOT / "output" / "zone" / "zone.json"
        if not p.exists():
            self.skipTest("尚未生成")
        r = json.loads(p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(r["zones"]), 2)
        for z in r["zones"]:
            self.assertIn(z["status"], ("certified", "pending", "failed"))


if __name__ == "__main__":
    unittest.main()
