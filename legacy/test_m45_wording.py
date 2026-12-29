"""M45：报告措辞生成 + 措辞防火墙。"""
import json
import unittest
from pathlib import Path

from sim_evidence import wording as wd

ROOT = Path(__file__).resolve().parent


def zone(theta=0.005, third_status="failed", k3=77):
    return {"theta": theta, "arm": "学生策略", "knee": 2.1, "n_per_point": 300,
            "zones": [
                {"lo": 0.7, "hi": 2.1, "k": 1, "n": 4200, "pm": 0.238,
                 "ci_lo": 0.000012, "ci_hi": 0.001129, "status": "certified",
                 "need_n": None},
                {"lo": 2.1, "hi": 3.0, "k": 42, "n": 2700, "pm": 15.56,
                 "ci_lo": 0.011845, "ci_hi": 0.020065, "status": "failed",
                 "need_n": None},
                {"lo": 3.0, "hi": 3.6, "k": k3, "n": 2100, "pm": 36.67,
                 "ci_lo": 0.030169, "ci_hi": 0.044152, "status": third_status,
                 "need_n": 2879 if third_status == "pending" else None}],
            "theta_sens": []}


class LintTest(unittest.TestCase):
    def test_catches_zero_collision(self):
        hits = wd.lint("本轮实现零碰撞")
        self.assertEqual([h["term"] for h in hits], ["零碰撞"])

    def test_catches_multiple(self):
        hits = wd.lint("零碰撞、完全安全、保证安全")
        self.assertEqual(len(hits), 3)

    def test_clean_text_passes(self):
        self.assertEqual(wd.lint("撞率 95% 上界 0.11%，低于 θ=0.5%"), [])

    def test_every_rule_has_replacement(self):
        for f in wd.FORBIDDEN:
            self.assertTrue(f["replace"])
            self.assertTrue(f["why"])


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.r = wd.build(zone(), client="测试方")

    def test_prose_clean(self):
        self.assertEqual(wd.lint(self.r["prose"]), [])
        self.assertEqual(self.r["lint"], [])

    def test_prose_has_bounds(self):
        self.assertIn("0.11%", self.r["prose"])
        self.assertIn("1.18%", self.r["prose"])
        self.assertIn("不构成实车", self.r["prose"])

    def test_counts(self):
        self.assertEqual(self.r["counts"], {"total": 9000, "certified": 1,
                                            "failed": 2, "pending": 0})

    def test_sections_six(self):
        self.assertEqual(len(self.r["sections"]), 6)

    def test_failed_says_more_samples_useless(self):
        txt = " ".join(self.r["sections"][2]["paras"])
        self.assertIn("加大样本量", txt)

    def test_pending_wording(self):
        r = wd.build(zone(third_status="pending"), client="x")
        txt = " ".join(r["sections"][2]["paras"])
        self.assertIn("不足以判定", txt)
        self.assertIn("2,879", txt)
        self.assertEqual(wd.lint(r["prose"]), [])

    def test_all_certified_no_failed_sentence(self):
        z = zone()
        z["zones"] = [z["zones"][0]]
        r = wd.build(z)
        self.assertNotIn("不满足要求", r["prose"])
        self.assertIn("满足要求", r["prose"])

    def test_deterministic(self):
        a = wd.build(zone(), client="x")
        b = wd.build(zone(), client="x")
        self.assertEqual(a["prose"], b["prose"])

    def test_markdown(self):
        md = wd.render_markdown(self.r)
        self.assertIn("措辞自查：通过", md)
        self.assertEqual(md.count("| 速度段 m/s |"), 1)
        self.assertEqual(md.count("| 0.7～2.1 |"), 1)

    def test_html_no_duplicate_head(self):
        self.r["_zones"] = zone()["zones"]
        h = wd.render_html_report(self.r, "x")
        self.assertEqual(h.count("<th>速度段 m/s</th>"), 1)
        self.assertNotIn("None", h)
        self.assertIn("通过", h)


class RealDataTest(unittest.TestCase):
    def test_on_shipped_zone(self):
        p = ROOT / "output" / "zone" / "zone.json"
        if not p.exists():
            self.skipTest("无分区数据")
        z = json.loads(p.read_text(encoding="utf-8"))
        r = wd.build(z, client="示例")
        self.assertEqual(r["lint"], [])
        self.assertTrue(r["prose"].startswith("在 0.7"))


if __name__ == "__main__":
    unittest.main()
