"""M16：判据口径。

阈值全是工程取值——标准没有规定 0.2 m 还是 0.5 m。那么“通过率 62.5%”这句话，
就必须能回答：其中多少是车的能力，多少是阈值恰好取在那里。

测试重点：口径换一档，判定要跟着变；而且必须变在**该变的那条规则**上。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sim_evidence import tolerance as tol
from sim_evidence.judge import judge, overall
from sim_evidence.scenario import load_library

ROOT = Path(__file__).resolve().parent.parent
LIB = load_library(ROOT / "scenarios")


def rec(case_id, **metrics):
    base = {"min_gap": 5.0, "ttc_min": 3.0, "max_decel": 3.0, "max_jerk": 8.0,
            "collision": False, "settled_speed": 0.0}
    base.update(metrics)
    return {"case_id": case_id, "scenario_id": "urban_cutin_dry", "metrics": base}


class ProfileTest(unittest.TestCase):
    def test_three_profiles_load_with_hash(self):
        ps = tol.list_profiles()
        names = {p["name"] for p in ps}
        self.assertTrue({"default", "strict", "relaxed"} <= names)
        for p in ps:
            self.assertEqual(8, len(p["sha8"]))
            self.assertIn("status", p)

    def test_profile_hash_tracks_values(self):
        a = tol.load_profile("default")
        b = tol.load_profile("strict")
        self.assertNotEqual(a["sha8"], b["sha8"])

    def test_every_threshold_has_source(self):
        for p in tol.list_profiles():
            self.assertTrue(p.get("source"))
            self.assertTrue(p.get("rationale"))


class RejudgeTest(unittest.TestCase):
    def _run(self, recs):
        d = Path(tempfile.mkdtemp())
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
        return d

    def test_threshold_change_flips_verdict(self):
        # 减速度 6.0：默认口径（6.5）过，严格口径（5.0）不过
        d = self._run([rec("c1", max_decel=6.0)])
        profs = [tol.load_profile("default"), tol.load_profile("strict")]
        rep = tol.rejudge(d, profs, {})
        self.assertEqual(1, rep["cases"])
        self.assertTrue(rep["rows"][0]["by_profile"]["default"]["passed"])
        self.assertFalse(rep["rows"][0]["by_profile"]["strict"]["passed"])
        self.assertTrue(rep["rows"][0]["decided_by_profile"])

    def test_clear_pass_is_not_flagged(self):
        d = self._run([rec("c1")])
        profs = [tol.load_profile(n) for n in ("default", "strict", "relaxed")]
        rep = tol.rejudge(d, profs, {})
        self.assertFalse(rep["rows"][0]["decided_by_profile"])
        self.assertEqual(1.0, rep["by_profile"]["strict"]["rate"])

    def test_marginal_effect_isolates_one_threshold(self):
        # 两条用例都刚好卡在减速度上，拧 min_gap 不应翻转任何一条
        d = self._run([rec("c1", max_decel=6.0), rec("c2", max_decel=6.2)])
        profs = [tol.load_profile("default")]
        rep = tol.rejudge(d, profs, {})
        self.assertEqual(0, rep["marginal"]["min_gap_m"]["紧"]["changed"])
        self.assertGreater(rep["marginal"]["max_decel_ms2"]["紧"]["changed"], 0)

    def test_closest_rule_points_at_the_failing_one(self):
        # 减速度贴线失败；净距宽松通过 → 贴线规则应是 R3，不是 R1
        d = self._run([rec("c1", max_decel=6.55, min_gap=40.0)])
        rep = tol.rejudge(d, [tol.load_profile("default")], {})
        self.assertEqual("R3_decel_limit", rep["rows"][0]["closest_rule"])

    def test_mrm_rule_only_for_mrm_scenarios(self):
        tags = {"urban_cutin_dry": ["cutin"]}
        d = self._run([rec("c1", settled_speed=5.0)])
        rep = tol.rejudge(d, [tol.load_profile("default")], tags)
        self.assertNotIn("R5_mrm_stop", rep["rows"][0]["margins"])
        tags["urban_cutin_dry"] = ["cutin", "mrm"]
        rep2 = tol.rejudge(d, [tol.load_profile("default")], tags)
        self.assertIn("R5_mrm_stop", rep2["rows"][0]["margins"])

    def test_offline_rejudge_matches_online_judge(self):
        """重判必须与流水线里的判定一致，否则“离线复算”就是另一套口径。"""
        d = self._run([rec("c1", max_decel=6.0, ttc_min=1.4)])
        rep = tol.rejudge(d, [tol.load_profile("default")], {})
        online = overall(judge(rec("c1", max_decel=6.0, ttc_min=1.4)["metrics"], [], tol.load_profile("default")["thresholds"]))
        self.assertEqual(online, rep["rows"][0]["by_profile"]["default"]["passed"])


class ReportTest(unittest.TestCase):
    def test_text_and_html(self):
        d = Path(tempfile.mkdtemp())
        rows = [rec(f"c{i}", max_decel=6.0 + i * 0.05) for i in range(4)]
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        profs = [tol.load_profile(n) for n in ("default", "strict", "relaxed")]
        rep = tol.rejudge(d, profs, {})
        txt = tol.render_text(rep)
        self.assertIn("口径跨度", txt)
        html = tol.render_html(rep)
        for token in ("判据口径", "单参数边际影响", "贴线用例", "离线重判"):
            self.assertIn(token, html)

    def test_unavailable_is_stated_not_faked(self):
        rep = {"available": False, "reason": "results.jsonl 为空"}
        self.assertIn("不可用", tol.render_text(rep))


if __name__ == "__main__":
    unittest.main()
