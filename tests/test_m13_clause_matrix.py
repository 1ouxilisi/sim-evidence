"""条款覆盖矩阵必须显示条款自己的结论，不能拿"整局过没过"顶替。

一局里 R1-R4 全过、车速超了 4 km/h：整局标记为"通过"，但 6.2 b) 实际不满足。
矩阵若只看整局，这条不合格就被藏起来了——而这正是标准条款存在的意义。
"""
from sim_evidence import report


def _html(clause_rows, passed=True):
    results = [{
        "case_id": "c1", "scenario_id": "gb47025_f4_case04", "status": "ok",
        "params": {}, "passed": passed, "metrics": {}, "verdicts": [],
        "frames_digest": None, "deterministic": True, "attempts": 1,
        "clause_rows": clause_rows,
    }]
    clauses = {"clauses": [{
        "id": "T47025-62-02", "title": "按路段规定速度行驶", "article": "6.2 b)",
        "status": "scene", "scenarios": ["gb47025_f4_case04"],
        "judge_ref": {"clause": "6.2", "item": "b)"},
    }]}
    manifest = {"created_at": "2026-12-05", "adapter": "carla",
                "scenario_class": {"gb47025_f4_case04": "standard"}}
    return report.build_html("rid", manifest, results,
                             {"suite": "t", "scenarios": 1}, clauses)


def test_matrix_shows_clause_failure_even_when_case_passes():
    html = _html([{"clause": "6.2", "item": "b)", "state": "fail", "evidence": "43.2 > 30"}])
    assert "不满足" in html


def test_matrix_shows_coverage_when_clause_passes():
    html = _html([{"clause": "6.2", "item": "b)", "state": "pass", "evidence": "20 < 30"}])
    assert "不满足" not in html


def test_matrix_says_unknown_when_no_data():
    html = _html([{"clause": "6.2", "item": "b)", "state": "not_evaluable", "evidence": "无"}])
    assert "判不了" in html


def test_clause_failure_becomes_failing_verdict():
    """条款不满足必须让整局不通过，并出现在逐条判定里。

    只放进第四节矩阵是不够的：封面"通过率 100%"和矩阵"6.2 b) 不满足"
    同时出现，评审只会记住矛盾那一处。
    """
    from sim_evidence import clausejudge as cj
    from sim_evidence import judge

    rows = [{"clause": "6.2", "item": "b)", "state": cj.FAIL,
             "evidence": "最高车速 40.6 km/h，路段限速 30 km/h"}]
    vs = cj.as_verdicts(rows)
    assert len(vs) == 1
    assert vs[0].rule == "S62b_speed_limit"
    assert vs[0].passed is False
    assert judge.overall(vs) is False


def test_passing_clause_adds_no_verdict():
    from sim_evidence import clausejudge as cj
    assert cj.as_verdicts([{"clause": "6.2", "item": "a)", "state": cj.PASS, "evidence": "-"}]) == []


def test_report_lists_judge_fields():
    """报告必须自曝"条款判定读了哪些字段"，并且把展示字段单列。

    这张表是 docs/78 消融实验的落地：只有 judge_fields 缺了才会判不了，
    show_fields 只进文字。读者据此才能判断"这份报告够判，但够不够别人复算"。
    """
    html = _html([])
    assert "条款判定到底读了哪些字段" in html
    assert "min_gap" in html
    assert "collision_at" in html          # 出现在"只进报告文字"那一列
    assert "够判不等于够验" in html
