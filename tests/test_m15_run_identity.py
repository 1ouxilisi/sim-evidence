"""run_id 必须能区分被测对象，且默认路径不能漂移。

背景是实测撞出来的：两组故障注入（一组自报介入请求、一组制动灯不亮）拿到同一个
run_id 42c8ead00dfbe97c，因为签名只记 adapter=carla，不记 ADS 是谁。
"同 id 同结论"这个引用前提当场失效。

修法只能是声明式：run_id 在跑之前就要定（用来建目录），跑完再补来不及。
所以给 --ads-id，非空才进哈希。默认路径必须与历史完全一致，否则已有证据全部对不上。
"""
from __future__ import annotations

from sim_evidence import evidence
from sim_evidence.report import _ads_block


def _cases():
    return [{"case_id": "gb47025_f4_case04", "scenario_id": "gb47025_f4_case04"}]


def test_ads_id_separates_run_ids():
    a = evidence.run_signature(_cases(), {"min_gap_m": 0.2}, "carla")
    b = evidence.run_signature(_cases(), {"min_gap_m": 0.2}, "carla", "vendorX/1.0")
    c = evidence.run_signature(_cases(), {"min_gap_m": 0.2}, "carla", "vendorY/1.0")
    ids = {evidence.sha256_obj(x) for x in (a, b, c)}
    assert len(ids) == 3, "不同被测对象必须得到不同 run_id"


def test_empty_ads_id_keeps_historical_signature():
    """不声明被测对象时，签名必须与加这个功能之前逐字节一致。"""
    cases = _cases()
    base = {
        "tool_version": evidence.VERSION,
        "code": evidence.code_fingerprint(),
        "adapter": "carla",
        "thresholds": {"min_gap_m": 0.2},
        "cases": cases,
    }
    for empty in ("", None, "   "):
        sig = evidence.run_signature(cases, {"min_gap_m": 0.2}, "carla", empty or "")
        assert evidence.sha256_obj(sig) == evidence.sha256_obj(base), empty


def test_ads_id_is_stripped():
    x = evidence.run_signature(_cases(), {}, "carla", "  acme/2.1  ")
    y = evidence.run_signature(_cases(), {}, "carla", "acme/2.1")
    assert evidence.sha256_obj(x) == evidence.sha256_obj(y)


def test_report_warns_when_unidentified_ads():
    rows = [{"metrics": {"ads_frames": 480, "ads_identified": True,
                         "ads_name": "demo-idm-ads", "ads_version": "0.2.0",
                         "ads_vendor": "sim-evidence"}}]
    html = _ads_block(rows, "五", {"ads_id": None})
    assert "run_id 不区分被测对象" in html
    assert "未声明" in html


def test_report_marks_declared_ads():
    rows = [{"metrics": {"ads_frames": 480, "ads_identified": True,
                         "ads_name": "acme-ads", "ads_version": "3.0"}}]
    html = _ads_block(rows, "五", {"ads_id": "acme-ads/3.0"})
    assert "run_id 不区分被测对象" not in html
    assert "acme-ads/3.0" in html


def test_report_silent_when_no_ads_at_all():
    """走内置 IDM 的跑法不该出现被测对象小节，也不该出现提示。"""
    assert _ads_block([{"metrics": {"min_gap": 8.0}}], "五", {}) == ""
