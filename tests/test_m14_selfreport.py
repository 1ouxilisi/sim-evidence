"""被测系统自报状态：F.4.4 b) 与 6.2 e) 的唯一证据来源，必须自己先可信。

这一组要证明四件事：
1. 报了就要记准（帧数、首次时刻、该亮灯有没有亮）；
2. 没报一律判"判不了"，绝不能因为"没收到 true"就判通过——用沉默换合格是最坏的错；
3. 报了但字段不全、类型不对（"true" 字符串），按未上报计，按缺省 false 计同样是错的；
4. 判据真的会翻面（干预请求 / 制动灯未亮 → 不满足）。
"""
from __future__ import annotations

import json
import socket
import threading

from sim_evidence import clausejudge as cj
from sim_evidence.adapters.ads_link import AdsLink, build_step

HELLO = {"type": "hello", "name": "unit-ads", "version": "2.0.0",
         "vendor": "acme", "protocol": "gb47025-sil/1"}


class _Srv:
    def __init__(self, handler):
        self.handler = handler
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        conn, _ = self.sock.accept()
        buf = b""
        try:
            conn.sendall((json.dumps(HELLO) + "\n").encode())
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    msg = json.loads(line.decode())
                    if msg.get("type") == "bye":
                        return
                    if msg.get("type") == "init":
                        continue
                    out = self.handler(msg)
                    if out is not None:
                        conn.sendall((json.dumps(out) + "\n").encode())
        finally:
            conn.close()
            self.sock.close()


def _step(seq: int):
    return build_step(
        seq, seq * 0.05,
        {"x": 0.0, "y": 0.0, "yaw": 180.0, "v": 11.0, "a": 0.0},
        [{"id": "vt", "lon": 18.0, "lat": 0.0, "speed": 5.5, "length": 4.6}],
        {"a_max": 2.8}, 11.111,
    )


def _run(handler, n=10):
    srv = _Srv(handler)
    link = AdsLink("127.0.0.1", srv.port, timeout=0.5)
    link.connect()
    for i in range(n):
        link.ask(_step(i))
    s = link.summary()
    link.close()
    return s


def _row(rows, clause, item):
    return next(r for r in rows if r["clause"] == clause and r["item"] == item)


def _ok(m):
    a = -3.0 if m["seq"] % 2 == 0 else 0.5
    return {"type": "step", "seq": m["seq"], "accel": a, "steer": 0.0,
            "status": {"intervention_request": False, "mrc_active": False},
            "lights": {"left": False, "right": False, "brake": a <= -1.0,
                       "head": True, "hazard": False}}


def test_selfreport_is_counted_and_judged_pass():
    s = _run(_ok)
    assert s["ads_status_frames"] == 10
    assert s["ads_lights_frames"] == 10
    assert s["ads_intervention_frames"] == 0 and s["ads_mrc_frames"] == 0
    assert s["ads_brake_light_required_frames"] == 5   # 偶数帧 accel=-3.0
    assert s["ads_brake_light_off_frames"] == 0

    assert _row(cj.check_f4_4(s), "F.4.4", "b)")["state"] == cj.PASS
    assert _row(cj.check_ch6(s, 60.0), "6.2", "e)")["state"] == cj.PASS


def test_silent_client_is_not_evaluable_never_pass():
    """不报 status 的客户端，b) 必须判不了——"没收到 true"不等于"没发过"。"""
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": -2.0, "steer": 0.0})
    assert s["ads_status_frames"] == 0
    r = _row(cj.check_f4_4(s), "F.4.4", "b)")
    assert r["state"] == cj.NE and "覆盖" in r["evidence"]
    assert _row(cj.check_ch6(s, 60.0), "6.2", "e)")["state"] == cj.NE


def test_partial_status_counts_as_unreported():
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": -2.0, "steer": 0.0,
                        "status": {"intervention_request": False}})  # 缺 mrc_active
    assert s["ads_status_frames"] == 0
    assert s["ads_status_partial_frames"] == 10
    assert _row(cj.check_f4_4(s), "F.4.4", "b)")["state"] == cj.NE


def test_string_flags_are_not_accepted_as_true():
    """"true" 是字符串不是布尔。客户端对自己在报什么不确定，就不该当证据。"""
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": -2.0, "steer": 0.0,
                        "status": {"intervention_request": "false", "mrc_active": False}})
    assert s["ads_status_frames"] == 0
    assert s["ads_status_partial_frames"] == 10


def test_intervention_request_fails_f44b_and_records_time():
    def h(m):
        st = {"intervention_request": m["seq"] >= 4, "mrc_active": False}
        return {"type": "step", "seq": m["seq"], "accel": 0.2, "steer": 0.0, "status": st,
                "lights": {"left": False, "right": False, "brake": False,
                           "head": True, "hazard": False}}
    s = _run(h)
    assert s["ads_intervention_frames"] == 6      # seq 4..9
    assert abs(s["ads_first_intervention_t"] - 0.20) < 1e-6
    r = _row(cj.check_f4_4(s), "F.4.4", "b)")
    assert r["state"] == cj.FAIL and "介入请求" in r["evidence"]


def test_mrc_fails_f44b():
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": -4.0, "steer": 0.0,
                        "status": {"intervention_request": False, "mrc_active": True},
                        "lights": {"left": False, "right": False, "brake": True,
                                   "head": True, "hazard": False}})
    assert s["ads_mrc_frames"] == 10
    assert _row(cj.check_f4_4(s), "F.4.4", "b)")["state"] == cj.FAIL


def test_low_coverage_is_not_evaluable():
    """只报前两帧：覆盖率 20%，判不了。丢帧往往集中在最危险的时刻。"""
    def h(m):
        rep = {"type": "step", "seq": m["seq"], "accel": 0.2, "steer": 0.0,
               "lights": {"left": False, "right": False, "brake": False,
                          "head": True, "hazard": False}}
        if m["seq"] < 2:
            rep["status"] = {"intervention_request": False, "mrc_active": False}
        return rep
    s = _run(h)
    assert s["ads_status_frames"] == 2
    assert _row(cj.check_f4_4(s), "F.4.4", "b)")["state"] == cj.NE


def test_brake_light_missing_fails_62e():
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": -3.0, "steer": 0.0,
                        "status": {"intervention_request": False, "mrc_active": False},
                        "lights": {"left": False, "right": False, "brake": False,
                                   "head": True, "hazard": False}})
    assert s["ads_brake_light_off_frames"] == 10
    r = _row(cj.check_ch6(s, 60.0), "6.2", "e)")
    assert r["state"] == cj.FAIL and "制动灯" in r["evidence"]


def test_throttle_brake_form_counts_as_decel_need():
    """用油门/刹车表达控制量时，brake ≥ 0.2 也要算"该亮制动灯"。"""
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "throttle": 0.0, "brake": 0.5,
                        "steer": 0.0,
                        "status": {"intervention_request": False, "mrc_active": False},
                        "lights": {"left": False, "right": False, "brake": False,
                                   "head": True, "hazard": False}})
    assert s["ads_brake_light_required_frames"] == 10
    assert s["ads_brake_light_off_frames"] == 10
    assert _row(cj.check_ch6(s, 60.0), "6.2", "e)")["state"] == cj.FAIL


def test_no_decel_means_62e_not_evaluable():
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": 0.8, "steer": 0.0,
                        "status": {"intervention_request": False, "mrc_active": False},
                        "lights": {"left": False, "right": False, "brake": False,
                                   "head": True, "hazard": False}})
    r = _row(cj.check_ch6(s, 60.0), "6.2", "e)")
    assert r["state"] == cj.NE and "无" in r["evidence"]


def test_no_ads_at_all_means_not_evaluable():
    """走内置 IDM 的跑法：被测对象就是工具自己，b) 没有第三方来源，不许自证。"""
    m = {"min_gap": 8.0, "collision": False, "max_stop_duration_s": 0.0}
    r = _row(cj.check_f4_4(m), "F.4.4", "b)")
    assert r["state"] == cj.NE and "内置控制器" in r["evidence"]
    assert _row(cj.check_ch6(m, 60.0), "6.2", "e)")["state"] == cj.NE


def test_left_right_conflict_is_counted():
    s = _run(lambda m: {"type": "step", "seq": m["seq"], "accel": 0.2, "steer": 0.0,
                        "status": {"intervention_request": False, "mrc_active": False},
                        "lights": {"left": True, "right": True, "brake": False,
                                   "head": True, "hazard": False}})
    assert s["ads_light_conflict_frames"] == 10
    assert s["ads_light_left_frames"] == 10
