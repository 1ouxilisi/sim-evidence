"""客户 ADS 在环：链路本身必须自己是可信的。

这一组测试全部跑在本机回环上，不需要 CARLA。要证明的是四件事：
1. 正常一问一答能把控制量带出来，统计对得上；
2. 客户算不过来/超时，不能把整个试验炸掉，要降级并记账；
3. 客户发回非法值（NaN、越界、油门刹车同时踩），要判非法而不是当真；
4. 客户没自报身份，证据里必须体现"被测对象未识别"——否则报告没法证明
   测的是客户的东西还是工具自己。
"""
from __future__ import annotations

import json
import socket
import threading
import time

from sim_evidence.adapters.ads_link import AdsLink, build_step

HELLO = {"type": "hello", "name": "unit-ads", "version": "1.2.3",
         "vendor": "acme", "protocol": "gb47025-sil/1"}


class _Srv:
    """极简回环服务端：按脚本逐帧回复，用来构造各种异常。"""

    def __init__(self, handler, hello=None):
        self.handler = handler
        self.hello = dict(HELLO if hello is None else hello)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        conn, _ = self.sock.accept()
        buf = b""
        try:
            conn.sendall((json.dumps(self.hello) + "\n").encode())
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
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


def _step(seq=1):
    return build_step(
        seq, 0.05,
        {"x": 0.0, "y": 0.0, "yaw": 180.0, "v": 11.0, "a": 0.0},
        [{"id": "vt", "lon": 18.0, "lat": 0.0, "speed": 5.5, "length": 4.6}],
        {"a_max": 2.8}, 11.111,
    )


def test_handshake_and_step():
    srv = _Srv(lambda m: {"type": "step", "seq": m["seq"], "accel": -1.5, "steer": 0.0})
    link = AdsLink("127.0.0.1", srv.port, timeout=0.5)
    ident = link.connect({"id": "x"})
    assert ident["name"] == "unit-ads"
    out = link.ask(_step(7))
    assert abs(out["accel"] + 1.5) < 1e-6
    s = link.summary()
    assert s["ads_identified"] is True
    assert s["ads_frames"] == 1
    assert s["ads_timeout_frames"] == 0
    link.close()


def test_timeout_degrades_to_hold_last():
    """客户算不完的时候，先保持上一条有效指令，不能把车当成"前一帧没说过话"。"""
    srv = _Srv(lambda m: None)  # 永远不回
    link = AdsLink("127.0.0.1", srv.port, timeout=0.05, max_consecutive_timeout=99)
    link.connect()
    link._last_valid = {"accel": -2.0, "steer": 0.0}
    out = link.ask(_step())
    assert out["degraded"] == "hold_last"
    assert abs(out["accel"] + 2.0) < 1e-6
    assert link.summary()["ads_timeout_frames"] == 1
    link.close()


def test_consecutive_timeout_falls_back_to_safe_stop():
    """连续超时说明被测系统已经不在了，继续沿用旧指令是拿乘客做实验。"""
    srv = _Srv(lambda m: None)
    link = AdsLink("127.0.0.1", srv.port, timeout=0.02, max_consecutive_timeout=3)
    link.connect()
    outs = [link.ask(_step(i)) for i in range(3)]
    assert outs[-1]["degraded"] == "hold_safe_stop"
    assert outs[-1]["accel"] < -8.0
    link.close()


def test_invalid_values_are_rejected():
    """算崩了（NaN）、语义矛盾（油门刹车同踩）、缺字段都必须判非法。"""
    bad = [
        {"type": "step", "accel": float("nan")},
        {"type": "step", "steer": 5.0},
        {"type": "step", "throttle": 0.5, "brake": 0.5},
        {"type": "step"},
    ]
    srv = _Srv(lambda m: dict(bad[m["seq"] % len(bad)], seq=m["seq"]))
    link = AdsLink("127.0.0.1", srv.port, timeout=0.5, max_consecutive_timeout=99)
    link.connect()
    for i in range(len(bad)):
        out = link.ask(_step(i))
        assert out.get("degraded") == "hold_last", f"第 {i} 种非法值没有被拦下"
    assert link.summary()["ads_invalid_frames"] == len(bad)
    link.close()


def test_overrange_accel_is_clamped_not_dropped():
    """越界的加速度要夹取，不能丢弃。

    丢弃等于放弃这一帧的控制权：上一条若是加速，车会继续加速贴上去。
    实测 28 帧被丢后 gap 掉到 3.26 m，恢复瞬间急刹 17.46 m/s²。
    夹取的是"客户算得狠"，方向仍然是客户表达的。
    """
    srv = _Srv(lambda m: {"type": "step", "seq": m["seq"], "accel": -99.0, "steer": 0.0})
    link = AdsLink("127.0.0.1", srv.port, timeout=0.5, max_consecutive_timeout=99)
    link.connect()
    out = link.ask(_step(0))
    assert abs(out["accel"] - (-20.0)) < 1e-9
    assert out.get("degraded") is None
    s = link.summary()
    assert s["ads_clamped_frames"] == 1 and s["ads_invalid_frames"] == 0
    link.close()


def test_throttle_brake_form_accepted():
    srv = _Srv(lambda m: {"type": "step", "seq": m["seq"], "throttle": 0.4, "brake": 0.0, "steer": 0.1})
    link = AdsLink("127.0.0.1", srv.port, timeout=0.5)
    link.connect()
    out = link.ask(_step())
    assert out["throttle"] == 0.4 and out["steer"] == 0.1
    link.close()


def test_missing_identity_is_visible_in_evidence():
    """客户不报名字时，证据里必须是"未识别"，不能默认它叫个什么。"""
    srv = _Srv(lambda m: {"type": "step", "seq": m["seq"], "accel": 0.0}, hello={"type": "hello"})
    link = AdsLink("127.0.0.1", srv.port, timeout=0.5)
    link.connect()
    s = link.summary()
    assert s["ads_identified"] is False
    assert s["ads_name"] == ""
    link.close()


def test_disconnect_is_recorded():
    srv = _Srv(lambda m: None)
    link = AdsLink("127.0.0.1", srv.port, timeout=0.05)
    link.connect()
    link._sock.close()  # 模拟对端消失
    out = link.ask(_step())
    assert link.summary()["ads_disconnected"] is True
    assert out.get("degraded") in ("hold_last", "hold_safe_stop")


def test_build_step_hides_ground_truth_only_exposes_perception():
    """观测里只能有感知能拿到的东西：给了真值等于把答案递过去。"""
    st = _step()
    keys = set(st["ego"].keys())
    assert keys == {"x", "y", "yaw", "v", "a", "v_des"}
    assert set(st["targets"][0].keys()) == {"id", "lon", "lat", "v", "len"}


def test_build_step_drops_nan_targets():
    """NaN 观测量不能透传给客户 ADS。

    冷启动那十几帧里路网投影还没稳，纵向距离会算成 NaN。原样发出去，客户
    算法代进跟车公式就输出 accel=NaN，链路判非法并降级——实测首次会话前
    24 帧（1.2 s）全废在这里，而第 2、3 次会话一帧不废。观测本身不可用时
    这一帧就不该把这个目标交出去。
    """
    from sim_evidence.adapters.ads_link import build_step

    step = build_step(
        1, 0.05,
        {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 11.0, "a": 0.0},
        [
            {"id": "bad", "lon": float("nan"), "lat": 0.2, "speed": 5.0, "length": 4.6},
            {"id": "good", "lon": 18.0, "lat": 0.3, "speed": 5.0, "length": 4.6},
        ],
        {"a_max": 2.8}, 11.111,
    )
    assert [t["id"] for t in step["targets"]] == ["good"]
    import json
    json.dumps(step, allow_nan=False)  # 严格 JSON：出现 NaN/Infinity 会抛
