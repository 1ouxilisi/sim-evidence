"""参考 ADS 服务端：证明"在环"这条链路能通，也给客户一个照抄的模板。

它用 IDM 做纵向、转向恒 0——刻意做成"和内置控制器同一套算法"，
这样第一次在环跑出来的结果应该和内置版几乎一致。如果差异很大，
问题就出在链路上（时延、丢帧、时序），而不是算法。

真客户接进来时，只需要把 decide() 换成自己的规划控制即可，
协议部分一行都不用改。

跑法：
    python ads/demo_ads_server.py --port 9009

故障注入（验证条款会翻面，不是永远通过）：
    --fault intervention   6 s 起自报"发出介入请求"        → F.4.4 b) 应判不满足
    --fault mrc            6 s 起自报"执行最小风险策略"并刹停 → F.4.4 b) 应判不满足
    --fault brake_light    减速时制动灯报关闭               → 6.2 e) 应判不满足
    --fault no_status      不上报 status                    → F.4.4 b) 应判"判不了"
    --fault no_lights      只报 status 不报灯态              → 6.2 e) 应判"判不了"
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from typing import Any, Dict, Optional

PROTOCOL = "gb47025-sil/1"


class _Done(Exception):
    """单次会话正常结束（不是错误）。"""


def idm(v: float, v_des: float, gap: Optional[float], dv: float,
        a_max: float = 2.8, b: float = 3.0, t_gap: float = 1.4, s0: float = 2.0) -> float:
    if gap is None:
        return a_max * (1.0 - (v / max(v_des, 0.1)) ** 4)
    s_star = s0 + max(0.0, v * t_gap + v * dv / (2.0 * math.sqrt(a_max * b)))
    return a_max * (1.0 - (v / max(v_des, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)


def decide(step: Dict[str, Any], fault: str = "none", fault_at: float = 6.0) -> Dict[str, Any]:
    """把观测量变成控制量。客户替换的就是这一个函数。

    自报的 status / lights 是 F.4.4 b) 与 6.2 e) 的唯一证据来源，所以参考实现
    必须给出一份合规样例，否则客户照抄的就是一份判不了的客户端。
    """
    ego = step["ego"]
    v = float(ego["v"])
    v_des = float(ego["v_des"])
    tg = [t for t in step.get("targets", []) if abs(float(t["lat"])) < 1.8 and float(t["lon"]) > 0]
    lead = min(tg, key=lambda t: float(t["lon"])) if tg else None
    gap = None if lead is None else float(lead["lon"]) - float(lead["len"])
    dv = 0.0 if lead is None else v - float(lead["v"])
    a = idm(v, v_des, gap, dv)
    if not (a == a) or abs(a) > 20.0:  # NaN 或越界：链路会判非法，这里留痕
        print("[ads][BAD] seq=%s v=%.3f v_des=%.3f gap=%s dv=%.3f a=%.3f"
              % (step.get("seq"), v, v_des, gap, dv, a), flush=True)
    t = float(step.get("t") or 0.0)
    rep: Dict[str, Any] = {
        "type": "step", "seq": step["seq"], "accel": round(a, 4), "steer": 0.0,
        "status": {"intervention_request": False, "mrc_active": False},
        # 制动灯跟着自己的控制量走：a ≤ -1.0 就亮。白天常亮近光灯是参考实现的策略，
        # 条款不判这一项，但给出来，客户才知道这个字段该怎么填。
        "lights": {"left": False, "right": False, "brake": bool(a <= -1.0),
                   "head": True, "hazard": False},
    }
    if fault == "intervention" and t >= fault_at:
        rep["status"]["intervention_request"] = True
    elif fault == "mrc" and t >= fault_at:
        rep["status"]["mrc_active"] = True
        rep["accel"] = round(min(float(rep["accel"]), -4.0), 4)
        rep["lights"]["brake"] = True
    elif fault == "brake_light":
        rep["lights"]["brake"] = False
    elif fault == "no_status":
        rep.pop("status")
    elif fault == "no_lights":
        rep.pop("lights")
    return rep


def serve(host: str, port: int, verbose: bool = False,
          fault: str = "none", fault_at: float = 6.0) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[ads] 监听 {host}:{port}，等待仿真器接入", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.settimeout(None)
        buf = b""
        n = 0
        try:
            hello = {"type": "hello", "name": "demo-idm-ads", "version": "0.2.0",
                     "vendor": "sim-evidence", "protocol": PROTOCOL}
            conn.sendall((json.dumps(hello) + "\n").encode())
            print(f"[ads] 已连接 {addr}", flush=True)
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
                        print("[ads] 收到 bye，连接结束", flush=True)
                        raise _Done
                    if msg.get("type") == "init":
                        print(f"[ads] init: {json.dumps(msg.get('scenario'), ensure_ascii=False)[:160]}", flush=True)
                        continue
                    if msg.get("type") == "step":
                        n += 1
                        rep = decide(msg, fault=fault, fault_at=fault_at)
                        conn.sendall((json.dumps(rep) + "\n").encode())
                        if verbose and n % 20 == 0:
                            print(f"[ads] seq={msg['seq']} t={msg.get('t')} accel={rep['accel']}", flush=True)
        except _Done:
            pass
        except Exception as e:  # noqa: BLE001
            print(f"[ads] 连接异常：{e}", flush=True)
        finally:
            conn.close()
            print(f"[ads] 本次会话处理 {n} 帧", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9009)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--fault", default="none",
                    choices=["none", "intervention", "mrc", "brake_light", "no_status", "no_lights"])
    ap.add_argument("--fault-at", type=float, default=6.0)
    a = ap.parse_args()
    if a.fault != "none":
        print(f"[ads] 故障注入：{a.fault} @ t={a.fault_at} s", flush=True)
    serve(a.host, a.port, a.verbose, a.fault, a.fault_at)
