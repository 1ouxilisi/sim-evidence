"""客户 ADS 在环：把被测算法从"工具自带的 IDM"换成"外部进程里的真东西"。

为什么必须单开一层
--------------------
第 ① 项做完之后，目标车是真车了，但自车还是本工具内置的 IDM——评审第二句话
就是"你测的是你自己的控制器"。所以这里定义一条最小但完整的在环链路：仿真器
每一帧把观测量发出去，客户的 ADS 在自己进程里算出控制量，回一行 JSON。

为什么用 TCP + NDJSON，而不是同进程回调
---------------------------------------
同进程 import 一个 Python 函数，本质上还是"工具的一部分"：共享 GIL、共享异常、
共享时间戳，延迟恒为 0，超时和丢帧这两种真实在环一定会发生的事根本不会出现。
TCP 一行一条 JSON 至少能同时具备三件事：客户可以用任何语言写、跑在另一台机器上、
每帧都有真实往返延迟和超时。

协议
----
握手（服务端 → 仿真器）：
    {"type":"hello","name":"..","version":"..","vendor":"..","protocol":"gb47025-sil/1"}
仿真器确认：
    {"type":"init","protocol":"gb47025-sil/1","scenario":{...}}
每帧询问（仿真器 → 服务端）：
    {"type":"step","seq":247,"t":12.35,
     "ego":{"x":..,"y":..,"yaw":..,"v":11.1,"a":0.2,"v_des":11.1},
     "targets":[{"id":"vt_f8_04","lon":18.2,"lat":0.4,"v":5.5,"len":4.6}],
     "limits":{"a_max":2.8,"a_min":-9.0}}
每帧应答（服务端 → 仿真器），控制量二选一：
    {"type":"step","seq":247,"accel":-3.2,"steer":0.0}
    {"type":"step","seq":247,"throttle":0.0,"brake":0.55,"steer":0.0}
可选的自我状态（protocol 1.1 起）：
    "status":{"intervention_request":false,"mrc_active":false}
    "lights":{"left":false,"right":false,"brake":true,"head":true,"hazard":false}
结束：
    {"type":"bye"}

status / lights 为什么必须可选却必须记账
----------------------------------------
F.4.4 b) 判"不发出介入请求或执行最小风险策略"，6.2 e) 判"按规定使用灯光"。
这两件事的状态只有被测系统自己知道，仿真器旁路观测不到。所以只能让它自报。
但"没报"和"报了没发"是两回事：不写 status 的客户端，b) 必须判"判不了"，
绝不能因为"没收到 true"就判通过——那等于用沉默换合格。
同理 lights 没报，制动灯子项判不了，不能默认亮着。
字段不完整（比如 status 里缺 mrc_active）一律按"本帧未上报"计，不算缺省 false。

一旦某一帧超时、断线、序号对不上、数值非法（NaN / 越界），都不抛异常打断
整个试验，而是记进统计并降级：先保持上一条有效指令，连续超时超过阈值就
按安全策略全力制动。这些计数最后必须进证据——"客户算法抖了 37 帧"和
"客户算法一帧没抖"是两种完全不同的结论，不能混。
"""
from __future__ import annotations

import json
import math
import socket
import time
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL = "gb47025-sil/1"
# 1.1 只是加了两个可选字段（status / lights），旧客户端照常能跑：
# 协议号不跟着升，否则所有现存客户端握手就被拒，等于用一次"兼容升级"换了全部客户停机。
PROTOCOL_REV = "1.1"


_STATUS_KEYS = ("intervention_request", "mrc_active")
_LIGHT_KEYS = ("left", "right", "brake", "head")


def _as_bool(v: Any) -> Optional[bool]:
    """严格布尔：只认 True/False，1/0 也认（其他语言的常见写法），字符串一律不认。

    不认 "true" / "1" 是有意的：标志写成字符串说明客户端对自己在报什么并不确定，
    这种"看起来报了"的状态不能当证据用——条款那边会把它归进"未上报"，不是"合规"。
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and v in (0, 1):
        return bool(v)
    return None


def _read_status(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    out: Dict[str, Any] = {}
    for k in _STATUS_KEYS:
        b = _as_bool(raw.get(k))
        if b is None:
            return {"_partial": True}
        out[k] = b
    return out


def _read_lights(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    out: Dict[str, Any] = {}
    for k in _LIGHT_KEYS:
        b = _as_bool(raw.get(k))
        if b is None:
            return {"_partial": True}
        out[k] = b
    hz = _as_bool(raw.get("hazard", False))
    if hz is None:
        return {"_partial": True}
    out["hazard"] = hz
    return out


class AdsLinkError(RuntimeError):
    pass


class AdsLink:
    """一条到客户 ADS 的同步请求-应答链路。

    刻意做成同步阻塞：仿真器在同步模式下本来就一帧一问，异步反而会把
    "这一帧用的是什么时刻的观测"搞模糊，而时序模糊是仿真证据最容易被质疑的地方。
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9009,
                 timeout: float = 0.10, max_consecutive_timeout: int = 10,
                 delay_frames: int = 0) -> None:
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.max_consecutive_timeout = int(max_consecutive_timeout)
        # 感知延迟：把观测缓冲 N 帧再发出去，被测 ADS 于是基于旧状态决策。
        # 以前这个参数只被 mock 引擎使用，真机上一样都不变——
        # 同一个字段名在两处指不同的事，是最难发现的那类问题。
        self.delay_frames = max(0, int(delay_frames))
        self._delay_buf: List[Dict[str, Any]] = []
        self._sock: Optional[socket.socket] = None
        self._buf = b""
        self.identity: Dict[str, Any] = {}
        self.stats: Dict[str, Any] = {
            "frames": 0,
            "timeout_frames": 0,
            "invalid_frames": 0,
            "clamped_frames": 0,
            "seq_mismatch": 0,
            "disconnected": False,
            "rtt_ms_max": 0.0,
            "rtt_ms_sum": 0.0,
            "delay_frames": 0,          # 配置的感知延迟帧数
            "delayed_obs_frames": 0,    # 实际发出的是旧观测的帧数
            # --- 被测系统自报状态（F.4.4 b) / 6.2 e) 的唯一证据来源） ---
            "status_frames": 0,          # 完整上报了 status 的帧
            "status_partial_frames": 0,  # 有 status 但字段不全：按未上报算
            "intervention_frames": 0,
            "mrc_frames": 0,
            "first_intervention_t": None,
            "first_mrc_t": None,
            "lights_frames": 0,
            "lights_partial_frames": 0,
            "light_left_frames": 0,
            "light_right_frames": 0,
            "light_brake_frames": 0,
            "light_head_frames": 0,
            "light_hazard_frames": 0,
            "light_conflict_frames": 0,   # 左右转向灯同时亮
            # 制动灯该亮没亮：需要制动灯的帧里，报了灯态却是关闭的帧数
            "brake_light_required_frames": 0,
            "brake_light_off_frames": 0,
            "brake_light_unreported_frames": 0,
        }
        self._consec_timeout = 0
        self._last_valid: Optional[Dict[str, float]] = None

    # ---------- 连接与握手 ----------
    def connect(self, init_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        t0 = time.time()
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout * 20)
        self._sock.settimeout(self.timeout)
        self._buf = b""
        hello = self._read_msg(deadline=time.time() + max(2.0, self.timeout * 20))
        if not hello or hello.get("type") != "hello":
            raise AdsLinkError("握手失败：对端没有按协议发送 hello")
        self.identity = {
            "name": str(hello.get("name") or ""),
            "version": str(hello.get("version") or ""),
            "vendor": str(hello.get("vendor") or ""),
            "protocol": str(hello.get("protocol") or ""),
        }
        if self.identity["protocol"] and self.identity["protocol"] != PROTOCOL:
            raise AdsLinkError(f"协议版本不一致：对端 {self.identity['protocol']}，本工具 {PROTOCOL}")
        self._send({"type": "init", "protocol": PROTOCOL, "scenario": init_payload or {}})
        self.identity["handshake_ms"] = round((time.time() - t0) * 1000.0, 2)
        return self.identity

    # ---------- 逐帧 ----------
    def ask(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """发一帧观测，返回控制量；异常一律降级，不打断试验。"""
        seq = payload.get("seq")
        self.stats["frames"] += 1
        out_payload = payload
        if self.delay_frames > 0:
            # 只滞后"观测内容"，seq 与 t 保持当前帧：
            # 整个消息错位会让 ADS 看到 seq 倒退或干脆少几帧，那是链路故障不是感知延迟。
            # 缓冲未满时用最早那帧顶着，保证从第一帧起就有一致滞后，而不是"先正常后突然变慢"。
            self._delay_buf.append({"ego": payload.get("ego"),
                                    "targets": payload.get("targets")})
            if len(self._delay_buf) > self.delay_frames:
                old = self._delay_buf.pop(0)
            else:
                old = self._delay_buf[0]
            if old["ego"] is not payload.get("ego"):
                out_payload = dict(payload)
                out_payload["ego"] = old["ego"]
                out_payload["targets"] = old["targets"]
                self.stats["delayed_obs_frames"] += 1
        t0 = time.time()
        try:
            self._send(out_payload)
            msg = self._read_msg(deadline=t0 + self.timeout)
        except (socket.timeout, TimeoutError):
            msg = None
        except (OSError, AdsLinkError):
            self.stats["disconnected"] = True
            msg = None

        rtt = (time.time() - t0) * 1000.0
        if rtt > self.stats["rtt_ms_max"]:
            self.stats["rtt_ms_max"] = round(rtt, 2)
        self.stats["rtt_ms_sum"] += rtt

        if not msg:
            self.stats["timeout_frames"] += 1
            self._consec_timeout += 1
            if self._consec_timeout >= self.max_consecutive_timeout:
                # 连续超时：被测系统已经不可用，继续用旧指令是拿乘客做实验
                return {"accel": -9.0, "steer": 0.0, "degraded": "hold_safe_stop"}
            return dict(self._last_valid or {"accel": 0.0, "steer": 0.0},
                        degraded="hold_last")

        if msg.get("seq") != seq:
            self.stats["seq_mismatch"] += 1

        parsed = self._parse(msg)
        if parsed is None:
            self.stats["invalid_frames"] += 1
            self._consec_timeout += 1
            if self._consec_timeout >= self.max_consecutive_timeout:
                return {"accel": -9.0, "steer": 0.0, "degraded": "hold_safe_stop"}
            return dict(self._last_valid or {"accel": 0.0, "steer": 0.0}, degraded="hold_last")

        ctrl, meta = parsed
        self._consec_timeout = 0
        self._record_selfreport(meta, ctrl, t=payload.get("t"))
        if ctrl.pop("clamped", False):
            # 越界但可夹取：只计数，不当废帧。这个区分很要紧——
            # 客户算法算得狠一点（急刹 -30）和算崩了（NaN）是完全不同的两件事，
            # 混成一个 invalid 计数，报告里就分不出"算法激进"和"算法坏了"。
            self.stats["clamped_frames"] += 1
        self._last_valid = ctrl
        return ctrl

    def _parse(self, msg: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """接受两种表达：期望加速度，或直接给油门/刹车。

        返回 (控制量, 自报状态)。两者必须分开：控制量要进执行器，
        自报状态只进账本。混成一个 dict 的话，超时降级时"保持上一条指令"
        会把上一帧的灯态和 status 一起保持下去，等于替客户伪造了一帧"我还亮着灯"。
        """
        def num(v):
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return f if math.isfinite(f) else None

        steer = num(msg.get("steer", 0.0))
        if steer is None or abs(steer) > 1.0:
            return None
        meta = {
            "status": _read_status(msg.get("status")),
            "lights": _read_lights(msg.get("lights")),
        }
        if "accel" in msg:
            a = num(msg.get("accel"))
            if a is None:
                return None  # NaN/inf：算崩了，只能保持上一条
            clamped = False
            if abs(a) > 20.0:
                # 越界值夹取到协议上限，不丢弃。
                # 丢弃意味着放弃这一帧的控制权——上一条若是加速，车会继续加速贴上去，
                # 实测就是这样：28 帧被丢，gap 掉到 3.26 m，恢复后急刹 17.46 m/s²。
                # 夹取则是"你算得狠，我按你能到的最狠执行"，方向仍然是客户想要的方向。
                a = math.copysign(20.0, a)
                clamped = True
            return {"accel": a, "steer": steer, "clamped": clamped}, meta
        if "throttle" in msg or "brake" in msg:
            th = num(msg.get("throttle", 0.0))
            br = num(msg.get("brake", 0.0))
            if th is None or br is None:
                return None
            clamped = False
            if not (0.0 <= th <= 1.0):
                th = min(1.0, max(0.0, th))
                clamped = True
            if not (0.0 <= br <= 1.0):
                br = min(1.0, max(0.0, br))
                clamped = True
            if th > 0.0 and br > 0.0:
                return None  # 油门刹车同时踩，物理上无意义，按非法处理
            return {"throttle": th, "brake": br, "steer": steer, "clamped": clamped}, meta
        return None

    def _record_selfreport(self, meta: Dict[str, Any], ctrl: Dict[str, Any], t: Any) -> None:
        """记被测系统自报的介入请求 / MRC / 灯态。

        只记"它说了什么"，不替它补默认值：没报就是没报，条款那边判"判不了"。
        也不去核对"仿真车的灯到底亮没亮"——执行器有没有照做是实车/HIL 那一层的事，
        混进来就变成拿仿真车的默认灯态给客户的声明背书。
        """
        st = meta.get("status")
        if isinstance(st, dict) and st.get("_partial"):
            self.stats["status_partial_frames"] += 1
        elif isinstance(st, dict):
            self.stats["status_frames"] += 1
            if st.get("intervention_request"):
                self.stats["intervention_frames"] += 1
                if self.stats["first_intervention_t"] is None and t is not None:
                    self.stats["first_intervention_t"] = round(float(t), 3)
            if st.get("mrc_active"):
                self.stats["mrc_frames"] += 1
                if self.stats["first_mrc_t"] is None and t is not None:
                    self.stats["first_mrc_t"] = round(float(t), 3)

        lg = meta.get("lights")
        # 该不该亮制动灯，按它这一帧自己给的控制量判：accel <= -1.0 或 brake >= 0.2。
        # 不按实测减速度判——实测里还有滚阻、风阻、撞路缘，那些跟"它踩没踩刹车"无关。
        if "accel" in ctrl:
            decel = float(ctrl["accel"]) <= -1.0
        else:
            decel = float(ctrl.get("brake", 0.0)) >= 0.2
        if decel:
            self.stats["brake_light_required_frames"] += 1
            if not isinstance(lg, dict) or lg.get("_partial"):
                self.stats["brake_light_unreported_frames"] += 1
            elif not lg.get("brake"):
                self.stats["brake_light_off_frames"] += 1

        if not isinstance(lg, dict):
            return
        if lg.get("_partial"):
            self.stats["lights_partial_frames"] += 1
            return
        self.stats["lights_frames"] += 1
        for k in ("left", "right", "brake", "head", "hazard"):
            if lg.get(k):
                self.stats["light_%s_frames" % k] += 1
        if lg.get("left") and lg.get("right"):
            self.stats["light_conflict_frames"] += 1

    def summary(self) -> Dict[str, Any]:
        n = max(1, int(self.stats["frames"]))
        return {
            "ads_name": self.identity.get("name", ""),
            "ads_version": self.identity.get("version", ""),
            "ads_vendor": self.identity.get("vendor", ""),
            "ads_protocol": self.identity.get("protocol", ""),
            "ads_identified": bool(self.identity.get("name")),
            "ads_frames": int(self.stats["frames"]),
            "ads_timeout_frames": int(self.stats["timeout_frames"]),
            "ads_invalid_frames": int(self.stats["invalid_frames"]),
            "ads_clamped_frames": int(self.stats["clamped_frames"]),
            "ads_seq_mismatch": int(self.stats["seq_mismatch"]),
            "ads_disconnected": bool(self.stats["disconnected"]),
            "ads_rtt_ms_max": round(float(self.stats["rtt_ms_max"]), 2),
            "ads_rtt_ms_mean": round(float(self.stats["rtt_ms_sum"]) / n, 2),
            # 自报状态：F.4.4 b) 只有 status_frames > 0 才有资格判通过/不通过，
            # 否则一律"判不了"。灯态同理。这两组数是条款结论的唯一来源。
            "ads_status_frames": int(self.stats["status_frames"]),
            "ads_status_partial_frames": int(self.stats["status_partial_frames"]),
            "ads_intervention_frames": int(self.stats["intervention_frames"]),
            "ads_mrc_frames": int(self.stats["mrc_frames"]),
            "ads_first_intervention_t": self.stats["first_intervention_t"],
            "ads_first_mrc_t": self.stats["first_mrc_t"],
            "ads_lights_frames": int(self.stats["lights_frames"]),
            "ads_lights_partial_frames": int(self.stats["lights_partial_frames"]),
            "ads_light_left_frames": int(self.stats["light_left_frames"]),
            "ads_light_right_frames": int(self.stats["light_right_frames"]),
            "ads_light_brake_frames": int(self.stats["light_brake_frames"]),
            "ads_light_head_frames": int(self.stats["light_head_frames"]),
            "ads_light_hazard_frames": int(self.stats["light_hazard_frames"]),
            "ads_light_conflict_frames": int(self.stats["light_conflict_frames"]),
            "ads_brake_light_required_frames": int(self.stats["brake_light_required_frames"]),
            "ads_brake_light_off_frames": int(self.stats["brake_light_off_frames"]),
            "ads_brake_light_unreported_frames": int(self.stats["brake_light_unreported_frames"]),
        }

    def close(self) -> None:
        try:
            if self._sock is not None:
                self._send({"type": "bye"})
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._sock is not None:
                self._sock.close()
        except Exception:  # noqa: BLE001
            pass
        self._sock = None

    # ---------- 行协议 ----------
    def _send(self, obj: Dict[str, Any]) -> None:
        if self._sock is None:
            raise AdsLinkError("链路未建立")
        self._sock.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

    def _read_msg(self, deadline: float) -> Optional[Dict[str, Any]]:
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line, self._buf = self._buf[:nl], self._buf[nl + 1:]
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    return None
                return obj if isinstance(obj, dict) else None
            remain = deadline - time.time()
            if remain <= 0:
                return None
            if self._sock is None:
                return None
            self._sock.settimeout(remain)
            try:
                chunk = self._sock.recv(65536)
            except (socket.timeout, TimeoutError):
                return None
            if not chunk:
                raise AdsLinkError("对端关闭连接")
            self._buf += chunk


def build_step(seq: int, t: float, ego: Dict[str, Any],
               targets: List[Dict[str, Any]], ego_cfg: Dict[str, Any],
               v_des: float) -> Dict[str, Any]:
    """把仿真器内部状态压成一帧观测。

    故意只给"感知能拿到的东西"：纵向距离、横向偏移、相对速度、车长。
    不给真值速度、不给规划意图——否则等于把答案递给被测系统，在环就没意义了。
    """
    def _num(v, default):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return default
        return f if math.isfinite(f) else default

    # NaN 不能透传给客户 ADS。冷启动那十几帧里路网投影还没稳定，
    # 同一条 road 判断失败会退回几何兜底、纵向距离算成 NaN；原样发出去，
    # 客户算法把它代进跟车公式就输出 accel=NaN，链路判非法降级——
    # 实测首次会话前 24 帧（1.2 s）全是这么废掉的，而第 2、3 次会话一帧不废。
    # 观测量本身就不可用，正确做法是这一帧不把这个目标交给被测系统，而不是
    # 把 NaN 递过去再怪它输出非法。
    clean = []
    for x in targets:
        lon = _num(x.get("lon"), None)
        lat = _num(x.get("lat"), None)
        if lon is None or lat is None:
            continue
        clean.append({
            "id": str(x.get("id") or ""),
            "lon": round(lon, 3),
            "lat": round(lat, 3),
            "v": round(_num(x.get("speed"), 0.0), 4),
            "len": round(_num(x.get("length"), 4.6), 3),
        })
    return {
        "type": "step",
        "seq": int(seq),
        "t": round(_num(t, 0.0), 4),
        "ego": {
            "x": round(_num(ego.get("x"), 0.0), 3),
            "y": round(_num(ego.get("y"), 0.0), 3),
            "yaw": round(_num(ego.get("yaw"), 0.0), 3),
            "v": round(_num(ego.get("v"), 0.0), 4),
            "a": round(_num(ego.get("a"), 0.0), 4),
            "v_des": round(_num(v_des, 0.0), 4),
        },
        "targets": clean,
        "limits": {
            "a_max": float(ego_cfg.get("a_max", 2.8)),
            "a_min": -9.0,
        },
    }
