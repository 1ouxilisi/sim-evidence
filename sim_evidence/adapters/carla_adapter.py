"""CARLA adapter（M2）。

职责边界：只做"把一个场景跑出来"，不做感知、不做规划算法。
默认用 IDM 纵向控制 + 真值位置的简易感知，目的是让闭环跑通、指标可比；
客户换自己的算法栈时，通过 `perception` / `controller` 两个钩子替换。

两个必须说清楚的口径问题：

1. **确定性**：CARLA 服务端是浮点并行物理，同一输入两次运行会有微小差异，
   不保证帧级一致。所以本 adapter 不写 frames_digest，`verify` 走指标容差比对。
2. **NPC 默认走 Traffic Manager（反应式）**：由 CARLA 的 TM 接管纵向/横向行为，
   会对自车做出反应；需要在场景里固定轨迹复现时，把 `road.npc_mode` 设为
   `scripted`，退回脚本化驱动。

坐标系约定：本 adapter 内部统一"左为正"。CARLA 的 right 向量取负号后再用，
避免与内置运动学模型（lane>0 表示左车道）出现语义相反的坑。
"""
from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import geom
from ..markings import Markings, check as _marking_check
from ..models import Case, Scenario
from . import road
from .ads_link import AdsLink, build_step as _build_step
from .marking_geo import MarkingProbe
from .mock_sim import _idm

LANE_WIDTH = 3.5

# 场景里的 friction 是路面附着系数（0.85 左右），CARLA 的 tire_friction 是另一个量纲
# （默认 3.5 表示干沥青高附着）。×4.0 让 0.85 → 3.4，接近默认值——**未标定**：
# 它保证"摩擦高→更易减速、摩擦低→更易打滑"这个方向对，绝对值不能当物理真值引用。
TIRE_FRICTION_SCALE = 4.0


class CarlaUnavailable(RuntimeError):
    pass


def _import_carla():
    try:
        import carla  # type: ignore
    except Exception as exc:  # pragma: no cover - 取决于环境
        raise CarlaUnavailable(
            "未安装 carla Python API。安装：pip install carla==0.9.15（版本须与服务端一致），"
            "或把 CARLA 发行包 PythonAPI/carla/dist 下的 egg 加入 PYTHONPATH。"
        ) from exc
    return carla


class CarlaAdapter:
    """一个实例对应一个 worker 进程里的一个 CARLA 连接。

    CARLA 客户端不是进程安全的，不要跨进程共享；调度层为每个 worker
    单独初始化一次，正是为此。
    """

    name = "carla"
    deterministic = False  # 服务端浮点并行物理，只能做指标容差比对

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        timeout: float = 20.0,
        default_map: str = "Town05",
        perception: Optional[Callable] = None,
        controller: Optional[Callable] = None,
        use_tm: bool = True,
        tm_port: int = 8000,
        spawn_index: int = 0,
        ads_host: Optional[str] = None,
        ads_port: int = 9009,
        ads_timeout: float = 0.10,
    ) -> None:
        self._carla = _import_carla()
        self._client = self._carla.Client(host, port)
        self._client.set_timeout(timeout)
        self._default_map = default_map
        # 出生点序号：场景需要"长直道"时，spawn_points[0] 往往落在弯道入口，
        # 本适配器没有横向控制（steer 恒为 0），弯道上必然冲出路面并卡住。
        # 由调用方按地图实测挑一个前方连续的出生点。
        self._spawn_index = int(spawn_index)
        # 运动学回放的基准：出生点所在的车道 waypoint 与地图对象。
        # 每帧都从它重新算 (s, lat)，不做增量纠偏，误差才不累积。
        self._warmed = False
        self._replay_base = None
        self._replay_map = None
        self._world = None
        self._current_map = None
        self._perception = perception or self._ground_truth_perception
        self._controller = controller or self._idm_controller
        self._use_tm = bool(use_tm)
        self._tm_port = int(tm_port)
        self._tm_active = False
        self.last_npc_mode = "scripted"
        # 客户 ADS 在环：给了 host 就不再用内置 IDM，被测对象变成外部进程。
        self._ads_host = ads_host
        self._ads_port = int(ads_port)
        self._ads_timeout = float(ads_timeout)
        self._ads: Any = None
        self.last_ads: Dict[str, Any] = {}
        # physics 模式下每辆目标车的控制状态（上一次 steer、是否已起步）
        self._npc_state: Dict[str, Dict[str, Any]] = {}

    # ---------- 生命周期 ----------
    def _ensure_world(self, map_name: str):
        if self._world is not None and self._current_map == map_name:
            return self._world
        try:
            self._world = self._client.load_world(map_name)
        except Exception:
            self._world = self._client.get_world()
            map_name = self._world.get_map().name.split("/")[-1]
        self._current_map = map_name
        return self._world

    def close(self) -> None:
        self._world = None

    # ---------- 钩子 ----------
    def _ground_truth_perception(self, world, ego, npcs: List[Any]) -> List[Dict[str, Any]]:
        """NPC 相对自车的纵向距离与横向偏移（左为正）。这是真值，不是感知。

        纵向距离取路线 s 差值而不是直线投影：弯道上直线投影会把"前方 50 米
        但已经转过 30 度"的车算成"侧前方"，从而判成不在本车道，这是早期
        版本在弯道上给出假通过/假失败的根因。
        """
        map_ = world.get_map()
        t = ego.get_transform()
        loc = t.location
        fwd = t.get_forward_vector()
        right = t.get_right_vector()
        out = []
        for npc in npcs:
            nt = npc.get_transform()
            lon, lat = road.relative(map_, loc, nt.location, fallback_right=right, fallback_fwd=fwd)
            v = npc.get_velocity()
            speed = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
            out.append(
                {
                    "id": getattr(npc, "id", id(npc)),
                    "lon": lon,
                    "lat": lat,
                    "speed": speed,
                    "length": 4.6,
                }
            )
        return out

    def _apply_tire_friction(self, vehicle: Any, friction: float) -> bool:
        """把附着系数写进四个车轮。失败不抛错——某些蓝图没有 physics control，
        那就退回默认值，并在 metrics 里记 0，让"这组没设上"看得见。"""
        try:
            pc = vehicle.get_physics_control()
            v = float(friction) * TIRE_FRICTION_SCALE
            for w in pc.wheels:
                w.tire_friction = v
            vehicle.apply_physics_control(pc)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _idm_controller(self, ego_speed: float, target: Optional[Dict[str, Any]], ego_cfg: Dict[str, Any], v_des: float) -> float:
        a_max = float(ego_cfg.get("a_max", 2.8))
        b = float(ego_cfg.get("b_comfort", 3.0))
        t_gap = float(ego_cfg.get("time_gap", 1.4))
        s0 = float(ego_cfg.get("min_gap", 1.8))
        if target is None:
            return a_max * (1 - (ego_speed / max(v_des, 0.1)) ** 4)
        gap = target["lon"] - target["length"]
        return _idm(ego_speed, v_des, gap, ego_speed - target["speed"], a_max, b, t_gap, s0)

    def _to_control(self, accel: float, speed: float = 0.0, a_meas: float = 0.0,
                    steer: float = 0.0):
        """把期望加速度翻译成油门/刹车。

        旧版是开环：throttle = accel / 3.0。实测自车在 9.60 m/s 就再也上不去
        （目标 11.111），因为 CARLA 里维持 11 m/s 需要约 0.25 的油门，而开环在
        接近目标速度时 IDM 输出的 a 很小、油门也就很小，稳态被滚阻和风阻吃掉。
        这不是"被测算法不行"，是执行器建模错了——所以改成加速度闭环：
        PI 跟踪期望加速度，再加一项维持速度的前馈油门。
        """
        carla = self._carla
        err = accel - a_meas
        self._acc_i = max(-0.35, min(0.75, self._acc_i + 0.06 * err * self._ctrl_dt))
        u = 0.34 * err + self._acc_i + 0.10 + 0.013 * max(speed, 0.0)
        # steer 由被测系统给：cut-in 场景是直道，内置 IDM 恒 0，在环时透传客户的转向。
        st = max(-1.0, min(1.0, float(steer)))
        if u >= 0:
            return carla.VehicleControl(throttle=min(1.0, u), brake=0.0, steer=st)
        return carla.VehicleControl(throttle=0.0, brake=min(1.0, -u * 1.8), steer=st)

    # ---------- 主流程 ----------
    def run(self, scenario: Scenario, case: Case) -> Dict[str, Any]:
        p = case.params
        dt = scenario.dt
        steps = int(round(scenario.duration / dt))
        world = self._ensure_world(str(scenario.road.get("carla_map", self._default_map)))

        settings = world.get_settings()
        prev_sync, prev_dt = settings.synchronous_mode, settings.fixed_delta_seconds
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = dt
        world.apply_settings(settings)

        # 进程内首次 load_world 之后，物理与时钟的相位还没对齐：直接进循环会让
        # 第 1 次执行整体错开约 3 帧（实测 lead_frames 151 vs 148、min_gap 16.94 vs 16.16、
        # jerk 4.01 vs 2.44），而第 2、3 次完全一致。空跑 10 帧把相位对齐，
        # 且必须在 spawn 之前做——spawn 后再空跑会把自车按 v0 往前推 0.5 s。
        if not self._warmed:
            try:
                for _ in range(10):
                    world.tick()
            except Exception:  # noqa: BLE001  桩环境没有 tick
                pass
            self._warmed = True

        spawned: List[Any] = []
        pairs: List[Tuple[Any, Any, float]] = []  # (actor_cfg, carla_actor, 初始横向偏移)
        try:
            bp_lib = world.get_blueprint_library()
            map_ = world.get_map()
            spawn_points = map_.get_spawn_points()
            if not spawn_points:
                raise RuntimeError("地图没有可用出生点")
            sp = spawn_points[int(self._spawn_index) % len(spawn_points)]
            base_wp = road.project(map_, sp.location)
            if base_wp is None:
                raise RuntimeError("出生点无法投影到车道，地图数据可能异常")
            self._replay_base = base_wp
            self._replay_map = map_
            ego_s0 = float((scenario.ego or {}).get("s0", 0.0))
            ego_tf = road.pose(map_, base_wp, ego_s0, 0)
            ego = world.spawn_actor(self._pick_blueprint(bp_lib, scenario.ego.get("blueprint", "vehicle.tesla.model3")), ego_tf)
            spawned.append(ego)
            # 导向标线判据要的是 (s, lat)，CARLA 只给世界坐标。投影器在 spawn 之后
            # 立刻建：晚建的话前几帧已经开出去几米，s 原点就偏了。
            _mkp = None
            try:
                _mkp = MarkingProbe(map_, base_wp, s0=ego_s0)
            except Exception:  # noqa: BLE001
                # 建不出来不中止：条款会判"判不了"，报告能看出来，比整跑失败好
                _mkp = None
            # 附着系数必须落到轮胎上。以前它只被用来换算内置 IDM 的减速度上限，
            # 在环模式下那句话等于没说——车还是默认 3.5 的干沥青。
            _fric = float(p.get("friction") if p.get("friction") is not None
                          else (scenario.weather or {}).get("friction", 0.8))
            friction_ok = 1 if self._apply_tire_friction(ego, _fric) else 0
            friction_used = _fric
            v_init = float((scenario.ego or {}).get("v0", 0.0))
            if v_init > 0:
                f0 = ego_tf.get_forward_vector()
                ego.set_target_velocity(self._carla.Vector3D(x=f0.x * v_init, y=f0.y * v_init, z=0.0))

            for a in scenario.actors:
                bp = self._pick_blueprint(bp_lib, getattr(a, "blueprint", "vehicle.audi.a2"))
                # spawn 位置按"参考车道中心 + 右向量偏移"自己算，不用
                # pose(lane=k)。实测 pose(lane=1) 在 s=100 处给出 yaw=161°，
                # 而道路本身的航向是 179.9°——那是一条已经分叉/偏转的左转车道，
                # 车头斜着朝路外 19° 出生，一起步就压上路缘，只能以 1.5 m/s
                # 沿路缘蹭行，横向越蹭越大（physics 模式前几版全栽在这）。
                # 位置差同样不可忽略：pose(lane=1) 给出 4.45 m 偏移，地图实际
                # 车道宽是 3.50 m。所以这里统一按几何自己摆：横向固定一个车道宽，
                # 航向直接取参考车道航向。
                lat0 = -float(a.lane) * LANE_WIDTH          # 右为正
                _tf0 = road.pose(map_, base_wp, float(a.s0), 0)
                _r0 = _tf0.get_right_vector()
                _l0 = _tf0.location
                tf = type(_tf0)(
                    location=type(_l0)(x=_l0.x + _r0.x * lat0,
                                       y=_l0.y + _r0.y * lat0,
                                       z=_l0.z),
                    rotation=_tf0.rotation)
                npc = world.spawn_actor(bp, tf)
                spawned.append(npc)
                # 目标车同样要设：只设自车的话,"路面滑"只对一半车成立
                if not self._apply_tire_friction(npc, _fric):
                    friction_ok = min(friction_ok, 0)
                # lat0 取实测横向偏移，不取 lane*3.5：地图车道宽未必正好 3.5 m，
                # 实测 spawn 后目标车在 4.45 m 而不是 3.5 m，参考轨迹从一开始就跟它
                # 差将近 1 m；这 1 m 会被 Pure Pursuit 当成"要纠正的误差"，直接起振。
                _ref0 = road.pose(map_, base_wp, float(a.s0), 0)
                _rr0 = _ref0.get_right_vector()
                lat_meas = -((tf.location.x - _ref0.location.x) * _rr0.x
                             + (tf.location.y - _ref0.location.y) * _rr0.y)
                pairs.append((a, npc, lat_meas))

            # 静态基础设施：只用于 6.2 d) 与 4.3 f)，不参与感知与跟车。
            # 不做成 Actor 是刻意的——跟车逻辑会把一根锥桶当"前车"贴上去。
            prop_actors: List[Any] = []
            props_missing = 0
            for pr in (scenario.props or []):
                try:
                    _s = float(pr.get("s", 0.0))
                    _lat = float(pr.get("lat", 0.0))
                    _tf0 = road.pose(map_, base_wp, _s, 0)
                    _r0 = _tf0.get_right_vector()
                    _l0 = _tf0.location
                    _ptf = type(_tf0)(
                        location=type(_l0)(x=_l0.x + _r0.x * _lat,
                                           y=_l0.y + _r0.y * _lat,
                                           z=_l0.z),
                        rotation=_tf0.rotation)
                    _bp = bp_lib.find(str(pr.get("blueprint") or "static.prop.conewrapper"))
                    _pa = world.spawn_actor(_bp, _ptf)
                    try:
                        # 静态物必须关物理：留着物理会被撞飞，下一帧它就不在原地，
                        # 而条款判的是"这个固定位置的障碍有没有被碰到"。
                        _pa.set_simulate_physics(False)
                    except Exception:  # noqa: BLE001
                        pass
                    prop_actors.append(_pa)
                    spawned.append(_pa)
                except Exception:  # noqa: BLE001
                    # 蓝图不存在、位置被占都算缺件，但必须计数：
                    # 静默跳过会让"场景里有护栏"这句话在证据里变成空话。
                    props_missing += 1

            npc_mode = str((scenario.road or {}).get("npc_mode", "autopilot" if self._use_tm else "scripted"))
            if npc_mode == "autopilot":
                npc_mode = self._activate_tm(pairs, scenario)
            self.last_npc_mode = npc_mode
            self._npc_state = {}

            # physics 模式：目标车是带轮胎的刚体，得先给它一个初速度。
            # 不给的话它从 0 起步，前 2 s 一直在加速，切入窗口里的几何全乱。
            if npc_mode == "physics":
                for a, npc, _lat in pairs:
                    f0 = npc.get_transform().get_forward_vector()
                    _v0 = float(a.v0)
                    try:
                        npc.set_target_velocity(
                            self._carla.Vector3D(x=f0.x * _v0, y=f0.y * _v0, z=0.0))
                    except Exception:  # noqa: BLE001
                        pass

            ego_cfg = scenario.ego or {}
            v_des = float(p.get("ego_speed_ratio", 1.0)) * float(ego_cfg.get("desired_speed", 20.0))
            max_decel_cap = 8.5 * (
                float(
                    p["friction"]
                    if p.get("friction") is not None
                    else (scenario.weather or {}).get("friction", 0.8)
                )
                / 0.8
            )

            if self._ads_host:
                # 在环：连不上就是试验条件不具备，直接抛错而不是悄悄退回内置 IDM。
                # 静默降级会让报告出现"通过"，而被测对象其实根本没参与——这比跑失败危险。
                _delay = float(p.get("sensor_delay") or 0.0)
                self._ads = AdsLink(self._ads_host, self._ads_port, self._ads_timeout,
                                    delay_frames=int(round(_delay / dt)) if _delay > 0 else 0)
                self._ads.connect({
                    "id": scenario.id,
                    "dt": dt,
                    "duration": scenario.duration,
                    "ego": {"v0": float(ego_cfg.get("desired_speed", 0.0))
                                   * float(p.get("ego_speed_ratio", 1.0) or 1.0)},
                    "actors": [{"id": str(a.id), "role": str(a.role)} for a in scenario.actors],
                })

            frames: List[Dict[str, Any]] = []
            self._ads_raw: Dict[str, Any] = {}
            # physics 模式的目标车跟踪统计：用来证明"这是被控的物理车"，
            # 不是每帧摆位姿的动画。评审看这三个数就知道目标车真的会抖、会慢。
            self._npc_frame: Dict[str, Any] = {}
            self._collided = False
            self._tm: Any = None
            self._npc_path_done: set = set()
            self._acc_i = 0.0
            self._ctrl_dt = dt
            self._npc_stat: Dict[str, float] = {
                "err_max": 0.0, "err_sq": 0.0, "n": 0,
                "v_min": float("inf"), "v_max": 0.0, "jump_max": 0.0,
            }
            min_gap = float("inf")
            ttc_min = float("inf")
            max_decel = 0.0
            max_decel_cmd = 0.0
            lead_frames = 0
            speed_hist: List[float] = []
            max_jerk = 0.0
            a_filt = 0.0
            tau = 0.15
            jerk_win = max(1, int(round(0.5 / dt)))
            a_hist: List[float] = []
            collision = False
            collision_at = None
            speed = 0.0
            _prev_speed = None
            # 车道/限速相关的采样子（6.2 a)、6.2 b)、4.3 e) 的证据来源）
            max_speed_kmh = 0.0
            prop_min = float("inf")
            limit_kmh = float("inf")
            edge_min = float("inf")
            edge_cross_frames = 0
            solid_cross_frames = 0
            lane_w = None
            lane_probe_err = 0
            stop_run = 0.0
            max_stop = 0.0
            _half_car = 0.9
            try:
                _half_car = float(ego.bounding_box.extent.y)
            except Exception:  # noqa: BLE001
                pass

            # 时钟以服务器快照为准，不用 k*dt：客户端理论时间与服务器实际推进的
            # 仿真时间在首次 tick 后会差 3 帧，目标车按理论时间摆位、自车按物理时间
            # 运动，两车整体错位——实测 lead_frames 145/151 对 148、min_gap 差 0.06~0.78 m，
            # 且偏差方向随机，看起来像"重复性差"。共用服务器时钟后偏差消失。
            # OpenDRIVE 限速只解析一次：4.6 MB XML，每帧解析会拖垮实时率。
            _limits = road.speed_limits(map_)
            _t0 = self._sim_clock(world)
            t = 0.0
            for k in range(steps):
                if npc_mode in ("scripted", "kinematic"):
                    self._drive_npcs(pairs, t, case.params)
                if npc_mode == "kinematic":
                    self._replay_lateral(world, ego, pairs, t, case.params)
                if npc_mode == "physics":
                    self._drive_physics(pairs, t, case.params)

                targets = self._perception(world, ego, [n for _, n, _ in pairs])
                lead = self._closest_in_lane(targets)
                v = ego.get_velocity()
                speed = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
                _steer_cmd = 0.0
                if self._ads is not None:
                    # 在环：观测压成一帧发出去，等客户算法回控制量。
                    # 超时/非法值不抛异常，降级计数由 AdsLink 记账，最后进 metrics。
                    _etf = ego.get_transform()
                    _step = _build_step(
                        k, t,
                        {"x": _etf.location.x, "y": _etf.location.y,
                         "yaw": _etf.rotation.yaw, "v": speed,
                         "a": (speed - _prev_speed) / dt if _prev_speed is not None else 0.0},
                        targets, ego_cfg, v_des)
                    _ctrl = self._ads.ask(_step)
                    if "accel" in _ctrl:
                        a = float(_ctrl["accel"])
                    else:
                        # 客户直接给油门/刹车：反解成一个等效加速度，后面的限幅、
                        # 抖动统计仍按同一口径走，避免两套指标不可比。
                        a = float(_ctrl.get("throttle", 0.0)) * 3.0 - float(_ctrl.get("brake", 0.0)) * 8.0
                        self._ads_raw = _ctrl
                    _steer_cmd = float(_ctrl.get("steer", 0.0))
                else:
                    a = self._controller(speed, lead, ego_cfg, v_des)
                a = max(-max_decel_cap, min(float(ego_cfg.get("a_max", 2.8)), a))
                _a_meas = (speed - _prev_speed) / dt if _prev_speed is not None else 0.0
                _prev_speed = speed
                ego.apply_control(self._to_control(a, speed, _a_meas, _steer_cmd))
                world.tick()
                _now = self._sim_clock(world)
                if _now is not None and _t0 is not None:
                    t = round(_now - _t0, 6)
                else:  # 桩测试环境没有快照时钟，退回理论时间
                    t = round((k + 1) * dt, 6)

                targets = self._perception(world, ego, [n for _, n, _ in pairs])
                lead = self._closest_in_lane(targets)
                v = ego.get_velocity()
                speed = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
                gap = None if lead is None else lead["lon"] - lead["length"]
                speed_hist.append(speed)
                # F.4.4 c) 判的是"是否出现 20 s 以上连续停车"，要最长连续段，不是终点速度
                if speed < 0.1:
                    stop_run += dt
                    max_stop = max(max_stop, stop_run)
                else:
                    stop_run = 0.0

                # 每帧取一次车道状态：车轮外沿余量、限速、是否实线。
                # 这三样是 6.2 a)/b) 与 4.3 e) 唯一的证据来源，必须在 tick 之后
                # 取——tick 前拿到的是上一帧的位置，最后 1~2 帧会漏采。
                _ls = None
                try:
                    _ls = road.lane_state(map_, ego.get_transform().location, _half_car)
                except Exception:  # noqa: BLE001
                    # 桩环境没有完整位姿类型。真机上若也失败，必须能从 metrics 看出来，
                    # 不能静默变成"6.2 a) 判不了"——那是把工具故障伪装成数据缺口。
                    lane_probe_err += 1
                if _ls is not None:
                    max_speed_kmh = max(max_speed_kmh, speed * 3.6)
                    _lim = _limits.get(_ls["road_id"]) if _ls.get("road_id") is not None else None
                    if _lim is None and _ls["speed_limit_kmh"] > 0:
                        _lim = _ls["speed_limit_kmh"]
                    if _lim:
                        limit_kmh = min(limit_kmh, _lim)
                    edge_min = min(edge_min, _ls["margin"])
                    if lane_w is None:
                        lane_w = _ls["lane_width"]
                    if _ls["crossed"]:
                        edge_cross_frames += 1
                        if _ls["solid_cross"]:
                            solid_cross_frames += 1

                # 6.2 d) / 4.3 f)：自车外轮廓到静态基础设施的最小距离。
                # AABB 是保守估计（车身斜置时框比轮廓大、量出的间隙偏小），
                # 对"会不会撞"这个问题保守方向是对的，报告里标明这是下界。
                if prop_actors:
                    try:
                        _ebb = ego.bounding_box
                        _etf2 = ego.get_transform()
                        _ea = geom.aabb(_etf2.location.x, _etf2.location.y,
                                        _ebb.extent.x, _ebb.extent.y, _etf2.rotation.yaw)
                        for _pa in prop_actors:
                            _pt = _pa.get_transform()
                            _pb = _pa.bounding_box
                            _pg = geom.gap(_ea, geom.aabb(
                                _pt.location.x, _pt.location.y,
                                _pb.extent.x, _pb.extent.y, _pt.rotation.yaw))
                            if _pg < prop_min:
                                prop_min = _pg
                    except Exception:  # noqa: BLE001
                        pass

                if gap is not None:
                    lead_frames += 1
                    min_gap = min(min_gap, gap)
                    if gap <= 0 and not collision:
                        collision = True
                        collision_at = t
                        self._collided = True
                    if lead is not None and speed > lead["speed"] and gap > 0:
                        ttc_min = min(ttc_min, gap / max(1e-6, speed - lead["speed"]))

                # 制动减速度取实测速度差（0.2 s 窗口，压掉物理引擎逐帧抖动）；
                # 控制指令只留作参考：车被路缘卡住时指令仍是满油门，用它会把"卡住"记成"没刹车"。
                max_decel_cmd = max(max_decel_cmd, max(0.0, -a))
                _w = max(1, int(round(0.2 / dt)))
                _b = speed_hist[-_w - 1] if len(speed_hist) > _w else speed_hist[0]
                if t >= 1.0:  # 跳过 spawn 瞬态：车刚生成时速度从 0 跳到位，会被算成 20 m/s² 假制动
                    max_decel = max(max_decel, max(0.0, (_b - speed) / (_w * dt)))
                alpha = dt / (tau + dt)
                a_filt += alpha * (a - a_filt)
                a_hist.append(a_filt)
                base = a_hist[-jerk_win] if len(a_hist) >= jerk_win else a_hist[0]
                max_jerk = max(max_jerk, abs(a_filt - base) / (jerk_win * dt))

                _fr = {"t": t, "ego_v": round(speed, 4),
                       "gap": None if gap is None else round(gap, 4), "a": round(a, 4),
                       "edge_margin": None if _ls is None else round(_ls["margin"], 3)}
                if npc_mode == "physics":
                    # 目标车自己的速度与横向位置必须逐帧留在证据里：
                    # "物理车"这三个字，评审只能靠这两列验证。
                    _fr.update(self._npc_frame)
                if _mkp is not None:
                    # 每帧记 (s, lat)：6.2 c) 的判据只有这两个输入，
                    # 不留下来就无法事后复核"这一帧到底在哪儿"。
                    try:
                        _mkp.annotate(_fr, ego.get_transform().location)
                    except Exception:  # noqa: BLE001
                        pass
                frames.append(_fr)

            metrics = {
                # 参数是否真的落到了车上：0 表示这组"摩擦/延迟"实际没生效，
                # 读报告的人不必去猜
                "friction_used": round(float(friction_used), 3),
                "tire_friction_applied": int(friction_ok),
                "tire_friction_value": round(float(friction_used) * TIRE_FRICTION_SCALE, 3),
                "sensor_delay_s": round(float(p.get("sensor_delay") or 0.0), 3),
                "ads_delay_frames": int(getattr(self._ads, "delay_frames", 0) or 0),
                "min_gap": None if math.isinf(min_gap) else round(min_gap, 4),
                "ttc_min": None if math.isinf(ttc_min) else round(ttc_min, 4),
                "max_decel": round(max_decel, 4),
                "max_decel_cmd": round(max_decel_cmd, 4),
                "lead_frames": lead_frames,
                "max_jerk": round(max_jerk, 3),
                "collision": collision,
                "collision_at": collision_at,
                "final_speed": round(speed, 3),
                "stopped": speed < 0.1,
                "steps": len(frames),
                "engine": "carla",
                # 目标车怎么动的，必须跟指标一起落盘：
                # kinematic/scripted 是理想轨迹回放（无侧倾、无侧滑），工况难度低于真实交通；
                # autopilot 是 TM 在开，会跟车。评审必须能一眼看出这份"通过"是在什么前提下拿到的。
                "npc_model": self.last_npc_mode,
                # 车道与限速：6.2 a)/b) 与 4.3 e) 的证据。
                # 缺值一律记 None，不记 0——0 会让"没采到"伪装成"贴着边界"，两者结论相反。
                "max_speed_kmh": round(max_speed_kmh, 3) if max_speed_kmh > 0 else None,
                "speed_limit_kmh": None if math.isinf(limit_kmh) else round(limit_kmh, 3),
                "min_lane_edge_margin": None if math.isinf(edge_min) else round(edge_min, 4),
                "lane_edge_cross_frames": edge_cross_frames,
                "lane_solid_cross_frames": solid_cross_frames,
                "lane_width_m": None if lane_w is None else round(lane_w, 3),
                "lane_probe_errors": lane_probe_err,
                "max_stop_duration_s": round(max_stop, 3),
                # 基础设施：条数、实际生成数、缺件数，以及全程最小外轮廓间隙。
                # 缺件数必须单独报：场景写了三根护栏、实际只生成两根，
                # 那么"没撞护栏"这个结论只对生成出来的那两根成立。
                "props_total": len(scenario.props or []),
                "props_spawned": len(prop_actors),
                "props_missing": props_missing,
                "min_prop_gap": None if math.isinf(prop_min) else round(prop_min, 4),
                "prop_contact": bool(prop_actors) and prop_min < 0.0,
            }
            # 6.2 c) 导向标线。几何来自场景标注（manual），不是 OpenDRIVE 真值，
            # 所以结论只能写成"给定标注、判据成立"。
            try:
                metrics["marking"] = _marking_check(
                    frames, Markings.from_dict(getattr(scenario, "markings", None)),
                    lat_of=lambda f: f.get("marking_lat"))
            except Exception as exc:  # noqa: BLE001
                metrics["marking"] = {"applicable": False, "error": f"{type(exc).__name__}: {exc}"}
            if _mkp is not None:
                metrics.update(_mkp.summary())
            if self._ads is not None:
                # 被测对象是谁、抖了多少帧，必须跟结论一起落盘：
                # "客户算法 0 帧超时"和"客户算法 37 帧超时"是两个完全不同的结论。
                metrics.update(self._ads.summary())
                self.last_ads = metrics.get("ads_name", "") or ""
            if npc_mode == "physics":
                _n = max(1, int(self._npc_stat["n"]))
                metrics.update({
                    "npc_track_err_max": round(float(self._npc_stat["err_max"]), 4),
                    "npc_track_err_rms": round(math.sqrt(self._npc_stat["err_sq"] / _n), 4),
                    "npc_speed_min": round(float(self._npc_stat["v_min"]), 3),
                    "npc_speed_max": round(float(self._npc_stat["v_max"]), 3),
                    # 单帧位移：正常不超过 v*dt 的 1.5 倍。远大于它说明有人 set_transform，
                    # 这条是"运动学回放"和"物理驱动"的判别式。
                    "npc_pos_jump_max": round(float(self._npc_stat["jump_max"]), 4),
                })
            return {"frames": frames, "metrics": metrics}
        finally:
            if self._ads is not None:
                try:
                    self._ads.close()
                except Exception:  # noqa: BLE001
                    pass
                self._ads = None
            self._release(spawned, pairs)
            settings.synchronous_mode = prev_sync
            settings.fixed_delta_seconds = prev_dt
            try:
                world.apply_settings(settings)
            except Exception:
                pass

    @staticmethod
    def _sim_clock(world: Any) -> Optional[float]:
        """服务器仿真时钟（秒）。桩环境没有快照时返回 None，调用方退回理论时间。"""
        try:
            return float(world.get_snapshot().timestamp.elapsed_seconds)
        except Exception:  # noqa: BLE001
            return None

    def _release(self, spawned: List[Any], pairs: List[Tuple[Any, Any, float]]) -> None:
        """先摘 TM 接管，再批量销毁。

        0.9.15 上先把被 TM 接管的 NPC `destroy()`、再让 TM 收摊，客户端会在
        进程收尾时抛 `trying to operate on a destroyed actor` 并直接 abort——
        这个异常是 C++ 层抛的，Python 的 try/except 拦不住，整个进程 core dump。
        真机复现与对照实验见 docs/62。
        """
        if self._tm_active:
            for _a, npc, _lat in pairs:
                try:
                    npc.set_autopilot(False, self._tm_port)
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._client.get_trafficmanager(self._tm_port).set_synchronous_mode(False)
            except Exception:  # noqa: BLE001
                pass
            self._tm_active = False

        ids = []
        for act in spawned:
            try:
                ids.append(act.id)
            except Exception:  # noqa: BLE001
                pass
        if ids:
            try:
                self._client.apply_batch(
                    [self._carla.command.DestroyActor(i) for i in ids])
                return
            except Exception:  # noqa: BLE001
                pass
        for act in spawned:
            try:
                act.destroy()
            except Exception:  # noqa: BLE001
                pass

    # ---------- NPC 接管 ----------
    def _activate_tm(self, pairs, scenario: Scenario) -> str:
        """交给 Traffic Manager 接管 NPC；不可用时诚实回退到脚本化。"""
        try:
            tm = self._client.get_trafficmanager(self._tm_port)
            tm.set_synchronous_mode(True)
            port = tm.get_port()
        except Exception:
            return "scripted"

        limit = float((scenario.road or {}).get("speed_limit_kmh", 50)) / 3.6
        self._tm_active = True
        for actor, npc, _lat in pairs:
            try:
                npc.set_autopilot(True, port)
                # 让 TM 按场景里设定的车速跑，而不是默认的限速上限
                target = max(1.0, float(actor.v0))
                tm.vehicle_percentage_speed_difference(npc, (target / max(limit, 1e-3) - 1.0) * 100.0)
                tm.ignore_lights_percentage(npc, 100.0)
                tm.auto_lane_change(npc, False)
                # 初始速度仍然设一次：TM 接管前的那一帧不至于静止起步
                fwd = npc.get_transform().get_forward_vector()
                npc.set_target_velocity(self._carla.Vector3D(x=fwd.x * target, y=fwd.y * target, z=0.0))
            except Exception:
                return "scripted"
        return "autopilot"

    # ---------- NPC 脚本化驱动 ----------
    def _drive_npcs(self, pairs: List[Tuple[Any, Any, float]], t: float, params: Optional[Dict[str, Any]] = None) -> None:
        """按场景配置给 NPC 设定目标速度：纵向速度 + 换道横向分量。

        这是固定轨迹回放，不是反应式交通；好处是同一场景每次跑出来的
        相对几何一致，便于把差异归因到自车算法而不是 NPC 随机行为。
        """
        carla = self._carla
        for actor, npc, lat0 in pairs:
            speed = float(actor.v0)
            if actor.decel_at is not None and t >= actor.decel_at:
                speed = max(0.0, speed - float(actor.decel) * (t - float(actor.decel_at)))
            lateral = 0.0
            cutin_at = actor.lane_change_at
            if params and params.get("cutin_time") is not None:
                cutin_at = float(params["cutin_time"])
            if cutin_at is not None and t >= cutin_at:
                dur = max(float((params or {}).get("cutin_duration")
                      or actor.lane_change_duration or 1.0), 0.1)
                prog = min(1.0, (t - float(cutin_at)) / dur)
                if prog < 1.0:
                    lateral = -lat0 / dur  # 向自车车道回正；lat0 为负（右侧）时为正
            tr = npc.get_transform()
            fwd = tr.get_forward_vector()
            right = tr.get_right_vector()
            vx = fwd.x * speed - right.x * lateral
            vy = fwd.y * speed - right.y * lateral
            try:
                npc.set_target_velocity(carla.Vector3D(x=vx, y=vy, z=0.0))
            except Exception:
                pass

    # ---------- 动力学驱动（目标车是被控物理车，不是动画） ----------
    def _drive_physics(self, pairs: List[Tuple[Any, Any, float]], t: float,
                       params: Optional[Dict[str, Any]] = None) -> None:
        """用 `VehicleControl` 开目标车：Pure Pursuit 跟横向参考 + 比例控速。

        为什么要有这条路：kinematic 模式每帧 `set_transform`，目标车没有侧倾、
        没有轮胎侧滑、加速度可以无限大，任何"自车反应"都是在跟一个动画片对戏。
        评审只要看一眼就能说"这不是前车"。physics 模式让目标车真的靠油门刹车
        转向走，代价是它跑不准标准规定的精确几何——这个偏差必须被量出来，
        而不是藏起来，所以同时记录 `npc_track_err_*` 与 `npc_pos_jump_max`。

        横向用 Pure Pursuit：取前视点 Ld（随车速放大），算车体坐标系下的方位角
        alpha，前轮转角 = atan2(2·L·sin(alpha), Ld)。纵向用比例控制，误差大时
        给前馈油门，避免从静止起步时爬得太慢。
        """
        if self._replay_base is None or self._replay_map is None:
            return
        carla = self._carla
        stat = self._npc_stat
        for actor, npc, lat0 in pairs:
            st = self._npc_state.setdefault(str(actor.id), {"prev": None})
            try:
                vel = npc.get_velocity()
                v_act = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
                tf = npc.get_transform()
                loc0 = tf.location
            except Exception:  # noqa: BLE001
                continue

            # ---- 参考轨迹：按**位置**参数化，不按时间 ----
            # 按时间算 prog 时，目标车只要落后一点，横向参考就跑得比车快，
            # 误差被当成"要纠正的量"→ 打舵 → 更落后，正反馈。实测横向从 4.45
            # 一路荡到 -7 m 并撞上路缘停死。改成"车走到哪儿，横向就偏到哪儿"：
            # 切入是空间上的一段（长度 = v0 × 持续时间），车沿路径前进时自然完成横移。
            cutin_at = actor.lane_change_at
            if params and params.get("cutin_time") is not None:
                cutin_at = float(params["cutin_time"])
            dur = max(float((params or {}).get("cutin_duration")
                      or actor.lane_change_duration or 1.0), 0.1)
            s_ref = float(actor.s0) + float(actor.v0) * t
            s_now = s_ref
            s_cut = -1.0
            if cutin_at is None:
                prog = 0.0
            else:
                s_cut = float(actor.s0) + float(actor.v0) * float(cutin_at)
                s_len = max(0.5, float(actor.v0) * dur)
                _wp = road.project(self._replay_map, loc0)
                if (_wp is not None
                        and getattr(_wp, "road_id", None) == getattr(self._replay_base, "road_id", None)):
                    s_now = float(_wp.s) - float(self._replay_base.s)
                else:
                    s_now = s_ref
                prog = max(0.0, min(1.0, (s_now - s_cut) / s_len))
            lat_ref = lat0 * (1.0 - prog)   # lat0 为实测横向偏移，左为正
            if os.environ.get("SIM_NPC_DEBUG") and int(round(t / self._ctrl_dt)) % 10 == 0:
                print("[npc] t=%.2f s_cut=%.1f s_now=%.1f prog=%.3f lat_ref=%.2f"
                      % (t, -1.0 if cutin_at is None else s_cut, s_now, prog, lat_ref))
            v_des = float(actor.v0)
            if actor.decel_at is not None and t >= float(actor.decel_at):
                v_des = max(0.0, v_des - float(actor.decel) * (t - float(actor.decel_at)))

            # ---- 横向：误差 + 航向的 PD（低增益，只做微调） ----
            # 前五版横向控制全部发散的真正原因不在增益，而在 spawn 位姿：目标车
            # 以前用 pose(lane=1) 出生，那条车道在 s=100 处航向 161°、比道路
            # 本身的 179.9° 偏了 19°，车头斜着朝路外，一起步就压上路缘，之后
            # 无论怎么打舵都只是在路缘上较劲。spawn 改成"参考车道中心 + 右向量
            # 偏移、航向取道路航向"之后，初始横向误差和航向误差都接近 0，
            # 控制器只需要维持，不需要纠偏，低增益就够。
            _ref = road.pose(self._replay_map, self._replay_base, s_ref, 0)
            _rr = _ref.get_right_vector()
            _rf = _ref.get_forward_vector()
            _lat_now = -((loc0.x - _ref.location.x) * _rr.x
                         + (loc0.y - _ref.location.y) * _rr.y)   # 左为正
            fwd = tf.get_forward_vector()
            _yaw_ref = math.atan2(_rf.y, _rf.x)
            _yaw_car = math.atan2(fwd.y, fwd.x)
            _dpsi = (_yaw_ref - _yaw_car + math.pi) % (2 * math.pi) - math.pi
            # ---- 横向：前视点跟踪（Pure Pursuit） ----
            # 刚才用"横向误差 + 航向误差"的 PD，车道保持是稳的，但切入段彻底
            # 卡住：航向项要求车头始终与道路平行，而变道恰恰需要车头先偏出去
            # 再偏回来，两项直接对冲，车在 3.5→2.8 之间来回蹭，最后被积攒的
            # 航向项反向推回左车道（实测 t=17 起从 2.84 m 一路冲到 13.6 m）。
            # 前视点跟踪没有这个矛盾：目标点是"前视距离处、横向在 lat_ref 的
            # 那个点"，换道时它自然落在车斜前方，车头偏角由几何自己算出来。
            # 前视距离随车速放大，低速时给小值免得切内圈。
            # 前视距离压小：切入段只有 16.7 m 长，前视 8 m 会让车一直"看着
            # 切入后方的点"，实测 24 s 结束横向还停在 1.1 m 没进本车道。
            Ld = max(2.5, min(9.0, 0.25 * v_act + 1.0))
            _pl = road.pose(self._replay_map, self._replay_base, s_ref + Ld, 0)
            _rl = _pl.get_right_vector()
            _tl = _pl.location
            _tx = _tl.x - _rl.x * lat_ref      # lat_ref 左为正 → 沿右向量反向
            _ty = _tl.y - _rl.y * lat_ref
            fwd = tf.get_forward_vector()
            # 车体右向量：CARLA 是左手系（x 前、y 右），forward=(fx,fy) 时右为 (fy,-fx)
            _crx, _cry = fwd.y, -fwd.x
            _dx = _tx - loc0.x
            _dy = _ty - loc0.y
            _lon = max(1.0, _dx * fwd.x + _dy * fwd.y)
            _latr = _dx * _crx + _dy * _cry     # 右为正
            _alpha = math.atan2(_latr, _lon)
            # 后轴到前轴 2.85 m；CARLA 的 steer 归一化到约 ±70°，故除 0.70。
            # 符号：目标在右（_alpha>0）要右转，而 steer 正=左转，所以取负。
            steer_cmd = -(2.0 * 2.85 * math.sin(_alpha)) / Ld / 0.70
            # 转向限幅按附着极限倒推，而不是按机械极限：a_lat = v²·tan(δ)/L，
            # 取 a_lat ≤ 5 m/s²（附着 0.85 的六成）→ δ ≤ 25° → 归一化后约 0.35。
            # 超过这个角，前轮进入滑移区，实测把限幅放到 0.7 时车会推出、横向
            # 速度反而从 0.5 m/s 掉到更低。
            steer_cmd = max(-0.35, min(0.35, steer_cmd))
            steer = 0.20 * float(st.get("steer", 0.0)) + 0.80 * steer_cmd
            st["steer"] = steer

            # ---- 纵向：PI 控速 ----
            err_v = v_des - v_act
            st["i"] = max(-0.30, min(0.80, float(st.get("i", 0.0)) + 0.09 * err_v * self._ctrl_dt))
            u = 0.26 * err_v + float(st["i"]) + 0.09 + 0.020 * max(v_act, 0.0)
            if u >= 0:
                thr, brk = min(1.0, u), 0.0
            else:
                thr, brk = 0.0, min(1.0, -u * 1.6)
            try:
                npc.apply_control(carla.VehicleControl(
                    throttle=float(thr), brake=float(brk), steer=float(steer)))
            except Exception:  # noqa: BLE001
                pass

            # ---- 统计：跟踪误差 / 单帧位移 / 实际车速 ----
            ref = road.pose(self._replay_map, self._replay_base, s_ref, 0)
            rr = ref.get_right_vector()
            # 右为正 → 取反成"左为正"，与判定器口径一致
            lat_actual = -((loc0.x - ref.location.x) * rr.x + (loc0.y - ref.location.y) * rr.y)
            # 误差是"实际横向位置 − 参考横向位置"。早期把它写成"相对车道中心"，
            # 于是目标车好好待在左车道（lat=3.5）也被算成 3.5 m 误差，
            # 一项合法偏移把整个跟踪指标毁了。
            lat_err = lat_actual - lat_ref
            self._npc_frame = {"npc_v": round(v_act, 3), "npc_lat": round(lat_actual, 3)}

            st["prev"] = (loc0.x, loc0.y)
            if self._collided:  # 碰撞后车会被顶飞，位置全乱，再统计就是造假数
                continue
            stat["err_max"] = max(stat["err_max"], abs(lat_err))
            stat["err_sq"] += lat_err * lat_err
            stat["n"] += 1
            if v_act > 0.2:  # 起步瞬间不算，否则 min 永远是 0
                stat["v_min"] = min(stat["v_min"], v_act)
            stat["v_max"] = max(stat["v_max"], v_act)
            prev = st.get("prev_prev")
            # 跳过起步窗口：spawn 后第一帧的位姿是"摆上去的"，与第二帧的物理
            # 位置之间会差出上百米，npc_pos_jump_max 每版都被这个伪影钉在 117 m，
            # 把真正的判别指标（远大于 v·dt 才说明有人瞬移）淹没了。
            if prev is not None and t > 0.30:
                jump = math.sqrt((loc0.x - prev[0]) ** 2 + (loc0.y - prev[1]) ** 2)
                stat["jump_max"] = max(stat["jump_max"], jump)
            st["prev_prev"] = (loc0.x, loc0.y)

    def _ensure_npc_path(self, npc: Any, actor: Any, lat0: float) -> None:
        """每个目标车只做一次：开 autopilot、交路径、交目标速度。"""
        key = str(getattr(actor, "id", id(npc)))
        if key in self._npc_path_done:
            return
        self._npc_path_done.add(key)
        if self._tm is None:
            try:
                self._tm = self._client.get_trafficmanager(self._tm_port)
                self._tm.set_synchronous_mode(True)
                self._tm.set_hybrid_physics_mode(False)
            except Exception:  # noqa: BLE001
                self._tm = False
        if not self._tm:
            return
        pts = self._npc_route(actor, lat0)
        if len(pts) < 4:
            return
        try:
            npc.set_autopilot(True, self._tm_port)
            self._tm.set_path(npc, pts, False)
        except Exception:  # noqa: BLE001
            pass

    def _npc_route(self, actor: Any, lat0: float) -> List[Any]:
        """把标准几何采样成世界坐标路径：左车道直行 → 切入段横移 → 本车道直行。

        横向用 smoothstep 过渡，避免折线在切入起点/终点处形成尖角，让 TM 一进
        入就猛打舵。采样步长 1 m——TM 的预瞄按点间距估曲率，点太稀会把直道
        读成弯道。
        """
        out: List[Any] = []
        s0 = float(actor.s0)
        v0 = float(actor.v0)
        cutin_at = actor.lane_change_at
        dur = max(float((params or {}).get("cutin_duration")
                      or actor.lane_change_duration or 1.0), 0.1)
        s_end = s0 + v0 * 30.0
        s_cut = s0 + v0 * float(cutin_at) if cutin_at is not None else None
        s_len = max(0.5, v0 * dur)
        s = max(0.0, s0 - 5.0)
        while s <= s_end:
            p = road.pose(self._replay_map, self._replay_base, s, 0)
            r = p.get_right_vector()
            if s_cut is None:
                lat = lat0
            else:
                prog = max(0.0, min(1.0, (s - s_cut) / s_len))
                prog = prog * prog * (3.0 - 2.0 * prog)
                lat = lat0 * (1.0 - prog)
            loc = p.location
            # lat 左为正 → 沿右向量反向偏移
            out.append(type(loc)(x=loc.x - r.x * lat, y=loc.y - r.y * lat, z=loc.z))
            s += 1.0
        return out

    # ---------- 运动学回放（目标车按标准轨迹摆放） ----------
    def _replay_lateral(self, world, ego, pairs, t: float, params: Optional[Dict[str, Any]] = None) -> None:
        """按 Frenet (s, lat) 每帧重建目标车位姿。

        为什么是一条独立的路：CARLA 的车是带轮胎的刚体，给 set_target_velocity
        一个横向速度分量，轮胎摩擦会把它吃掉，实测 3 s 切入横移不到半米，目标车
        整段停在 |lat|>1.8 m 的相邻车道里，判定器认不出它是"本车道前车"，
        min_gap 恒为 None。而 GB/T 47025 里目标车的运动是**规定输入**、不是被测
        对象，试验要的是几何可重复，所以这里改成运动学摆放。

        为什么不是"读当前位置再纠偏"：那是增量法，误差会累积。实测目标车沿初始
        朝向直行时每秒横向漂 0.9 m，切入前 15 s 就飘到 15 m 外；切入时再一次性
        平移十几米，物理引擎直接崩（lat 127、lon -766，位置满天飞）。改成每帧从
        基准车道重算 (s, lat)，误差不累积，三次结果可以做到完全一致。

        代价：目标车没有侧倾、没有轮胎侧滑，报告里必须写明"目标车为运动学回放"。
        """
        if self._replay_base is None or self._replay_map is None:
            return
        for actor, npc, lat0 in pairs:
            if actor.lane_change_at is None and not (params or {}).get("cutin_time"):
                continue
            cutin_at = float(actor.lane_change_at)
            if params and params.get("cutin_time") is not None:
                cutin_at = float(params["cutin_time"])
            dur = max(float((params or {}).get("cutin_duration")
                      or actor.lane_change_duration or 1.0), 0.1)
            # 切入前 prog 必须就是 0，不能提前 return：一旦返回，目标车在整个
            # 切入前的十几秒里没有任何约束，会一路漂出车道。
            prog = 0.0 if t < cutin_at else min(1.0, (t - cutin_at) / dur)
            s = float(actor.s0) + float(actor.v0) * t
            # pairs 里的 lat0 已在 spawn 后改成实测的"左为正"
            lat = lat0 * (1.0 - prog)
            tf = road.pose(self._replay_map, self._replay_base, s, 0)
            right = tf.get_right_vector()
            loc = tf.location
            new_loc = type(loc)(x=loc.x - right.x * lat, y=loc.y - right.y * lat, z=loc.z + 0.3)
            try:
                npc.set_transform(type(tf)(location=new_loc, rotation=tf.rotation))
            except Exception:
                pass

    # ---------- 工具 ----------
    def _pick_blueprint(self, bp_lib, name: str):
        exact = bp_lib.find(name)
        if exact is not None:
            return exact
        candidates = bp_lib.filter("vehicle.*")
        if not candidates:
            raise RuntimeError("蓝图库中没有可用车辆蓝图")
        return candidates[0]

    @staticmethod
    def _closest_in_lane(targets: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        front = [x for x in targets if abs(x["lat"]) < 1.8 and x["lon"] > 0]
        if not front:
            return None
        return min(front, key=lambda x: x["lon"])
