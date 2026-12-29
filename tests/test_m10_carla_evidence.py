"""真机证据层：缺数据不能变合格。

这三条测试对应的是 2026-12 在 CARLA 上实测暴露出来的问题：
适配器在 autopilot 模式下不给切入动作、自车没有横向控制冲出路缘被卡住，
两次 run 都"通过率 100%"，但 min_gap / ttc_min 全是 None —— 也就是说，
判定器把"什么都没测到"当成了"符合要求"。这类假通过比跑失败危险得多。
"""
from __future__ import annotations

import inspect

from sim_evidence.judge import DEFAULT_THRESHOLDS, judge
from sim_evidence.adapters import carla_adapter


def _verdicts(metrics):
    return {v.rule: v for v in judge(metrics, [], DEFAULT_THRESHOLDS)}


def test_missing_gap_and_ttc_must_not_pass():
    vs = _verdicts(
        {
            "min_gap": None,
            "ttc_min": None,
            "collision": False,
            "max_decel": 0.17,
            "max_jerk": 2.6,
        }
    )
    assert vs["R1_no_contact"].passed is False, "min_gap 无实测值时不能判合格"
    assert vs["R2_ttc_margin"].passed is False, "ttc_min 无实测值时不能判合格"
    assert "缺证据" in vs["R1_no_contact"].note
    assert "缺证据" in vs["R2_ttc_margin"].note


def test_real_gap_still_passes():
    vs = _verdicts(
        {
            "min_gap": 30.9,
            "ttc_min": 5.15,
            "collision": False,
            "max_decel": 0.17,
            "max_jerk": 2.6,
        }
    )
    assert vs["R1_no_contact"].passed is True
    assert vs["R2_ttc_margin"].passed is True
    assert "缺证据" not in vs["R1_no_contact"].note


def test_carla_adapter_takes_spawn_index():
    """出生点必须可指定：本引擎没有横向控制，弯道入口会让车冲出路缘卡死。"""
    params = inspect.signature(carla_adapter.CarlaAdapter.__init__).parameters
    assert "spawn_index" in params
    assert params["spawn_index"].default == 0


def _trials(gaps):
    return [
        {
            "case_id": "c~%d" % (i + 1),
            "status": "ok",
            "passed": True,
            "metrics": {"min_gap": g, "ttc_min": 7.38, "max_decel": 2.856, "max_jerk": 2.436},
        }
        for i, g in enumerate(gaps)
    ]


def test_spread_ignores_float_noise():
    """浮点末位差不算离散。

    CARLA 同步模式三次实测 16.1637 / 16.164 / 16.1623，旧逻辑用 `max != min`
    把它们全记成 spread，summary 于是常年在报"指标有离散"——报警一多就没人看，
    真离散反而被淹没。
    """
    from sim_evidence.pipeline import merge_trials

    merged = merge_trials(_trials([16.1637, 16.164, 16.1623]))
    assert merged[0]["spread"] == {}, "0.01% 量级的差异不应记为离散"


def test_spread_catches_cold_start():
    """冷启动那次必须抓得住，并记下相对极差。

    实测：CARLA 服务器刚起、第一次 load_world 时自车状态略有不同，
    最小净距 16.9396 vs 16.165，相对极差 4.6%。
    """
    from sim_evidence.pipeline import merge_trials

    merged = merge_trials(_trials([16.9396, 16.165, 16.1642]))
    spread = merged[0]["spread"]
    assert "min_gap" in spread
    assert spread["min_gap"]["rel"] > 0.04
    assert spread["min_gap"]["max"] == 16.9396


def test_physics_scenario_loads():
    """动力学目标车是独立场景变体，id 必须与条款映射一致。"""
    from sim_evidence.scenario import load_scenario

    sc = load_scenario("scenarios/carla/gb47025_f4_case04_physics.json")
    assert sc.id == "gb47025_f4_case04", "id 变了就过不了条款映射校验"
    assert sc.road.get("npc_mode") == "physics"


def test_physics_mode_is_wired_into_loop():
    """physics 分支必须真的在循环里被调用，不能只是场景里写了个字段。"""
    src = inspect.getsource(carla_adapter.CarlaAdapter.run)
    assert '_drive_physics' in src
    assert 'npc_mode == "physics"' in src


def test_physics_records_tracking_error_fields():
    """物理目标车必须自证：跟踪误差、单帧位移、实际车速。

    这三个字段是"动力学"与"动画"的判别式——kinematic 版没有它们，
    评审也就没有任何依据相信目标车真的会抖。
    """
    src = inspect.getsource(carla_adapter.CarlaAdapter.run)
    for key in ("npc_track_err_max", "npc_pos_jump_max", "npc_speed_min", "npc_speed_max"):
        assert key in src, key


def test_physics_without_reference_does_not_crash():
    """桩环境里没有车道基准时，_drive_physics 必须静默返回而不是抛异常。"""
    from sim_evidence.adapters.carla_adapter import CarlaAdapter

    ad = CarlaAdapter.__new__(CarlaAdapter)
    ad._replay_base = None
    ad._replay_map = None
    ad._npc_stat = {"err_max": 0.0, "err_sq": 0.0, "n": 0,
                    "v_min": float("inf"), "v_max": 0.0, "jump_max": 0.0}
    ad._npc_state = {}
    ad._drive_physics([], 0.0, None)  # 不应抛异常


def test_spawn_uses_centerline_plus_right_vector():
    """目标车出生位姿不能用 pose(lane=k)，那是"车道位姿"，不是"车道中心"。

    实测 Town05 spawn_point 21：pose(lane=1) 在 s=100 处航向 161°，而道路
    本身是 179.9°——那是一条已经偏转的左转车道，车头斜着朝路外 19° 出生，
    一起步就压路缘，之后所有横向控制都在跟路缘较劲（连续五版调参全部白费）。
    同一处 pose(lane=1) 给出的横向偏移是 4.45 m，而地图车道宽是 3.50 m。
    所以出生位姿必须自己算：参考车道中心 + 右向量偏移，航向直接取道路航向。
    """
    src = inspect.getsource(carla_adapter.CarlaAdapter.run)
    assert "road.pose(map_, base_wp, float(a.s0), 0)" in src, "必须从参考车道中心出发"
    assert "_r0.x * lat0" in src and "_r0.y * lat0" in src, "横向偏移必须沿右向量自己算"
    assert "rotation=_tf0.rotation" in src, "航向必须取道路航向，不能用邻道位姿的航向"


def test_relative_uses_smaller_of_lane_and_geometry():
    """横向偏移取"车道号差"和"几何投影"里绝对值更小的那个。

    两个口径各有盲区：换道过程中车已压进本车道半边（几何 1.1 m），lane_id
    还挂在邻道，差值恒为一个车道宽，判定器于是永远认不出"本车道前车"，
    min_gap 恒为 None；反过来，弯道上几何投影会把同车道前车算成偏出十几米，
    这就是"弯道假失败"。取较小值后两头都能对上。
    """
    from sim_evidence.adapters import road

    class _F:
        def __init__(self, x, y):
            self.x, self.y = x, y

        def __sub__(self, o):
            return _F(self.x - o.x, self.y - o.y)

    class _T:
        def __init__(self, loc, right):
            self.location = loc
            self._r = right

        def get_right_vector(self):
            return self._r

    class _WP:
        def __init__(self, s, lane_id, loc, right, lw=3.5, road_id=1):
            self.s, self.lane_id, self.road_id, self.lane_width = s, lane_id, road_id, lw
            self.transform = _T(loc, right)

    class _Map:
        def __init__(self, a, b):
            self._a, self._b = a, b

        def get_waypoint(self, loc, project_to_road=True):
            return self._a if loc is self._a.transform.location else self._b

    ego_loc = _F(0.0, 0.0)
    npc_loc = _F(10.0, 1.1)          # 已切入本车道半边，几何偏移 1.1 m
    right = _F(0.0, -1.0)            # 前方朝 +x 时，右向量指 -y
    we = _WP(0.0, -2, ego_loc, right)
    wo = _WP(10.0, -1, npc_loc, right)   # 车道号还挂在邻道，差一个车道宽
    lon, lat = road.relative(_Map(we, wo), ego_loc, npc_loc)
    assert abs(lat - 1.1) < 0.05, f"换道中应以几何偏移为准，实测 {lat}"
    assert abs(lon - 10.0) < 0.05


def test_lane_state_margin_is_from_wheel_edge_not_centroid():
    """余量必须从车轮外沿算，不能从质心算。

    车宽 1.8 m、车道 3.5 m：质心偏到边界时外沿早出去 0.9 m。
    用质心判，这条规则永远判不出骑轧——量出来的余量会恒为正。
    """
    from sim_evidence.adapters import road

    class _V:
        def __init__(self, x, y, z=0.0):
            self.x, self.y, self.z = x, y, z

        def __sub__(self, o):
            return _V(self.x - o.x, self.y - o.y, self.z - o.z)

    class _T:
        def __init__(self, loc):
            self.location = loc

        def get_right_vector(self):
            return _V(1.0, 0.0, 0.0)

    class _WP:
        lane_width = 3.5
        lane_change = "LaneChange.None"
        speed_limit = 30.0

        def __init__(self, loc):
            self.transform = _T(loc)

    wp = _WP(_V(0.0, 0.0))
    orig = road.project
    road.project = lambda m, l: wp
    try:
        inside = road.lane_state(object(), _V(0.2, 0.0), 0.9)
        # 中心偏右 0.2 m + 半车宽 0.9 = 1.1，余 1.75-1.1 = 0.65
        assert abs(inside["margin"] - 0.65) < 1e-9
        assert inside["crossed"] is False

        out = road.lane_state(object(), _V(1.0, 0.0), 0.9)
        # 右向量指向 +x，故 -x 为左；偏移 +1.0 是向右越界。1.0 + 0.9 > 1.75 → 负余量
        assert out["margin"] < 0 and out["crossed"] is True
        # 该车道 LaneChange.None：两侧实线，越哪边都算骑轧实线
        assert out["solid_cross"] is True
    finally:
        road.project = orig


def test_lane_state_respects_one_sided_solid_line():
    """lane_change=Left 表示只能向左变道，右边界是实线。

    只判"是不是 None"会把这种路段当成两侧都能越，越过右侧实线就漏判——
    而 Town05 上这条路的 lane_change 恰好就是 Left。
    """
    from sim_evidence.adapters import road

    class _V:
        def __init__(self, x, y, z=0.0):
            self.x, self.y, self.z = x, y, z

        def __sub__(self, o):
            return _V(self.x - o.x, self.y - o.y, self.z - o.z)

    class _T:
        def __init__(self, loc):
            self.location = loc

        def get_right_vector(self):
            return _V(1.0, 0.0, 0.0)

    class _WP:
        lane_width = 3.5
        lane_change = "LaneChange.Left"
        road_id = 0

        def __init__(self, loc):
            self.transform = _T(loc)

    wp = _WP(_V(0.0, 0.0))
    orig = road.project
    road.project = lambda m, l: wp
    try:
        right = road.lane_state(object(), _V(1.0, 0.0), 0.9)   # 向右越界（off<0）
        left = road.lane_state(object(), _V(-1.0, 0.0), 0.9)   # 向左越界（off>0）
        assert right["crossed"] and right["solid_cross"] is True
        assert left["crossed"] and left["solid_cross"] is False
    finally:
        road.project = orig


def test_speed_limits_converts_mph_to_kmh():
    """Town05 标的是 55 mph。当 km/h 用会把限速放大 1.6 倍，超速永远判不出来。"""
    from sim_evidence.adapters import road

    class _M:
        def to_opendrive(self):
            return ('<OpenDRIVE><road id="0"><type s="0" type="town">'
                    '<speed max="55" unit="mph"/></type></road>'
                    '<road id="7"><type s="0" type="town">'
                    '<speed max="60" unit="km/h"/></type></road></OpenDRIVE>')

    lim = road.speed_limits(_M())
    assert abs(lim[0] - 88.512) < 0.01
    assert lim[7] == 60.0
