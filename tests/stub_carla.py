"""CARLA Python API 的最小替身（仅测试用）。

道路几何做成一段圆弧（半径 120 m），因为这次要验的正是"弯道投影"：
直线路段的 bug 用圆弧一照就现形——直线偏移会把车摆到切线上、把前方车判成侧前方。

物理只做最简单的沿路积分，不追求真实，**不能**用来代替真实仿真验收。
"""
from __future__ import annotations

import math

ROAD_RADIUS = 120.0


class Vector3D:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def length(self):
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)


class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def __sub__(self, other):
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __add__(self, v):
        return Location(self.x + v.x, self.y + v.y, self.z + v.z)


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()

    def get_forward_vector(self):
        y = math.radians(self.rotation.yaw)
        return Vector3D(math.cos(y), math.sin(y), 0.0)

    def get_right_vector(self):
        # 标准平面坐标：右向量 = (sin, -cos)，与"左为正"的约定配套
        y = math.radians(self.rotation.yaw)
        return Vector3D(math.sin(y), -math.cos(y), 0.0)


class Waypoint:
    """圆弧上的一个点。s 为沿路里程，lane 正数在左（半径内），负数在右。"""

    def __init__(self, map_, s, lane=0, road_id=1):
        self.map = map_
        self.s = float(s)
        self.lane_id = int(lane)
        self.road_id = road_id
        self.lane_width = 3.5
        self.transform = map_.transform_at(self.s, self.lane_id)

    def next(self, distance):
        return [Waypoint(self.map, self.s + float(distance), self.lane_id, self.road_id)]

    def get_left_lane(self):
        if self.lane_id >= 1:
            return None
        return Waypoint(self.map, self.s, self.lane_id + 1, self.road_id)

    def get_right_lane(self):
        if self.lane_id <= -1:
            return None
        return Waypoint(self.map, self.s, self.lane_id - 1, self.road_id)


class TrafficManager:
    """TM 的最小替身：只记录调用，不模拟行为。"""

    def __init__(self, port=8000):
        self._port = port
        self.calls = []
        self.sync = False

    def set_synchronous_mode(self, value):
        self.sync = bool(value)
        self.calls.append(("sync", value))

    def get_port(self):
        return self._port

    def vehicle_percentage_speed_difference(self, actor, pct):
        self.calls.append(("speed_diff", round(float(pct), 2)))

    def ignore_lights_percentage(self, actor, pct):
        self.calls.append(("ignore_lights", pct))

    def auto_lane_change(self, actor, enabled):
        self.calls.append(("auto_lane_change", bool(enabled)))


class Map:
    name = "Town05"

    def transform_at(self, s, lane=0):
        """圆弧参数化：里程 s → 世界位姿，yaw 沿切线，lane 沿径向偏移。"""
        theta = float(s) / ROAD_RADIUS
        r = ROAD_RADIUS - float(lane) * 3.5
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        yaw = math.degrees(theta) + 90.0
        return Transform(Location(x, y, 0.0), Rotation(yaw=yaw))

    def get_spawn_points(self):
        return [self.transform_at(0.0, 0)]

    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        theta = math.atan2(location.y, location.x)
        if theta < 0:
            theta += 2 * math.pi
        r = math.hypot(location.x, location.y)
        lane = int(round((ROAD_RADIUS - r) / 3.5))
        return Waypoint(self, theta * ROAD_RADIUS, lane)


class VehicleControl:
    def __init__(self, throttle=0.0, brake=0.0, steer=0.0):
        self.throttle, self.brake, self.steer = throttle, brake, steer


class Blueprint:
    def __init__(self, bp_id):
        self.id = bp_id


class BlueprintLibrary:
    def __init__(self):
        self._bps = [Blueprint("vehicle.tesla.model3"), Blueprint("vehicle.audi.a2"), Blueprint("vehicle.truck")]

    def find(self, name):
        for b in self._bps:
            if b.id == name:
                return b
        return None

    def filter(self, pattern):
        prefix = pattern.replace("*", "")
        return [b for b in self._bps if b.id.startswith(prefix)]


class Actor:
    def __init__(self, world, blueprint, transform):
        self.world = world
        self.blueprint = blueprint
        self.id = world.next_id()
        self.transform = transform
        self.speed = 0.0
        self.target_velocity = Vector3D()
        self.control = VehicleControl()
        self.destroyed = False
        self.autopilot = False
        self.tm_port = None
        self.s = world.map.get_waypoint(transform.location).s

    def set_autopilot(self, enabled, tm_port=None):
        self.autopilot = bool(enabled)
        self.tm_port = tm_port

    def get_transform(self):
        return self.transform

    def set_transform(self, tf):
        self.transform = tf

    def get_velocity(self):
        fwd = self.transform.get_forward_vector()
        return Vector3D(fwd.x * self.speed, fwd.y * self.speed, 0.0)

    def set_target_velocity(self, v):
        self.target_velocity = v

    def apply_control(self, control):
        if self.target_velocity.length() > 0.01:
            self.speed = self.target_velocity.length()
            self.target_velocity = Vector3D()
        self.control = control

    def destroy(self):
        self.destroyed = True

    def step(self, dt):
        """沿路积分：位置由里程 s 反算，保证车始终贴着弯道。"""
        if self.destroyed:
            return
        if self.target_velocity.length() > 0.01:
            self.speed = self.target_velocity.length()
        elif self.autopilot:
            pass  # TM 接管：保持巡航速度
        else:
            self.speed = max(0.0, self.speed + (self.control.throttle * 3.0 - self.control.brake * 8.0) * dt)
        self.s += self.speed * dt
        self.transform = self.world.map.transform_at(self.s, 0)


class WorldSettings:
    def __init__(self):
        self.synchronous_mode = False
        self.fixed_delta_seconds = None


class World:
    def __init__(self):
        self.settings = WorldSettings()
        self.actors = []
        self.map = Map()
        self._id = 0
        self._bp_lib = BlueprintLibrary()

    def next_id(self):
        self._id += 1
        return self._id

    def get_settings(self):
        return self.settings

    def apply_settings(self, settings):
        self.settings = settings

    def get_blueprint_library(self):
        return self._bp_lib

    def get_map(self):
        return self.map

    def spawn_actor(self, blueprint, transform):
        actor = Actor(self, blueprint, transform)
        self.actors.append(actor)
        return actor

    def get_actors(self):
        return list(self.actors)

    def tick(self, seconds=None):
        dt = seconds or self.settings.fixed_delta_seconds or 0.05
        for a in self.actors:
            a.step(dt)


class Client:
    def __init__(self, host="127.0.0.1", port=2000):
        self.host, self.port = host, port
        self.timeout = 5.0
        self._world = World()

    def set_timeout(self, t):
        self.timeout = t

    def load_world(self, name):
        self._world.get_map().name = name
        return self._world

    def get_world(self):
        return self._world

    def get_trafficmanager(self, port=8000):
        if not hasattr(self, "_tm"):
            self._tm = TrafficManager(port)
        return self._tm
