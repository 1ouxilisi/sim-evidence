"""在实例里跑：三档轮胎摩擦全力制动，测实际减速度。

用法（实例内，CARLA 服务已在 2000 端口）：
    /root/autodl-tmp/py310/bin/python deploy/calibrate-friction.py \
        --frictions 0.55,0.70,0.85 --out output/calib_friction.json

产出的是标定样本 [(场景摩擦, 实测最大减速度)]，随后：
    python -m sim_evidence.cli calibrate --samples output/calib_friction.json

这个脚本故意不复用适配器：适配器里 ego 是 IDM 跟车，最大减速度由场景
行为决定；标定要的是"轮胎能给出多少"，必须是全力制动到停这一件事。
混在一起，标定结果会被跟车行为污染。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

TIRE_FRICTION_SCALE_DEFAULT = 4.0


def _try_import():
    try:
        import carla  # noqa: F401
        return carla
    except Exception as exc:  # noqa: BLE001
        print(f"✗ 导入 carla 失败：{exc}", file=sys.stderr)
        print("  先跑 deploy/carla-smoke.sh 的第 3 步确认环境", file=sys.stderr)
        return None


def calibrate_one(carla, client, world, friction: float, scale: float,
                  v0_kmh: float, map_name: str) -> dict:
    bp_lib = world.get_blueprint_library()
    bp = bp_lib.filter("vehicle.tesla.model3")[0] if bp_lib.filter("vehicle.tesla.model3") \
        else bp_lib.filter("vehicle.*")[0]
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("地图上没有出生点")
    vehicle = world.spawn_actor(bp, spawn_points[3])
    try:
        world.tick()
        # 轮胎摩擦：四个轮子都要写，漏一个就成了三轮车
        value = float(friction) * float(scale)
        physics_ok = 0
        for wheel in vehicle.get_physics_control().wheels:
            wheel.tire_friction = value
            physics_ok += 1
        pc = vehicle.get_physics_control()
        vehicle.apply_physics_control(pc)

        # 先给到初速再松油门，避免用加速过程混进制动测量
        v0 = float(v0_kmh) / 3.6
        vehicle.set_target_velocity(carla.Vector3D(x=v0, y=0.0, z=0.0))
        for _ in range(20):
            world.tick()
        v_before = vehicle.get_velocity()
        v_start = math.sqrt(v_before.x ** 2 + v_before.y ** 2 + v_before.z ** 2)

        t0 = time.time()
        samples = []
        for _ in range(400):
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0,
                                                       hand_brake=False))
            world.tick()
            v = vehicle.get_velocity()
            speed = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
            samples.append((time.time() - t0, speed))
            if speed < 0.3:
                break
        # 用 v-t 线性段斜率取减速度：比"首末差/总时间"稳，
        # 后者会把轮胎抱死后的抖动也算成制动能力。
        seg = [(t, s) for t, s in samples if s > 0.3]
        if len(seg) < 5:
            raise RuntimeError("制动过程帧数太少，检查仿真步长是否固定")
        n = len(seg)
        mt = sum(t for t, _ in seg) / n
        ms = sum(s for _, s in seg) / n
        num = sum((t - mt) * (s - ms) for t, s in seg)
        den = sum((t - mt) ** 2 for t, _ in seg)
        decel = -num / den if den > 0 else 0.0
        return {
            "friction": float(friction),
            "scale": float(scale),
            "tire_friction_value": round(value, 3),
            "wheels_written": physics_ok,
            "v0_mps": round(v_start, 3),
            "max_decel_ms2": round(decel, 4),
            "frames": n,
            "map": map_name,
        }
    finally:
        try:
            vehicle.destroy()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--frictions", default="0.55,0.70,0.85")
    ap.add_argument("--scale", type=float, default=TIRE_FRICTION_SCALE_DEFAULT)
    ap.add_argument("--v0-kmh", type=float, default=60.0)
    ap.add_argument("--out", default="output/calib_friction.json")
    args = ap.parse_args()

    carla = _try_import()
    if carla is None:
        return 2
    frictions = [float(x) for x in args.frictions.split(",") if x.strip()]
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.load_world(args.map) if args.map else client.get_world()
    # 固定步长：变步长下 v-t 斜率会被帧间隔抖动污染
    settings = world.get_settings()
    settings.fixed_delta_seconds = 0.05
    settings.synchronous_mode = True
    world.apply_settings(settings)

    samples, rows = [], []
    for f in frictions:
        r = calibrate_one(carla, client, world, f, args.scale, args.v0_kmh,
                          world.get_map().name)
        rows.append(r)
        samples.append([f, r["max_decel_ms2"]])
        print(f"  friction={f:.2f}  tire={r['tire_friction_value']:.2f}  "
              f"decel={r['max_decel_ms2']:.3f} m/s²（{r['max_decel_ms2']/9.80665:.3f} g）")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"scale": args.scale, "v0_kmh": args.v0_kmh,
                   "samples": samples, "rows": rows}, fh, ensure_ascii=False, indent=2)
    print(f"\n写入 {args.out}")
    print(f"下一步：python -m sim_evidence.cli calibrate --samples {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
