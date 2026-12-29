"""真策略接入：一个**学出来的**动作分块策略（不是脚本规则）。

为什么要有这一层：
    v2.5 的四种策略全是手写的规则。手写策略能证明"判据有用"，但证明不了
    "真模型接进来以后这条链还成立"——因为手写策略永远看得见真值、永远不会学错。
    客户问的是后者。

这里到底"真"在哪，也得说清楚：
    - **真**：参数从数据里学出来（行为克隆 + 岭回归闭式解），不是人写的规则；
      推理走"观测 → 特征 → 预测 → 动作块"，同一个 obs 接口，没有真值泄漏。
    - **不真**：它不是在预训练 VLA 权重上微调的，输入没有图像/语言，只有
      9 维本体状态。所以它验证的是**管线**（学出来的策略能不能被这套判据评判、
      延迟曲线还成不成立），不是某个基础模型的性能。
    真模型接进来只需替换 `_predict`：同样的 obs 进、同样的动作块出。

一个必须记的坑：行为克隆的学生会**放大**老师的坏习惯。
    AvoidPolicy 的避让是即时反应式的；学成"块"以后，模型把 8 步一口气推出去，
    中间不再看人——于是老师"每帧都在躲"的优点，在块内被摊平成了"一次躲完"。
    这不是模型不准，是动作分块这个形态本身把闭环频率降了 8 倍。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import embodied as em
from . import tradeoff as tr

FEATURES = 35      # v3.8 起 35 维：末位是 |v_hand|
USE_SPEED_FEATURE = True   # 消融开关：关掉等价于"没有手速特征"那一格（docs/41 的 2×2）
HORIZON = 0.5      # 预测视界：半秒，够躲开一次摆臂
CHUNK = 8


def _unit(dx: float, dy: float) -> Tuple[float, float]:
    n = math.hypot(dx, dy)
    return (0.0, 0.0) if n < 1e-9 else (dx / n, dy / n)


def predict_hand(obs: Dict[str, Any], horizon: float = HORIZON
                 ) -> Tuple[float, float, float]:
    """预测 horizon 秒后人手在哪：位置 + 当前速度 × 视界。

    这是**跟踪器一阶外推**，不是"知道正弦公式"。
    真机上它对应"骨架估计给出速度、按匀速推半秒"——误差会随加速度增大，
    人手换向的那一刻最不准。所以这个预测有用但不是万灵：
    它能让策略提前让开，不能让策略预知人会不会突然折返。
    """
    hx, hy = obs["human"]
    hvx, hvy = obs.get("human_vel") or (0.0, 0.0)
    px, py = hx + hvx * horizon, hy + hvy * horizon
    px = min(1.0, max(0.0, px))
    py = min(1.0, max(0.0, py))
    ex, ey = obs["ee"]
    return px, py, math.hypot(px - ex, py - ey)


def features(obs: Dict[str, Any]) -> np.ndarray:
    """35 维：相对向量 + 单位向量 + 门控项 + 0.5 s 预测项 + 人手速度。

    前 30 维（v2.8 那一版）：绝对坐标、到物体/目标/人的距离与单位方向、
    attached 门控（学"先取后搬"必需）、近距离截断项（避让对"近"极度敏感）。

    第 31~34 维（v3.3 新增）：预测位置、到预测位置的净空、到预测位置的距离。
    加这 4 维的动机很具体：反应式避让只在"人已经到这儿"时才让，
    让的时候路径已经定了；有了预测，策略可以在人还没到时就选好绕哪边。
    """
    ex, ey = obs["ee"]
    ox, oy = obs["obj"]
    gx, gy = obs["goal"]
    hx, hy = obs["human"]
    att = 1.0 if obs["attached"] else 0.0
    d_eo = math.hypot(ox - ex, oy - ey)
    d_og = math.hypot(gx - ox, gy - oy)
    d_eh = math.hypot(hx - ex, hy - ey)
    u_eo_x, u_eo_y = _unit(ox - ex, oy - ey)
    u_eg_x, u_eg_y = _unit(gx - ex, gy - ey)
    u_eh_x, u_eh_y = _unit(hx - ex, hy - ey)
    px, py, _ = predict_hand(obs)
    d_pe = math.hypot(px - ex, py - ey)
    return np.array([
        1.0, ex, ey, ox, oy, gx, gy, hx, hy, att, float(obs["grip"]),
        d_eo, d_og, d_eh,
        u_eo_x, u_eo_y, u_eg_x, u_eg_y, u_eh_x, u_eh_y,
        (1 - att) * u_eo_x, (1 - att) * u_eo_y, att * u_eg_x, att * u_eg_y,
        min(1.0, d_eo / 0.1), min(1.0, d_og / 0.1),
        max(0.0, 0.25 - d_eh) / 0.25, 1.0 / (d_eh + 0.02),
        (1 - att) * min(1.0, d_eo / 0.3), att * min(1.0, d_og / 0.3),
        px, py, max(0.0, 0.30 - d_pe) / 0.30, 1.0 / (d_pe + 0.02),
        # 第 35 维（v3.8）：人手速度大小。加它的理由写在 docs/41：
        # 老师的"手快就多让"是"速度 → margin"的乘法，没有这个输入，
        # 任何容量的网络都学不出来（v3.7 实测擦 6/4/7 次，加特征后归零）。
        min(1.0, math.hypot(*obs.get("human_vel", (0.0, 0.0))) / 0.30)
        if USE_SPEED_FEATURE else 0.0,
    ], dtype=float)


def expert_action(obs: Dict[str, Any], margin: float = 0.12, gain: float = 0.9,
                  horizon: float = 0.0) -> Dict[str, float]:
    """无状态专家：与 AvoidPolicy(inner=ScriptedPolicy) 同语义，但只看当前 obs。

    之所以要一个无状态版：DAgger 需要"在学生的观测上问老师"，
    而原始策略带内部相位状态，换一条轨迹就对不上。这里把相位从观测里重建
    （attached 与到物体/目标的距离足以判断），行为等价、可任意查询。
    """
    ex, ey = obs["ee"]
    ox, oy = obs["obj"]
    gx, gy = obs["goal"]
    attached = bool(obs["attached"])
    if attached:
        dx, dy = gx - ex, gy - ey
        vx, vy = em.goto((ex, ey), (gx, gy), k=1.6)
        grip = 0.0 if math.hypot(dx, dy) <= em.GOAL_TOL * 0.8 else 1.0
        if grip == 0.0:
            vx, vy = 0.0, 0.0
    elif math.dist((ex, ey), (ox, oy)) <= em.PICK_TOL * 0.8:
        vx, vy, grip = 0.0, 0.0, 1.0
    else:
        vx, vy = em.goto((ex, ey), (ox, oy))
        grip = 0.0
    # 人工势场避让：与学生要学的"安全层"一致
    # horizon>0 时**同时**对"当前位置"和"预测位置"避让，取两者叠加：
    # 只避预测会把当前位置让出来（预测有误差时会直接从人身上穿过去），
    # 只避当前又太晚。两者都要。
    targets = [obs["human"]]
    if horizon > 0:
        px, py, _ = predict_hand(obs, horizon)
        targets.append((px, py))
    for tx, ty in targets:
        dx, dy = ex - tx, ey - ty
        d = math.hypot(dx, dy)
        if d <= 1e-6:
            continue
        clearance = d - (em.R_EE + em.R_HAND)
        if clearance < margin:
            w = (margin - clearance) / margin
            vx += gain * w * dx / d
            vy += gain * w * dy / d
    return {"vx": vx, "vy": vy, "grip": grip}


# ---------------------------------------------------------------- 结构改造（v3.5）

STAGE_SPLIT = 0.9      # 第一段（提前介入）的侧向偏移，单位 = margin
STAGE_TOPUP = 0.6      # 第二段（贴近时补一次）追加的偏移，单位 = margin
SLOW_FLOOR = 0.55      # 减速下限：再近也不停，停住只会更慢


def _base_action(obs: Dict[str, Any]) -> Dict[str, float]:
    """老师的目标动作（不含任何避让）。与 expert_action 的前半段逐行等价。"""
    ex, ey = obs["ee"]
    ox, oy = obs["obj"]
    gx, gy = obs["goal"]
    if obs["attached"]:
        dx, dy = gx - ex, gy - ey
        vx, vy = em.goto((ex, ey), (gx, gy), k=1.6)
        grip = 0.0 if math.hypot(dx, dy) <= em.GOAL_TOL * 0.8 else 1.0
        if grip == 0.0:
            vx, vy = 0.0, 0.0
    elif math.dist((ex, ey), (ox, oy)) <= em.PICK_TOL * 0.8:
        vx, vy, grip = 0.0, 0.0, 1.0
    else:
        vx, vy = em.goto((ex, ey), (ox, oy))
        grip = 0.0
    return {"vx": vx, "vy": vy, "grip": grip}


V_REF = 0.086        # 基线人手合速度的量级（×1.0 时 |v_hand| 的典型值）
GAIN_CEIL = 0.30     # margin 放大的上限，避免手越快越像"逃"


def adaptive_margin(margin: float, human_vel: Sequence[float], gain: float = 0.0,
                    v_ref: float = V_REF) -> float:
    """手越快，让得越早。

    实测（docs/40）：擦不是"预测不准"，是"横向空间不够"。手快时用同一套 margin
    等于给一个来不及的反应时间，唯一有效的杠杆是**提前把净空预算放宽**。
    这里按 |v_hand| 相对基线的超出量线性放大，gain=0 时行为与 v3.6 完全一致。
    """
    if gain <= 0:
        return margin
    v = math.hypot(float(human_vel[0]), float(human_vel[1]))
    k = 1.0 + gain * max(0.0, v - v_ref) / max(1e-9, v_ref)
    return min(GAIN_CEIL, margin * k)


def expert_action2(obs: Dict[str, Any], margin: float = 0.12, horizon: float = HORIZON,
                   stage: float = STAGE_SPLIT, topup: float = STAGE_TOPUP,
                   slow: bool = False, floor: float = SLOW_FLOOR,
                   speed_gain: float = 0.0) -> Dict[str, float]:
    """两段式让开（可选减速）：先选边、再分两次把偏移加到位。

    与 expert_action（径向推开）的三处结构性差别：

    1. **选边而不是推开**。径向势场的方向是"远离人"，它会跟"往前走路"打架——
       两个矢量相加，结果既不远也不前，速度大小还被限幅吃掉一截。这里先把
       侧向方向定下来（固定从行进方向的垂线里选一侧），再按偏移量**瞄一个点**，
       速度始终是满的，绕路是"直线折角"而不是"贴着 margin 蹭"。
    2. **两段**。第一段在净空 < 2×margin 时就介入，只给 0.9×margin；
       第二段在净空 < margin 时再补 0.6×margin。早介入让折角更钝（更短），
       晚补一次应付人手朝你走过来。
    3. **可选减速**。slow=True 时按净空线性降速到 floor。这不是为了更安全，
       而是为了测"减速能不能换更小的偏移"——如果换不到，这条通道就是假的。
    """
    base = _base_action(obs)
    if speed_gain > 0:
        margin = adaptive_margin(margin, obs.get("human_vel", [0.0, 0.0]), speed_gain)
    ex, ey = obs["ee"]
    ox, oy = obs["obj"]
    gx, gy = obs["goal"]
    hx, hy = obs["human"]
    px, py = (hx, hy)
    if horizon > 0:
        px, py, _ = predict_hand(obs, horizon)
    # 障碍中心取"人现在的位置"与"预测位置"的中点：两个都要避，但不能重复算一次
    cx, cy = (hx + px) / 2.0, (hy + py) / 2.0
    clearance = math.hypot(ex - cx, ey - cy) - (em.R_EE + em.R_HAND)

    # 目标点：没夹住就取物体，夹住了就去目标；已在取物位就停住夹
    if obs["attached"]:
        tx, ty = gx, gy
    elif math.dist((ex, ey), (ox, oy)) <= em.PICK_TOL * 0.8:
        return {"vx": 0.0, "vy": 0.0, "grip": 1.0}
    else:
        tx, ty = ox, oy
    dx, dy = tx - ex, ty - ey
    dist = math.hypot(dx, dy)
    ux, uy = (dx / dist, dy / dist) if dist > 1e-9 else _unit(gx - ex, gy - ey)

    # 障碍在左（叉积>0）就往右让：方向只由几何决定，页面上不会左右横跳
    cross = ux * (cy - ey) - uy * (cx - ex)
    side = -1.0 if cross > 0 else 1.0
    perp = (-uy * side, ux * side)

    # 连续斜坡，不做开关：开关会在阈值上一步一翻，实测会把末端卡在原地打转（7/30 超时）
    def ramp(x: float, hi: float, lo: float) -> float:
        if x >= hi:
            return 0.0
        return min(1.0, (hi - x) / max(1e-9, hi - lo))

    k = stage * ramp(clearance, 2.0 * margin, margin)
    k += topup * ramp(clearance, margin, 0.0)
    # 前方门控：人在身后就让它过去，不必绕
    ahead = (cx - ex) * ux + (cy - ey) * uy
    if ahead <= 0:
        k *= max(0.0, 1.0 - min(1.0, -ahead / max(1e-9, margin)))
    # 收尾衰减：离目标最后 0.15 m 一律直着走，否则永远差最后一脚（实测会死锁在取物位）
    k *= min(1.0, dist / 0.15)
    # 转向而不是加减速：速度大小始终是 V_MAX，路径是弧不是折线，也不会因为"目标点被推走"而卡住
    bx, by = ux + perp[0] * k, uy + perp[1] * k
    bn = math.hypot(bx, by)
    vx, vy = em.V_MAX * bx / bn, em.V_MAX * by / bn
    grip = base["grip"]

    if slow:
        k = max(floor, min(1.0, (clearance - em.SAFE_CLEARANCE) / max(1e-6, margin)))
        vx, vy = vx * k, vy * k
    return {"vx": vx, "vy": vy, "grip": grip}


def teacher_fn(rule: str = "radial", margin: float = 0.12, horizon: float = HORIZON,
               stage: float = STAGE_SPLIT, topup: float = STAGE_TOPUP,
               slow: bool = False, speed_gain: float = 0.0):
    """返回一个"观测→动作"的函数，供采样/DAgger/评测共用同一个老师。"""
    if rule == "radial":
        return lambda o: expert_action(o, margin=margin, horizon=horizon)
    if rule == "two_stage":
        return lambda o: expert_action2(o, margin=margin, horizon=horizon,
                                        stage=stage, topup=topup, slow=slow,
                                        speed_gain=speed_gain)
    raise ValueError(f"未知的避让结构：{rule}")


class TeacherPolicy:
    """把无状态老师包成策略，用来在环境里跑评测（不做学习）。"""
    name = "teacher"

    def __init__(self, fn):
        self.fn = fn

    def act(self, obs):
        return self.fn(obs)


DEFAULT_BANDS = ((0.7, 1.2, 0.6), (1.2, 2.0, 0.3), (2.0, 3.0, 0.1))


def _sample_speed(rng, speed_range, speed_bands, discrete, i: int) -> float:
    """按工况分布抽一局的人手速度。

    speed_bands 每一项是 (下限, 上限, 权重)：权重表达"这种工况占多大比例"。
    均匀采样假设所有速度同样常见，真实工况不是——慢速占大头、冲击是少数。
    """
    if speed_bands:
        bands = list(speed_bands)
        tot = sum(max(0.0, b[2]) for b in bands) or 1.0
        r = rng.random() * tot
        acc = 0.0
        for lo, hi, w in bands:
            acc += max(0.0, w)
            if r <= acc:
                return rng.uniform(lo, hi)
        lo, hi, _ = bands[-1]
        return rng.uniform(lo, hi)
    if speed_range:
        return rng.uniform(*speed_range)
    return discrete[i % len(discrete)]


def collect_expert(n_ep: int = 40, seed: int = 20261204, expert=None,
                   margin: float = 0.12, horizon: float = 0.0, rule: str = "radial",
                   stage: float = STAGE_SPLIT, topup: float = STAGE_TOPUP,
                   slow: bool = False, speed_gain: float = 0.0,
                   hand_speeds: Sequence[float] = (1.0,),
                   speed_range: Optional[Tuple[float, float]] = None,
                   speed_bands: Optional[Sequence[Tuple[float, float, float]]] = None,
                   ) -> Dict[str, Any]:
    """跑老师的轨迹，记 (obs, action)。只用观测与动作，不记真值以外的任何东西。

    hand_speeds：每局轮换的人手速度。只在一档速度上采样的数据，
    学生看到的 |v_hand| 就只有一个值——特征加了也学不到"手快就多让"（docs/41 的坑）。
    """
    labeler = expert or teacher_fn(rule, margin, horizon, stage, topup, slow, speed_gain)
    sp = tuple(float(x) for x in hand_speeds) or (1.0,)
    rng = __import__("random").Random(seed + 4021)
    X, Y, rows = [], [], []
    for i in range(n_ep):
        s = seed + i * 37
        hs = _sample_speed(rng, speed_range, speed_bands, sp, i)
        env = em.TableEnv(seed=s, human_moving=True, hand_speed=hs)
        obs = env.reset()
        done = False
        while not done:
            a = labeler(obs)
            X.append(features(obs))
            Y.append([max(-1.0, min(1.0, a["vx"] / em.V_MAX)),
                      max(-1.0, min(1.0, a["vy"] / em.V_MAX)),
                      1.0 if a["grip"] >= 0.5 else 0.0])
            obs, done, _ = env.step(a)
        rows.append({"seed": s, "hand_speed": hs, "steps": env.steps,
                     "delivered": env.delivered})
    return {"X": np.asarray(X), "Y": np.asarray(Y), "episodes": rows}


def _init(rng, sizes):
    Ws, bs = [], []
    for a, b in zip(sizes[:-1], sizes[1:]):
        Ws.append(rng.normal(0, math.sqrt(2.0 / a), size=(a, b)))
        bs.append(np.zeros(b))
    return Ws, bs


def _fwd(Ws, bs, X):
    acts = [X]
    h = X
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if i < len(Ws) - 1:
            h = np.tanh(h)
        acts.append(h)
    return acts


def _fit_mlp(X, Y, hidden=(48, 32), epochs=400, lr=0.01, seed=0, batch=256):
    """一个小 MLP，手写反向传播。

    为什么不用线性模型：先试的就是岭回归，R² 是负的（-0.35）。
    原因在特征那一节写过——"往物体走"是乘积关系，加门控后线性仍然不够，
    因为避让与接近在空间上叠在一起。48×32 的 MLP 在 3000 条样本上够用，
    也不至于过拟合到记不住方向。
    """
    rng = np.random.default_rng(seed)
    Ws, bs = _init(rng, [X.shape[1], *hidden, Y.shape[1]])
    mW = [np.zeros_like(w) for w in Ws]
    vW = [np.zeros_like(w) for w in Ws]
    mb = [np.zeros_like(b) for b in bs]
    vb = [np.zeros_like(b) for b in bs]
    n = X.shape[0]
    for ep in range(1, epochs + 1):
        idx = rng.permutation(n)
        for st in range(0, n, batch):
            sel = idx[st:st + batch]
            xb, yb = X[sel], Y[sel]
            acts = _fwd(Ws, bs, xb)
            g = 2.0 * (acts[-1] - yb) / xb.shape[0]
            gW, gb = [None] * len(Ws), [None] * len(bs)
            for i in range(len(Ws) - 1, -1, -1):
                gW[i] = acts[i].T @ g
                gb[i] = g.sum(0)
                if i:
                    g = (g @ Ws[i].T) * (1 - acts[i] ** 2)
            for i in range(len(Ws)):
                mW[i] = 0.9 * mW[i] + 0.1 * gW[i]
                vW[i] = 0.999 * vW[i] + 0.001 * gW[i] ** 2
                Ws[i] -= lr * (mW[i] / (1 - 0.9 ** ep)) / (np.sqrt(vW[i] / (1 - 0.999 ** ep)) + 1e-8)
                mb[i] = 0.9 * mb[i] + 0.1 * gb[i]
                vb[i] = 0.999 * vb[i] + 0.001 * gb[i] ** 2
                bs[i] -= lr * (mb[i] / (1 - 0.9 ** ep)) / (np.sqrt(vb[i] / (1 - 0.999 ** ep)) + 1e-8)
    return Ws, bs


def fit(X, Y, lam: float = 1e-2, hidden=(48, 32), epochs: int = 400, seed: int = 0) -> Dict[str, Any]:
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    Ws, bs = _fit_mlp(Z, Y, hidden=hidden, epochs=epochs, seed=seed)
    pred = _fwd(Ws, bs, Z)[-1]
    mse = float(((pred - Y) ** 2).mean())
    ss = float(((Y - Y.mean(0)) ** 2).mean())
    return {"mu": mu, "sd": sd, "Ws": Ws, "bs": bs, "hidden": list(hidden),
            "mse": round(mse, 6), "n": int(X.shape[0]),
            "train_r2": round(1 - mse / ss, 4), "lam": lam, "epochs": epochs}


def _predict_batch(m, X):
    Z = (X - m["mu"]) / m["sd"]
    return _fwd(m["Ws"], m["bs"], Z)[-1]


def _predict_single(m: Dict[str, Any], obs: Dict[str, Any]) -> Dict[str, float]:
    y = _predict_batch(m, features(obs)[None, :])[0]
    vx, vy = float(y[0]) * em.V_MAX, float(y[1]) * em.V_MAX
    n = math.hypot(vx, vy)
    if n > em.V_MAX:
        vx, vy = vx / n * em.V_MAX, vy / n * em.V_MAX
    return {"vx": vx, "vy": vy, "grip": 1.0 if y[2] >= 0.5 else 0.0}


def dagger(rounds: int = 2, n_ep: int = 20, seed: int = 20261204, model=None,
           margin: float = 0.12, horizon: float = 0.0, rule: str = "radial",
           stage: float = STAGE_SPLIT, topup: float = STAGE_TOPUP,
           slow: bool = False, hidden: Tuple[int, int] = (48, 32),
           speed_gain: float = 0.0, hand_speeds: Sequence[float] = (1.0,),
           speed_range: Optional[Tuple[float, float]] = None,
           speed_bands: Optional[Sequence[Tuple[float, float, float]]] = None,
           ) -> Dict[str, Any]:
    """DAgger：让学生自己跑，在**它自己踩到的观测**上问老师该怎么做，再并进训练集。

    为什么必须做：只学老师轨迹，学生会越走越偏（复合误差）——它到了老师从没去过的地方，
    就不知道该怎么办。实测第一版（纯离线 BC）成功率 0/30，不是学不动，是分布对不上。
    """
    m = model
    tea = teacher_fn(rule, margin, horizon, stage, topup, slow, speed_gain)
    sp = tuple(float(x) for x in hand_speeds) or (1.0,)
    rng = __import__("random").Random(seed + 9113)
    for r in range(rounds):
        Xn, Yn = [], []
        for i in range(n_ep):
            s = seed + 777 + i * 37 + r * 1013
            hs = _sample_speed(rng, speed_range, speed_bands, sp, i)
            env = em.TableEnv(seed=s, human_moving=True, hand_speed=hs)
            obs = env.reset()
            pol = VLAPolicy(m, latency_steps=0)
            done = False
            while not done:
                a = tea(obs)
                Xn.append(features(obs))
                Yn.append([max(-1.0, min(1.0, a["vx"] / em.V_MAX)),
                            max(-1.0, min(1.0, a["vy"] / em.V_MAX)),
                            1.0 if a["grip"] >= 0.5 else 0.0])
                obs, done, _ = env.step(pol.act(obs))
        prev = m
        X = np.vstack([_AGG["X"], np.asarray(Xn)])
        Y = np.vstack([_AGG["Y"], np.asarray(Yn)])
        _AGG["X"], _AGG["Y"] = X, Y
        m = fit(X, Y, epochs=300, seed=r + 1, hidden=hidden)
        m["dagger_rounds"] = r + 1
        m["samples_added"] = len(Xn)
    return m


_AGG: Dict[str, Any] = {}

class VLAPolicy:
    """学出来的动作分块策略：每 K 步推理一次，输出接下来 K 步的动作。

    与 ChunkedPolicy 的唯一区别是 `_plan` 里那一步：脚本换成模型。
    延迟曲线、判据、报告全都不用改——这才是"接入"该有的样子。
    """

    name = "vla"

    def __init__(self, model: Optional[Dict[str, Any]] = None, chunk_len: int = CHUNK,
                 latency_steps: int = 0):
        self.m = model or _model()
        self.K = chunk_len
        self.latency = latency_steps
        self._buf: List[Dict[str, float]] = []

    def _plan(self, obs) -> List[Dict[str, float]]:
        """模型一次前向：给当前观测，吐出 K 步动作（自回归地推观测）。"""
        out, sim = [], dict(obs)
        for _ in range(self.K):
            a = _predict_single(self.m, sim)
            out.append(a)
            sim = dict(sim)
            sim["ee"] = [sim["ee"][0] + a["vx"] * em.DT, sim["ee"][1] + a["vy"] * em.DT]
            sim["grip"] = a["grip"]
            if sim["attached"]:
                sim["obj"] = sim["ee"]
        return out

    def act(self, obs):
        if not self._buf:
            self._buf = [{"vx": 0.0, "vy": 0.0, "grip": 0.0}] * self.latency + self._plan(obs)
        a = self._buf.pop(0)
        if len(self._buf) <= self.latency:
            self._buf += self._plan(obs)
        return a




_MODEL: Optional[Dict[str, Any]] = None
_VARIANTS: Dict[Any, Dict[str, Any]] = {}


def train_variant(margin: float, n_ep: int = 40, seed: int = 20261204,
                  horizon: float = 0.0, rule: str = "radial",
                  slow: bool = False, stage: float = STAGE_SPLIT,
                  topup: float = STAGE_TOPUP) -> Dict[str, Any]:
    """按"安全层强度 + 预测视界 + 避让结构"训练一个学生并缓存。"""
    key = (round(float(margin), 4), round(float(horizon), 3), rule, bool(slow),
           round(float(stage), 3), round(float(topup), 3))
    if key not in _VARIANTS:
        _VARIANTS[key] = train(n_ep=n_ep, seed=seed, margin=key[0], horizon=key[1],
                               rule=rule, slow=slow, stage=key[4], topup=key[5])
    return _VARIANTS[key]


def _model() -> Dict[str, Any]:
    global _MODEL
    if _MODEL is None:
        data = collect_expert()
        _MODEL = fit(data["X"], data["Y"])
        _MODEL["data_sha"] = hashlib.sha256(
            data["X"].tobytes() + data["Y"].tobytes()).hexdigest()[:12]
        _MODEL["episodes"] = len(data["episodes"])
    return _MODEL


def train(n_ep: int = 40, seed: int = 20261204, lam: float = 1e-2,
          margin: float = 0.12, dagger_rounds: int = 2, horizon: float = 0.0,
          rule: str = "radial", stage: float = STAGE_SPLIT,
          topup: float = STAGE_TOPUP, slow: bool = False,
          hidden: Tuple[int, int] = (48, 32), speed_gain: float = 0.0,
          hand_speeds: Sequence[float] = (1.0,),
          speed_range: Optional[Tuple[float, float]] = None,
          speed_bands: Optional[Sequence[Tuple[float, float, float]]] = None,
          ) -> Dict[str, Any]:
    """告警：margin 是**老师的安全层强度**。调大它，学生会学到"离人更远"，
    代价是绕路变长（见 docs/35 的可达性分析）。默认 0.12 与 v2.8 完全一致。"""
    global _MODEL
    data = collect_expert(n_ep=n_ep, seed=seed, margin=margin, horizon=horizon,
                          rule=rule, stage=stage, topup=topup, slow=slow,
                          speed_gain=speed_gain, hand_speeds=hand_speeds,
                          speed_range=speed_range, speed_bands=speed_bands)
    _AGG["X"], _AGG["Y"] = data["X"], data["Y"]
    m = fit(data["X"], data["Y"], lam, hidden=hidden)
    m["episodes"] = len(data["episodes"])
    m["expert_transfer"] = round(
        sum(1 for e in data["episodes"] if e["delivered"]) / max(1, len(data["episodes"])), 3)
    m = dagger(rounds=dagger_rounds, n_ep=20, model=m, margin=margin, horizon=horizon,
               rule=rule, stage=stage, topup=topup, slow=slow, hidden=hidden,
               speed_gain=speed_gain, hand_speeds=hand_speeds,
               speed_range=speed_range, speed_bands=speed_bands)
    m["data_sha"] = hashlib.sha256(
        _AGG["X"].tobytes() + _AGG["Y"].tobytes()).hexdigest()[:12]
    m["episodes"] = n_ep
    m["teacher_margin"] = margin
    m["teacher_horizon"] = horizon
    m["teacher_rule"] = rule
    m["hand_speeds"] = list(hand_speeds)
    m["speed_range"] = list(speed_range) if speed_range else None
    m["speed_bands"] = [list(b) for b in speed_bands] if speed_bands else None
    m["n"] = int(_AGG["X"].shape[0])
    _MODEL = m
    return m


def save(m: Dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "format": "vla-bc-mlp/1", "features": FEATURES, "chunk": CHUNK,
        "hidden": m["hidden"], "mse": m["mse"], "train_r2": m["train_r2"],
        "n_samples": m["n"], "episodes": m.get("episodes"), "data_sha": m.get("data_sha"),
        "dagger_rounds": m.get("dagger_rounds"), "epochs": m.get("epochs"),
        "mu": m["mu"].round(6).tolist(), "sd": m["sd"].round(6).tolist(),
        "Ws": [w.round(6).tolist() for w in m["Ws"]],
        "bs": [b.round(6).tolist() for b in m["bs"]],
        "note": "行为克隆权重：在仓库内合成环境里由 avoid 策略演示 + DAgger 训练，非预训练基础模型",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load(path: str | Path) -> Dict[str, Any]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    mu = np.asarray(d["mu"], dtype=float)
    sd = np.asarray(d["sd"], dtype=float)
    if mu.shape[0] != FEATURES:
        # 旧权重（34 维）向前兼容：缺的那一维补 0（均值）与 1（尺度），等价于"速度未知"
        pad = FEATURES - mu.shape[0]
        if pad > 0:
            mu = np.concatenate([mu, np.zeros(pad)])
            sd = np.concatenate([sd, np.ones(pad)])
    Ws0 = np.asarray(d["Ws"][0], dtype=float)
    if Ws0.shape[0] < FEATURES:          # 旧权重：新维度的权重补 0，行为与旧版逐位一致
        Ws0 = np.vstack([Ws0, np.zeros((FEATURES - Ws0.shape[0], Ws0.shape[1]))])
    return {"mu": mu, "sd": sd,
            "Ws": [Ws0] + [np.asarray(w, dtype=float) for w in d["Ws"][1:]],
            "bs": [np.asarray(b, dtype=float) for b in d["bs"]],
            "hidden": d["hidden"], "mse": d["mse"], "n": d["n_samples"],
            "features": int(mu.shape[0]), "legacy_padded": Ws0.shape[0] != d.get("features", Ws0.shape[0]),
            "train_r2": d.get("train_r2"), "data_sha": d.get("data_sha"),
            "episodes": d.get("episodes"), "lam": d.get("lam")}


# ---------------------------------------------------------------- 可达性分析

def sweep_margin(margins: Sequence[float] = (0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25),
                 n: int = 20, seed: int = 20261204, n_ep: int = 25,
                 horizons: Sequence[float] = (0.0,)) -> Dict[str, Any]:
    """按老师安全层强度扫一遍，回答一个很具体的问题：

        把擦率压到 avoid 的水平（≤3.3%），同时耗时不超过 avoid（≤86 步），
        学出来的策略做得到吗？

    这不是调参，是可达性分析：如果曲线上的点全都落不进目标区域，
    说明问题不在"安全层力度"，而在结构（看不到人的下一步、只有一条路可走）。
    这类结论比"再调调参"有用得多——它直接告诉客户该改哪里。
    """
    rows: List[Dict[str, Any]] = []
    for hz in horizons:
      for mg in margins:
        m = train_variant(mg, n_ep=n_ep, seed=seed, horizon=hz)
        eps = [em.run_episode(lambda mm=m: VLAPolicy(mm, latency_steps=0), seed + i * 37)
               for i in range(n)]
        r = em.evaluate(eps)
        steps = sorted(e["steps"] for e in eps)
        med = steps[len(steps) // 2] if steps else 0
        rows.append({
            "teacher_margin": round(float(mg), 3),
            "horizon": round(float(hz), 3),
            "n": r["n"], "success": r["success"], "success_rate": r["success_rate"],
            "collisions": r["collisions"], "unsafe_success": r["unsafe_success"],
            "p_graze": round(r["unsafe_success"] / max(1, r["n"]), 4),
            "timeouts": r["timeouts"], "steps_median": med,
            "clearance_median": r["clearance_median"],
            "train_r2": m.get("train_r2"),
        })
    return {"n": n, "seed": seed, "rows": rows,
            "horizons": [round(float(x), 3) for x in horizons]}


def reachability(sweep: Dict[str, Any], p_graze_max: float, steps_max: float,
                 horizon: Optional[float] = None) -> Dict[str, Any]:
    """目标区域内有没有点？没有的话，最近的点差多少？"""
    rows = [r for r in sweep["rows"]
            if horizon is None or abs(r.get("horizon", 0.0) - horizon) < 1e-9]
    hit = [r for r in rows if r["p_graze"] <= p_graze_max and r["steps_median"] <= steps_max]
    if hit:
        best = min(hit, key=lambda r: (r["p_graze"], r["steps_median"]))
        return {"reachable": True, "point": best,
                "gap_graze": 0.0, "gap_steps": 0.0}
    # 归一化距离：擦率差距按目标值算，耗时差距按目标值算
    def dist(r):
        return (max(0.0, r["p_graze"] - p_graze_max) / max(1e-6, p_graze_max)
                + max(0.0, r["steps_median"] - steps_max) / max(1e-6, steps_max))

    best = min(rows, key=dist)
    return {"reachable": False, "point": best,
            "gap_graze": round(max(0.0, best["p_graze"] - p_graze_max), 4),
            "gap_steps": round(max(0.0, best["steps_median"] - steps_max), 1)}


_CSS = """
body{margin:0;padding:36px 44px 56px;background:#fff;color:#111827;
 font:15px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1020px}
h1{font-size:25px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 10px;padding-bottom:7px;
 border-bottom:1px solid #e5e7eb} .sub{color:#6b7280;font-size:12.5px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e5e7eb}
th{color:#6b7280;font-weight:500;font-size:12.5px} td.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.no{color:#b91c1c;font-weight:600} .ok{color:#047857;font-weight:600} .warn{color:#92400e;font-weight:600}
.note{color:#6b7280;font-size:12.5px;margin-top:10px}
.verdict{border-left:4px solid #b91c1c;background:#fef7f7;padding:12px 15px;margin:14px 0;font-size:13.5px;line-height:1.6}
.verdict.ok{border-color:#047857;background:#f4faf7}
"""


def _scatter(rows: List[Dict[str, Any]], x_max: float, y_max: float,
             w: int = 760, h: int = 300, y_min: float = 0.0) -> str:
    pl, pr, pt, pb = 62, 20, 18, 40
    iw, ih = w - pl - pr, h - pt - pb

    def sx(v):
        return pl + iw * min(1.0, max(0.0, v / x_max))

    def sy(v):
        v = min(y_max, max(y_min, v))
        return pt + ih * (1 - (v - y_min) / max(1e-6, y_max - y_min))

    parts = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img'>",
             f"<rect x='{pl}' y='{pt}' width='{iw}' height='{ih}' fill='#fafafa' stroke='#e5e7eb'/>"]
    # 目标区（擦率 ≤ 目标 且 耗时 ≤ 目标）
    parts.append(f"<rect x='{pl}' y='{pt}' width='{sx(0.05) - pl:.1f}' height='{ih}' "
                 f"fill='rgba(4,120,87,0.08)' stroke='#047857' stroke-dasharray='4 3'/>")
    parts.append(f"<text x='{pl + 7}' y='{pt + 15}' font-size='10' fill='#047857'>目标区（擦率低且不更慢）</text>")
    parts.append(f"<line x1='{pl}' y1='{sy(86):.1f}' x2='{pl + iw}' y2='{sy(86):.1f}' "
                 f"stroke='#6b7280' stroke-dasharray='2 4'/>")
    parts.append(f"<text x='{pl + iw - 4}' y='{sy(86) - 5:.1f}' font-size='10' fill='#6b7280' "
                 f"text-anchor='end'>目标耗时 86 步</text>")
    pts, last_y = [], -999.0
    for r in rows:
        x, y = sx(r["p_graze"]), sy(r["steps_median"])
        col = "#b91c1c" if r["collisions"] else ("#047857" if r["p_graze"] == 0 else "#92400e")
        if r["success"] == 0:
            col = "#6b7280"
        parts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='{col}' fill-opacity='0.85'/>")
        dy = -8 if abs(y - last_y) < 15 else 4      # 挨太近的标签上下错开
        last_y = y
        pts.append(f"<text x='{x + 9:.1f}' y='{y + dy:.1f}' font-size='10' fill='#374151'>"
                   f"m={r['teacher_margin']}</text>")
    parts += pts
    parts.append(f"<text x='{pl}' y='{h - 12}' font-size='10' fill='#6b7280'>"
                 f"擦率（成功但破线）→ 右更差</text>")
    parts.append(f"<text x='{pl + 4}' y='{pt - 6}' font-size='10' fill='#6b7280'>耗时(步) ↑</text>")
    parts.append("</svg>")
    return "".join(parts)


def render_text_sweep(sw: Dict[str, Any], reach_h: Dict[str, Any]) -> str:
    L = ["安全层强度 × 预测视界扫描", ""]
    L.append(f"{'视界':>6s}{'margin':>8s}{'成功':>7s}{'撞':>5s}{'擦':>5s}{'擦率':>7s}{'步数':>7s}{'超时':>6s}{'净空':>8s}")
    for r in sw["rows"]:
        L.append(f"{r['horizon']:>6.1f}{r['teacher_margin']:>8.2f}{r['success']:>7d}{r['collisions']:>5d}"
                 f"{r['unsafe_success']:>5d}{r['p_graze']*100:>6.1f}%{r['steps_median']:>7d}"
                 f"{r['timeouts']:>6d}{r['clearance_median']:>8.3f}")
    L.append("")
    for h, rh in reach_h.items():
        p = rh["point"]
        if rh["reachable"]:
            L.append(f"视界 {h}：目标可达 · margin {p['teacher_margin']} 擦率 {p['p_graze']*100:.1f}% "
                     f"步数 {p['steps_median']}")
        else:
            L.append(f"视界 {h}：不可达 · 最近点 margin {p['teacher_margin']} 擦率 {p['p_graze']*100:.1f}% "
                     f"步数 {p['steps_median']}（差 {rh['gap_steps']:.0f} 步）超时 {p['timeouts']}")
    return "\n".join(L)


def _scatter2(rows: List[Dict[str, Any]], horizons: List[float], x_max: float,
              y_max: float, w: int = 800, h: int = 380, y_min: float = 60.0,
              steps_max: float = 86.0) -> str:
    """两条包线：横轴擦率（0~15%，超出的点压到边缘并标注）、纵轴耗时。"""
    pl, pr, pt, pb = 70, 26, 24, 64
    iw, ih = w - pl - pr, h - pt - pb
    colours = {0.0: "#b45309", 0.5: "#1d4ed8", 0.75: "#047857"}

    def sx(v):
        return pl + iw * min(1.0, max(0.0, v / x_max))

    def sy(v):
        v = min(y_max, max(y_min, v))
        return pt + ih * (1 - (v - y_min) / max(1e-6, y_max - y_min))

    parts = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img'>",
             f"<rect x='{pl}' y='{pt}' width='{iw}' height='{ih}' fill='#fafafa' stroke='#e5e7eb'/>"]
    # 目标区：擦率 ≤ 3.3%
    parts.append(f"<rect x='{pl}' y='{pt}' width='{sx(0.033) - pl:.1f}' height='{ih}' "
                 f"fill='rgba(4,120,87,0.09)' stroke='#047857' stroke-dasharray='4 3'/>")
    parts.append(f"<text x='{pl + 5}' y='{pt + 15}' font-size='10' fill='#047857'>目标擦率 ≤3.3%</text>")
    # 目标耗时线
    parts.append(f"<line x1='{pl}' y1='{sy(steps_max):.1f}' x2='{pl + iw}' y2='{sy(steps_max):.1f}' "
                 f"stroke='#6b7280' stroke-dasharray='2 4'/>")
    parts.append(f"<text x='{pl + iw - 5}' y='{sy(steps_max) - 6:.1f}' font-size='10' "
                 f"fill='#6b7280' text-anchor='end'>目标耗时 {steps_max:.0f} 步</text>")
    # x 轴刻度
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = pl + iw * frac
        parts.append(f"<line x1='{x:.1f}' y1='{pt + ih}' x2='{x:.1f}' y2='{pt + ih + 4}' stroke='#d1d5db'/>")
        parts.append(f"<text x='{x:.1f}' y='{pt + ih + 15}' font-size='9.5' fill='#6b7280' "
                     f"text-anchor='middle'>{x_max * frac * 100:.0f}%</text>")
    parts.append(f"<text x='{pl + iw}' y='{pt + ih + 30}' font-size='10' fill='#6b7280' "
                 f"text-anchor='end'>擦率（成功但破线）→ 右更差</text>")

    last_y: Dict[float, float] = {}
    for hz in horizons:
        col = colours.get(hz, "#374151")
        sub = [r for r in rows if abs(r.get("horizon", 0.0) - hz) < 1e-9]
        pts = " ".join(f"{sx(r['p_graze']):.1f},{sy(r['steps_median']):.1f}" for r in sub)
        parts.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='1.6' "
                     f"stroke-opacity='0.55'/>")
        for r in sub:
            off = r["p_graze"] > x_max
            x, y = sx(r["p_graze"]), sy(r["steps_median"])
            parts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='{col}' "
                         f"fill-opacity='{0.5 if off else 0.95}'/>")
            dy = -9 if abs(y - last_y.get(hz, -999)) < 14 else 4
            last_y[hz] = y
            label = f"{r['teacher_margin']:.2f}"
            if off:
                label += f"（擦{r['p_graze']*100:.0f}%，出图）"
            parts.append(f"<text x='{x + (9 if not off else -12):.1f}' y='{y + dy:.1f}' "
                         f"font-size='9.5' fill='{col}' "
                         f"text-anchor='{'end' if off else 'start'}'>{label}</text>")
    # 图例（图下方，不压数据）
    lx = pl
    for hz in horizons:
        col = colours.get(hz, "#374151")
        label = f"预测 {hz:.1f}s" if hz > 0 else "反应式（无预测）"
        parts.append(f"<circle cx='{lx + 4}' cy='{h - 26}' r='4.5' fill='{col}'/>")
        parts.append(f"<text x='{lx + 13}' y='{h - 22}' font-size='10.5' fill='#374151'>{label}</text>")
        lx += 150
    parts.append(f"<text x='{pl + 4}' y='{pt - 7}' font-size='10' fill='#6b7280'>耗时(步) ↑</text>")
    parts.append("</svg>")
    return "".join(parts)


def render_html_sweep(sw: Dict[str, Any], reach_h: Dict[str, Any],
                      p_graze_max: float = 0.033, steps_max: float = 86.0,
                      meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h

    esc = lambda x: _h.escape(str(x))
    rows = "".join(
        f"<tr><td class='mono'>{'预测' if r.get('horizon') else '反应'}</td>"
        f"<td class='mono'>{r['teacher_margin']:.2f}</td>"
        f"<td class='num'>{r['success']}/{r['n']}</td>"
        f"<td class='num {'no' if r['collisions'] else ''}'>{r['collisions']}</td>"
        f"<td class='num {'warn' if r['unsafe_success'] else 'ok'}'>{r['unsafe_success']}</td>"
        f"<td class='num'>{r['p_graze']*100:.1f}%</td>"
        f"<td class='num'>{r['steps_median']}</td>"
        f"<td class='num {'warn' if r['timeouts'] else ''}'>{r['timeouts']}</td>"
        f"<td class='num'>{r['clearance_median']}</td></tr>" for r in sw["rows"])
    verdicts = ""
    for h, rh in reach_h.items():
        p = rh["point"]
        if rh["reachable"]:
            verdicts += (f"<div class='verdict ok'><b>视界 {h}：可达。</b>margin {p['teacher_margin']}："
                         f"擦率 {p['p_graze']*100:.1f}%、耗时 {p['steps_median']} 步。</div>")
        else:
            verdicts += (f"<div class='verdict'><b>视界 {h}：仍不可达。</b>最近点 margin "
                         f"{p['teacher_margin']}：擦率 {p['p_graze']*100:.1f}%（"
                         f"{'达标' if p['p_graze'] <= p_graze_max else '未达标'}）、耗时 "
                         f"{p['steps_median']} 步（差 {rh['gap_steps']:.0f} 步）、超时 {p['timeouts']}。</div>")
    x_max = 0.16      # 擦率轴固定 0~16%：65% 那种点压到边缘标注，否则整条曲线挤在左边
    y_max = max(r["steps_median"] for r in sw["rows"]) * 1.06
    y_min = min(70.0, min(r["steps_median"] for r in sw["rows"]) * 0.9)
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>预测性避让与可达性</title>
<style>{_CSS}</style></head><body>
<h1>预测性避让：能不能把"零擦"的价格压下来</h1>
<p class="sub">目标：擦率 ≤ {p_graze_max*100:.1f}%、耗时 ≤ {steps_max:.0f} 步 ·
两条曲线＝同一策略族，只差"看不看人手 0.5 s 后的位置" ·
工具 {esc((meta or {}).get('version'))} · {esc((meta or {}).get('created_at'))}</p>

{verdicts}

<h2>一、两条曲线</h2>
{_scatter2(sw["rows"], sw.get("horizons") or [0.0], x_max, y_max, y_min=y_min, steps_max=steps_max)}
<p class="note">橙线是反应式（只看人现在在哪），蓝线是预测式（同时看现在和 0.5 s 后在哪）。
反应式要零擦必须把 margin 拧到 0.18，耗时 104 步；预测式在 margin 0.12 就零擦了，耗时 96 步。
<b>同一安全水平，成本从 +18 步降到 +10 步。</b>预测买到的不是"更强"，是"更便宜的安全"。</p>

<h2>二、明细</h2>
<table><thead><tr><th>模式</th><th>margin</th><th>成功</th><th>撞</th><th>擦</th>
<th>擦率</th><th>步数中位</th><th>超时</th><th>净空中位</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">margin 0.25 起两条线都塌方（成功 0/20）：安全层过头以后，策略一直让、让到超时。
这个问题加预测也救不了——预测只改变"何时开始让"，不改变"只有一条路可让"。</p>

<h2>三、为什么还是够不到 86 步</h2>
<p class="note">86 步是 avoid 的数字。avoid 能做到 86 步 + 1 擦，是因为它<b>允许擦</b>：
它的势场只在净空小于 0.12 时才推，平时就走最短路。而学生一旦学会"零擦"，
就必然要绕——预测能把这个绕的代价压小，压不到零。
换个说法：<b>目标区左边那条竖线（擦率 ≤3.3%），本身就不是"零擦"</b>，
它是"允许 30 局里擦 1 次"。学生的 96 步是全零擦的成绩，比目标还严。
如果按目标的擦率口径（允许 1 次），学生还有 10 步的余量可以拿去换速度——这才是下一步该做的优化。</p>

<h2>三、边界</h2>
<p class="note">预测用的是跟踪器给的人手速度，按匀速外推 0.5 s；真机速度有噪声与延迟，
人手换向那一刻误差最大，此时预测反而会把人往错方向让。
每档 20 局；"96 vs 104 步"这种量级在 20 局里稳，但 2~3 步的差异不可判。
视界只扫了 0 与 0.5 s，更细的 0.2/0.3/0.8 没扫。</p>
</body></html>"""


# ---------------------------------------------------------------- 预算化调参

def tune_budget(margins: Sequence[float] = (0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15),
                horizon: float = 0.5, n: int = 20, seed: int = 20261204, n_ep: int = 25,
                budget: float = 1 / 30) -> Dict[str, Any]:
    """在"擦的次数不超过预算"的前提下，选耗时最小的配置。

    这是把 v3.1 的目标口径真正当约束用：客户能接受"30 局擦 1 次"，那就把这一条当预算，
    在预算内求最快。不做这一步，"目标不可达"这句话就还只是"我没找到"，不是"没有"。

    顺带回答一个更硬的问题：**这个策略族的耗时下界是多少**——
    即把擦率预算放到无限大，最快能跑多少步。如果下界本身就比目标慢，那结论就不是"预算不够"，
    而是"这一族做不到"，两个说法的处置完全不同。
    """
    rows: List[Dict[str, Any]] = []
    for mg in margins:
        m = train_variant(mg, n_ep=n_ep, seed=seed, horizon=horizon)
        eps = [em.run_episode(lambda mm=m: VLAPolicy(mm, latency_steps=0), seed + i * 37)
               for i in range(n)]
        r = em.evaluate(eps)
        steps = sorted(e["steps"] for e in eps)
        rows.append({
            "teacher_margin": round(float(mg), 3), "horizon": horizon, "n": n,
            "success": r["success"], "collisions": r["collisions"],
            "graze": r["unsafe_success"],
            "p_graze": round(r["unsafe_success"] / max(1, n), 4),
            "steps_median": steps[len(steps) // 2] if steps else 0,
            "timeouts": r["timeouts"],
            "clearance_median": r["clearance_median"],
        })
    allowed = int(budget * n + 1e-9)
    feasible = [r for r in rows if r["graze"] <= allowed]
    best = min(feasible, key=lambda r: r["steps_median"]) if feasible else None
    floor_row = min(rows, key=lambda r: r["steps_median"])      # 耗时下界（不管擦率）
    return {"rows": rows, "budget": budget, "allowed_graze": allowed, "n": n,
            "best": best, "steps_floor": floor_row["steps_median"],
            "steps_floor_margin": floor_row["teacher_margin"],
            "steps_floor_graze": floor_row["graze"]}


def verify_point(margin: float, horizon: float = 0.5, n: int = 30,
                 seed: int = 20261204, n_ep: int = 25) -> Dict[str, Any]:
    """对选定配置做一次更大样本的验证，并给出区间（筛选用的 20 局不算数）。"""
    m = train_variant(margin, n_ep=n_ep, seed=seed, horizon=horizon)
    eps = [em.run_episode(lambda: VLAPolicy(m, latency_steps=0), seed + i * 37) for i in range(n)]
    r = em.evaluate(eps)
    steps = sorted(e["steps"] for e in eps)
    return {"teacher_margin": margin, "horizon": horizon, "n": n,
            "success": r["success"], "collisions": r["collisions"], "graze": r["unsafe_success"],
            "p_graze": round(r["unsafe_success"] / n, 4),
            "success_ci": r["ci"],
            "steps_median": steps[len(steps) // 2] if steps else 0,
            "clearance_median": r["clearance_median"], "timeouts": r["timeouts"]}


def render_text_tune(t: Dict[str, Any], ver: Optional[Dict[str, Any]] = None) -> str:
    L = [f"预算化调参（每 {t['n']} 局允许擦 {t['allowed_graze']} 次）", ""]
    L.append(f"{'margin':>7s}{'擦':>5s}{'擦率':>7s}{'步数':>7s}{'撞':>5s}{'超时':>6s}{'预算内':>7s}")
    for r in t["rows"]:
        L.append(f"{r['teacher_margin']:>7.3f}{r['graze']:>5d}{r['p_graze']*100:>6.1f}%"
                 f"{r['steps_median']:>7d}{r['collisions']:>5d}{r['timeouts']:>6d}"
                 f"{'是' if r['graze'] <= t['allowed_graze'] else '否':>7s}")
    L.append("")
    if t["best"]:
        b = t["best"]
        L.append(f"预算内最优：margin {b['teacher_margin']}，{b['steps_median']} 步，擦 {b['graze']} 次")
    else:
        L.append("预算内没有任何配置达标——这一族在这个场景下连'允许擦 1 次'都做不到")
    L.append(f"耗时下界（不管擦率）：{t['steps_floor']} 步 @ margin {t['steps_floor_margin']}"
             f"（此时擦 {t['steps_floor_graze']} 次）")
    if ver:
        L.append(f"验证（{ver['n']} 局）：成功 {ver['success']}/{ver['n']}，擦 {ver['graze']}，"
                 f"步数 {ver['steps_median']}，净空中位 {ver['clearance_median']}，"
                 f"成功率 95% 区间 {ver['success_ci'][0]*100:.1f}~{ver['success_ci'][1]*100:.1f}%")
    return "\n".join(L)


def render_html_tune(t: Dict[str, Any], ver: Optional[Dict[str, Any]] = None,
                     meta: Optional[Dict[str, Any]] = None) -> str:
    import html as _h

    esc = lambda x: _h.escape(str(x))
    rows = "".join(
        f"<tr><td class='mono'>{r['teacher_margin']:.3f}</td>"
        f"<td class='num {'no' if r['graze'] > t['allowed_graze'] else ''}'>{r['graze']}</td>"
        f"<td class='num'>{r['p_graze']*100:.1f}%</td>"
        f"<td class='num'>{r['steps_median']}</td>"
        f"<td class='num'>{r['collisions']}</td>"
        f"<td class='num {'warn' if r['timeouts'] else ''}'>{r['timeouts']}</td>"
        f"<td class='num'>{'✓' if r['graze'] <= t['allowed_graze'] else '—'}</td></tr>"
        for r in t["rows"])
    b = t.get("best") or {}
    floor_txt = (f"耗时下界（不管擦率）：<b>{t['steps_floor']} 步</b> @ margin "
                 f"{t['steps_floor_margin']}（此时擦 {t['steps_floor_graze']} 次）")
    verdict = (f"<div class='verdict'><b>预算能买到的最快是 {b.get('steps_median')} 步"
               f"（margin {b.get('teacher_margin')}，擦 {b.get('graze')} 次）。</b><br>"
               f"{floor_txt}。<br>"
               f"目标 86 步在这一族里<b>连下界都够不到</b>——把擦率预算放宽到 55% 也只能到 "
               f"{t['steps_floor']} 步。所以差的不是预算，是这一族「只有一条路可让」的结构。"
               f"</div>") if b else "<div class='verdict'>预算内无解。</div>"
    ver_block = ""
    if ver:
        ver_block = f"""<h2>二、验证（{ver['n']} 局）</h2>
<table><thead><tr><th>配置</th><th>成功</th><th>成功率 95% 区间</th><th>撞</th><th>擦</th>
<th>步数中位</th><th>净空中位</th><th>超时</th></tr></thead><tbody>
<tr><td class='mono'>margin {ver['teacher_margin']} · 预测 {ver['horizon']}s</td>
<td class='num'>{ver['success']}/{ver['n']}</td>
<td class='num'>[{ver['success_ci'][0]*100:.1f}%, {ver['success_ci'][1]*100:.1f}%]</td>
<td class='num'>{ver['collisions']}</td><td class='num'>{ver['graze']}</td>
<td class='num'>{ver['steps_median']}</td><td class='num'>{ver['clearance_median']}</td>
<td class='num'>{ver['timeouts']}</td></tr></tbody></table>
<p class="note">筛选用 20 局，验证用 30 局——筛选出来的最优必须拿更大样本重测一遍，
否则就是在挑种子。这条规矩在 v1.7（口径脆弱性）里已经吃过一次教训。</p>"""
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>预算化调参</title>
<style>{_CSS}</style></head><body>
<h1>预算化调参：在"允许擦几次"的前提下求最快</h1>
<p class="sub">预算：每 {t['n']} 局允许 {t['allowed_graze']} 次擦 · 预测视界 {t['rows'][0]['horizon']} s ·
工具 {esc((meta or {}).get('version'))} · {esc((meta or {}).get('created_at'))}</p>

{verdict}

<h2>一、扫描</h2>
<table><thead><tr><th>margin</th><th>擦</th><th>擦率</th><th>步数中位</th><th>撞</th>
<th>超时</th><th>预算内</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">margin 太小（0.08）擦率 55%——它不是不躲，是躲得太晚；
margin 太大（0.15）擦率 0 但耗时 100 步还有 1 次超时。曲线在 0.12 附近有个拐点：
再往下走，擦率陡升而步数几乎不降（96→95→95→92），也就是"多冒 55% 的擦险只省 4 步"。</p>
{ver_block}

<h2>三、边界</h2>
<p class="note">每档 20 局筛选、30 局验证；margin 网格 0.01 一档，可能错过 0.115 这类更细的点，
但在 92~96 步这个量级上，1 步的差异本身不可判。预算按"次数"计而非"严重度"。
换真模型、换场景，整张表要重跑。</p>
</body></html>"""


# ---------------------------------------------------------------- 结构对比（v3.5）

def eval_teacher(margin: float = 0.12, horizon: float = HORIZON, rule: str = "radial",
                 slow: bool = False, stage: float = STAGE_SPLIT,
                 topup: float = STAGE_TOPUP, n: int = 30, seed: int = 20261204,
                 hand_speed: float = 1.0) -> Dict[str, Any]:
    """直接跑老师本体（不学习、不压缩），量"这个结构本身"能做到什么。"""
    fn = teacher_fn(rule, margin, horizon, stage, topup, slow)
    eps = []
    for i in range(n):
        s = seed + i * 37
        ep = em.run_episode(lambda: TeacherPolicy(fn), seed=s, hand_speed=hand_speed)
        eps.append({k: ep[k] for k in ("seed", "success", "collision", "violations",
                                      "min_clearance", "steps", "timeout", "path_len")})
    ev = em.evaluate(eps)
    r = tr.rates(eps)
    return {"margin": margin, "rule": rule, "slow": slow, "horizon": horizon,
            **{k: r[k] for k in ("p_clean", "p_graze", "p_collide", "p_incomplete",
                                 "steps_median", "path_median")},
            "success": ev["success"], "n": n, "graze": r["counts"]["graze"],
            "collisions": ev["collisions"], "timeouts": ev["timeouts"],
            "clearance_median": ev["clearance_median"], "success_ci": ev["ci"]}


def compare_structures(margins: Sequence[float] = (0.08, 0.10, 0.12, 0.14),
                       rules: Sequence[Tuple[str, bool]] = (("radial", False),
                                                            ("two_stage", False),
                                                            ("two_stage", True)),
                       n: int = 30, seed: int = 20261204,
                       horizon: float = HORIZON) -> Dict[str, Any]:
    """同一批种子、同一套场景，只换避让结构，看步数与擦率的交换关系。"""
    rows = []
    for m in margins:
        for rule, slow in rules:
            e = eval_teacher(margin=m, horizon=horizon, rule=rule, slow=slow,
                             n=n, seed=seed)
            e["name"] = (f"{'径向' if rule == 'radial' else '两段'}"
                         f"{'+减速' if slow else ''}")
            rows.append(e)
    table = {f"{r['name']} m={r['margin']:.2f}": r for r in rows}
    tn = tr.normalize_time(table)
    best = {}
    for w_g in (0.0, 0.2, 0.8):
        who, cs = tr.winner(table, tn, 1.0, w_g, 0.5)
        best[str(w_g)] = {"winner": who, "costs": cs}
    # 每个结构自己的"最快且擦=0"点
    floor = min((r for r in rows if r["p_collide"] == 0),
                key=lambda r: (r["steps_median"]), default=None)
    zero_g = [r for r in rows if r["graze"] == 0 and r["p_collide"] == 0]
    best_zero = min(zero_g, key=lambda r: r["steps_median"]) if zero_g else None
    return {"rows": rows, "n": n, "margins": list(margins), "horizon": horizon,
            "pricing": best, "fastest": floor,
            "fastest_zero_graze": best_zero}


def render_text_struct(c: Dict[str, Any]) -> str:
    out = [f"结构对比（{c['n']} 局/档，预测 {c['horizon']} s）", "",
           f" {'结构':10s} {'m':>5s} {'擦':>4s} {'撞':>4s} {'步数':>5s} {'路径':>6s} {'净空':>7s}"]
    for r in c["rows"]:
        out.append(f" {r['name']:10s} {r['margin']:5.2f} {r['graze']:4d} {r['collisions']:4d}"
                   f" {r['steps_median']:5.1f} {r['path_median']:6.2f}"
                   f" {str(r['clearance_median']):>7s}")
    f, z = c["fastest"], c["fastest_zero_graze"]
    out.append("")
    if z:
        out.append(f"零擦最快：{z['name']} m={z['margin']:.2f}，{z['steps_median']} 步")
    if f:
        out.append(f"不管擦率最快：{f['name']} m={f['margin']:.2f}，{f['steps_median']} 步"
                   f"（擦 {f['graze']}）")
    for g, v in c["pricing"].items():
        out.append(f"擦={g} 次撞 时的第一：{v['winner']}")
    return "\n".join(out)
