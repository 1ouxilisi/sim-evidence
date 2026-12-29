"""轮胎附着标定：把 `TIRE_FRICTION_SCALE` 从"方向对"变成"有数"。

为什么要单独测：场景里的 `friction` 是"路面附着系数"，物理含义明确——
全力制动时能达到的减速度上限 ≈ friction × g。CARLA 的 `set_wheel_...`
收的是轮胎摩擦系数，量纲相同但标尺不同（默认 3.5 对应"正常沥青"，
而正常沥青的 μ 大约是 0.9）。所以必须有一个换算系数，而这个系数
只能测出来，不能拍出来。

方法：同一条直道、同一辆车、同一个初速，只改轮胎摩擦，全力制动到停，
测实际减速度，反推有效附着 μ_eff = a / g。理想情况 μ_eff ≈ friction。
若 μ_eff 系统性偏小（系数 c = μ_eff / friction < 1），说明 scale 给小了，
新 scale = 旧 scale / c。

这里只做数学，不碰 CARLA，因此可以在任何机器上验证算法本身。
真正取数在 `deploy/calibrate-friction.py`（需要实例里有 CARLA）。
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

G = 9.80665


def effective_mu(max_decel_ms2: float, g: float = G) -> float:
    """实测最大减速度 → 有效附着系数。"""
    return float(max_decel_ms2) / float(g)


def fit_scale(
    samples: Sequence[Tuple[float, float]],
    base_scale: float,
    g: float = G,
) -> Dict[str, float]:
    """过原点最小二乘：μ_eff = c · friction，返回建议的 scale。

    samples: [(场景 friction, 实测最大减速度 m/s²), ...]
    base_scale: 当前代码里的 TIRE_FRICTION_SCALE

    为什么过原点而不是带截距：附着为 0 时制动力也必须为 0，
    这是物理约束，不是拟合偏好。带截距会把"完全无附着"拟合成
    "还能刹住一点"，那正是这类标定最不该出现的错误。
    """
    if len(samples) < 2:
        raise ValueError("至少两个摩擦档位才能标定，单点只能平移不能定斜率")
    xs: List[float] = []
    ys: List[float] = []
    for mu_scene, dec in samples:
        if mu_scene <= 0:
            raise ValueError(f"场景摩擦必须为正：{mu_scene}")
        if dec <= 0:
            raise ValueError(f"实测减速度必须为正：{dec}")
        xs.append(float(mu_scene))
        ys.append(effective_mu(dec, g))
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    c = sxy / sxx
    if c <= 0:
        raise ValueError("拟合斜率为非正，样本与摩擦方向矛盾，先查数据")
    suggested = float(base_scale) / c
    resid = max(abs(y - c * x) for x, y in zip(xs, ys))
    return {
        "slope_c": round(c, 4),
        "suggested_scale": round(suggested, 3),
        "base_scale": round(float(base_scale), 3),
        "max_residual_mu": round(resid, 4),
        "r2_like": round(1.0 - (resid / max(ys)) ** 2, 4),
    }


def verdict(res: Dict[str, float], tol: float = 0.10) -> str:
    """给一句人能直接用的判断，不要让人自己比数字。"""
    c = res["slope_c"]
    if abs(c - 1.0) <= tol:
        return f"当前 scale 已足够（偏离 {abs(c-1)*100:.0f}%，在 {tol*100:.0f}% 容差内）"
    if c < 1.0:
        return (f"当前 scale 偏小：轮胎实际给不出场景声称的附着，"
                f"建议改为 {res['suggested_scale']}（约放大 {1/c:.2f} 倍）")
    return (f"当前 scale 偏大：轮胎给出的附着高于场景声称值，"
            f"建议改为 {res['suggested_scale']}（约缩小 {c:.2f} 倍）")
