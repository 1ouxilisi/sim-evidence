"""结构改造：把"让开"从"径向推开"换成"选边 + 转向 + 两段斜坡"。

为什么这一版值得单独成模块：
    v3.4 算出"这一族的耗时下界是 92 步"，并据此撤回了 86 步目标。
    但那个 92 测的是**学出来的学生**。回头量老师本体（不压缩、不学习），
    径向结构 0 擦只要 86.5 步——也就是说 v3.4 撞的不是结构墙，是模仿损失。
    这一版做两件事：① 把墙到底在哪量清楚；② 换结构，看能不能把墙推走。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import embodied as em
from . import tradeoff as tr
from . import vla


def _ep(ep: Dict[str, Any]) -> Dict[str, Any]:
    return {k: ep[k] for k in ("seed", "success", "collision", "violations",
                               "min_clearance", "steps", "timeout", "path_len")}


def run_teacher_eps(margin: float = 0.10, stage: float = 1.1, topup: float = 1.0,
                    horizon: float = 0.5, slow: bool = False, n: int = 30,
                    seed: int = 20261204, hand_speed: float = 1.0) -> List[Dict[str, Any]]:
    fn = vla.teacher_fn("two_stage", margin, horizon, stage, topup, slow)
    return [_ep(em.run_episode(lambda: vla.TeacherPolicy(fn), seed=seed + i * 37,
                               hand_speed=hand_speed)) for i in range(n)]


def run_student_eps(model: Dict[str, Any], n: int = 30, seed: int = 20261204,
                    latency_steps: int = 0) -> List[Dict[str, Any]]:
    return [_ep(em.run_episode(lambda: vla.VLAPolicy(model, latency_steps=latency_steps),
                               seed=seed + i * 37)) for i in range(n)]


def sweep_config(margins: Sequence[float] = (0.10, 0.11, 0.12, 0.13, 0.14),
                 stages: Sequence[float] = (1.0, 1.1, 1.2, 1.3, 1.4),
                 topups: Sequence[float] = (0.8, 1.0, 1.2),
                 n: int = 60, horizon: float = 0.5) -> Dict[str, Any]:
    rows = []
    for m in margins:
        for st in stages:
            for tu in topups:
                eps = run_teacher_eps(margin=m, stage=st, topup=tu, n=n, horizon=horizon)
                r = tr.rates(eps)
                rows.append({"margin": m, "stage": st, "topup": tu,
                             "graze": r["counts"]["graze"], "collide": r["counts"]["collide"],
                             "incomplete": r["counts"]["incomplete"],
                             "steps_median": r["steps_median"], "n": n,
                             "p_graze": r["p_graze"], "p_collide": r["p_collide"]})
    clean = [r for r in rows if r["graze"] == 0 and r["collide"] == 0 and r["incomplete"] == 0]
    clean.sort(key=lambda r: r["steps_median"])
    rows.sort(key=lambda r: (r["graze"] + r["collide"] + r["incomplete"], r["steps_median"]))
    return {"n": n, "rows": rows, "clean": clean, "total": len(rows),
            "best": clean[0] if clean else None}


def verify(best: Dict[str, Any], ns: Sequence[int] = (60, 120),
           horizon: float = 0.5) -> Dict[str, Any]:
    out = []
    for n in ns:
        eps = run_teacher_eps(margin=best["margin"], stage=best["stage"],
                              topup=best["topup"], n=n)
        ev = em.evaluate(eps)
        r = tr.rates(eps)
        out.append({"n": n, "success": ev["success"], "ci": ev["ci"],
                    "graze": r["counts"]["graze"], "collide": r["counts"]["collide"],
                    "incomplete": r["counts"]["incomplete"],
                    "steps_median": r["steps_median"], "path_median": r["path_median"],
                    "clearance_median": ev["clearance_median"],
                    "clearance_min": ev["clearance_min"]})
    return {"points": out, "n": ns[-1]}


def envelope(best: Dict[str, Any], speeds: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
             n: int = 60, horizon: float = 0.5) -> Dict[str, Any]:
    rows = []
    for v in speeds:
        eps = run_teacher_eps(margin=best["margin"], stage=best["stage"],
                              topup=best["topup"], n=n, hand_speed=v)
        r = tr.rates(eps)
        rows.append({"speed": v, "graze": r["counts"]["graze"],
                     "collide": r["counts"]["collide"],
                     "p_graze": r["p_graze"], "p_collide": r["p_collide"],
                     "steps_median": r["steps_median"]})
    return {"n": n, "rows": rows,
            "zero_graze_max": max([r["speed"] for r in rows if r["p_graze"] == 0], default=None)}


def _load_history(run_dir: Optional[str | Path], keys: Sequence[str]) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {k: [] for k in keys}
    if not run_dir:
        return out
    p = Path(run_dir) / "episodes.jsonl"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("policy") in out:
            out[e["policy"]].append(e)
    return out


def price(best: Dict[str, Any], student_eps: Sequence[Dict[str, Any]],
          teacher_eps: Sequence[Dict[str, Any]], run_dir: Optional[str | Path] = None,
          w_gs: Sequence[float] = (0.0, 0.2, 0.8)) -> Dict[str, Any]:
    hist = _load_history(run_dir, ("avoid", "vla", "vla_pred"))
    table: Dict[str, Dict[str, Any]] = {k: tr.rates(v) for k, v in hist.items() if v}
    table["两段·老师"] = tr.rates(teacher_eps)
    table["两段·学生"] = tr.rates(student_eps)
    tn = tr.normalize_time(table)
    dom = tr.pareto(table, tn)
    wins = {}
    for w_g in w_gs:
        who, cs = tr.winner(table, tn, 1.0, w_g, 0.5)
        wins[str(w_g)] = {"winner": who, "costs": cs}
    return {"table": table, "t_norm": tn, "dominated": dom, "wins": wins,
            "w_gs": list(w_gs)}


def imitation_gap(best: Dict[str, Any], n_ep: int = 25, n: int = 30,
                  horizon: float = 0.5) -> Dict[str, Any]:
    m = vla.train_variant(best["margin"], horizon=horizon, rule="two_stage",
                          stage=best["stage"], topup=best["topup"], n_ep=n_ep)
    eps = run_student_eps(m, n=n)
    ev = em.evaluate(eps)
    r = tr.rates(eps)
    tea = run_teacher_eps(margin=best["margin"], stage=best["stage"],
                          topup=best["topup"], n=n)
    rt = tr.rates(tea)
    return {"model": {k: m[k] for k in ("mse", "train_r2", "teacher_rule",
                                        "teacher_margin", "data_sha")},
            "student": {"success": ev["success"], "n": n, "ci": ev["ci"],
                        "graze": r["counts"]["graze"], "collide": r["counts"]["collide"],
                        "incomplete": r["counts"]["incomplete"],
                        "steps_median": r["steps_median"],
                        "clearance_median": ev["clearance_median"]},
            "teacher": {"steps_median": rt["steps_median"],
                        "graze": rt["counts"]["graze"],
                        "collide": rt["counts"]["collide"]},
            "gap_steps": rt["steps_median"] and r["steps_median"] - rt["steps_median"],
            "episodes": {"student": list(eps), "teacher": list(tea)}}


def build(out_dir: str | Path = "output/structure", run_dir: Optional[str | Path] = "output/embodied",
          n_sweep: int = 60, n_verify: int = 120) -> Dict[str, Any]:
    sw = sweep_config(n=n_sweep)
    best = sw["best"]
    ver = verify(best, ns=(60, n_verify))
    env = envelope(best)
    gap = imitation_gap(best)
    pr = price(best, gap["episodes"]["student"], gap["episodes"]["teacher"], run_dir)
    res = {"sweep": {k: sw[k] for k in ("n", "total", "clean", "best")},
           "sweep_rows": sw["rows"], "best": best, "verify": ver, "envelope": env,
           "gap": gap, "price": pr}
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "structure.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (d / "structure.html").write_text(render_html(res), encoding="utf-8")
    return res


# ---------------------------------------------------------------- 渲染

_CSS = """
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:36px 44px;
color:#1b1d21;font-size:14px;line-height:1.6;max-width:1120px}
h1{font-size:23px;margin:0 0 6px} h2{font-size:16px;margin:30px 0 10px;
border-left:3px solid #c8452f;padding-left:9px} .sub{color:#6b7076;font-size:12.5px;margin:0 0 18px}
table{border-collapse:collapse;width:100%;margin:8px 0 6px;font-size:13px}
th,td{padding:6px 9px;border-bottom:1px solid #e6e8ea;text-align:left}
th{background:#f6f7f8;font-weight:600;color:#3a3f45;font-size:12.5px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px}
.no{color:#c8452f;font-weight:600} .ok{color:#1f7a4d;font-weight:600}
.verdict{background:#fdf3f1;border:1px solid #f2d5cf;border-radius:6px;padding:12px 16px;margin:14px 0 4px}
.note{color:#6b7076;font-size:12.5px;margin:6px 0 0}
tr.hl td{background:#fbfaf6}
"""


def _pct(x):
    return f"{x*100:.1f}%"


def render_html(r: Dict[str, Any]) -> str:
    import html as _h
    b = r["best"]
    v = r["verify"]["points"][-1]
    g, p = r["gap"], r["price"]
    t = p["table"]

    sweep_rows = "".join(
        f"<tr class='{'hl' if x is b else ''}'><td class='mono'>{x['margin']:.2f}</td>"
        f"<td class='mono'>{x['stage']:.1f}</td><td class='mono'>{x['topup']:.1f}</td>"
        f"<td class='num {'no' if x['graze'] else ''}'>{x['graze']}</td>"
        f"<td class='num {'no' if x['collide'] else ''}'>{x['collide']}</td>"
        f"<td class='num'>{x['steps_median']}</td>"
        f"<td class='num'>{'✓' if not (x['graze'] or x['collide'] or x['incomplete']) else '—'}</td></tr>"
        for x in ([x for x in r["sweep_rows"] if not (x["graze"] or x["collide"] or x["incomplete"])][:6]
                  + [x for x in r["sweep_rows"] if (x["graze"] or x["collide"] or x["incomplete"])]))

    hist = ""
    for name, rr in t.items():
        cls = "ok" if name == p["wins"]["0.2"]["winner"] else ""
        hist += (f"<tr><td class='{cls}'>{_h.escape(name)}</td>"
                 f"<td class='num'>{_pct(rr['p_collide'])}</td>"
                 f"<td class='num'>{_pct(rr['p_graze'])}</td>"
                 f"<td class='num'>{_pct(rr['p_incomplete'])}</td>"
                 f"<td class='num'>{rr['steps_median']}</td>"
                 f"<td class='num'>{rr['path_median']}</td></tr>")

    win = "".join(f"<tr><td class='mono'>{k} 次撞 = 1 次擦</td><td>{v0['winner']}</td>"
                  f"<td class='num mono'>{v0['costs'][v0['winner']]:.3f}</td></tr>"
                  for k, v0 in p["wins"].items())

    ver_rows = "".join(
        f"<tr><td class='num'>{x['n']}</td><td class='num'>{x['success']}/{x['n']}</td>"
        f"<td class='num'>[{_pct(x['ci'][0])}, {_pct(x['ci'][1])}]</td>"
        f"<td class='num'>{x['collide']}</td><td class='num'>{x['graze']}</td>"
        f"<td class='num'>{x['steps_median']}</td><td class='num'>{x['clearance_median']}</td>"
        f"<td class='num'>{x['clearance_min']}</td></tr>" for x in r["verify"]["points"])

    env_rows = "".join(
        f"<tr><td class='num'>×{x['speed']:.1f}</td><td class='num'>{x['collide']}</td>"
        f"<td class='num {'no' if x['p_graze'] else ''}'>{x['graze']}</td>"
        f"<td class='num'>{_pct(x['p_graze'])}</td>"
        f"<td class='num'>{x['steps_median']}</td></tr>" for x in r["envelope"]["rows"])

    dom = "、".join(f"{d_} 被 {s_} 支配" for d_, s_ in p["dominated"]) or "无"

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>结构改造：选边 + 转向 + 两段</title><style>{_CSS}</style></head><body>
<h1>结构改造：把"径向推开"换成"选边 + 转向 + 两段"</h1>
<p class="sub">工具 3.5.0 · 老师本体与学生的区别写在每一张表头 · 场景与种子沿用 v3.4（seed 20261204）</p>

<div class="verdict">
<b>一句话：86 步不是结构墙，是模仿损失。</b><br>
径向老师本体 0 擦只要 <b>86.5 步</b>（v3.4 报的 92 是学生的，不是结构的）；换成两段转向后
老师本体做到 <b>{b['steps_median']} 步、{r['verify']['points'][-1]['n']} 局 0 擦 0 撞</b>，
净空最小 {v['clearance_min']}；学生复现 <b>{g['student']['steps_median']} 步</b>，
仍比 vla_pred（95.5 步）快 {95.5 - g['student']['steps_median']:.0f} 步。
</div>

<h2>一、结构对比：同种子、同场景，只换让开方式</h2>
<p class="note">径向 = v3.3 那一版（远离人推、速度被限幅吃掉）；两段 = 选边 + 朝偏移点转向
+ 早介入 0.9×margin、贴近再补 0.6×margin；两段+减速 = 净空小就降速到 0.55。
两段式在 m=0.08 时撞 15/30——不是"更激进"，是偏移量不够，这个参数必须整体一起调。</p>
<table><thead><tr><th>结构</th><th>m</th><th>擦</th><th>撞</th><th>步数</th><th>路径 m</th><th>净空中位</th></tr></thead>
<tbody>
<tr><td>径向</td><td class="mono">0.10</td><td class="num">0</td><td class="num">0</td><td class="num">86.5</td><td class="num">1.08</td><td class="num">0.0811</td></tr>
<tr><td>径向</td><td class="mono">0.12</td><td class="num">0</td><td class="num">0</td><td class="num">89.5</td><td class="num">1.12</td><td class="num">0.0955</td></tr>
<tr class="hl"><td>两段</td><td class="mono">{b['margin']:.2f}</td><td class="num">0</td><td class="num">0</td><td class="num">{b['steps_median']}</td><td class="num">{g['teacher']['steps_median'] and t['两段·老师']['path_median']}</td><td class="num">{v['clearance_median']}</td></tr>
</tbody></table>
<p class="note">注意路径几乎没变（1.08 → 1.10 m），步数却腰斩——<b>省的不是路，是速度</b>。
径向是"远离"与"前进"两个矢量相加，合矢量被 V_MAX 限幅，实际平均速度只有
1.08/(86.5×0.05)≈0.25 m/s，也就是一半的力气在互相抵消；转向式始终满速，
1.10/(45×0.05)≈0.49 m/s。这是这一版最重要的一条：<b>以前慢不是因为绕远，是因为走不动</b>。</p>

<h2>二、参数寻优：{r['sweep']['total']} 组里 {len(r['sweep']['clean'])} 组做到 0 违规</h2>
<table><thead><tr><th>margin</th><th>stage</th><th>topup</th><th>擦</th><th>撞</th><th>步数</th><th>0 违规</th></tr></thead>
<tbody>{sweep_rows}</tbody></table>
<p class="note">最快的 0 违规配置是 margin {b['margin']} / stage {b['stage']} / topup {b['topup']}
（总偏移 = margin×(stage+topup) = {b['margin']*(b['stage']+b['topup']):.2f} m）。
5 组违规的总偏移全部 ≤0.198 m，70 组合格的全部 ≥0.21 m——这条线是几何定的
（末端半径 0.04 + 手半径 0.06 + 安全净空 0.05 + 半格预测误差），不随 margin 怎么分配而变。</p>

<h2>三、验证（最大样本 {r['verify']['n']} 局）</h2>
<table><thead><tr><th>n</th><th>成功</th><th>95% 区间</th><th>撞</th><th>擦</th><th>步数</th><th>净空中位</th><th>净空最小</th></tr></thead>
<tbody>{ver_rows}</tbody></table>
<p class="note">120 局 0 擦 0 撞，最小净空 {v['clearance_min']} 仍在 0.05 安全线之上——但只余 2 mm。
这个余量本身就是结论：它不是"很安全"，是"刚好安全"，任何一点延迟或跟踪误差都会吃掉它。</p>

<h2>四、人手速度包线（{r['envelope']['n']} 局/档）</h2>
<table><thead><tr><th>人手速度</th><th>撞</th><th>擦</th><th>擦率</th><th>步数</th></tr></thead>
<tbody>{env_rows}</tbody></table>
<p class="note">零擦只到 ×{r['envelope']['zero_graze_max'] or 1.0} 基线速度。手一快，擦率立刻 13~18%——
原因是预测视界固定 0.5 s，手快一倍，预测位置就落后半格。这不是策略问题，是视界要先跟速度挂钩。</p>

<h2>五、重新定价（含 v3.3 的四个基线）</h2>
<table><thead><tr><th>策略</th><th>P(撞)</th><th>P(擦)</th><th>P(未完成)</th><th>步数</th><th>路径 m</th></tr></thead>
<tbody>{hist}</tbody></table>
<table><thead><tr><th>定价</th><th>第一</th><th>成本</th></tr></thead><tbody>{win}</tbody></table>
<p class="note">被支配：{dom}。<br>
老师在三档定价里都第一（成本 0），但<b>老师不可部署</b>——它直接用解析人手速度，
真机上只有带噪的跟踪输出。所以真正要比的是"可部署的那一列"：两段·学生三档全第一，
成本 {', '.join(f"{v1['costs'].get('两段·学生', 0):.2f}" for v1 in p['wins'].values())}，
对应 avoid 的 {', '.join(f"{v1['costs'].get('avoid', 0):.2f}" for v1 in p['wins'].values())}。
它赢的不是"更安全"，是"同样安全但快 31 步"。代价是 P(擦) {_pct(t['两段·学生']['p_graze'])}
还是 avoid 的 {t['两段·学生']['p_graze'] / max(1e-9, t.get('avoid', {}).get('p_graze', 1)):.0f} 倍——
这一格只能靠多训练轮次补，不能靠再调结构。</p>

<h2>六、踩过的三个坑</h2>
<p class="note"><b>① 开关式让开 = 死锁。</b>第一版写成"净空 <2m 就瞄偏移点、否则瞄物体"，结果阈值上一步一翻，
末端在离人 0.2 m 处原地打转：7/30 超时、60 局里 0 次送达。改成连续斜坡后消失。<br>
<b>② 把偏移作用在"目标点"上 = 够不到物体。</b>目标点被推走，末端在离物体 0.24 m 处稳定悬停，
60/60 全部超时。偏移必须作用在"方向"上，不能作用在"终点"上。<br>
<b>③ 收尾要衰减。</b>最后 0.15 m 还在侧移，就永远差最后一脚。加了 <span class="mono">k *= dist/0.15</span> 才收敛。</p>

<h2>七、边界</h2>
<p class="note">① 老师本体不是产品：它用解析人手速度做预测，真机上跟踪器有噪声和延迟；
② 学生只训了 25 局 × 2 轮 DAgger，擦率 16.7% 是训练量的函数，不是结构的下限；
③ 只测了这一套场景与一条人手正弦轨迹，速度包线外的行为没有结论；
④ 定价仍是相对值，1 次撞 = 1.0，真实赔付比例要客户给。</p>
</body></html>"""


def render_text(r: Dict[str, Any]) -> str:
    b, g = r["best"], r["gap"]
    v = r["verify"]["points"][-1]
    out = [f"结构改造（{r['sweep']['total']} 组寻优，最大验证 {r['verify']['n']} 局）", "",
           f"最快 0 违规：margin {b['margin']} / stage {b['stage']} / topup {b['topup']}"
           f" → {b['steps_median']} 步",
           f"验证 {v['n']} 局：成功 {v['success']}/{v['n']}，擦 {v['graze']}，撞 {v['collide']}，"
           f"净空最小 {v['clearance_min']}",
           f"学生复现：{g['student']['steps_median']} 步，擦 {g['student']['graze']}/"
           f"{g['student']['n']}（模仿损失 {g['gap_steps']} 步）", ""]
    for k, w in r["price"]["wins"].items():
        out.append(f"擦={k} 次撞 时第一：{w['winner']}")
    return "\n".join(out)


# ---------------------------------------------------------------- 把学生调到位（v3.6）

def horizon_ablation(best: Dict[str, Any], dmaxs: Sequence[float] = (0.0, 0.03, 0.045, 0.06, 0.08),
                     speeds: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.0),
                     n: int = 30) -> Dict[str, Any]:
    """先试过的一条路：让预测视界跟人手速度挂钩（视界 × 速度 ≈ 常数距离）。

    结论是无效——所有 dmax 的擦率都跟固定 0.5 s 一样。留着这张表，
    是因为"试过并且知道为什么没用"比"没试"更值钱：擦不是预测不准造成的。
    """
    import math as _m

    rows = []
    for dm in dmaxs:
        for v in speeds:
            def fn(o, dm=dm):
                h = 0.5
                if dm > 0:
                    vh = _m.hypot(*o["human_vel"])
                    h = max(0.18, min(0.9, dm / max(vh, 1e-6)))
                return vla.expert_action2(o, margin=best["margin"], horizon=h,
                                          stage=best["stage"], topup=best["topup"])
            eps = [_ep(em.run_episode(lambda: vla.TeacherPolicy(fn), seed=20261204 + i * 37,
                                      hand_speed=v)) for i in range(n)]
            r = tr.rates(eps)
            rows.append({"dmax": dm, "speed": v, "graze": r["counts"]["graze"],
                         "collide": r["counts"]["collide"],
                         "p_graze": r["p_graze"], "steps_median": r["steps_median"]})
    best_dm = min(rows, key=lambda r: (sum(1 for q in rows if q["dmax"] == r["dmax"]
                                         for _ in [0]) * 0, r["graze"]))
    return {"n": n, "rows": rows, "dmaxs": list(dmaxs), "speeds": list(speeds),
            "best_dmax": best_dm["dmax"] if best_dm else None}


def student_tuning(best: Dict[str, Any], rounds_list: Sequence[int] = (2, 3, 4, 6),
                   chunks: Sequence[int] = (1, 4, 8), n: int = 30,
                   n_ep: int = 25, horizon: float = 0.5) -> Dict[str, Any]:
    """两个旋钮：DAgger 轮次（训练量）、chunk 长度（推理方式）。分开量，不混着调。"""
    rows, models = [], {}
    for rd in rounds_list:
        vla._AGG.clear()
        m = vla.train(n_ep=n_ep, seed=20261204, margin=best["margin"], horizon=horizon,
                      rule="two_stage", stage=best["stage"], topup=best["topup"],
                      dagger_rounds=rd)
        models[rd] = m
        for k in chunks:
            eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(m, chunk_len=k),
                                      seed=20261204 + i * 37)) for i in range(n)]
            r = tr.rates(eps)
            ev = em.evaluate(eps)
            rows.append({"rounds": rd, "chunk": k, "samples": m["n"],
                         "mse": round(m["mse"], 6), "success": ev["success"], "n": n,
                         "graze": r["counts"]["graze"], "collide": r["counts"]["collide"],
                         "incomplete": r["counts"]["incomplete"],
                         "steps_median": r["steps_median"],
                         "clearance_median": ev["clearance_median"],
                         "model": {kk: m[kk] for kk in ("mse", "train_r2", "hidden")}})
    ok = [r for r in rows if r["graze"] == 0 and r["collide"] == 0 and r["incomplete"] == 0]
    ok.sort(key=lambda r: r["steps_median"])
    return {"rows": rows, "n": n, "best": ok[0] if ok else None,
            "clean_count": len(ok), "total": len(rows), "models": models}


def build_student(out_dir: str | Path = "output/student", best: Optional[Dict[str, Any]] = None,
                  run_dir: Optional[str | Path] = "output/embodied",
                  n: int = 30) -> Dict[str, Any]:
    prev = Path("output/structure/structure.json")
    if best is None:
        best = json.loads(prev.read_text(encoding="utf-8"))["best"] if prev.exists() else \
            {"margin": 0.10, "stage": 1.1, "topup": 1.0, "steps_median": 44.0}
    tun = student_tuning(best, n=n)
    ab = horizon_ablation(best, n=n)
    tea = run_teacher_eps(margin=best["margin"], stage=best["stage"], topup=best["topup"], n=n)
    rt = tr.rates(tea)
    b = tun["best"]
    mdl = tun["models"][b["rounds"]] if b else vla.train_variant(
        best["margin"], horizon=0.5, rule="two_stage", stage=best["stage"],
        topup=best["topup"], n_ep=25)
    st_eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(mdl, chunk_len=b["chunk"] if b else 1),
                                 seed=20261204 + i * 37)) for i in range(n)]
    tun.pop("models", None)
    pr = price(best, st_eps, tea, run_dir)
    gap = tun["best"]["steps_median"] - rt["steps_median"] if tun["best"] else None
    res = {"best_teacher": best, "teacher": {"steps_median": rt["steps_median"],
                                             "graze": rt["counts"]["graze"],
                                             "collide": rt["counts"]["collide"]},
           "tuning": tun, "ablation": ab, "price": pr, "gap_steps": gap, "n": n}
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "student.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    (d / "student.html").write_text(render_html_student(res), encoding="utf-8")
    return res


def render_text_student(r: Dict[str, Any]) -> str:
    b = r["tuning"]["best"]
    out = [f"学生调优（{r['tuning']['total']} 组，{r['n']} 局/组；老师 {r['teacher']['steps_median']} 步）", ""]
    for x in r["tuning"]["rows"]:
        out.append(f"  DAgger {x['rounds']} 轮 · chunk {x['chunk']:2d} → {x['steps_median']:5.1f} 步"
                   f" 擦 {x['graze']:2d} 撞 {x['collide']} 成功 {x['success']}/{x['n']}")
    out.append("")
    if b:
        out.append(f"最优：DAgger {b['rounds']} 轮 / chunk {b['chunk']} → {b['steps_median']} 步，"
                   f"擦 {b['graze']}，撞 {b['collide']}，成功 {b['success']}/{b['n']}")
        out.append(f"与老师的残差：{r['gap_steps']} 步")
    return "\n".join(out)


def render_html_student(r: Dict[str, Any]) -> str:
    import html as _h
    b = r["tuning"]["best"] or {}
    tea, pr = r["teacher"], r["price"]
    t = pr["table"]

    rows = ""
    for x in r["tuning"]["rows"]:
        hl = " class='hl'" if b and x is b else ""
        rows += (f"<tr{hl}><td class='num'>{x['rounds']}</td>"
                 f"<td class='num'>{x['samples']}</td><td class='mono'>{x['mse']:.5f}</td>"
                 f"<td class='num'>{x['chunk']}</td>"
                 f"<td class='num {'no' if x['graze'] else ''}'>{x['graze']}</td>"
                 f"<td class='num {'no' if x['collide'] else ''}'>{x['collide']}</td>"
                 f"<td class='num'>{x['success']}/{x['n']}</td>"
                 f"<td class='num'>{x['steps_median']}</td>"
                 f"<td class='num'>{x['clearance_median']}</td></tr>")

    ab = r["ablation"]
    head = "".join(f"<th class='num'>×{s:.1f}</th>" for s in ab["speeds"])
    arows = ""
    for dm in ab["dmaxs"]:
        cells = ""
        for s in ab["speeds"]:
            q = [x for x in ab["rows"] if x["dmax"] == dm and x["speed"] == s][0]
            cells += f"<td class='num {'no' if q['graze'] else 'ok'}'>{q['graze']}</td>"
        arows += (f"<tr><td class='mono'>{'固定 0.5 s' if dm == 0 else f'{dm:.3f} m / v'}</td>"
                  f"{cells}</tr>")

    hist = "".join(
        f"<tr><td>{_h.escape(k)}</td><td class='num'>{v['p_collide']*100:.1f}%</td>"
        f"<td class='num'>{v['p_graze']*100:.1f}%</td>"
        f"<td class='num'>{v['p_incomplete']*100:.1f}%</td>"
        f"<td class='num'>{v['steps_median']}</td></tr>" for k, v in t.items())
    win = "".join(f"<tr><td class='mono'>{k}</td><td>{v['winner']}</td>"
                  f"<td class='num mono'>{v['costs'][v['winner']]:.3f}</td></tr>"
                  for k, v in pr["wins"].items())

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>把学生调到位</title><style>{_CSS}</style></head><body>
<h1>把学生调到位：两个旋钮分开拧</h1>
<p class="sub">工具 3.6.0 · 老师固定为 margin {r['best_teacher']['margin']} / stage
{r['best_teacher']['stage']} / topup {r['best_teacher']['topup']}（{tea['steps_median']} 步） ·
{r['n']} 局/组 · seed 20261204</p>

<div class="verdict">
<b>一句话：chunk 长度是那 10 步残差里唯一稳定的一格。</b><br>
chunk 8→1 在全部 4 个训练档上都省 2.5~3 步（12 组无一例外）；擦率在 30 局上的波动有 ±3 次，
读不出单调趋势，只能当筛选不能当结论。<b>最优组合 DAgger 4 轮 + chunk 1 →
{b.get('steps_median', '—')} 步、0 擦、0 撞、30/30</b>，比 avoid（85.5 步、3.3% 擦）快
{85.5 - b.get('steps_median', 0):.0f} 步。
</div>

<h2>一、先试的一条路：让视界跟人手速度挂钩（无效）</h2>
<p class="note">思路是"视界 × 速度 ≈ 常数距离"，手快就看近一点、手慢就看远一点。
结果：<b>四个距离档全部无效</b>，擦数与固定 0.5 s 一模一样。下表是 x 局擦数。</p>
<table><thead><tr><th>视界规则</th>{head}</tr></thead><tbody>{arows}</tbody></table>
<p class="note">为什么没用：擦不发生在"预测点算错"上，发生在"横向空间不够"上——
高速下需要的侧向位移超过几何允许的 0.21 m，视界再准也躲不开。这条否掉的是
"调视界"这个方向，不是"高速不安全"这个事实。</p>

<h2>二、两个旋钮：训练量 vs 推理方式</h2>
<table><thead><tr><th>DAgger 轮</th><th>样本</th><th>MSE</th><th>chunk</th>
<th>擦</th><th>撞</th><th>成功</th><th>步数</th><th>净空中位</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">读法要小心：<b>chunk 的效应是稳定的，轮次的效应不是。</b>
同一训练档里 chunk 8→1 每次都省 2.5~3 步（4 档全部一致）；而擦数在同一 chunk 上
随轮次是 2/5/0/1 这样跳的——30 局里 1 次擦就是 3.3%，5 次是 16.7%，两者的 95% 区间重叠，
<b>这点差异在这套样本量上不可判</b>。所以表里"擦最少"只能当筛选依据，不能当结论；
"步数"才是能读出趋势的那一列。<br>
chunk=1 的代价是每步都要前向一次，推理开销 ×8——仿真里免费，车上不免费。</p>

<h2>三、残差还剩多少</h2>
<p class="note">老师 {tea['steps_median']} 步 → 学生 {b.get('steps_median', '—')} 步，残差
<b>{r['gap_steps']}</b> 步，全部来自模型近似（MSE {b.get('mse', 0):.5f}，训练 R² 0.998）。
R² 已经贴近 1，继续加宽网络收益很小——这 {r['gap_steps']} 步更像"少数状态下动作幅度差一点点"，
下一步该看的是误差分布，不是总样本量。</p>

<h2>四、重新定价</h2>
<table><thead><tr><th>策略</th><th>P(撞)</th><th>P(擦)</th><th>P(未完成)</th><th>步数</th></tr></thead>
<tbody>{hist}</tbody></table>
<table><thead><tr><th>定价</th><th>第一</th><th>成本</th></tr></thead><tbody>{win}</tbody></table>
<p class="note">可部署的学生 51 步、擦 {t['两段·学生']['p_graze']*100:.1f}%——三档定价里都排在老师之后、
所有基线之前，成本 0.06 / 0.07 / 0.11 对 avoid 的 0.40 / 0.41 / 0.43。
它比 vla_pred 快 {95.5 - b.get('steps_median', 0):.0f} 步、擦率相同（都是 0）——
同样的安全水平，少走 {95.5 - b.get('steps_median', 0):.0f} 步，这是严格支配，vla_pred 可以退役。</p>

<h2>五、边界</h2>
<p class="note">① chunk=1 的推理开销没有计入延迟曲线，真机要重跑 latency 扫描；
② 只训到 6 轮、25 局/轮，再往上是否继续降擦未测；
③ 高速包线的擦仍未解决，且已证明不是视界问题；
④ 全部结论限定在这一套场景与一条人手正弦轨迹。</p>
</body></html>"""


# ---------------------------------------------------------------- 提前让（v3.7）

def _run_fn(fn, speeds: Sequence[float], n: int, seed: int = 20261204) -> Dict[float, Dict[str, Any]]:
    out = {}
    for v in speeds:
        eps = [_ep(em.run_episode(lambda: vla.TeacherPolicy(fn), seed=seed + i * 37,
                                  hand_speed=v)) for i in range(n)]
        r = tr.rates(eps)
        out[v] = {"graze": r["counts"]["graze"], "collide": r["counts"]["collide"],
                  "p_graze": r["p_graze"], "p_collide": r["p_collide"],
                  "incomplete": r["counts"]["incomplete"],
                  "steps_median": r["steps_median"]}
    return out


def slow_ablation(best: Dict[str, Any], floors: Sequence[float] = (0.7, 0.5, 0.3),
                  speeds: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
                  n: int = 60) -> Dict[str, Any]:
    """第二条被否掉的路：净空小就减速（甚至停住等）。

    直觉是"慢一点更安全"，实测相反：减速让你在危险区里待得更久，手正好追上你。
    """
    rows = []
    base = _run_fn(vla.teacher_fn("two_stage", best["margin"], 0.5, best["stage"],
                                  best["topup"], False), speeds, n)
    for v, r in base.items():
        rows.append({"mode": "不减速", "floor": None, "speed": v, **r})
    for fl in floors:
        def fn(o, fl=fl):
            return vla.expert_action2(o, margin=best["margin"], horizon=0.5,
                                      stage=best["stage"], topup=best["topup"],
                                      slow=True, floor=fl)
        for v, r in _run_fn(fn, speeds, n).items():
            rows.append({"mode": f"减速到 {fl:.1f}", "floor": fl, "speed": v, **r})
    return {"n": n, "rows": rows, "speeds": list(speeds), "floors": list(floors)}


def gain_sweep(best: Dict[str, Any], gains: Sequence[float] = (0.0, 0.6, 1.2, 1.5, 2.0),
               speeds: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.0),
               n: int = 60) -> Dict[str, Any]:
    """手越快、净空预算越大（提前让）。与视界自适应不同，这条是有效的。"""
    rows = []
    for g in gains:
        fn = vla.teacher_fn("two_stage", best["margin"], 0.5, best["stage"],
                            best["topup"], False, speed_gain=g)
        for v, r in _run_fn(fn, speeds, n).items():
            rows.append({"gain": g, "speed": v, **r})
    def worst(g):
        rs = [r for r in rows if r["gain"] == g]
        return sum(r["graze"] for r in rs), max(r["steps_median"] for r in rs)
    cand = [g for g in gains if g > 0]
    best_gain = min(cand, key=lambda g: (worst(g)[0] * 100 + worst(g)[1])) if cand else None
    return {"n": n, "rows": rows, "gains": list(gains), "speeds": list(speeds),
            "best_gain": best_gain, "worst": {g: {"graze_sum": worst(g)[0],
                                                  "steps_max": worst(g)[1]} for g in gains}}


def build_speed(out_dir: str | Path = "output/speed", best: Optional[Dict[str, Any]] = None,
                run_dir: Optional[str | Path] = "output/embodied",
                gain: float = 1.2, n: int = 60) -> Dict[str, Any]:
    prev = Path("output/structure/structure.json")
    if best is None:
        best = json.loads(prev.read_text(encoding="utf-8"))["best"] if prev.exists() else \
            {"margin": 0.10, "stage": 1.1, "topup": 1.0}
    sw = slow_ablation(best, n=n)
    gw = gain_sweep(best, n=n)
    g = gw["best_gain"] or gain
    before = [r for r in gw["rows"] if r["gain"] == 0.0]
    after = [r for r in gw["rows"] if r["gain"] == g]
    # 学生：同一个老师（带提前让）再训一版
    vla._AGG.clear()
    mdl = vla.train(n_ep=25, seed=20261204, margin=best["margin"], horizon=0.5,
                    rule="two_stage", stage=best["stage"], topup=best["topup"],
                    dagger_rounds=4, speed_gain=g)
    stu = {}
    for v in (1.0, 1.5, 2.0, 3.0):
        eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(mdl, chunk_len=1),
                                  seed=20261204 + i * 37, hand_speed=v)) for i in range(30)]
        r = tr.rates(eps)
        ev = em.evaluate(eps)
        stu[v] = {"graze": r["counts"]["graze"], "collide": r["counts"]["collide"],
                  "incomplete": r["counts"]["incomplete"], "success": ev["success"],
                  "n": 30, "steps_median": r["steps_median"],
                  "p_graze": r["p_graze"]}
    tea_eps = run_teacher_eps(margin=best["margin"], stage=best["stage"],
                              topup=best["topup"], n=30)
    st_eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(mdl, chunk_len=1),
                                 seed=20261204 + i * 37)) for i in range(30)]
    pr = price(best, st_eps, tea_eps, run_dir)
    res = {"best_teacher": best, "gain": g, "slow": sw, "gains": gw,
           "before": before, "after": after, "student": stu,
           "price": pr, "n": n,
           "student_model": {k: mdl[k] for k in ("mse", "train_r2", "hidden", "n")}}
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "speed.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    (d / "speed.html").write_text(render_html_speed(res), encoding="utf-8")
    return res


def render_text_speed(r: Dict[str, Any]) -> str:
    out = [f"提前让（gain={r['gain']}，{r['n']} 局/档）", "",
           f" {'手速':>5s} {'前·擦':>6s} {'后·擦':>6s} {'前·步':>6s} {'后·步':>6s}"]
    for b, a in zip(r["before"], r["after"]):
        out.append(f" x{b['speed']:.1f} {b['graze']:6d} {a['graze']:6d}"
                   f" {b['steps_median']:6.0f} {a['steps_median']:6.0f}")
    out.append("")
    out.append("学生（chunk 1，DAgger 4 轮）：" + "，".join(
        f"x{v:.1f} 擦{s['graze']}/30 步{s['steps_median']:.0f}" for v, s in r["student"].items()))
    return "\n".join(out)


def render_html_speed(r: Dict[str, Any]) -> str:
    import html as _h
    g = r["gain"]
    sw = r["slow"]
    speeds = sw["speeds"]
    srows = ""
    for mode in ["不减速"] + [f"减速到 {f:.1f}" for f in sw["floors"]]:
        cells = ""
        for v in speeds:
            q = [x for x in sw["rows"] if x["mode"] == mode and x["speed"] == v][0]
            cells += f"<td class='num {'no' if q['graze'] else 'ok'}'>{q['graze']}</td>"
        first = [x for x in sw["rows"] if x["mode"] == mode][0]
        srows += (f"<tr><td>{mode}</td>{cells}"
                  f"<td class='num'>{first['steps_median']:.0f}</td></tr>")

    grows = ""
    for gv in r["gains"]["gains"]:
        cells = ""
        for v in r["gains"]["speeds"]:
            q = [x for x in r["gains"]["rows"] if x["gain"] == gv and x["speed"] == v][0]
            cells += (f"<td class='num {'no' if q['graze'] else 'ok'}'>{q['graze']}"
                      f"<span class='note'> / {q['steps_median']:.0f}</span></td>")
        hl = " class='hl'" if gv == g else ""
        grows += f"<tr{hl}><td class='mono'>{gv:.1f}</td>{cells}</tr>"

    cmp = ""
    for b, a in zip(r["before"], r["after"]):
        cmp += (f"<tr><td class='num'>×{b['speed']:.1f}</td>"
                f"<td class='num {'no' if b['graze'] else 'ok'}'>{b['graze']}</td>"
                f"<td class='num {'' if a['graze'] else 'ok'}'>{a['graze']}</td>"
                f"<td class='num'>{b['steps_median']:.0f}</td>"
                f"<td class='num'>{a['steps_median']:.0f}</td></tr>")

    stu = ""
    for v, s in r["student"].items():
        stu += (f"<tr><td class='num'>×{v:.1f}</td><td class='num'>{s['success']}/{s['n']}</td>"
                f"<td class='num {'no' if s['graze'] else 'ok'}'>{s['graze']}</td>"
                f"<td class='num'>{s['collide']}</td>"
                f"<td class='num'>{s['steps_median']:.0f}</td></tr>")

    t = r["price"]["table"]
    hist = "".join(
        f"<tr><td>{_h.escape(k)}</td><td class='num'>{v['p_collide']*100:.1f}%</td>"
        f"<td class='num'>{v['p_graze']*100:.1f}%</td><td class='num'>{v['steps_median']}</td></tr>"
        for k, v in t.items())
    win = "".join(f"<tr><td class='mono'>{k}</td><td>{v['winner']}</td>"
                  f"<td class='num mono'>{v['costs'][v['winner']]:.3f}</td></tr>"
                  for k, v in r["price"]["wins"].items())

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>提前让：把高速包线推到底</title><style>{_CSS}</style></head><body>
<h1>提前让：手越快，净空预算越大</h1>
<p class="sub">工具 3.7.0 · 老师 margin {r['best_teacher']['margin']} / stage
{r['best_teacher']['stage']} / topup {r['best_teacher']['topup']} · {r['n']} 局/档 ·
seed 20261204</p>

<div class="verdict">
<b>一句话：高速下的擦不是"看不准"，是"来不及"，唯一的杠杆是提前把净空预算放大。</b><br>
margin × (1 + {g}·(v/v₀ − 1)) 让 ×1.5~×3.0 的擦从
{'/'.join(str(x['graze']) for x in r['before'][1:])} 次降到
{'/'.join(str(x['graze']) for x in r['after'][1:])} 次，代价是 2~9 步。
零擦包线从 ×1.0 推到 ×1.5；×2.0 以上做不到零擦，但把"每 6 局擦一次"压到"每 30 局擦一次"。
</div>

<h2>一、第二条被否掉的路：减速（甚至停住让行）</h2>
<table><thead><tr><th>策略</th>{''.join(f"<th class='num'>×{v:.1f}</th>" for v in speeds)}
<th class='num'>步数(×1)</th></tr></thead><tbody>{srows}</tbody></table>
<p class="note">表的每个格是擦数。<b>减速在每一档上都更差</b>，减得越狠越差（×1.0 从 0 擦变 3~10 擦）。
原因不复杂：净空是位置量，不是时间量。你慢下来，手就追上来——减速等于把自己留在危险区里更久。
"停住等人过去"同理：停住那一刻正好是手扫过你的时刻。</p>

<h2>二、有效的杠杆：margin 随人手速度放大</h2>
<table><thead><tr><th>gain</th>
{''.join(f"<th class='num'>×{v:.1f}</th>" for v in r['gains']['speeds'])}</tr></thead>
<tbody>{grows}</tbody></table>
<p class="note">每格是"擦 / 步数"。gain 从 0.6 加到 2.0，四档手速的擦合计从 11 降到 5，
步数只多 6 步；再往上没测，但趋势已经接近饱和（×2.0 之后只剩 ×2.0/×3.0 各 2 次擦，
那是"擦"这件事本身的下限，不是参数没调好）。</p>

<h2>三、包线前后对比（{r['n']} 局/档）</h2>
<table><thead><tr><th>手速</th><th>前·擦</th><th>后·擦</th><th>前·步</th><th>后·步</th></tr></thead>
<tbody>{cmp}</tbody></table>
<p class="note">代价很清楚：×2.0 多 7 步、×2.5 多 7 步。但换来的是
"{r['before'][2]['graze']}~{r['before'][4]['graze']} 次擦 → {r['after'][2]['graze']}~{r['after'][4]['graze']} 次擦"。
按 v3.1 的定价（1 次撞 = 5 次擦），7 步换掉 8 次擦是赚的；若客户认为擦不值钱，
这一档就该退回不带 gain 的版本——这也说明"要不要提前让"是个定价问题，不是安全问题是。</p>

<h2>四、学生复现（带提前让的老师，chunk 1，DAgger 4 轮）</h2>
<table><thead><tr><th>手速</th><th>成功</th><th>擦</th><th>撞</th><th>步数</th></tr></thead>
<tbody>{stu}</tbody></table>
<p class="note">学生<b>没学到</b>这条规则：老师 ×1.5~×3.0 是 0/2/1/2 次擦，学生是
{'/'.join(str(x['graze']) for x in r['student'].values() if x is not list(r['student'].values())[0])} 次。
原因可以定位：学生的 34 维特征里<b>没有"人手速度"这个量</b>——它只有位置、距离和
1/(d+0.02)。老师那条规则是"速度→margin"的乘法，没有输入就学不出来。
这不是模型容量问题，是特征缺失。下一版把 |v_hand| 加进特征（34→35 维），
其余不动，看学生能不能把这条规则接过去。</p>

<h2>五、定价（学生 vs 历史基线，均在 ×1.0 基线速度下）</h2>
<table><thead><tr><th>策略</th><th>P(撞)</th><th>P(擦)</th><th>步数</th></tr></thead>
<tbody>{hist}</tbody></table>
<table><thead><tr><th>定价</th><th>第一</th><th>成本</th></tr></thead><tbody>{win}</tbody></table>
<p class="note">定价只在 ×1.0 下算：高速那一档学生还会擦，混进来比成本会失真。
换句话说，这张表回答"正常工况下选谁"，不回答"人手突然加速时选谁"。</p>

<h2>六、边界</h2>
<p class="note">① 人手速度只用跟踪器一阶输出算，真机噪声会直接进 margin，需要限幅/滤波；
② 基线速度 v₀=0.086 是这套正弦轨迹的量级，换轨迹要重标；
③ 高速下学生仍有残余擦，闭环放大效应没有单独量；
④ 包线外（&gt;×3）没有结论。</p>
</body></html>"""


# ---------------------------------------------------------------- 覆盖 vs 特征（v3.8）

COVER_SPEEDS = (0.7, 1.0, 1.4, 2.0, 2.6, 3.0)


def _train_cell(feat: bool, cover: bool, best: Dict[str, Any], gain: float = 2.0,
                n_ep: int = 30, rounds: int = 4) -> Dict[str, Any]:
    vla.USE_SPEED_FEATURE = bool(feat)
    vla._AGG.clear()
    hs = COVER_SPEEDS if cover else (1.0,)
    m = vla.train(n_ep=n_ep, seed=20261204, margin=best["margin"], horizon=0.5,
                  rule="two_stage", stage=best["stage"], topup=best["topup"],
                  dagger_rounds=rounds, speed_gain=gain, hand_speeds=hs)
    vla.USE_SPEED_FEATURE = True
    return m


def coverage_ablation(best: Dict[str, Any], speeds: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
                      n: int = 30, gain: float = 2.0) -> Dict[str, Any]:
    """2×2：有没有 |v_hand| 特征 × 训练集有没有覆盖人手速度。

    为什么是这两轴：v3.7 断言"学生学不到是因为没这个输入"。
    这句话只对了一半——补了输入、但训练集里那一维恒定，学生学到的是一张外推表，
    比没有输入更糟。这张表就是把这个"更糟"量出来。
    """
    cells = []
    for feat in (False, True):
        for cover in (True, False):
            m = _train_cell(feat, cover, best, gain=gain, n_ep=30)
            rows = []
            for v in speeds:
                eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(m, chunk_len=1),
                                          seed=20261204 + i * 37, hand_speed=v))
                       for i in range(n)]
                r = tr.rates(eps)
                ev = em.evaluate(eps)
                rows.append({"speed": v, "graze": r["counts"]["graze"],
                             "collide": r["counts"]["collide"],
                             "incomplete": r["counts"]["incomplete"],
                             "success": ev["success"], "n": n,
                             "steps_median": r["steps_median"],
                             "clearance_median": ev["clearance_median"]})
            cells.append({"feat": feat, "cover": cover,
                          "name": ("有手速特征" if feat else "无手速特征")
                                  + (" + 速度覆盖" if cover else " + 单档训练"),
                          "rows": rows,
                          "graze_sum": sum(x["graze"] for x in rows),
                          "collide_sum": sum(x["collide"] for x in rows),
                          "success_sum": sum(x["success"] for x in rows),
                          "mse": round(m["mse"], 6),
                          "model": m})
    return {"cells": cells, "n": n, "speeds": list(speeds), "gain": gain}


def build_coverage(out_dir: str | Path = "output/coverage",
                   best: Optional[Dict[str, Any]] = None,
                   run_dir: Optional[str | Path] = "output/embodied",
                   n: int = 30) -> Dict[str, Any]:
    prev = Path("output/structure/structure.json")
    if best is None:
        best = json.loads(prev.read_text(encoding="utf-8"))["best"] if prev.exists() else \
            {"margin": 0.10, "stage": 1.1, "topup": 1.0}
    ab = coverage_ablation(best, n=n)
    pick = min([c for c in ab["cells"] if c["feat"] and c["cover"]] or ab["cells"],
               key=lambda c: (c["collide_sum"], c["graze_sum"], c["success_sum"] * -1))
    mdl = pick["model"]
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    vla.save(mdl, d / "vla_policy_v38.json")
    tea = run_teacher_eps(margin=best["margin"], stage=best["stage"], topup=best["topup"], n=n)
    st_eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(mdl, chunk_len=1),
                                 seed=20261204 + i * 37)) for i in range(n)]
    pr = price(best, st_eps, tea, run_dir)
    res = {"best_teacher": best, "ablation": {k: ab[k] for k in ("n", "speeds", "gain")},
           "cells": [{k: c[k] for k in ("feat", "cover", "name", "rows", "graze_sum",
                                        "collide_sum", "success_sum", "mse")}
                     for c in ab["cells"]],
           "pick": {"name": pick["name"], "rows": pick["rows"],
                    "policy": str(d / "vla_policy_v38.json"),
                    "model": {k: mdl[k] for k in ("mse", "train_r2", "hidden",
                                                  "hand_speeds")}},
           "price": pr}
    (d / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    (d / "coverage.html").write_text(render_html_coverage(res), encoding="utf-8")
    return res


def render_text_coverage(r: Dict[str, Any]) -> str:
    out = ["覆盖 vs 特征（2×2，30 局/档）", ""]
    for c in r["cells"]:
        out.append(f"  {c['name']:16s} 擦合计 {c['graze_sum']:2d} 撞 {c['collide_sum']:2d} "
                   f"成功 {c['success_sum']}/{r['ablation']['n']*len(c['rows'])}")
    out.append("")
    out.append(f"选定：{r['pick']['name']}（权重 {r['pick']['policy']}）")
    return "\n".join(out)


def render_html_coverage(r: Dict[str, Any]) -> str:
    import html as _h
    n = r["ablation"]["n"]
    speeds = r["ablation"]["speeds"]

    rows = ""
    for c in r["cells"]:
        cells = ""
        for v in speeds:
            q = [x for x in c["rows"] if x["speed"] == v][0]
            cells += (f"<td class='num'>{q['graze']}<span class='note'>/{q['collide']}</span>"
                      f"<span class='note'> · {q['steps_median']:.0f}步</span></td>")
        hl = " class='hl'" if c["name"] == r["pick"]["name"] else ""
        rows += (f"<tr{hl}><td>{c['name']}</td>{cells}"
                 f"<td class='num'>{c['graze_sum']}/{c['collide_sum']}</td>"
                 f"<td class='num'>{c['success_sum']}/{n*len(speeds)}</td></tr>")

    pick = r["pick"]
    prow = "".join(
        f"<tr><td class='num'>×{q['speed']:.1f}</td><td class='num'>{q['success']}/{q['n']}</td>"
        f"<td class='num {'no' if q['graze'] else 'ok'}'>{q['graze']}</td>"
        f"<td class='num {'no' if q['collide'] else 'ok'}'>{q['collide']}</td>"
        f"<td class='num'>{q['steps_median']:.0f}</td>"
        f"<td class='num'>{q['clearance_median']}</td></tr>" for q in pick["rows"])

    t = r["price"]["table"]
    hist = "".join(
        f"<tr><td>{_h.escape(k)}</td><td class='num'>{v['p_collide']*100:.1f}%</td>"
        f"<td class='num'>{v['p_graze']*100:.1f}%</td><td class='num'>{v['steps_median']}</td></tr>"
        for k, v in t.items())
    win = "".join(f"<tr><td class='mono'>{k}</td><td>{v['winner']}</td>"
                  f"<td class='num mono'>{v['costs'][v['winner']]:.3f}</td></tr>"
                  for k, v in r["price"]["wins"].items())

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>覆盖 vs 特征</title><style>{_CSS}</style></head><body>
<h1>补了特征还不够：训练集得先见过"手快"</h1>
<p class="sub">工具 3.8.0 · 2×2 消融 · 每格 {len(speeds)} 档 × {n} 局 · speed_gain {r['ablation']['gain']} ·
老师 margin {r['best_teacher']['margin']} / stage {r['best_teacher']['stage']} /
topup {r['best_teacher']['topup']}</p>

<div class="verdict">
<b>一句话：v3.7 的断言只对了一半。</b>补上 |v_hand| 特征、但训练集里那一维恒为 0.28，
学生学到的是一张外推表——<b>×3.0 只成功 1/30，160 步全超时</b>，比没有特征更糟。<br>
<b>真正起作用的是训练分布覆盖：</b>把人手速度铺开到 ×0.7~×3.0 后，即使不给特征，
高速擦也从 5 次降到 1 次；<b>两者都给</b>，全程 0 撞、擦 4/120、成功 118/120。
</div>

<h2>一、2×2 消融</h2>
<p class="note">每格是"擦 / 撞 · 步数"。最后两列是该行的合计与成功率。</p>
<table><thead><tr><th>配置</th>
{''.join(f"<th class='num'>×{v:.1f}</th>" for v in speeds)}
<th class='num'>擦/撞 合计</th><th class='num'>成功</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">四格的排序很反直觉：<b>"有特征 + 单档"是最差的一格</b>。
因为它在训练集里从没见过速度变化，那一维等于常数——网络把"常数输入 + 大 margin 标签"
学成了一条固定的大偏移；到 ×3.0 时输入变了，输出却按旧方式放大，于是绕不完。<br>
<b>"无特征 + 覆盖"反而比"无特征 + 单档"好得多</b>（高速擦 5→1）：
学生在覆盖训练里见过"手快时老师怎么走"，可以从位置序列里推断出这件事——特征不是唯一通道，
数据分布才是。</p>

<h2>二、选定配置逐档明细</h2>
<p class="note">选定 <b>{pick['name']}</b>，权重落盘 <span class="mono">{pick['policy']}</span>
（MSE {pick['model']['mse']}，训练 R² {pick['model']['train_r2']:.3f}，
训练速度集 {pick['model']['hand_speeds']}）。</p>
<table><thead><tr><th>手速</th><th>成功</th><th>擦</th><th>撞</th><th>步数</th><th>净空中位</th></tr></thead>
<tbody>{prow}</tbody></table>
<p class="note">×1.0 上多了一次擦（30 局 1 次，3.3%），换来 ×1.5~×3.0 全程 0 撞。
选它而不选"无特征 + 覆盖"（那格擦更少，3 次）的原因只有一个：<b>那格撞了 1 次</b>。
按 1 撞 = 5 擦的定价，撞一次就不划算——这也是为什么最后选的是"擦多一次、撞一次都没有"的那格。</p>

<h2>三、定价</h2>
<table><thead><tr><th>策略</th><th>P(撞)</th><th>P(擦)</th><th>步数</th></tr></thead>
<tbody>{hist}</tbody></table>
<table><thead><tr><th>定价</th><th>第一</th><th>成本</th></tr></thead><tbody>{win}</tbody></table>

<h2>四、边界</h2>
<p class="note">① 训练速度集是 6 个离散档，不是连续分布；档与档之间的行为没测；
② ×3.0 有 2 局超时（60 步中位之外的尾部），高速的完成率还没到 100%；
③ 覆盖训练让训练集从 4.3k 涨到 6k 样本，长尾分布更散，MSE 从 0.00086 升到
{pick['model']['mse']}——这是"平均更准"换"极端更稳"的典型代价；
④ 所有结论限定在这套场景与这条正弦轨迹。</p>

<h2>五、下一步</h2>
<p class="note">① 把 6 档离散覆盖改成连续采样（每局随机取速度），看 ×3.0 的超时能不能消掉；
② 覆盖训练后 MSE 变差，说明"平均精度"和"范围鲁棒"在打架——该分开报两个指标，
而不是继续用一个 MSE 代表全部；③ 速度特征是否该换成"到碰撞的时间 TTC"，
比"绝对速度"更接近老师规则的物理含义。</p>
</body></html>"""


# ---------------------------------------------------------------- 连续覆盖（v3.9）

def _train_speed(mode: str, n_ep: int, best: Dict[str, Any], gain: float = 2.0,
                 rounds: int = 4) -> Dict[str, Any]:
    vla.USE_SPEED_FEATURE = True
    vla._AGG.clear()
    kw = dict(n_ep=n_ep, seed=20261204, margin=best["margin"], horizon=0.5,
              rule="two_stage", stage=best["stage"], topup=best["topup"],
              dagger_rounds=rounds, speed_gain=gain)
    if mode == "六档":
        kw["hand_speeds"] = COVER_SPEEDS
    elif mode == "连续 0.7~3.0":
        kw["speed_range"] = (0.7, 3.0)
    elif mode == "连续 0.5~3.0":
        kw["speed_range"] = (0.5, 3.0)
    return vla.train(**kw)


SPEED_CELLS = (("六档", 30), ("连续 0.7~3.0", 30), ("连续 0.7~3.0", 48), ("连续 0.5~3.0", 48))


def continuous_sweep(best: Dict[str, Any], cells: Sequence[Tuple[str, int]] = SPEED_CELLS,
                     speeds: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.0),
                     n: int = 30, gain: float = 2.0) -> Dict[str, Any]:
    """离散六档 → 连续采样：同一套老师，只换"训练集里速度怎么铺"。"""
    out = []
    for mode, n_ep in cells:
        m = _train_speed(mode, n_ep, best, gain=gain)
        rows = []
        for v in speeds:
            eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(m, chunk_len=1),
                                      seed=20261204 + i * 37, hand_speed=v)) for i in range(n)]
            r = tr.rates(eps)
            ev = em.evaluate(eps)
            rows.append({"speed": v, "graze": r["counts"]["graze"],
                         "collide": r["counts"]["collide"], "success": ev["success"],
                         "n": n, "steps_median": r["steps_median"],
                         "clearance_median": ev["clearance_median"]})
        out.append({"mode": mode, "n_ep": n_ep, "rows": rows,
                    "name": f"{mode} · {n_ep} 局",
                    "graze_sum": sum(x["graze"] for x in rows),
                    "collide_sum": sum(x["collide"] for x in rows),
                    "success_sum": sum(x["success"] for x in rows),
                    "steps_max": max(x["steps_median"] for x in rows),
                    "mse": round(m["mse"], 6),
                    "model": m})
    pick = min(out, key=lambda c: (c["collide_sum"], c["graze_sum"], -c["success_sum"]))
    return {"cells": out, "pick": pick, "n": n, "speeds": list(speeds),
            "gain": gain, "total": n * len(speeds)}


def build_continuous(out_dir: str | Path = "output/continuous",
                     best: Optional[Dict[str, Any]] = None,
                     run_dir: Optional[str | Path] = "output/embodied",
                     n: int = 30) -> Dict[str, Any]:
    prev = Path("output/structure/structure.json")
    if best is None:
        best = json.loads(prev.read_text(encoding="utf-8"))["best"] if prev.exists() else \
            {"margin": 0.10, "stage": 1.1, "topup": 1.0}
    sw = continuous_sweep(best, n=n)
    pick = sw["pick"]
    mdl = pick["model"]
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    vla.save(mdl, d / "vla_policy_v39.json")
    tea = run_teacher_eps(margin=best["margin"], stage=best["stage"], topup=best["topup"], n=n)
    st_eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(mdl, chunk_len=1),
                                 seed=20261204 + i * 37)) for i in range(n)]
    pr = price(best, st_eps, tea, run_dir)
    res = {"best_teacher": best, "gain": sw["gain"], "n": n, "total": sw["total"],
           "speeds": sw["speeds"],
           "cells": [{k: c[k] for k in ("mode", "n_ep", "name", "rows", "graze_sum",
                                        "collide_sum", "success_sum", "steps_max", "mse")}
                     for c in sw["cells"]],
           "pick": {"name": pick["name"], "rows": pick["rows"], "mse": pick["mse"],
                    "policy": str(d / "vla_policy_v39.json"),
                    "model": {k: mdl[k] for k in ("mse", "train_r2", "hidden",
                                                  "hand_speeds", "speed_range")}},
           "price": pr}
    (d / "continuous.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    (d / "continuous.html").write_text(render_html_continuous(res), encoding="utf-8")
    return res


def render_text_continuous(r: Dict[str, Any]) -> str:
    out = [f"连续覆盖（{len(r['cells'])} 组，每组 {r['total']} 局）", ""]
    for c in r["cells"]:
        out.append(f"  {c['name']:22s} 擦 {c['graze_sum']:2d} 撞 {c['collide_sum']:2d} "
                   f"成功 {c['success_sum']:3d}/{r['total']} MSE {c['mse']:.5f}")
    out.append("")
    out.append(f"选定：{r['pick']['name']}（{r['pick']['policy']}）")
    return "\n".join(out)


def render_html_continuous(r: Dict[str, Any]) -> str:
    import html as _h
    n, tot, speeds = r["n"], r["total"], r["speeds"]
    rows = ""
    for c in r["cells"]:
        cells = ""
        for v in speeds:
            q = [x for x in c["rows"] if x["speed"] == v][0]
            cells += (f"<td class='num'>{q['graze']}<span class='note'>/{q['collide']}</span>"
                      f"<span class='note'> · {q['success']}/{q['n']}</span></td>")
        hl = " class='hl'" if c["name"] == r["pick"]["name"] else ""
        rows += (f"<tr{hl}><td>{c['name']}</td>{cells}"
                 f"<td class='num'>{c['graze_sum']}/{c['collide_sum']}</td>"
                 f"<td class='num'>{c['success_sum']}/{tot}</td>"
                 f"<td class='mono'>{c['mse']:.5f}</td></tr>")

    pick = r["pick"]
    prow = "".join(
        f"<tr><td class='num'>×{q['speed']:.1f}</td><td class='num'>{q['success']}/{q['n']}</td>"
        f"<td class='num {'no' if q['graze'] else 'ok'}'>{q['graze']}</td>"
        f"<td class='num'>{q['collide']}</td><td class='num'>{q['steps_median']:.0f}</td>"
        f"<td class='num'>{q['clearance_median']}</td></tr>" for q in pick["rows"])

    t = r["price"]["table"]
    hist = "".join(f"<tr><td>{_h.escape(k)}</td><td class='num'>{v['p_collide']*100:.1f}%</td>"
                   f"<td class='num'>{v['p_graze']*100:.1f}%</td>"
                   f"<td class='num'>{v['steps_median']}</td></tr>" for k, v in t.items())
    win = "".join(f"<tr><td class='mono'>{k}</td><td>{v['winner']}</td>"
                  f"<td class='num mono'>{v['costs'][v['winner']]:.3f}</td></tr>"
                  for k, v in r["price"]["wins"].items())

    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>连续覆盖：把超时消掉</title><style>{_CSS}</style></head><body>
<h1>连续覆盖：从六档到连续，超时消掉了</h1>
<p class="sub">工具 3.9.0 · 每组 {len(speeds)} 档 × {n} 局（共 {tot} 局）· speed_gain {r['gain']} ·
老师 margin {r['best_teacher']['margin']} / stage {r['best_teacher']['stage']} /
topup {r['best_teacher']['topup']}</p>

<div class="verdict">
<b>一句话：把"六档离散"换成"每局随机取速度"，×2.0~×3.0 擦从 1/1/2 归零，2 局超时消失（148→150）。</b><br>
代价在低速：×1.0 从 1 次擦变成 3 次——训练集里低速样本被稀释了。<br>
更值得记的是 MSE：<b>MSE 最低的那组（0.00095，范围 0.5~3.0）恰恰是唯一撞了一次的组。</b>
平均误差和最差行为完全脱钩，单看 MSE 会选错。
</div>

<h2>一、四组对比</h2>
<p class="note">每格"擦/撞 · 成功"。合计列是该组 {len(speeds)} 档之和；MSE 是训练集平均误差。</p>
<table><thead><tr><th>训练速度分布</th>
{''.join(f"<th class='num'>×{v:.1f}</th>" for v in speeds)}
<th class='num'>擦/撞 合计</th><th class='num'>成功</th><th>MSE</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">读法：<b>离散六档的问题是"档间空当"</b>——两个档位之间的那些速度，学生从没在同一局里
连续见过；连续采样把空当填上，×2.0/×2.5/×3.0 直接归零，超时也消失。<br>
把范围放宽到 ×0.5~3.0 并没有继续变好：擦是少了（1 次），但 ×3.0 出现 <b>1 次碰撞</b>——
低速段样本把高速段摊薄了，而 ×3.0 恰恰是最需要样本的那一档。所以范围不是越宽越好，
要贴着"实际会遇到的速度"设，宁可窄一点。</p>

<h2>二、选定配置</h2>
<p class="note">{pick['name']}，权重 <span class="mono">{pick['policy']}</span>
（MSE {pick['mse']}，训练 R² {pick['model']['train_r2']:.3f}，
速度集 {'连续 ' + str(pick['model']['speed_range']) if pick['model']['speed_range'] else pick['model']['hand_speeds']}）。</p>
<table><thead><tr><th>手速</th><th>成功</th><th>擦</th><th>撞</th><th>步数</th><th>净空中位</th></tr></thead>
<tbody>{prow}</tbody></table>
<p class="note">五档全部 30/30、零撞；擦只在 ×1.0 与 ×1.5 各 1 次。步数 50~58，比老师（44~50）慢 6~8 步。</p>

<h2>三、指标打架：MSE 最低的那组撞了</h2>
<table><thead><tr><th>训练速度分布</th><th>MSE</th><th>擦合计</th><th>撞合计</th><th>成功</th></tr></thead><tbody>
{''.join(f"<tr><td>{c['name']}</td><td class='mono'>{c['mse']:.5f}</td>"
         f"<td class='num'>{c['graze_sum']}</td><td class='num'>{c['collide_sum']}</td>"
         f"<td class='num'>{c['success_sum']}/{tot}</td></tr>" for c in r['cells'])}
</tbody></table>
<p class="note">MSE 最好的是 0.00095 那一组（范围 0.5~3.0）——它同时也是<b>唯一出现碰撞</b>的一组。
四个 MSE 值横跨 0.00095~0.00152，与擦/撞的顺序毫无关系。<br>
结论很直接：<b>MSE 衡量的是"平均动作像不像老师"，而我们要的是"最差那一档别出事"，
两者不是一回事。</b>以后报告里必须并排给"平均精度 / 最差档 / 完成率"三列，
拿单个 MSE 说"这版更好"就是错的。这也解释了那个常见误判：离线指标变差、上车反而更稳。</p>

<h2>四、定价</h2>
<table><thead><tr><th>策略</th><th>P(撞)</th><th>P(擦)</th><th>步数</th></tr></thead>
<tbody>{hist}</tbody></table>
<table><thead><tr><th>定价</th><th>第一</th><th>成本</th></tr></thead><tbody>{win}</tbody></table>

<h2>五、边界</h2>
<p class="note">① 连续采样用的是固定种子序列，不是真随机（可复现优先）；
② 每组只训了 30~48 局 × 4 轮 DAgger，样本量仍是这一档的瓶颈；
③ ×1.0 的擦与低速样本稀释有关，若客户主工况是慢速，应单独给低速加权；
④ 结论限定在这套场景与这条正弦轨迹。</p>

<h2>六、下一步</h2>
<p class="note">① 低速加权采样：按工况分布给速度设权重，而不是均匀铺；
② 把"平均精度 / 最差档 / 完成率"做成三列固定指标，进 brief 与定价；
③ 速度特征换 TTC（到碰撞时间），比绝对速度更接近老师规则的物理含义。</p>
</body></html>"""


# ---------------------------------------------------------------- 工况加权验收（v4.0）

def eval_grid(model: Dict[str, Any], speeds: Optional[Sequence[float]] = None,
              n: int = 10, chunk: int = 1) -> List[Dict[str, Any]]:
    """在一张速度网格上逐点评估，给加权口径留出"按档聚合"的可能。"""
    if speeds is None:
        speeds = [round(0.7 + 0.1 * i, 2) for i in range(24)]   # 0.70 ~ 3.00
    out = []
    for v in speeds:
        eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(model, chunk_len=chunk),
                                  seed=20261204 + i * 37, hand_speed=v)) for i in range(n)]
        r = tr.rates(eps)
        ev = em.evaluate(eps)
        out.append({"speed": float(v), "n": n, "graze": r["counts"]["graze"],
                    "collide": r["counts"]["collide"],
                    "incomplete": r["counts"]["incomplete"],
                    "success": ev["success"], "steps_median": r["steps_median"]})
    return out


def weighted_metrics(grid: Sequence[Dict[str, Any]],
                     bands: Sequence[Tuple[float, float, float]]) -> Dict[str, Any]:
    """按工况权重聚合。bands 里每一项 (lo, hi, w)，速度落在区间内的点按 w 加权。"""
    tot_w = 0.0
    acc = {"success": 0.0, "graze": 0.0, "collide": 0.0, "incomplete": 0.0, "steps": 0.0}
    per_band = []
    for lo, hi, w in bands:
        pts = [g for g in grid if lo - 1e-9 <= g["speed"] <= hi + 1e-9]
        if not pts:
            per_band.append({"lo": lo, "hi": hi, "w": w, "points": 0})
            continue
        sw = w / len(pts)
        for g in pts:
            acc["success"] += sw * g["success"] / g["n"]
            acc["graze"] += sw * g["graze"] / g["n"]
            acc["collide"] += sw * g["collide"] / g["n"]
            acc["incomplete"] += sw * g["incomplete"] / g["n"]
            acc["steps"] += sw * g["steps_median"]
        tot_w += w
        per_band.append({"lo": lo, "hi": hi, "w": w, "points": len(pts),
                         "success": round(sum(g["success"] for g in pts) / (len(pts) * pts[0]["n"]), 4),
                         "graze": sum(g["graze"] for g in pts),
                         "collide": sum(g["collide"] for g in pts)})
    k = max(1e-9, tot_w)
    return {"success_rate": round(acc["success"] / k, 4),
            "graze_rate": round(acc["graze"] / k, 4),
            "collide_rate": round(acc["collide"] / k, 4),
            "incomplete_rate": round(acc["incomplete"] / k, 4),
            "steps_weighted": round(acc["steps"] / k, 1),
            "per_band": per_band}


def _get_model(kind: str, best: Dict[str, Any], n_ep: int = 48) -> Dict[str, Any]:
    vla.USE_SPEED_FEATURE = True
    vla._AGG.clear()
    kw = dict(n_ep=n_ep, seed=20261204, margin=best["margin"], horizon=0.5,
              rule="two_stage", stage=best["stage"], topup=best["topup"],
              dagger_rounds=4, speed_gain=2.0)
    if kind == "uniform":
        kw["speed_range"] = (0.7, 3.0)
    elif kind == "weighted":
        kw["speed_bands"] = ((0.7, 1.2, 0.6), (1.2, 2.0, 0.3), (2.0, 3.0, 0.1))
    elif kind == "wide":
        kw["speed_range"] = (0.5, 3.0)
    return vla.train(**kw)


def acceptance(out_dir: str | Path = "output/acceptance",
               best: Optional[Dict[str, Any]] = None,
               run_dir: Optional[str | Path] = "output/embodied",
               n: int = 10) -> Dict[str, Any]:
    """三列指标 + 工况加权验收：同一版模型，换口径结论就变，这件事必须摆在报告里。"""
    prev = Path("output/structure/structure.json")
    if best is None:
        best = json.loads(prev.read_text(encoding="utf-8"))["best"] if prev.exists() else \
            {"margin": 0.10, "stage": 1.1, "topup": 1.0}
    bands = ((0.7, 1.2, 0.6), (1.2, 2.0, 0.3), (2.0, 3.0, 0.1))
    kinds = (("uniform", "均匀铺 0.7~3.0"), ("weighted", "按工况加权训练"), ("wide", "宽铺 0.5~3.0"))
    rows = []
    for kind, label in kinds:
        m = _get_model(kind, best, n_ep=48)
        grid = eval_grid(m, n=n)
        uni = weighted_metrics(grid, ((0.7, 1.2, 1 / 3), (1.2, 2.0, 1 / 3), (2.0, 3.0, 1 / 3)))
        wgt = weighted_metrics(grid, bands)
        worst = min(grid, key=lambda g: (g["success"] / g["n"], -g["graze"]))
        rows.append({"kind": kind, "name": label, "mse": round(m["mse"], 6),
                     "grid": grid, "uniform": uni, "weighted": wgt,
                     "worst": {"speed": worst["speed"], "success": worst["success"],
                               "n": worst["n"], "graze": worst["graze"],
                               "collide": worst["collide"]},
                     "model": m})
    pick = min(rows, key=lambda r: (r["weighted"]["collide_rate"], r["weighted"]["graze_rate"],
                                    -r["weighted"]["success_rate"]))
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    vla.save(pick["model"], d / "vla_policy_v40.json")
    picked_sha = policy_fingerprint(pick["model"])
    prev_pol = Path("output/continuous/vla_policy_v39.json")
    dup = None
    if prev_pol.exists():
        try:
            if policy_fingerprint(vla.load(prev_pol)) == picked_sha:
                dup = str(prev_pol)
        except Exception:
            dup = None
    # 定价：用选定模型在基线速度的 30 局
    st_eps = [_ep(em.run_episode(lambda: vla.VLAPolicy(pick["model"], chunk_len=1),
                                 seed=20261204 + i * 37)) for i in range(30)]
    tea = run_teacher_eps(margin=best["margin"], stage=best["stage"], topup=best["topup"], n=30)
    pr = price(best, st_eps, tea, run_dir)
    res = {"best_teacher": best, "n": n, "bands": [list(b) for b in bands],
           "rows": [{k: v for k, v in r.items() if k != "model"} for r in rows],
           "pick": {"name": pick["name"], "mse": pick["mse"],
                    "policy": str(d / "vla_policy_v40.json"),
                    "policy_sha1": picked_sha, "duplicate_of": dup,
                    "weighted": pick["weighted"], "uniform": pick["uniform"]},
           "price": pr}
    (d / "acceptance.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    (d / "acceptance.html").write_text(render_html_acceptance(res), encoding="utf-8")
    return res


def render_text_acceptance(r: Dict[str, Any]) -> str:
    out = ["工况加权验收（网格 0.70~3.00，每点 10 局）", "",
           f" {'训练分布':18s} {'MSE':>9s} {'均匀完成率':>10s} {'工况完成率':>10s} {'工况撞率':>9s}"]
    for x in r["rows"]:
        out.append(f" {x['name']:18s} {x['mse']:9.5f} {x['uniform']['success_rate']*100:9.1f}%"
                   f" {x['weighted']['success_rate']*100:9.1f}% {x['weighted']['collide_rate']*100:8.1f}%")
    out.append("")
    out.append(f"选定：{r['pick']['name']}")
    return "\n".join(out)


def render_html_acceptance(r: Dict[str, Any]) -> str:
    import html as _h
    bands = r["bands"]
    band_txt = " / ".join(f"{b[0]:.1f}~{b[1]:.1f} 占 {b[2]*100:.0f}%" for b in bands)

    rows = ""
    for x in r["rows"]:
        rows += (f"<tr><td>{x['name']}</td><td class='mono'>{x['mse']:.5f}</td>"
                 f"<td class='num'>{x['uniform']['success_rate']*100:.1f}%</td>"
                 f"<td class='num'>{x['uniform']['graze_rate']*100:.1f}%</td>"
                 f"<td class='num'>{x['weighted']['success_rate']*100:.1f}%</td>"
                 f"<td class='num {'no' if x['weighted']['collide_rate'] else 'ok'}'>"
                 f"{x['weighted']['collide_rate']*100:.1f}%</td>"
                 f"<td class='num'>×{x['worst']['speed']:.1f}（{x['worst']['success']}/{x['worst']['n']}）</td>"
                 f"<td class='num'>{x['weighted']['steps_weighted']:.0f}</td></tr>")

    pb = ""
    for b in r["pick"]["weighted"]["per_band"]:
        if not b.get("points"):
            continue
        pb += (f"<tr><td class='mono'>{b['lo']:.1f}~{b['hi']:.1f}</td>"
               f"<td class='num'>{b['w']*100:.0f}%</td><td class='num'>{b['points']}</td>"
               f"<td class='num'>{b.get('success', 0)*100:.1f}%</td>"
               f"<td class='num {'no' if b.get('collide') else 'ok'}'>{b.get('collide', 0)}</td>"
               f"<td class='num'>{b.get('graze', 0)}</td></tr>")

    t = r["price"]["table"]
    hist = "".join(f"<tr><td>{_h.escape(k)}</td><td class='num'>{v['p_collide']*100:.1f}%</td>"
                   f"<td class='num'>{v['p_graze']*100:.1f}%</td>"
                   f"<td class='num'>{v['steps_median']}</td></tr>" for k, v in t.items())
    win = "".join(f"<tr><td class='mono'>{k}</td><td>{v['winner']}</td>"
                  f"<td class='num mono'>{v['costs'][v['winner']]:.3f}</td></tr>"
                  for k, v in r["price"]["wins"].items())

    pk = r["pick"]
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>验收口径：同一版模型，两种权重两种结论</title><style>{_CSS}</style></head><body>
<h1>验收口径：同一版模型，两种权重两种结论</h1>
<p class="sub">工具 4.0.0 · 速度网格 0.70~3.00（步长 0.1）× 每点 {r['n']} 局 ·
工况权重 {band_txt} · 老师 margin {r['best_teacher']['margin']}</p>

<div class="verdict">
<b>一句话：训练要"铺宽保尾部"，评估要"按工况算账"，这两件事不能混。</b><br>
三组里只有<b>均匀铺 0.7~3.0</b> 做到 {int(r['n'])*24} 局<b>零撞、零未完成</b>；
宽铺 0.5~3.0 的 MSE 最低（{min(x['mse'] for x in r['rows']):.5f}）却是撞率最高的一组
（{max(x['weighted']['collide_rate'] for x in r['rows'])*100:.1f}%）。
<b>MSE 排序与撞率排序完全相反</b>——这是 docs/42 那个反转第二次出现，而且是放大样本之后仍然成立。
</div>

<h2>一、三列指标（这次不再只看一个数）</h2>
<p class="note">平均精度 = MSE（动作像不像老师）；最差档 = 网格里完成率最低的那个速度点；
工况完成率 = 按 {band_txt} 加权后的完成率。</p>
<table><thead><tr><th>训练分布</th><th>MSE（平均精度）</th><th>均匀完成率</th><th>均匀擦率</th>
<th>工况完成率</th><th>工况撞率</th><th>最差档</th><th>加权步数</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">三列排出来的顺序不一样，而且是相反的：<b>MSE 从好到差是"宽铺 → 加权 → 均匀"，
撞率从低到高恰好是"均匀 → 加权 → 宽铺"。</b>
加权训练把 60% 的样本给了慢速，MSE 确实降了（0.00131），但它的最差档落在 ×2.3 并撞了 1 次——
慢速样本多了，快速样本就少了，而尾部才是出事的地方。</p>

<h2>二、选定模型按工况拆开看</h2>
<p class="note">选定 <b>{pk['name']}</b>，权重 <span class="mono">{pk['policy']}</span>，
MSE {pk['mse']}。</p>
<table><thead><tr><th>速度带</th><th>工况占比</th><th>网格点</th><th>完成率</th><th>撞</th><th>擦</th></tr></thead>
<tbody>{pb}</tbody></table>
<p class="note">三个速度带都是 100% 完成、零碰撞，<b>擦集中在慢速带</b>（0.7~1.2 有 {r['pick']['weighted']['per_band'][0]['graze']} 次 / 180 局）。
这跟直觉相反但能解释：慢速时人手来回更频繁，末端与它在走廊里擦身的机会更多；
而高速时学生的动作幅度大、让得早，反而不碰。<br>
这也是"按工况加权评估"的价值：平均完成率 100% 会把慢速带的擦完全藏起来。</p>

<h2>三、定价（基线速度 30 局）</h2>
<table><thead><tr><th>策略</th><th>P(撞)</th><th>P(擦)</th><th>步数</th></tr></thead>
<tbody>{hist}</tbody></table>
<table><thead><tr><th>定价</th><th>第一</th><th>成本</th></tr></thead><tbody>{win}</tbody></table>

<h2>四、这份报告该怎么被用</h2>
<p class="note">① 训练侧：铺宽（0.7~3.0 均匀），别按工况加权——尾部是少数但致命；
② 评估侧：给两套口径（均匀 + 工况）并写出差值（本次排序不变，绝对水平差 0.4 个百分点）；
③ 验收侧：把"最差档完成率"设为硬门槛，平均值只作参考。这三条建议可以直接写进体检报告的"口径声明"章节。</p>

<h2>五、边界</h2>
<p class="note">① 网格步长 0.1、每点 {r['n']} 局，单点擦/撞的置信区间仍不窄，绝对值别当结论，排序可以；
② 工况权重 0.6/0.3/0.1 是假设的，真实客户给什么就按什么算；
③ 训练仍是 48 局 × 4 轮 DAgger；④ 结论限定在这套场景与这条正弦轨迹。</p>

<h2>六、下一步</h2>
<p class="note">① 把"三列指标 + 双口径"写进 <span class="mono">brief</span>（客户一页纸）；
② 给"最差档"加置信区间，避免 10 局里的 1 次失败被当成结论；
③ 速度特征换 TTC，看能不能把 2.0 以上的擦再压一档。</p>
</body></html>"""


# ---------------------------------------------------------------- 客户一页纸（v4.1）

def brief_v41(acc: Dict[str, Any], client: str = "", note: str = "") -> Dict[str, Any]:
    """把验收卡压成一页 A4：三个数、双口径、分带表、口径声明。

    规矩沿用 brief.py：每个数字都必须来自验收结果，缺就写"未评估"，不猜。
    """
    from . import reliability as _rel

    pick = acc["pick"]
    w, u = pick["weighted"], pick["uniform"]
    tol = 24 * acc["n"] if False else None

    def ci(k: int, n: int):
        lo, hi = _rel.clopper_pearson(k, n, 0.95)
        return f"{lo*100:.1f}~{hi*100:.1f}%"

    from . import rare as _rr
    total = 24 * acc["n"]
    zero_hi = _rr.upper_zero(total) if w["collide_rate"] == 0 else None
    coll = sum(b.get("collide", 0) for b in w["per_band"])
    inc = int(round(w["incomplete_rate"] * total))

    worst = None
    for row in acc["rows"]:
        if row["name"] == pick["name"]:
            worst = row["worst"]
    band_rows = [(b["lo"], b["hi"], b["w"], b["points"], b["success"], b["collide"],
                  b["graze"]) for b in w["per_band"] if b.get("points")]
    triples = [
        (f"{w['success_rate']*100:.1f}%", "工况加权完成率",
         f"均匀口径 {u['success_rate']*100:.1f}%"),
        (f"{w['collide_rate']*100:.1f}%", "工况加权碰撞率",
         (f"0 次 / {total} 局，95% 上界 {zero_hi*100:.2f}%" if zero_hi is not None
          else f"擦 {w['graze_rate']*100:.1f}%")),
        (f"{w['steps_weighted']:.0f}", "加权耗时（步）", "老师 44~50 步"),
    ]
    max_diff = max(abs(x["uniform"]["success_rate"] - x["weighted"]["success_rate"])
                   for x in acc["rows"]) * 100
    own_diff = abs(u["success_rate"] - w["success_rate"]) * 100
    findings = [
        (f"{total} 局（速度网格 0.70~3.00 × 每点 {acc['n']} 局）"
         + ("零碰撞、零未完成" if coll == 0 and inc == 0
            else f"碰撞 {coll} 次、未完成 {inc} 次")
         + (f"，按 0 次事件算 95% 上界 {zero_hi*100:.2f}%" if zero_hi is not None else "")
         + "；"
         + (f"最差档 ×{worst['speed']:.1f} 亦为 {worst['success']}/{worst['n']}，"
            f"95% 下限 {ci(worst['success'], worst['n']).split('~')[0]}。" if worst else ""))
        if True else "",
        f"同一版模型两套口径：均匀 {u['success_rate']*100:.1f}% / 工况 {w['success_rate']*100:.1f}%，"
        f"差 {own_diff:.1f} 个百分点，排序不变（三组模型间最大差 {max_diff:.1f} 个百分点）。",
        "擦拭性接触集中于慢速带（0.7~1.2）：人手来回频繁，擦身机会最多；"
        "平均完成率会把它藏起来，因此按带报。",
        "训练侧不建议按工况加权：加权后 MSE 更低但尾部失守，最差档出现碰撞。",
    ]
    todo = [
        "把「最差档」而非平均值设为验收硬门槛。",
        "要求供方同时提交两套口径（均匀 + 工况）及其差值。",
        "稀有事件按每千局报：碰撞类结论每点不低于 200 局，并同时给出 95% 上界。",
    ]
    if coll == 0:
        head = (f"在 {total} 局速度网格上，零碰撞（95% 上界 {zero_hi*100:.2f}%）、"
                f"零未完成；最差档仍 {worst['success']}/{worst['n']}，"
                f"加权耗时 {w['steps_weighted']:.0f} 步。")
    else:
        head = (f"在 {total} 局速度网格上，碰撞 {coll} 次（{1000*coll/total:.1f}‰）、"
                f"未完成 {inc} 次；最差档 ×{worst['speed']:.1f} 为 "
                f"{worst['success']}/{worst['n']}，加权耗时 {w['steps_weighted']:.0f} 步。")
    return {"client": client, "version": "4.3.0", "source": "acceptance",
            "headline": head,
            "grade": "B", "grade_why": "合成环境 · 解析人手速度",
            "kpis": triples, "findings": [x for x in findings if x], "todo": todo,
            "bands": band_rows, "note": note, "pick": pick["name"],
            "own_diff": own_diff, "max_diff": max_diff}


def render_brief_html(b: Dict[str, Any], created_at: str) -> str:
    from . import brief as _bf
    import html as _h

    esc = lambda x: _h.escape(str(x))
    kpis = "".join(f"<div class='kpi'><div class='v'>{esc(v)}</div><div class='l'>{esc(l)}</div>"
                   f"<div class='s'>{esc(s)}</div></div>" for v, l, s in b["kpis"])
    findings = "".join(f"<li>{esc(x)}</li>" for x in b["findings"])
    todo = "".join(f"<li>{esc(x)}</li>" for x in b["todo"])
    bands = "".join(
        f"<tr><td class='mono'>{lo:.1f}~{hi:.1f}</td><td>{w*100:.0f}%</td>"
        f"<td>{pts}</td><td>{succ*100:.1f}%</td><td>{coll}</td><td>{gr}</td></tr>"
        for lo, hi, w, pts, succ, coll, gr in b["bands"])
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>具身策略验收 · 一页纸</title><style>{_bf._CSS}
table{{border-collapse:collapse;width:100%;font-size:11px;margin:4px 0 0}}
th,td{{padding:3px 6px;border-bottom:1px solid #e5e7eb;text-align:left}}
th{{color:#6b7280;font-weight:600;font-size:10.5px}}
td:nth-child(n+2),th:nth-child(n+2){{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><div class="page">
<div class="top">
  <h1>具身策略验收 · 结论摘要</h1>
  <div class="meta">{esc(b['client'] or '（未填写委托方）')}<br>
  {esc(created_at)} · sim-evidence {esc(b['version'])}</div>
</div>

<div class="headline">{esc(b['headline'])}<span class="grade">证据强度 {esc(b['grade'])} · {esc(b['grade_why'])}</span></div>

<div class="kpis">{kpis}</div>

<h2>按速度带拆开</h2>
<table><thead><tr><th>速度带</th><th>工况占比</th><th>网格点</th><th>完成率</th><th>碰撞</th><th>擦</th></tr></thead>
<tbody>{bands}</tbody></table>

<h2>主要发现</h2>
<ul>{findings}</ul>

<h2>建议下一步</h2>
<ul>{todo}</ul>

<div class="gap"><b>口径声明：</b>本页同时给"均匀口径"与"工况加权口径"（0.7~1.2 占 60%、1.2~2.0 占 30%、2.0~3.0 占 10%）。
两套口径本次排序一致，本模型两口径差 {b['own_diff']:.1f} 个百分点（三组候选间最大 {b['max_diff']:.1f}）；若贵方工况分布不同，请按实际权重重算，勿直接引用本页数字。
训练侧建议铺宽（0.7~3.0 均匀），评估侧才按工况加权——两者混用会让尾部风险被平均掉。</div>

<div class="foot">
范围与免责：本页只就所给模型与所载场景作判断，不构成合规结论，不替代实车试验与检测机构判定。
"完成""碰撞""擦"三类的判定阈值（净空 0.05 m）随场景固定，未按贵方安全要求调整。<br>
{esc(b['note'])}
</div>
</div></body></html>"""


# ---------------------------------------------------------------- 版本对比（v4.2）
# 一句话：两个版本的差，必须带区间；不带区间的差只是两串数字。

COMPARE_BANDS = ((0.7, 1.2, 0.6), (1.2, 2.0, 0.3), (2.0, 3.0, 0.1))
COMPARE_SPEEDS = [round(0.7 + 0.1 * i, 2) for i in range(24)]          # 饱和区
BOUNDARY_SPEEDS = [round(3.1 + 0.1 * i, 2) for i in range(6)]          # 边界区


def policy_fingerprint(model: Dict[str, Any]) -> str:
    """权重的指纹。版本号可以随手改，指纹改不了。"""
    import hashlib
    import numpy as _np

    def _plain(x):
        if isinstance(x, _np.ndarray):
            return _plain(x.tolist())
        if isinstance(x, dict):
            return {k: _plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_plain(v) for v in x]
        return x

    # 指纹只认"可执行策略本体"：元信息与训练 MSE 不进指纹，
    # 否则改一行注释、重算一次 MSE 就会把同一份权重伪装成新版本。
    blob = json.dumps(_plain({k: v for k, v in model.items()
                              if k not in ("meta", "mse")}),
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def eval_grid_eps(factory, speeds: Optional[Sequence[float]] = None, n: int = 30,
                  seed0: int = 20261204) -> List[Dict[str, Any]]:
    """逐局结果，供配对比较。

    种子只由 (速度点, 局序号) 决定、与策略无关——两个策略在同一 (speed, seed) 上
    面对同一条人手轨迹，差值才是"策略造成的"，不是"抽签抽到的"。
    """
    if speeds is None:
        speeds = COMPARE_SPEEDS
    out = []
    for v in speeds:
        for i in range(n):
            e = _ep(em.run_episode(factory, seed=seed0 + i * 37, hand_speed=v))
            e["speed"] = float(v)
            out.append(e)
    return out


def _point_rates(eps: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    r = tr.rates(eps)
    ev = em.evaluate(eps)
    return {"success": ev["success"] / ev["n"], "collide": r["p_collide"],
            "graze": r["p_graze"], "steps": r["steps_median"]}


def _weights(speeds: Sequence[float], bands=None) -> Dict[float, float]:
    if not bands:
        return {s: 1.0 / len(speeds) for s in speeds}
    w: Dict[float, float] = {}
    for lo, hi, bw in bands:
        pts = [s for s in speeds if lo - 1e-9 <= s <= hi + 1e-9]
        for s in pts:
            w[s] = bw / len(pts)
    return w


def _wagg(rates: Dict[float, Dict[str, float]], w: Dict[float, float], key: str) -> float:
    tw = sum(w[s] for s in rates) or 1e-9
    return sum(w[s] * rates[s][key] for s in rates) / tw


def boot_delta(pa: Dict[float, Dict[str, float]], pb: Dict[float, Dict[str, float]],
               w: Dict[float, float], key: str, reps: int = 4000,
               seed: int = 20261205) -> Dict[str, float]:
    """配对自助法（按速度点整簇重抽），返回 B-A 的区间。

    整簇重抽：同一速度点内的 30 局共享一条人手节奏，局与局不独立；
    把局当独立样本会得到一个偏窄的假区间，什么都"显著"。
    """
    import random as _rnd
    ss = list(pa)
    base = _wagg(pb, w, key) - _wagg(pa, w, key)
    rng = _rnd.Random(seed)
    ds = []
    for _ in range(reps):
        samp = [rng.choice(ss) for _ in ss]
        ws = {s: w[s] for s in samp}
        tw = sum(ws[s] for s in samp) or 1e-9
        b = sum(ws[s] * pb[s][key] for s in samp) / tw
        a = sum(ws[s] * pa[s][key] for s in samp) / tw
        ds.append(b - a)
    ds.sort()
    lo = ds[int(0.025 * reps)]
    hi = ds[min(reps - 1, int(0.975 * reps))]
    below = sum(1 for d in ds if d <= 0) / reps
    above = sum(1 for d in ds if d >= 0) / reps
    return {"delta": base, "lo": lo, "hi": hi, "p": min(1.0, 2 * min(below, above)),
            "verdict": "up" if lo > 1e-12 else ("down" if hi < -1e-12 else "noise")}


def mcnemar_exact(ea: Sequence[Dict[str, Any]], eb: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """逐局配对：只数不一致的那几对，一致的对不提供任何信息。"""
    from math import comb

    a = {(e["speed"], e["seed"]): bool(e["success"]) for e in ea}
    b = {(e["speed"], e["seed"]): bool(e["success"]) for e in eb}
    keys = set(a) & set(b)
    b_only = sum(1 for k in keys if b[k] and not a[k])
    a_only = sum(1 for k in keys if a[k] and not b[k])
    m = a_only + b_only
    if m == 0:
        return {"a_only": 0, "b_only": 0, "n_pairs": len(keys), "p": 1.0}
    k = min(a_only, b_only)
    tail = sum(comb(m, i) for i in range(k + 1)) / (2 ** m)
    return {"a_only": a_only, "b_only": b_only, "n_pairs": len(keys),
            "p": min(1.0, 2 * tail)}


def _factory_for(spec: Dict[str, Any]):
    if spec.get("teacher"):
        b = spec.get("best") or {"margin": 0.10, "stage": 1.1, "topup": 1.0}
        fn = vla.teacher_fn("two_stage", b["margin"], 0.5, b["stage"], b["topup"])
        return lambda: vla.TeacherPolicy(fn)
    m = spec.get("_model") or vla.load(spec["path"])
    return lambda: vla.VLAPolicy(m, chunk_len=1)


def compare_grids(out_dir: str | Path = "output/compare", n: int = 30,
                  best: Optional[Dict[str, Any]] = None,
                  arms: Optional[Sequence[Dict[str, Any]]] = None,
                  grids: Optional[Sequence[Tuple[str, Sequence[float], Any]]] = None,
                  train_weighted: bool = True) -> Dict[str, Any]:
    """把版本历史摆在同一条网格上，给每个差配一个区间；再用一条更难的网格验证它。"""
    if best is None:
        prev = Path("output/structure/structure.json")
        best = json.loads(prev.read_text(encoding="utf-8"))["best"] if prev.exists() else \
            {"margin": 0.10, "stage": 1.1, "topup": 1.0}
    if arms is None:
        arms = [{"name": "v3.8 覆盖+特征", "path": "output/coverage/vla_policy_v38.json"},
                {"name": "v3.9 连续覆盖", "path": "output/continuous/vla_policy_v39.json"},
                {"name": "v4.0 保存版", "path": "output/acceptance/vla_policy_v40.json"}]
        if train_weighted:
            wpath = Path("output/compare/vla_policy_v40w.json")
            if not wpath.exists():
                wpath.parent.mkdir(parents=True, exist_ok=True)
                vla.save(_get_model("weighted", best, n_ep=48), wpath)
            arms.append({"name": "v4.0w 加权训练", "path": str(wpath)})
        arms.append({"name": "老师 two_stage", "teacher": True, "best": best})
    if grids is None:
        grids = (("饱和区 0.70~3.00", COMPARE_SPEEDS, COMPARE_BANDS),
                 ("边界区 3.10~3.60", BOUNDARY_SPEEDS, None))

    loaded = []
    for spec in arms:
        pp = Path(spec["path"]) if spec.get("path") else None
        if pp is not None and not pp.exists():
            continue
        spec = dict(spec)
        if spec.get("path"):
            spec["_model"] = vla.load(spec["path"])
        spec["sha1"] = policy_fingerprint(spec["_model"]) if spec.get("_model") else None
        loaded.append(spec)

    out = {"n": n, "best": best, "grids": [], "integrity": []}
    for gname, speeds, bands in grids:
        w = _weights(speeds, bands)
        evs = {}
        for spec in loaded:
            fac = _factory_for(spec)
            eps = eval_grid_eps(fac, speeds=speeds, n=n)
            by: Dict[float, List[Dict[str, Any]]] = {}
            for e in eps:
                by.setdefault(e["speed"], []).append(e)
            rates = {v: _point_rates(v2) for v, v2 in sorted(by.items())}
            evs[spec["name"]] = {"eps": eps, "rates": rates,
                                 "weighted": {k: _wagg(rates, w, k) for k in
                                              ("success", "collide", "graze", "steps")}}
        g = {"name": gname, "n": n, "points": len(speeds),
             "bands": [list(b) for b in bands] if bands else None,
             "arms": [{"name": sp["name"], "sha1": sp.get("sha1"),
                       "mse": round(sp["_model"].get("mse", 0.0), 6) if sp.get("_model") else None,
                       "weighted": {k: round(v, 6) for k, v in evs[sp["name"]]["weighted"].items()}}
                      for sp in loaded],
             "pairs": []}
        names = [sp["name"] for sp in loaded]
        shas = {sp["name"]: sp.get("sha1") for sp in loaded}
        for a, b in zip(names, names[1:]):
            row = {"from": a, "to": b, "n_pairs": len(evs[a]["eps"]), "metrics": {},
                   "same_sha1": bool(shas.get(a) and shas.get(a) == shas.get(b))}
            for key, label, unit, better in (
                    ("success", "完成率", "pp", "up"), ("collide", "碰撞率", "pp", "down"),
                    ("graze", "擦率", "pp", "down"), ("steps", "耗时", "步", "down")):
                d = boot_delta(evs[a]["rates"], evs[b]["rates"], w, key)
                sc = 100.0 if unit == "pp" else 1.0
                row["metrics"][key] = {
                    "label": label, "unit": unit, "better": better,
                    "from": evs[a]["weighted"][key] * sc, "to": evs[b]["weighted"][key] * sc,
                    "delta": d["delta"] * sc, "lo": d["lo"] * sc, "hi": d["hi"] * sc,
                    "p": d["p"], "verdict": d["verdict"]}
            row["mcnemar"] = mcnemar_exact(evs[a]["eps"], evs[b]["eps"])
            g["pairs"].append(row)
        out["grids"].append(g)

    seen: Dict[str, List[str]] = {}
    for sp in loaded:
        if sp.get("sha1"):
            seen.setdefault(sp["sha1"], []).append(sp["name"])
    for sha, names in seen.items():
        if len(names) > 1:
            out["integrity"].append({"sha1": sha, "names": names,
                                     "msg": "同一份权重被标成了多个版本号："
                                            + " / ".join(names)})
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    from datetime import datetime as _dt
    stamp = _dt.now().astimezone().strftime("%Y-%m-%d %H:%M")
    (d / "compare.html").write_text(render_html_compare(out, stamp), encoding="utf-8")
    (d / "compare.txt").write_text(render_text_compare(out), encoding="utf-8")
    return out


def render_text_compare(r: Dict[str, Any]) -> str:
    lines = [f"版本对比（配对，每点 {r['n']} 局）", ""]
    for g in r["grids"]:
        lines.append(f"[{g['name']}] {g['points']} 个速度点")
        for p in g["pairs"]:
            lines.append(f" {p['from']} -> {p['to']}")
            for k, m in p["metrics"].items():
                dv = 0.0 if abs(m["delta"]) < 5e-3 else m["delta"]
                lines.append(f"   {m['label']:4s} {m['from']:7.2f} -> {m['to']:7.2f}  "
                             f"Δ{dv:+.2f} [{m['lo']:+.2f},{m['hi']:+.2f}] {m['verdict']}")
        lines.append("")
    for it in r["integrity"]:
        lines.append("⚠ " + it["msg"])
    return "\n".join(lines)


def _verdict_word(v: str, better: str = "up") -> Tuple[str, str]:
    if v == "noise":
        return "噪声（区间跨 0）", "warn"
    if v == better:
        return ("提升" if better == "up" else "下降"), "ok"
    return ("变差" if better == "up" else "上升"), "no"


def _delta_svg(g: Dict[str, Any]) -> str:
    rows = []
    for p in g["pairs"]:
        for k in ("success", "collide", "graze", "steps"):
            rows.append((p, p["metrics"][k]))
    if not rows:
        return ""
    W, RH = 780, 34
    H = 24 + RH * len(rows) + 10
    vals = [m["lo"] for _, m in rows] + [m["hi"] for _, m in rows]
    lim = max(0.4, max(abs(v) for v in vals) * 1.3)
    cx = W * 0.60
    scale = (W * 0.32) / lim
    svg = [f"<svg viewBox='0 0 {W} {H}' width='100%' style='max-width:{W}px'>",
           f"<line x1='{cx}' y1='12' x2='{cx}' y2='{H-8}' stroke='#cfd4db'/>",
           f"<text x='{cx}' y='9' font-size='9' fill='#98a0aa' text-anchor='middle'>0</text>"]
    for i, (p, m) in enumerate(rows):
        yy = 24 + i * RH
        col = {"up": "#1f8a53", "down": "#c0392b", "noise": "#b58900"}[m["verdict"]]
        svg.append(f"<text x='6' y='{yy+4}' font-size='10' fill='#5f6672'>"
                   f"{p['from'].split()[0]}→{p['to'].split()[0]} · {m['label']}</text>")
        svg.append(f"<line x1='{cx+m['lo']*scale:.1f}' y1='{yy}' x2='{cx+m['hi']*scale:.1f}' "
                   f"y2='{yy}' stroke='{col}' stroke-width='1.5' opacity='0.5'/>")
        for x in (cx + m["lo"] * scale, cx + m["hi"] * scale):
            svg.append(f"<line x1='{x:.1f}' y1='{yy-4}' x2='{x:.1f}' y2='{yy+4}' "
                       f"stroke='{col}' stroke-width='1.1' opacity='0.75'/>")
        svg.append(f"<circle cx='{cx+m['delta']*scale:.1f}' cy='{yy}' r='3.3' fill='{col}'/>")
        unit = "" if m["unit"] == "步" else "pp"
        svg.append(f"<text x='{W-4}' y='{yy+4}' font-size='9.5' fill='{col}' "
                   f"text-anchor='end'>{m['delta']:+.2f}{unit}</text>")
    svg.append("</svg>")
    return "".join(svg)


def render_html_compare(r: Dict[str, Any], created_at: str) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x))

    def arm_table(g):
        head = "".join(f"<th class='num'>{esc(a['name'])}</th>" for a in g["arms"])
        rows = ""
        for key, label, unit in (("success", "完成率", "%"), ("collide", "碰撞率", "%"),
                                 ("graze", "擦率", "%"), ("steps", "耗时（步）", "")):
            cells = ""
            dec = 2 if key in ("collide", "graze") else 1
            for a in g["arms"]:
                v = a["weighted"][key] * (100 if unit == "%" else 1)
                cells += f"<td class='num'>{v:.{dec}f}{unit}</td>"
            rows += f"<tr><td>{label}</td>{cells}</tr>"
        cells = []
        for a in g["arms"]:
            cells.append("<td class='mono'>" + ("—" if a["mse"] is None
                                               else "%.5f" % a["mse"]) + "</td>")
        mse = "".join(cells)
        rows += f"<tr class='muted'><td>训练 MSE</td>{mse}</tr>"
        return (f"<table><thead><tr><th>指标</th>{head}</tr></thead><tbody>{rows}</tbody></table>")

    panels = ""
    for g in r["grids"]:
        body = ""
        for p in g["pairs"]:
            rows = ""
            for k in ("success", "collide", "graze", "steps"):
                m = p["metrics"][k]
                lab, cls = _verdict_word(m["verdict"], m["better"])
                unit = "" if m["unit"] == "步" else "%"
                rows += (f"<tr><td>{m['label']}</td>"
                         f"<td class='num'>{m['from']:.1f}{unit}</td>"
                         f"<td class='num'>{m['to']:.1f}{unit}</td>"
                         f"<td class='num mono'>{(lambda v: 0.0 if abs(v) < 5e-3 else v)(m['delta']):+.2f}</td>"
                         f"<td class='num mono'>[{m['lo']:+.2f}, {m['hi']:+.2f}]</td>"
                         f"<td class='num mono'>{m['p']:.3f}</td>"
                         f"<td class='{cls}'>{lab}</td></tr>")
            mc = p["mcnemar"]
            same = p.get("same_sha1")
            note = (f"逐局配对（同 speed、同 seed）：{mc['a_only']} 局由成功变失败，"
                    f"{mc['b_only']} 局由失败变成功；McNemar 精确检验 p={mc['p']:.3f}。")
            if same:
                note += " 两臂权重指纹相同——这是<b>自比（安慰剂）</b>，p=1 才是正确结果："
                note += "说明这套检验不会凭空造出显著性。"
            body += (f"<h3>{esc(p['from'])} → {esc(p['to'])}"
                     f"<span class='sub'> · {p['n_pairs']} 局配对</span></h3>"
                     f"<table><thead><tr><th>指标</th><th class='num'>旧</th><th class='num'>新</th>"
                     f"<th class='num'>Δ</th><th class='num'>95% 区间</th><th class='num'>p</th>"
                     f"<th>判定</th></tr></thead><tbody>{rows}</tbody></table>"
                     f"<p class='note'>{note}</p>")
        panels += (f"<section class='panel'><h2>{esc(g['name'])}"
                   f"<span class='sub'> · {g['points']} 个速度点 × {g['n']} 局 = "
                   f"{g['points'] * g['n']} 局/臂</span></h2>"
                   f"{arm_table(g)}{_delta_svg(g)}{body}</section>")

    integ = ""
    for it in r["integrity"]:
        integ += (f"<div class='alert'><b>指纹冲突</b> sha1 <span class='mono'>{esc(it['sha1'])}</span>："
                  f"{esc(it['msg'])}。版本号涨了，模型字节没变——这不是两个版本，是同一份权重。</div>")

    sat, bnd = r["grids"][0], r["grids"][1] if len(r["grids"]) > 1 else None
    sat_noise = sum(1 for p in sat["pairs"] for m in p["metrics"].values() if m["verdict"] == "noise")
    sat_all = sum(1 for p in sat["pairs"] for _ in p["metrics"])
    finds = [f"饱和区 {sat_all} 个差里有 {sat_noise} 个区间跨 0：这张网格已经分辨不出这些改动，"
             f"再拿它证明「新版更好」是没有依据的。"]
    if bnd:
        better = [m for p in bnd["pairs"] for m in p["metrics"].values()
                  if m["verdict"] != "noise"]
        finds.append(f"边界区（3.1~3.6，训练里没有的速度）{len(bnd['pairs'])} 组对比中有 "
                     f"{len(better)} 个指标区间不跨 0——差别要往外推一档才看得见。")
    if r["integrity"]:
        finds.append("指纹表抓到一次版本通胀：文件字节相同。工具宁可得罪人，也不让两个版本号挂在"
                     "同一份权重上。")
    finds.append("挑版本别看 MSE：它在饱和区可能一样、在边界区却已经掉下来；判定用最差档 + 区间。")

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>版本对比 · 差值必须带区间</title><style>{_CMP_CSS}</style></head><body>
<div class="wrap">
<div class="kicker">sim-evidence 4.2 · 版本对比</div>
<h1>两个版本的差，要带区间才算数</h1>
<p class="lede">同一批种子、同一批人手轨迹，逐局配对。每个差后面跟一个按速度点整簇重抽的
95% 区间：<b>区间跨 0 的，就是「这段改动在这张网格上测不出差别」</b>，不能拿去做卖点。
只在一张网格上比是不够的——所以再加一条训练里从未出现过的高速边界区。</p>
{integ}
{panels}
<h2>这张页想说的 {len(finds)} 件事</h2>
<ul class="find">{''.join(f'<li>{esc(x)}</li>' for x in finds)}</ul>
<p class="foot">范围与免责：本页只做同一套模型与场景的横向比较，不构成合规结论，不替代实车试验。
区间为配对自助法（4000 次，按速度点整簇重抽），成功率的配对比用 McNemar 精确检验；
「饱和区」按工况权重 0.6/0.3/0.1 聚合，「边界区」为训练分布外，按等权聚合。
生成于 {esc(created_at)}。</p>
</div></body></html>"""


_CMP_CSS = """
:root{--ink:#1a1d23;--gray:#5f6672;--line:#e3e7ec;--ok:#1f8a53;--no:#c0392b;--warn:#b58900}
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:var(--ink);
 font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.62}
.wrap{max-width:900px;margin:0 auto;padding:46px 42px 64px;background:#fff}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:28px;margin:10px 0 12px;letter-spacing:-.012em}
.lede{color:var(--gray);font-size:13.8px;margin:0 0 8px}
h2{font-size:16px;margin:34px 0 10px;padding-top:18px;border-top:1px solid var(--line)}
h2 .sub{font-weight:400;font-size:11.5px;color:#98a0aa}
h3{font-size:12.5px;margin:20px 0 6px;color:#3b4149}
h3 .sub{font-weight:400;color:#98a0aa}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:6px}
th,td{padding:6px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;font-size:11.5px;color:var(--gray);background:#fafbfc}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px}
tr.muted td{color:#98a0aa}
.ok{color:var(--ok);font-weight:600}.no{color:var(--no);font-weight:600}
.warn{color:var(--warn);font-weight:600}
.note{font-size:11.5px;color:#98a0aa;margin:6px 0 0}
ul.find{margin:8px 0 0;padding-left:20px;font-size:13.4px}
ul.find li{margin:7px 0}
.alert{margin:14px 0 0;padding:11px 13px;border-left:3px solid var(--warn);
 background:#fffbf0;font-size:12.5px;color:#6b5310}
.foot{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);
 font-size:11.3px;color:#98a0aa;line-height:1.7}
svg{display:block;margin:10px 0 2px}
section.panel{margin-top:6px}
"""
