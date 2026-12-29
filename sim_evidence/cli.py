"""命令行入口。

    python -m sim_evidence.cli run --n 20 --workers 8
    python -m sim_evidence.cli run --adapter carla --host 127.0.0.1 --port 2000 --workers 4
    python -m sim_evidence.cli verify output/<run_id>
    python -m sim_evidence.cli scenarios
    python -m sim_evidence.cli coverage
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
import math
import sys
from pathlib import Path

from . import evidence, pipeline
from .scenario import describe_coverage, load_library

ROOT = Path(__file__).resolve().parent.parent


def cmd_run(args) -> int:
    out = pipeline.run_suite(
        scenario_root=args.scenarios,
        n_per_scenario=args.n,
        seed=args.seed,
        out_dir=args.out,
        thresholds_path=args.thresholds,
        clauses_path=args.clauses,
        suite_name=args.suite,
        workers=args.workers,
        retries=args.retries,
        timeout=args.timeout,
        adapter_name=args.adapter,
        adapter_opts={"host": args.host, "port": args.port, "map": args.map,
                      "spawn": getattr(args, "spawn", 0),
                      "ads_host": getattr(args, "ads_host", None),
                      "ads_port": getattr(args, "ads_port", 9009),
                      "ads_timeout": getattr(args, "ads_timeout", 0.10)},
        resume=args.resume,
        attribute_failures=getattr(args, "attribute", None),
        repeat=args.repeat,
        ads_id=getattr(args, "ads_id", "") or "",
        keep_frames=bool(getattr(args, "keep_frames", False)),
    )
    s = out["summary"]
    rate = 100.0 * s["passed"] / max(1, s["ok"])
    print(f"run_id     : {out['run_id']}")
    print(f"引擎/并发   : {out['adapter']} / {out['workers']} worker")
    print(f"执行用例    : {out['cases']}（通过 {s['passed']} / 失败 {s['failed']} / 异常 {s['errors']}，通过率 {rate:.1f}%）")
    if args.repeat > 1:
        print(f"重复执行    : 每例 {args.repeat} 次，{args.repeat} 次全过才计通过；结论不一致 {s.get('unstable', 0)} 条，指标有离散 {s.get('spread_cases', 0)} 条")
    att = s.get("attribution") or {}
    if att.get("counts"):
        parts = [f"{att['labels'][k]} {n}" for k, n in att["counts"].items()]
        print(f"失败归因    : {' / '.join(parts)}（共 {att['total']} 条失败）")
    bc = s.get("by_class") or {}
    if bc:
        parts = []
        for key, label in (("standard", "标准"), ("generalized", "泛化")):
            b = bc.get(key)
            if b:
                parts.append(f"{label} {b['passed']}/{b['total']}（{100.0*b['passed']/max(1,b['total']):.1f}%）")
        print(f"场景分类    : {' · '.join(parts)}")
    print(f"输出目录    : {out['run_dir']}")
    print(f"报告        : {out['report']}")
    return 0 if s["errors"] == 0 else 2


def cmd_calibrate(args) -> int:
    """把标定样本变成一句可执行的结论，而不是一堆需要人自己比的数字。"""
    import json as _json
    from . import calibrate as _c
    base = args.base_scale
    if base is None:
        try:
            from .adapters.carla_adapter import TIRE_FRICTION_SCALE as base  # type: ignore
        except Exception:  # noqa: BLE001
            base = 4.0
    d = _json.load(open(args.samples, encoding="utf-8"))
    samples = [tuple(x) for x in d.get("samples") or []]
    if len(samples) < 2:
        print(f"✗ 样本不足：{len(samples)} 组。至少两档摩擦才能定斜率")
        return 2
    try:
        res = _c.fit_scale(samples, base)
    except ValueError as exc:
        print(f"✗ 标定失败：{exc}")
        return 2
    print("标定样本：")
    for mu, dec in samples:
        print(f"  摩擦 {mu:.2f} → 减速度 {dec:6.3f} m/s² → 有效附着 {dec/9.80665:.3f}")
    print(f"\n斜率 c（有效附着 / 场景摩擦）= {res['slope_c']:.4f}"
          f"   最大残差 {res['max_residual_mu']:.4f}")
    print(f"当前 scale={res['base_scale']}  →  建议 scale={res['suggested_scale']}")
    print(f"结论：{_c.verdict(res)}")
    return 0


def cmd_verify(args) -> int:
    runner = pipeline.runner_for(
        args.scenarios,
        adapter_name=args.adapter,
        adapter_opts={"host": args.host, "port": args.port, "map": args.map},
    )
    res = evidence.verify(args.run_dir, runner, tol=args.tol)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["reproducible"] else 1


def cmd_evidence(args) -> int:
    """证据索引：每条条款站在哪一层数据上，那层能被验到什么。"""
    from . import evidence_index as ei

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(ei.render_markdown(), encoding="utf-8")
        print(f"已写出 {args.out}")
    else:
        print(ei.render_markdown())
    return 0


def cmd_recheck(args) -> int:
    """不重跑仿真，只从落盘帧复算指标。"""
    from . import recheck as rcheck

    res = rcheck.recheck(args.run_dir, scenario_root=args.scenarios, tol=args.tol)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(rcheck.render(res))
    return 0 if res.get("ok") else 1


def cmd_bench(args) -> int:
    """并发压测：同一批用例在不同并发度下的耗时。"""
    import tempfile
    import time

    rows = []
    for w in [int(x) for x in args.workers.split(",")]:
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            out = pipeline.run_suite(
                scenario_root=args.scenarios,
                n_per_scenario=args.n,
                seed=args.seed,
                out_dir=d,
                thresholds_path=args.thresholds,
                adapter_name=args.adapter,
                workers=w,
                retries=args.retries,
                timeout=args.timeout,
                adapter_opts={"delay": args.delay},
            )
            dt = time.time() - t0
        rows.append((w, out["cases"], dt))
        print(f"workers={w:<3d} 用例={out['cases']:<6d} 耗时={dt:7.3f}s  吞吐={out['cases']/dt:8.1f} 用例/s")
    base = rows[0][2]
    for w, n, dt in rows[1:]:
        print(f"workers={w} 相对串行加速 {base/dt:.2f}x")
    return 0


def cmd_preflight(args) -> int:
    """现场预检：开跑前先确认这六件事，别跑到一半才发现配置不对。"""
    from . import preflight

    rep = preflight.run_preflight(
        args.adapter, {"host": args.host, "port": args.port, "map": args.map,
                       "tm_port": args.tm_port, "delay": args.delay},
        scenario_root=args.scenarios, map_name=args.map, cases=args.cases,
        hours=args.hours, workers=args.workers,
    )
    print(preflight.render_text(rep))
    paths = preflight.write(rep, args.out, args.json)
    print(f"\n报告：{paths['html']}")
    return 0 if rep["fails"] == 0 else 1


def cmd_crosscheck(args) -> int:
    """跨实现交叉验证：结论翻转比数值偏差重要，先看翻转。"""
    from . import crosscheck

    lib = load_library(args.scenarios)
    modes = ["steps", "perception"] if args.mode == "all" else [args.mode]
    rc = 0
    for mode in modes:
        rep = crosscheck.run_crosscheck(
            lib, n_per_scenario=args.n, seed=args.seed, mode=mode, grid_dt=args.grid_dt,
            auto_lag=args.auto_lag,
            extra_a=({"t_shift": args.a_t_shift} if args.a_t_shift else None),
            extra_b=({"t_shift": args.b_t_shift} if args.b_t_shift else None),
        )
        print(crosscheck.render_text(rep))
        paths = crosscheck.write(
            rep,
            str(Path(args.out_dir) / f"crosscheck_{mode}.html"),
            str(Path(args.out_dir) / f"crosscheck_{mode}.json"),
        )
        print(f"\n报告：{paths['html']}\n")
        # steps 是"应当一致"的自检，不一致要报错；perception 是"看差多少"的度量，翻转是预期结果
        if mode == "steps" and not rep["consistent"]:
            rc = 1
    return rc


def cmd_vla_brief(args) -> int:
    """具身策略验收的客户一页纸（A4，可选 PDF）。"""
    import shutil
    import subprocess

    from . import structure as st

    acc = json.loads((Path(args.run) / "acceptance.json").read_text(encoding="utf-8"))
    b = st.brief_v41(acc, client=args.client, note=args.note)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone()
    hp = out / "brief-embodied-v41.html"
    hp.write_text(st.render_brief_html(b, stamp.strftime("%Y-%m-%d %H:%M")), encoding="utf-8")
    print(b["headline"])
    for v, l, s in b["kpis"]:
        print(f"  {l}：{v}（{s}）")
    print(f"\n一页纸：{hp}")
    if args.pdf:
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome:
            print("未找到 chromium，跳过 PDF")
        else:
            pdf = hp.with_suffix(".pdf")
            subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox",
                            f"--print-to-pdf={pdf}", "--no-pdf-header-footer", str(hp)],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"PDF：{pdf}" if pdf.exists() else "PDF 生成失败")
    return 0


def cmd_vla_spec_register(args) -> int:
    from . import policy as pol

    try:
        spec = pol.load(args.spec)
    except pol.SpecError as e:
        print(f"口径包不合法：{e}")
        return 2
    r = pol.register(spec, reg_dir=args.dir, effective=args.effective)
    if r.get("conflict"):
        print(f"冲突：{r['why']}")
        return 3
    if r.get("unchanged"):
        print(f"已登记且内容一致：{spec['name']} r{spec['revision']}  {r['fingerprint']}")
        return 0
    rec = r["record"]
    print(f"已登记：{rec['name']} r{rec['revision']}  指纹 {rec['fingerprint']}"
          f"{'  生效 ' + rec['effective'] if rec['effective'] else ''}")
    print(f"文件：{Path(args.dir) / rec['file']}")
    return 0


def cmd_vla_carla_doctor(args) -> int:
    from . import carladoctor as cd

    rep = cd.check(port=args.port, home=args.home, client_version=args.client_ver,
                   python=args.python, host=args.host)
    print(cd.render_text(rep))
    if args.html:
        from . import evidence as ev
        hp = Path(args.html)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(cd.render_html(rep, host=args.host, port=args.port,
                                     version=ev.VERSION), encoding="utf-8")
        print(f"体检单：{hp}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"\nJSON：{args.json}")
    if args.perf and args.sec_per_run:
        got = cd.write_perf(args.perf, args.sec_per_run)
        print(f"实测单局耗时已写入：{args.perf}（{got['sec_per_run']*1000:.2f} ms/局）")
    return 1 if rep["fails"] else 0


def cmd_vla_spec_timeline(args) -> int:
    from . import policy as pol

    z = json.loads(Path(args.zone).read_text(encoding="utf-8"))
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    lrec, lspec = (None, None)
    if not args.no_shadow:
        lrec, lspec = pol.pick(args.shadow, args.reg_dir)
    spr = pol.measured_sec_per_run(z) or None
    label = f" r{lrec['revision']} " if lrec else "今日"
    rows = pol.timeline(z["zones"], args.start, args.end, reg_dir=args.reg_dir,
                        today=today, shadow_spec=lspec, shadow_label=label,
                        sec_per_run=spr, workers=args.workers)
    nxt = pol.upcoming(z["zones"], reg_dir=args.reg_dir, today=today)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    (out / "timeline.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    (out / "timeline.html").write_text(
        pol.render_timeline(rows, "同一批数据，按每月生效口径回放", stamp, nxt,
                            shadow_label=label),
        encoding="utf-8")
    for r in rows:
        if r.get("known"):
            now = r.get("now")
            extra = ""
            if now:
                extra = (f"  →  按{label} {now['ok']}/{now['pending']}/{now['failed']}"
                         f" 上限 {now['cap']:.1f}"
                         + (f" 补 {now['runs']:,} 局 ≈ {now.get('human')}"
                            if now.get("runs") else " 无需补样本"))
            print(f"{r['date']}  r{r['revision']}  可证 {r['ok']}  待定 {r['pending']}"
                  f"  超阈值 {r['failed']}  上限 {r['cap']:.1f} m/s{extra}")
        else:
            print(f"{r['date']}  未登记口径")
    for n in nxt:
        print(f"未生效：r{n['revision']} 自 {n['effective']} 起，届时 可证 {n['ok']} / "
              f"待定 {n['pending']} / 超阈值 {n['failed']}，上限 {n['cap']:.1f} m/s")
    print(f"\n页面：{out / 'timeline.html'}")
    return 0


def cmd_vla_spec_list(args) -> int:
    from . import policy as pol

    rows = pol.history(args.dir)
    if not rows:
        print("注册表为空")
        return 0
    print(f"{'口径包':<22}{'版本':<8}{'指纹':<14}{'生效':<12}客户")
    for r in rows:
        print(f"{r['name'][:20]:<22}r{r['revision']:<7}{r['fingerprint']:<14}"
              f"{(r.get('effective') or '—'):<12}{r.get('client','')}")
    return 0


def cmd_vla_spec(args) -> int:
    """校验口径包，并把分区按分段 θ 重判一遍。"""
    from . import policy as pol

    try:
        spec = pol.load(args.spec)
    except pol.SpecError as e:
        print(f"口径包不合法：{e}")
        return 2
    z = json.loads(Path(args.zone).read_text(encoding="utf-8"))
    zs = pol.rejudge(z["zones"], spec)
    s = pol.summarize(zs)
    print(f"口径包：{spec['name']}（{spec['source']}）")
    for seg in spec["segments"]:
        print(f"  {seg['lo']:.1f}~{seg['hi']:.1f} m/s → θ={seg['theta']*100:.2f}%")
    print(f"重判：可证 {s['certified']} / 超阈值 {s['failed']} / 待定 {s['pending']}"
          f"（判定变化 {s['changed']} 段）")
    for x in zs:
        arrow = "" if x.get("before") in (None, x["status"]) else f"  ← 原 {x['before']}"
        need = (f"，需累计 {x['need_n']:,} 局（+{x['need_n']-x['n']:,}）"
                if x["need_n"] else "")
        print(f"  {x['lo']:.1f}~{x['hi']:.1f}  θ={x['theta']*100:.2f}%  "
              f"{x['k']}/{x['n']:,}  {x['status']}{need}{arrow}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"spec": spec, "zones": zs, "summary": s}
    (out / "spec.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    (out / "spec.html").write_text(pol.render_html(payload, stamp), encoding="utf-8")
    print(f"\n结果：{out / 'spec.json'}\n页面：{out / 'spec.html'}")
    return 0


def cmd_vla_zone_text(args) -> int:
    """分区数据 → 报告措辞（markdown + html），并自查禁用表述。"""
    from . import wording as wd

    if args.check:
        hits = wd.lint(args.check)
        if not hits:
            print("通过：未命中禁用表述")
            return 0
        for h in hits:
            print(f"命中「{h['term']}」：{h['why']}\n  改为：{h['replace']}")
        return 1

    z = json.loads(Path(args.zone).read_text(encoding="utf-8"))
    spec = None
    if args.spec:
        from . import policy as pol
        try:
            spec = pol.load(args.spec)
        except pol.SpecError as e:
            print(f"口径包不合法：{e}")
            return 2
    r = wd.build(z, client=args.client, model=args.model, scenario=args.scenario,
                 spec=spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = out / "report.md"
    md.write_text(wd.render_markdown(r), encoding="utf-8")
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    r["_zones"] = z["zones"]
    hp = out / "report.html"
    cmd = (f"python3 -m sim_evidence.cli vla-zone-text --client \"{args.client}\"")
    hp.write_text(wd.render_html_report(r, stamp, cmd), encoding="utf-8")
    print(r["prose"])
    print(f"\n措辞自查：{'通过' if not r['lint'] else str(len(r['lint'])) + ' 处命中'}")
    if spec:
        print(f"口径包：{spec['name']}")
    print(f"markdown：{md}\nhtml：{hp}")
    return 0


def cmd_vla_zone_brief(args) -> int:
    """分区一页纸：能签到哪里、哪里已经超、超多少。"""
    import shutil
    import subprocess

    from . import zone as zn

    z = json.loads(Path(args.zone).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone()
    if args.spec:
        from . import policy as pol
        try:
            spec = pol.load(args.spec)
        except pol.SpecError as e:
            print(f"口径包不合法：{e}")
            return 2
        prev = None
        if args.prev_zone:
            pz = json.loads(Path(args.prev_zone).read_text(encoding="utf-8"))
            pzs = pz["zones"]
            if args.prev_spec:
                try:
                    pspec = pol.load(args.prev_spec)
                except pol.SpecError as e:
                    print(f"上一版口径包不合法：{e}")
                    return 2
                pzs = pol.rejudge(pzs, pspec)
            else:
                base = pz.get("theta")
                pzs = [dict(x, theta=x.get("theta") or base) for x in pzs]
            prev = {"zones": pzs}
        as_of = args.as_of or datetime.now().astimezone().strftime("%Y-%m-%d")
        st = pol.spec_status(spec, as_of, reg_dir=args.reg_dir)
        b = zn.brief_v49(z, spec, client=args.client, sec_per_run=args.sec_per_run,
                         workers=args.workers, note=args.note, prev=prev,
                         prev_label=args.prev_label, spec_status=st)
        print(f"口径状态：{st['state']}（{st.get('why','')}）")
        b["_spec_segments"] = spec["segments"]
        hp = out / "brief-zone-v49.html"
        hp.write_text(zn.render_brief_v49_html(b, stamp.strftime("%Y-%m-%d %H:%M")),
                      encoding="utf-8")
    else:
        b = zn.brief_v46(z, client=args.client, note=args.note)
        hp = out / "brief-zone-v46.html"
        hp.write_text(zn.render_brief_v46_html(b, stamp.strftime("%Y-%m-%d %H:%M")),
                      encoding="utf-8")
    print(b["headline"])
    for v, l, s in b["kpis"]:
        print(f"  {l}：{v}（{s}）")
    print(f"\n一页纸：{hp}")
    if args.pdf:
        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome:
            print("未找到 chromium，跳过 PDF")
        else:
            pdf = hp.with_suffix(".pdf")
            subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox",
                            f"--print-to-pdf={pdf}", "--no-pdf-header-footer", str(hp)],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"PDF：{pdf}" if pdf.exists() else "PDF 生成失败")
    return 0


def cmd_vla_zone(args) -> int:
    """把速度曲线切成"能签字 / 不能签字 / 待定"三段。"""
    from . import zone as zn

    res = zn.build(out_dir=args.out, theta=args.theta, knee_path=args.knee, arm=args.arm)
    print(zn.render_text_zone(res))
    print(f"\n报告：{Path(args.out) / 'zone.html'}")
    return 0


def cmd_vla_knee(args) -> int:
    """速度–撞率曲线：撞率随速度怎么变、拐点在哪、每类工况要跑多少局。"""
    from . import knee as kn

    res = kn.build(out_dir=args.out, n=args.n, base_upto=args.base_upto)
    print(kn.render_text_knee(res))
    print(f"\n报告：{Path(args.out) / 'knee.html'}")
    return 0


def cmd_vla_rare(args) -> int:
    """稀有事件：把「零碰撞」换算成带局数与上界的句子。"""
    from . import rare as rr

    res = rr.build(out_dir=args.out, n=args.n)
    print(rr.render_text_rare(res))
    print(f"\n报告：{Path(args.out) / 'rare.html'}")
    return 0


def cmd_vla_compare(args) -> int:
    """版本对比：同一网格逐局配对，差值给区间，再拿一条更难的网格验证。"""
    from . import structure as st

    res = st.compare_grids(out_dir=args.out, n=args.n)
    print(st.render_text_compare(res))
    print(f"\n报告：{Path(args.out) / 'compare.html'}")
    return 0


def cmd_vla_accept(args) -> int:
    """三列指标 + 工况加权验收：同一版模型，两种权重两种结论。"""
    from . import structure as st

    res = st.acceptance(out_dir=args.out, run_dir=args.run, n=args.n)
    print(st.render_text_acceptance(res))
    print(f"\n报告：{Path(args.out) / 'acceptance.html'}")
    return 0


def cmd_vla_continuous(args) -> int:
    """连续覆盖：离散六档 → 每局随机取速度，看超时与高速擦能不能消掉。"""
    from . import structure as st

    res = st.build_continuous(out_dir=args.out, run_dir=args.run, n=args.n)
    print(st.render_text_continuous(res))
    print(f"\n报告：{Path(args.out) / 'continuous.html'}")
    return 0


def cmd_vla_coverage(args) -> int:
    """覆盖 vs 特征：2×2 消融，回答"学生学不到到底是缺输入还是缺数据"。"""
    from . import structure as st

    res = st.build_coverage(out_dir=args.out, run_dir=args.run, n=args.n)
    print(st.render_text_coverage(res))
    print(f"\n报告：{Path(args.out) / 'coverage.html'}")
    return 0


def cmd_vla_speed(args) -> int:
    """提前让：margin 随人手速度放大，把高速包线推到底（先否掉减速那条路）。"""
    from . import structure as st

    res = st.build_speed(out_dir=args.out, run_dir=args.run, n=args.n)
    print(st.render_text_speed(res))
    print(f"\n报告：{Path(args.out) / 'speed.html'}")
    return 0


def cmd_vla_student(args) -> int:
    """把学生调到位：DAgger 轮次与 chunk 长度分开拧，并留一条视界消融的负结果。"""
    from . import structure as st

    res = st.build_student(out_dir=args.out, run_dir=args.run, n=args.n)
    print(st.render_text_student(res))
    print(f"\n报告：{Path(args.out) / 'student.html'}")
    return 0


def cmd_vla_struct(args) -> int:
    """结构改造：选边 + 转向 + 两段让开，并与 v3.3 基线重新定价。"""
    from . import structure as st

    res = st.build(out_dir=args.out, run_dir=args.run, n_sweep=args.n_sweep,
                   n_verify=args.n_verify)
    print(st.render_text(res))
    print(f"\n报告：{Path(args.out) / 'structure.html'}")
    return 0


def cmd_vla_tune(args) -> int:
    """预算化调参：允许擦几次的约束下求最快。"""
    from . import vla as _vla

    margins = [float(x) for x in str(args.margins).split(",") if x.strip()]
    tune = _vla.tune_budget(margins=margins, horizon=args.horizon, n=args.n,
                            seed=args.seed, n_ep=args.train_ep, budget=args.budget)
    print(_vla.render_text_tune(tune))
    ver = None
    if args.verify and tune.get("best"):
        ver = _vla.verify_point(args.verify, horizon=args.horizon, n=args.verify_n,
                                seed=args.seed, n_ep=args.train_ep)
        print(f"\n验证（{ver['n']} 局）：成功 {ver['success']}/{ver['n']}，擦 {ver['graze']}，"
              f"步数 {ver['steps_median']}，区间 [{ver['success_ci'][0]*100:.1f}, "
              f"{ver['success_ci'][1]*100:.1f}]%")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp = out / "tune.html"
    hp.write_text(_vla.render_html_tune(tune, ver, meta), encoding="utf-8")
    (out / "tune.json").write_text(json.dumps({"tune": tune, "verify": ver},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_vla_sweep(args) -> int:
    """安全层强度扫描 + 目标可达性判断。"""
    from . import vla as _vla

    margins = [float(x) for x in str(args.margins).split(",") if x.strip()]
    horizons = [float(x) for x in str(getattr(args, "horizons", "0.0,0.5")).split(",") if x.strip()]
    sw = _vla.sweep_margin(margins=margins, n=args.n, seed=args.seed, n_ep=args.train_ep,
                           horizons=horizons)
    reach = _vla.reachability(sw, args.target_graze, args.target_steps)
    reach_h = {str(h): _vla.reachability(sw, args.target_graze, args.target_steps, h)
               for h in horizons}
    print(_vla.render_text_sweep(sw, reach_h))
    for h, rh in reach_h.items():
        p_ = rh["point"]
        print(f"  视界 {h}：{'可达' if rh['reachable'] else '不可达'} · 最近点 margin {p_['teacher_margin']} "
              f"擦率 {p_['p_graze']*100:.1f}% 步数 {p_['steps_median']}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp = out / "reachability.html"
    hp.write_text(_vla.render_html_sweep(sw, reach_h, args.target_graze, args.target_steps, meta),
                  encoding="utf-8")
    (out / "reachability.json").write_text(json.dumps(
        {"sweep": sw, "reachability": reach, "reachability_by_horizon": reach_h,
         "target": {"p_graze_max": args.target_graze, "steps_max": args.target_steps}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_tradeoff(args) -> int:
    """撞 vs 擦：四类分类 + 定价排序 + 支配关系。"""
    from . import tradeoff as td

    a = td.analyze(args.run)
    print(td.render_text(a))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp = out / "tradeoff.html"
    hp.write_text(td.render_html(a, meta), encoding="utf-8")
    (out / "tradeoff.json").write_text(json.dumps(a, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_brief(args) -> int:
    """客户版一页纸：从一次跑批生成结论摘要（可出 PDF）。"""
    from . import brief as bf

    b = bf.build(args.run, client=args.client, note=args.note)
    print(bf.render_text(b))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone()
    hp = out / f"brief-{b['source']}.html"
    hp.write_text(bf.render_html(b, stamp.strftime("%Y-%m-%d %H:%M")), encoding="utf-8")
    print(f"\n一页纸：{hp}")
    if args.pdf:
        import shutil
        import subprocess

        chrome = shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome:
            print("未找到 chromium，跳过 PDF")
        else:
            pdf = hp.with_suffix(".pdf")
            subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox",
                            f"--print-to-pdf={pdf}", "--no-pdf-header-footer",
                            str(hp)], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"PDF：{pdf}" if pdf.exists() else "PDF 生成失败")
    return 0


def cmd_coexist(args) -> int:
    """冲突判据：车/行人/舱内臂同一时间轴，扫一个控制变量看两套判据是否反向。"""
    from . import coexist as co

    caps = [float(x) for x in args.caps.split(",") if x.strip()]
    rows = co.sweep(tuple(caps), ramp_s=args.ramp, arm_kp=args.arm_kp, arm_kd=args.arm_kd)
    res = {"rows": rows, "conflict": co.conflicts(rows)}
    print(co.render_text(res))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp = out / "report.html"
    hp.write_text(co.render_html(res, meta), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({
        "kind": "coexist",
        "conflict": res["conflict"],
        "rows": [{k: r[k] for k in ("cap", "P", "R", "E")} |
                 {"ped_min_gap": r["metrics"]["ped_min_gap"],
                  "max_decel": r["metrics"]["max_decel"],
                  "max_jerk": r["metrics"]["max_jerk"],
                  "ee_drift_max": r["metrics"]["ee_drift_max"],
                  "ee_clear_min": r["metrics"]["ee_clear_min"]} for r in rows],
        "created_at": meta["created_at"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_embodied(args) -> int:
    """具身判据：任务成功率 + 末端安全距离 + 延迟扫描。"""
    from . import embodied as em

    if args.chunks:
        data = em.load_chunks(args.chunks)
        print(f"读入策略日志 {data['path']}：{len(data['rows'])} 段"
              f"{'（synthetic）' if data['meta'].get('synthetic') else ''}")
        seeds = em.episode_seeds(data["rows"])
        n_ep = max(1, len({int(r.get("episode", 0)) for r in data["rows"]}))
        eps = [em.run_episode(lambda i=i: em.ReplayPolicy(data["rows"], episode=i),
                              seeds.get(i, args.seed + i * 37))
               for i in range(min(args.n, n_ep))]
        summary = em.evaluate(eps)
        print(f"  成功 {summary['success']}/{summary['n']}（{summary['success_rate']*100:.1f}%）"
              f" 碰撞 {summary['collisions']} 成功但不安全 {summary['unsafe_success']}")
        res = {"n": summary["n"], "seed": args.seed, "human_moving": True,
               "policies": {"replay": {"summary": summary, "episodes": eps}},
               "latency_sweep": []}
    else:
        res = em.compare(n=args.n, seed=args.seed, conf=args.conf,
                         hand_sweep=getattr(args, "hand_sweep", False),
                         hand_amp=getattr(args, "hand_amp", False))
        print(em.render_text(res))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp = out / "report.html"
    hp.write_text(em.render_html(res, meta), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({
        "kind": "embodied",
        "n": res["n"],
        "policies": {k: v["summary"] for k, v in res["policies"].items()},
        "latency_sweep": res.get("latency_sweep", []),
        "latency_sweep_vla": res.get("latency_sweep_vla", []),
        "vla_model": res.get("vla_model"),
        "vla_error": res.get("vla_error"),
        "hand_sweep": res.get("hand_sweep"),
        "hand_amp": res.get("hand_amp"),
        "created_at": meta["created_at"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if res.get("vla_weights"):
        from . import vla as _vla

        _vla.save(res["vla_weights"], out / "vla_policy.json")
        print(f"真策略权重：{out / 'vla_policy.json'}")
    (out / "episodes.jsonl").write_text("\n".join(
        json.dumps({"policy": k, **{kk: vv for kk, vv in e.items() if kk != "traj"}}, ensure_ascii=False)
        for k, v in res["policies"].items() for e in v["episodes"]), encoding="utf-8")
    print(f"\n报告：{hp}")
    print(f"封包：python3 -m sim_evidence.cli bundle build --run {out} --out dist/embodied.zip")
    return 0


def cmd_sil(args) -> int:
    """开环 vs 闭环：同一批用例，只换被测系统。"""
    from . import sil as sil_mod
    from . import scenario as scen
    from .judge import load_thresholds

    lib = scen.load_library(args.scenarios)
    if args.only:
        keep = {x.strip() for x in args.only.split(",") if x.strip()}
        lib = {k: v for k, v in lib.items() if k in keep}
    th = load_thresholds(args.thresholds)
    res = sil_mod.compare(lib, n=args.n, seed=args.seed, thresholds=th)
    print(f"用例 {res['n']} 条（{len(res['by_scenario'])} 个场景）")
    print(f"  开环（全知 IDM）通过率 {res['open_rate']*100:.1f}%  · 碰撞 {res['open_crash_rate']*100:.1f}%")
    print(f"  闭环（雷达+AEB）通过率 {res['closed_rate']*100:.1f}%  · 碰撞 {res['closed_crash_rate']*100:.1f}%")
    print(f"  结论翻转：开环过→闭环保 {res['flips_down']} 条 / 开环挂→闭环保 {res['flips_up']} 条\n")
    for sid, d in res["by_scenario"].items():
        flag = "  ← 只在这里翻车" if d["closed"] == 0 and d["open"] > 0 else ""
        print(f"  {sid:24s} 开环 {d['open']}/{d['n']}  闭环 {d['closed']}/{d['n']}"
              f"  碰撞 {d['open_crash']}→{d['closed_crash']}{flag}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp, jp = out / "sil.html", out / "sil.json"
    hp.write_text(sil_mod.render_html(res, meta), encoding="utf-8")
    jp.write_text(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_xosc(args) -> int:
    """OpenSCENARIO 导入与映射体检：能复现多少、哪部分没映射。"""
    from . import xosc as xo

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}

    if args.dir:
        res = xo.audit_dir(args.dir, dt=args.dt)
        print(xo.render_text(res))
        hp, jp = out / "xosc.html", out / "xosc.json"
        hp.write_text(xo.render_html(res, meta), encoding="utf-8")
        jp.write_text(json.dumps({k: v for k, v in res.items() if k != "items"}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
        print(f"\n报告：{hp}")
        return 0 if res["total"] else 2

    if not args.file:
        print("需要 --file 或 --dir")
        return 2

    parsed = xo.parse_file(args.file)
    mapped = xo.to_scenario(parsed, dt=args.dt)
    a = xo.audit(parsed, mapped) if mapped.get("ok") else {
        "file": mapped.get("file"), "level": "not_reproducible",
        "reasons": mapped.get("reasons") or [mapped.get("error")],
        "unsupported": {}, "unsupported_total": 0, "notes": []}
    print(xo.render_text({**a, "items": None} if False else a))
    if not mapped.get("ok"):
        return 2

    if args.write:
        dest = Path(args.write)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(mapped["scenario"], ensure_ascii=False, indent=2), encoding="utf-8")
        # 写出来立刻校验一遍：能不能被场景层接受，比“看起来对”重要
        try:
            from . import scenario as scen

            sc = scen.load_scenario(dest)
            print(f"\n已写入并校验通过：{dest}（{len(sc.actors)} 个参与者，{sc.duration:.1f}s）")
            print(f"可以跑：python3 -m sim_evidence.cli run --scenarios {dest.parent} --n 1")
        except Exception as e:  # noqa: BLE001
            print(f"\n已写入 {dest}，但场景校验未通过：{e}")
            return 1
    return 0


def cmd_intake(args) -> int:
    """外部数据体检：别人给的表能撑住什么结论。"""
    from . import intake as it

    data = it.load_table(args.data)
    rep = it.audit(data, thresholds_declared=bool(args.thresholds), conf=args.conf, target=args.target)
    print(it.render_text(rep))
    if not rep.get("available"):
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp, jp = out / "intake.html", out / "intake.json"
    meta = {"version": evidence.VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    hp.write_text(it.render_html(rep, meta), encoding="utf-8")
    jp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_bundle(args) -> int:
    """证据包：把 run 与各层报告钉成一包，附根哈希。"""
    from . import bundle as bd

    if args.bundle_cmd == "verify":
        print(bd.render_text(bd.verify(args.zip)))
        return 0 if bd.verify(args.zip)["ok"] else 1

    extras = list(args.include or [])
    if not extras:
        # 默认带上下载目录里存在的各层报告，缺的会在清单里标出来，不静默
        cand = ["report.html", "compliance_gap.html", "tolerance.html", "reliability.html",
                "crosscheck_steps.html", "crosscheck_perception.html", "registration.html",
                "preflight.html", "credibility.html", "clause_workbench.html", "realdata.html"]
        extras = [str(Path("output") / c) for c in cand if (Path("output") / c).exists()]
    run = Path(args.run)
    if not run.exists():
        print(f"run 目录不存在：{run}")
        return 2
    m = bd.build(run, args.out, extras=extras, note=args.note)
    print(f"证据包 · {run.name} · 版本 {m['version']}")
    print(f"  文件 {m['file_count']} 个 / {m['total_bytes'] / 1024:.0f} KB → {m['zip']}（{m['zip_bytes'] / 1024:.0f} KB 压缩后）")
    rs = m.get("run_summary") or {}
    if rs:
        print(f"  用例 {rs.get('total')} · 通过 {rs.get('passed')} · 失败 {rs.get('failed')} · 异常 {rs.get('errors')}")
    print(f"  根哈希 {m['root_sha256']}")
    if m["missing_expected_reports"]:
        print(f"  缺的报告（已在清单里标出）：{', '.join(m['missing_expected_reports'])}")
    print("")
    print(bd.render_text(bd.verify(m["zip"])))
    return 0


def cmd_realdata(args) -> int:
    """实车数据比对：先卡数据质量，再按事件/触发零点开环比。"""
    from . import realdata as rd
    from .adapters import registry
    from .generator import generate_cases

    lib = load_library(args.scenarios)
    if args.scenario not in lib:
        print(f"场景不存在：{args.scenario}")
        return 2
    sc = lib[args.scenario]
    log = rd.load_log(args.log)
    rep = rd.compare(log, [], anchor=args.anchor) if not log.get("available") else None

    case = generate_cases(sc, n=max(1, args.n), seed=args.seed)[0]
    sim = registry.create("mock", {}).run(sc, case)["frames"]
    rep = rd.compare(log, sim, anchor=args.anchor, window_s=args.window)
    rep["scenario_id"] = args.scenario
    rep["version"] = evidence.VERSION
    print(rd.render_text(rep))
    if not rep.get("available"):
        return 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp, jp = out / "realdata.html", out / "realdata.json"
    hp.write_text(rd.render_html(rep), encoding="utf-8")
    jp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0 if rep["consistent"] else 1


def cmd_reliability(args) -> int:
    """可靠性样本量：这批条数能支撑多强的结论。"""
    from . import reliability as rl

    lib = load_library(args.scenarios)
    rep = rl.assess(args.run, conf=args.conf, target=args.target,
                    tags_of={k: (v.tags or []) for k, v in lib.items()},
                    class_of={k: v.scenario_class for k, v in lib.items()})
    print(rl.render_text(rep))
    if not rep.get("available"):
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp, jp = out / "reliability.html", out / "reliability.json"
    hp.write_text(rl.render_html(rep), encoding="utf-8")
    jp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_tolerance(args) -> int:
    """判据口径重判：换阈值不重跑仿真，量出“结论有多少是口径给的”。"""
    from . import tolerance as tol

    lib = load_library(args.scenarios)
    names = args.profiles.split(",") if args.profiles else ["default", "strict", "relaxed"]
    profiles = [tol.load_profile(n) for n in names]
    rep = tol.rejudge(args.run, profiles, tol.tags_map(lib))
    print(tol.render_text(rep))
    if not rep.get("available"):
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp, jp = out / "tolerance.html", out / "tolerance.json"
    hp.write_text(tol.render_html(rep), encoding="utf-8")
    jp.write_text(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_register(args) -> int:
    """轨迹配准：先把出生位姿对齐，再谈两条轨迹差多少。"""
    from . import registration as reg
    from .adapters import registry
    from .generator import generate_cases

    lib = load_library(args.scenarios)
    if args.scenario:
        want = set(args.scenario.split(","))
        lib = {k: v for k, v in lib.items() if k in want}

    a_opts: dict = {"pose_yaw": args.a_pose_yaw, "pose_dx": args.a_pose_dx, "pose_dy": args.a_pose_dy}
    b_opts: dict = {"pose_yaw": args.b_pose_yaw, "pose_dx": args.b_pose_dx, "pose_dy": args.b_pose_dy}
    if args.b_dt:
        b_opts["dt"] = args.b_dt
    ad_a = registry.create(args.adapter_a, a_opts)
    ad_b = registry.create(args.adapter_b, b_opts)

    reports = []
    for sid in sorted(lib):
        sc = lib[sid]
        per = []
        for case in generate_cases(sc, n=args.n, seed=args.seed):
            ra = ad_a.run(sc, case)
            rb = ad_b.run(sc, case)
            r = reg.register_pair(ra["frames"], rb["frames"], anchor_frames=args.anchor_frames)
            r["scenario_id"] = sid
            r["case_id"] = case.case_id
            per.append(r)
        ok = [x for x in per if x.get("available")]
        if not ok:
            reports.append({"available": False, "scenario_id": sid, "reason": per[0].get("reason")})
            continue
        # 场景级取用例中位，避免一条极端用例决定整条场景的结论
        med = lambda k: sorted([x["resid_anchor"][k] for x in ok])[len(ok) // 2]
        base = ok[len(ok) // 2]
        reports.append({
            "available": True,
            "scenario_id": sid,
            "anchor": base["anchor"],
            "fit": base["fit"],
            "resid_anchor": {
                **base["resid_anchor"],
                "rmse": round(med("rmse"), 4),
                "lateral": {**base["resid_anchor"]["lateral"],
                            "abs_mean": round(sorted([x["resid_anchor"]["lateral"]["abs_mean"] for x in ok])[len(ok) // 2], 4)},
                "longitudinal": {**base["resid_anchor"]["longitudinal"],
                                 "abs_mean": round(sorted([x["resid_anchor"]["longitudinal"]["abs_mean"] for x in ok])[len(ok) // 2], 4)},
            },
            "resid_fit": {"rmse": round(sorted([x["resid_fit"]["rmse"] for x in ok])[len(ok) // 2], 4)},
            "pose_share": base.get("pose_share"),
            "yaw_span_deg": base.get("yaw_span_deg"),
            "notes": base.get("notes"),
            "caveats": base.get("caveats"),
            "cases": len(ok),
        })

    summ = reg.summarize(reports)
    meta = {"version": evidence.VERSION, "anchor_frames": args.anchor_frames,
            "a": args.adapter_a, "b": args.adapter_b}

    print(f"轨迹配准 · 起点对齐取前 {args.anchor_frames} 帧 · 每场景 {args.n} 条用例")
    print(f"工具版本 {evidence.VERSION} · 场景 {len(reports)} 个 · A = {args.adapter_a} / B = {args.adapter_b}")
    if args.b_pose_yaw or args.b_pose_dx or args.b_pose_dy:
        print(f"B 侧注入出生位姿：yaw {args.b_pose_yaw:+.2f}° / 平移 ({args.b_pose_dx:+.2f}, {args.b_pose_dy:+.2f}) m"
              f" → 合成 {math.hypot(args.b_pose_dx, args.b_pose_dy):.2f} m")
    print()
    if not summ.get("available"):
        print("不可用：所选实现没有输出世界坐标（ego_x/ego_y）。")
        return 2
    for r in reports:
        if not r.get("available"):
            print(f"  {r['scenario_id']:<24} 不可用（{r.get('reason')}）")
            continue
        a, ra = r["anchor"], r["resid_anchor"]
        flag = "  ← 需查" if r.get("notes") else ""
        print(f"  {r['scenario_id']:<24} 起点差 {a['yaw_deg']:+5.2f}° / {a['shift_m']:4.2f} m"
              f"   残差 RMSE {ra['rmse']:.3f} m（横 {ra['lateral']['abs_mean']:.3f} / 纵 {ra['longitudinal']['abs_mean']:.3f}）"
              f"   拟合后 {r['resid_fit']['rmse']:.3f}{flag}")
    for r in reports:
        for n in r.get("notes") or []:
            print(f"\n  [需查] {r['scenario_id']}：{n}")
    for r in reports:
        for n in r.get("caveats") or []:
            print(f"\n  [提示] {r['scenario_id']}：{n}")
    print(f"\n汇总：残差中位 {summ['rmse_median']:.3f} m / 最差 {summ['rmse_max']:.3f} m"
          f" · 横向中位 {summ['lateral_median']:.3f} m · 纵向中位 {summ['longitudinal_median']:.3f} m")
    print("起点对齐后的残差才是判据；全程拟合残差只用于看“位姿能解释多少”。")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp, jp = out / "registration.html", out / "registration.json"
    hp.write_text(reg.render_html(reports, meta), encoding="utf-8")
    jp.write_text(json.dumps({"meta": meta, "summary": summ, "reports": reports}, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    print(f"\n报告：{hp}")
    return 0


def cmd_credibility(args) -> int:
    """按 GB/T 47025 附录 A 做可执行部分的自查，并明确列出做不了的部分。"""
    from . import credibility

    lib = load_library(args.scenarios)
    rep = credibility.run_all(
        lib,
        adapter_name=args.adapter,
        adapter_opts={"host": args.host, "port": args.port, "map": args.map},
        n_unc=args.n,
        tool_version=evidence.VERSION,
    )
    print(credibility.render_text(rep))
    paths = credibility.write(rep, args.out, args.json)
    print(f"\n报告：{paths['html']}")
    if paths.get("json"):
        print(f"数据：{paths['json']}")
    return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1


def cmd_scenarios(args) -> int:
    lib = load_library(args.scenarios)
    for sc in lib.values():
        print(f"{sc.id:28s} {sc.name}  [{', '.join(sc.tags)}]")
    print(f"\n共 {len(lib)} 个场景")
    return 0


# ---------------- 条款映射工作台 ----------------

def _book_and_lib(args):
    from . import clauses

    lib = load_library(args.scenarios)
    return clauses.load_book(args.clauses), lib


def _guard(doc, lib) -> bool:
    from . import clauses

    issues = clauses.validate(doc, list(lib))
    print(clauses.render_issues(issues))
    return not clauses.has_errors(issues)


def cmd_clause(args) -> int:
    from . import clauses

    rules_dir = Path(args.clauses).parent
    doc, lib = _book_and_lib(args)
    sub = args.clause_cmd

    if sub == "list":
        for c in clauses.clauses_of(doc):
            print(f"{c.id:12s} {len(c.scenarios):2d} 场景 {len(c.rules):2d} 规则  {c.title[:46]}")
        print(f"\n共 {len(doc.get('clauses', []))} 条条款")
        return 0

    if sub == "validate":
        issues = clauses.validate(doc, list(lib))
        print(clauses.render_issues(issues))
        errs = sum(1 for i in issues if i["level"] == "error")
        warns = len(issues) - errs
        print(f"\n错误 {errs} · 提醒 {warns}")
        return 0 if errs == 0 else 1

    if sub == "show":
        c = next((x for x in clauses.clauses_of(doc) if x.id == args.id), None)
        if not c:
            print(f"没有条款 {args.id}")
            return 1
        print(json.dumps(c.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if sub == "add":
        if any(x.id == args.id for x in clauses.clauses_of(doc)):
            print(f"条款 {args.id} 已存在，用 clause set / clause map 修改")
            return 1
        c = clauses.Clause(id=args.id, title=args.title, std=args.std,
                           scenarios=args.scenario or [], rules=args.rule or [])
        clauses.put_clause(doc, c)
        if not _guard(doc, lib):
            print("\n未保存：先修掉上面的错误。")
            return 2
        clauses.save_book(doc, args.clauses)
        print(f"已新增 {args.id}")
        return 0

    if sub == "set":
        c = next((x for x in clauses.clauses_of(doc) if x.id == args.id), None)
        if not c:
            print(f"没有条款 {args.id}")
            return 1
        if args.title:
            c.title = args.title
        if args.std:
            c.std = args.std
        clauses.put_clause(doc, c)
        if not _guard(doc, lib):
            return 2
        clauses.save_book(doc, args.clauses)
        print(f"已更新 {args.id}")
        return 0

    if sub == "map":
        c = next((x for x in clauses.clauses_of(doc) if x.id == args.id), None)
        if not c:
            print(f"没有条款 {args.id}")
            return 1
        for s in args.add_scenario or []:
            if s not in c.scenarios:
                c.scenarios.append(s)
        for s in args.rm_scenario or []:
            if s in c.scenarios:
                c.scenarios.remove(s)
        for r in args.add_rule or []:
            if r not in c.rules:
                c.rules.append(r)
        for r in args.rm_rule or []:
            if r in c.rules:
                c.rules.remove(r)
        clauses.put_clause(doc, c)
        if not _guard(doc, lib):
            return 2
        clauses.save_book(doc, args.clauses)
        print(f"已更新 {args.id}：场景 {len(c.scenarios)} 条、规则 {len(c.rules)} 条")
        return 0

    if sub == "rm":
        if not clauses.drop_clause(doc, args.id):
            print(f"没有条款 {args.id}")
            return 1
        issues = clauses.validate(doc, list(lib))
        print(clauses.render_issues(issues))
        clauses.save_book(doc, args.clauses)
        print(f"已删除 {args.id}（如需回滚：clause log 找到版本后用 clause restore）")
        return 0

    if sub == "save":
        path = clauses.snapshot(doc, rules_dir, note=args.note or "", author=args.author or "")
        print(f"已保存版本 {path.name}")
        return 0

    if sub == "log":
        rows = clauses.list_versions(rules_dir)
        if not rows:
            print("还没有保存过版本（clause save --note \"...\"）")
            return 0
        for r in rows:
            print(f"{r['saved_at']}  {r['file']}  {r.get('clauses')} 条  {r.get('note','')}")
        return 0

    if sub == "diff":
        if args.a:
            base = clauses.load_version(rules_dir, args.a)
        else:
            rows = clauses.list_versions(rules_dir)
            if not rows:
                print("没有历史版本可比（先 clause save --note \"...\"）")
                return 1
            base = clauses.load_version(rules_dir, rows[-1]["file"])
        if not base:
            print("基准版本不存在")
            return 1
        target = doc
        if args.b:
            target = clauses.load_version(rules_dir, args.b)
        print(clauses.render_diff(clauses.diff(base, target)))
        return 0

    if sub == "restore":
        book = clauses.load_version(rules_dir, args.version)
        if not book:
            print("版本不存在")
            return 1
        clauses.save_book(book, args.clauses)
        print(f"已回滚到 {args.version}（回滚前建议先 clause save）")
        return 0

    if sub == "export":
        from . import clause_ui

        run_dir = Path(args.run) if args.run else None
        out = clause_ui.build_workbench(doc, lib, run_dir=run_dir, out_path=args.out)
        print(f"工作台已生成：{out}")
        return 0

    if sub == "gap":
        from . import gaps

        rep = gaps.analyse(doc)
        print(gaps.render_text(rep))
        if args.md:
            md_path = Path(args.out).with_suffix(".md")
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(gaps.render_markdown(rep), encoding="utf-8")
            print(f"\nMarkdown：{md_path}")
        if args.html:
            print(f"HTML：{gaps.write_html(rep, args.html)}")
        return 0

    return 1


def cmd_explain(args) -> int:
    """从一次运行的结果里导出失败归因清单，可直接当整改单用。"""
    import json
    from pathlib import Path as _P

    run_dir = _P(args.run_dir)
    rows = [json.loads(x) for x in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    failed = [r for r in rows if r.get("status") == "ok" and not r["passed"]]
    if args.primary:
        failed = [r for r in failed if (r.get("attribution") or {}).get("primary") == args.primary]
    for r in sorted(failed, key=lambda x: (x["attribution"]["primary"], x["case_id"])):
        a = r["attribution"]
        fix = (a.get("fix") or {}).get("text") or "—"
        print(f'{r["case_id"]:28s} {a["primary_label"]:8s} {a["confidence"]:7s} {fix}')
    print(f"\n共 {len(failed)} 条")
    return 0


def cmd_audit(args) -> int:
    """参数敏感性自检：采样出来的参数必须真的改变轨迹。"""
    from . import sensitivity

    lib = load_library(args.scenarios)
    rep = sensitivity.audit(lib, adapter_name=args.adapter, adapter_opts={"host": args.host, "port": args.port})
    width = max(len(x) for x in lib) + 2
    for sid, rows in rep["scenarios"].items():
        flags = " ".join(f"{r['param']}{'✓' if r['sensitive'] else '✗'}" for r in rows)
        print(f"{sid:{width}s} {flags}")
    if rep["dead"]:
        print("\n失效参数（生成了但不影响结果，等于伪造覆盖度）：")
        for d in rep["dead"]:
            print(f"  {d['scenario']} → {d['param']}")
        return 1
    print("\n全部参数均影响轨迹：没有假参数。")
    return 0


def cmd_clause_check(args) -> int:
    """条款级符合性判定：把一次 run 的指标翻译成"能作为哪条条款的证据"。

    与 run 报告里的 R1-R4 不是一回事：R1-R4 是工具内部阈值，
    这里是标准原文的判据；判不了的一律标 not_evaluable，不算通过。
    """
    import json as _json
    from pathlib import Path as _Path

    from . import clausejudge as cj

    run_dir = _Path(args.run_dir)
    res = [_json.loads(x) for x in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not res:
        print("run 目录里没有 results.jsonl 记录")
        return 2
    rec = res[0]
    m = rec.get("metrics", {})

    sc = _json.loads(_Path(args.scenario).read_text(encoding="utf-8"))
    limit = (sc.get("road") or {}).get("speed_limit_kmh")
    infra = bool((sc.get("road") or {}).get("objects") or (sc.get("road") or {}).get("infrastructure"))

    rows = []
    rows += cj.check_f4_4(m)
    rows += cj.check_ch6(m, limit, infra)
    rows += cj.check_record(m)
    rows += cj.check_repeat(int(rec.get("trials") or 1))
    stats = cj.summarize(rows)

    mark = {cj.PASS: "通过", cj.FAIL: "不通过", cj.NA: "不适用", cj.NE: "判不了"}
    print(f"场景 {rec.get('scenario_id')}  用例 {rec.get('case_id')}")
    print(f"{'条款':<8}{'项':<3}{'结论':<7}依据")
    for r in rows:
        print(f"{r['clause']:<8}{r['item']:<3}{mark[r['state']]:<7}{r['evidence']}")
    print(
        f"\n共 {stats['total']} 项：通过 {stats['pass']} / 不通过 {stats['fail']} / "
        f"不适用 {stats['not_applicable']} / 判不了 {stats['not_evaluable']}"
    )
    print(
        f"可出证据比例：占全部 {stats['judged_of_total']:.0%}，占适用项 {stats['judged_of_applicable']:.0%}"
    )
    if stats["not_evaluable"]:
        print("判不了的项不是通过：报告里必须单列，不能并进合格结论。")

    if args.out:
        outd = _Path(args.out)
        outd.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_dir": str(run_dir),
            "scenario_id": rec.get("scenario_id"),
            "case_id": rec.get("case_id"),
            "trials": rec.get("trials"),
            "summary": stats,
            "rows": rows,
        }
        (outd / "clause_check.json").write_text(
            _json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lines = [
            f"# 条款符合性判定：{rec.get('scenario_id')}",
            "",
            f"- run 目录：`{run_dir}`",
            f"- 用例：`{rec.get('case_id')}`，重复 {rec.get('trials')} 次",
            f"- 可出证据：{stats['pass'] + stats['fail']} / {stats['total']} 项",
            "",
            "| 条款 | 项 | 结论 | 依据 | 缺什么 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            lines.append(
                f"| {r['clause']} | {r['item']} | {mark[r['state']]} | {r['evidence']} | {r['missing']} |"
            )
        (outd / "clause_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n已写出：{outd / 'clause_check.json'}、{outd / 'clause_check.md'}")
    return 0


def cmd_coverage(args) -> int:
    lib = load_library(args.scenarios)
    for tag, ids in describe_coverage(lib).items():
        print(f"{tag:16s} {len(ids):2d}  {', '.join(ids)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sim-evidence", description="仿真试验合规证据链工具（M2）")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="跑一遍完整流水线并出报告")
    r.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    r.add_argument("--thresholds", default=str(ROOT / "rules" / "thresholds.json"))
    r.add_argument("--clauses", default=str(ROOT / "rules" / "clauses.json"))
    r.add_argument("--n", type=int, default=20, help="每个场景生成的用例数")
    r.add_argument("--seed", type=int, default=20261204)
    r.add_argument("--out", default=str(ROOT / "output"))
    r.add_argument("--suite", default="full")
    r.add_argument("--adapter", default="mock", choices=["mock", "carla", "slowmock", "sil"], help="执行引擎")
    r.add_argument("--workers", type=int, default=1, help="并发 worker 数，1 表示串行")
    r.add_argument("--retries", type=int, default=1, help="单条失败重试次数")
    r.add_argument("--timeout", type=float, default=300.0, help="单条用例超时秒数")
    r.add_argument("--keep-frames", action="store_true",
                   help="逐帧落盘到 frames/：别人才能从原始帧复算指标，而不用相信结论")
    r.add_argument("--host", default="127.0.0.1", help="CARLA 服务端地址")
    r.add_argument("--port", type=int, default=2000)
    r.add_argument("--map", default="Town05", help="CARLA 地图名")
    r.add_argument("--ads-host", default=None,
                   help="客户 ADS 在环：连接该地址的 ADS 服务，不给则用内置 IDM")
    r.add_argument("--ads-port", type=int, default=9009)
    r.add_argument("--ads-timeout", type=float, default=0.10,
                   help="单帧等待客户 ADS 应答的超时（秒）")
    r.add_argument("--ads-id", default="",
                   help="被测对象标识（名称/版本/厂商任意字符串）。"
                        "声明后进 run 签名，同一个场景跑两个不同 ADS 会得到不同 run_id；"
                        "不声明则签名与历史一致，但报告会提示本次 run_id 不区分被测对象")
    r.add_argument("--spawn", type=int, default=0,
                   help="出生点序号：本引擎不做横向控制，弯道会冲出路面，长直道场景需指定实测过的出生点")
    r.add_argument("--resume", default=None, help="续跑：指定已有 run 目录")
    r.add_argument("--repeat", type=int, default=1,
                   help="每条用例重复执行次数；GB/T 47025 5.4.1 要求 3 次，用 --repeat 3 对齐")
    r.add_argument("--attribute", dest="attribute", action="store_true", default=None, help="强制开启失败归因（CARLA 下默认关）")
    r.add_argument("--no-attribute", dest="attribute", action="store_false", help="关闭失败归因")
    r.set_defaults(func=cmd_run)

    ei = sub.add_parser("evidence", help="证据分层索引：每条条款建立在哪一层数据上")
    ei.add_argument("--out", default="", help="写到这个 .md 路径")
    ei.set_defaults(func=cmd_evidence)

    rc = sub.add_parser("recheck", help="从落盘帧复算指标（不重跑仿真）")
    rc.add_argument("run_dir")
    rc.add_argument("--scenarios", default=str(ROOT / "scenarios"),
                    help="场景目录（要复算 6.2 c) 时需要，用来读标线标注）")
    rc.add_argument("--tol", type=float, default=2e-3)
    rc.add_argument("--json", action="store_true")
    rc.set_defaults(func=cmd_recheck)

    v = sub.add_parser("verify", help="重放校验：验证结论是否可复算")
    v.add_argument("run_dir")
    v.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    v.add_argument("--adapter", default="mock", choices=["mock", "carla", "sil"])
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=2000)
    v.add_argument("--map", default="Town05")
    v.add_argument("--tol", type=float, default=0.05, help="metrics 口径的相对容差")
    v.set_defaults(func=cmd_verify)

    cal = sub.add_parser("calibrate", help="轮胎附着标定：由实测减速度反推 scale")
    cal.add_argument("--samples", required=True, help="deploy/calibrate-friction.py 的输出 json")
    cal.add_argument("--base-scale", type=float, default=None, help="当前 TIRE_FRICTION_SCALE")
    cal.set_defaults(func=cmd_calibrate)

    b = sub.add_parser("bench", help="并发压测：不同 worker 数下的耗时")
    b.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    b.add_argument("--thresholds", default=str(ROOT / "rules" / "thresholds.json"))
    b.add_argument("--n", type=int, default=50)
    b.add_argument("--seed", type=int, default=20261204)
    b.add_argument("--adapter", default="mock", choices=["mock", "carla", "slowmock", "sil"])
    b.add_argument("--workers", default="1,2,4,8", help="逗号分隔，如 1,4,8")
    b.add_argument("--retries", type=int, default=1)
    b.add_argument("--timeout", type=float, default=300.0)
    b.add_argument("--delay", type=float, default=0.05, help="slowmock 的单条模拟耗时（秒）")
    b.set_defaults(func=cmd_bench)

    pf = sub.add_parser("preflight", help="现场预检（开跑前查六件事）")
    pf.add_argument("--adapter", default="mock", choices=["mock", "carla", "slowmock", "sil"])
    pf.add_argument("--host", default="127.0.0.1")
    pf.add_argument("--port", type=int, default=2000)
    pf.add_argument("--tm-port", type=int, default=8000)
    pf.add_argument("--map", default="Town05")
    pf.add_argument("--delay", type=float, default=0.05, help="slowmock 单条耗时，用于演示容量换算")
    pf.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    pf.add_argument("--cases", type=int, default=160)
    pf.add_argument("--hours", type=float, default=8.0)
    pf.add_argument("--workers", type=int, default=4)
    pf.add_argument("--out", default=str(ROOT / "output" / "preflight.html"))
    pf.add_argument("--json", default=str(ROOT / "output" / "preflight.json"))
    pf.set_defaults(func=cmd_preflight)

    cc = sub.add_parser("crosscheck", help="跨实现交叉验证（两套引擎比轨迹与结论）")
    cc.add_argument("--mode", default="steps", choices=["steps", "perception", "all"])
    cc.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    cc.add_argument("--n", type=int, default=10, help="每场景用例数")
    cc.add_argument("--seed", type=int, default=20261204)
    cc.add_argument("--grid-dt", type=float, default=0.10, help="轨迹对齐的公共时间网格")
    cc.add_argument("--auto-lag", action="store_true",
                    help="比对前先估并校正两边的相位差（接真实引擎时必须开）")
    cc.add_argument("--a-t-shift", type=float, default=0.0, help="给 A 侧注入相位偏移（秒），用于演练")
    cc.add_argument("--b-t-shift", type=float, default=0.0, help="给 B 侧注入相位偏移（秒），用于演练")
    cc.add_argument("--out-dir", default=str(ROOT / "output"))
    cc.set_defaults(func=cmd_crosscheck)

    vbf = sub.add_parser("vla-brief", help="具身策略验收的客户一页纸")
    vbf.add_argument("--run", default=str(ROOT / "output" / "acceptance"))
    vbf.add_argument("--out", default=str(ROOT / "output" / "brief41"))
    vbf.add_argument("--client", default="")
    vbf.add_argument("--note", default="")
    vbf.add_argument("--pdf", action="store_true")
    vbf.set_defaults(func=cmd_vla_brief)

    vzb = sub.add_parser("vla-zone-brief", help="速度分区验收的客户一页纸（A4，可选 PDF）")
    vzb.add_argument("--zone", default=str(ROOT / "output" / "zone" / "zone.json"))
    vzb.add_argument("--out", default=str(ROOT / "output" / "brief46"))
    vzb.add_argument("--client", default="")
    vzb.add_argument("--note", default="")
    vzb.add_argument("--spec", default="", help="客户口径包：给定则出口径版一页纸")
    vzb.add_argument("--prev-zone", default="", help="上一版的 zone.json（做同页对比）")
    vzb.add_argument("--prev-spec", default="", help="上一版用的口径包（缺省=该 zone 自带 θ）")
    vzb.add_argument("--prev-label", default="", help="对比栏标题，如 供方默认 θ=0.5%")
    vzb.add_argument("--reg-dir", default=str(ROOT / "rules" / "specs"))
    vzb.add_argument("--as-of", default="", help="按哪天判定口径生效（缺省今天）")
    vzb.add_argument("--sec-per-run", type=float, default=30.0,
                     help="单局仿真耗时（秒），用于机时估算")
    vzb.add_argument("--workers", type=int, default=1)
    vzb.add_argument("--pdf", action="store_true")
    vzb.set_defaults(func=cmd_vla_zone_brief)

    vsr = sub.add_parser("vla-spec-register", help="登记口径包到注册表（版本化）")
    vsr.add_argument("--spec", required=True)
    vsr.add_argument("--effective", default="", help="生效日期 YYYY-MM-DD")
    vsr.add_argument("--dir", default=str(ROOT / "rules" / "specs"))
    vsr.set_defaults(func=cmd_vla_spec_register)

    vcd = sub.add_parser("vla-carla-doctor", help="CARLA 真机体检：能不能装、能不能起、版本对不对")
    vcd.add_argument("--port", type=int, default=2000)
    vcd.add_argument("--host", default="127.0.0.1")
    vcd.add_argument("--home", default="", help="CARLA 安装目录，用于查磁盘")
    vcd.add_argument("--python", default="python3")
    vcd.add_argument("--client-ver", default="0.9.15")
    vcd.add_argument("--json", default="")
    vcd.add_argument("--html", default="", help="体检单页面")
    vcd.add_argument("--perf", default="", help="把实测单局耗时写进 perf.json")
    vcd.add_argument("--sec-per-run", type=float, default=0.0)
    vcd.set_defaults(func=cmd_vla_carla_doctor)

    vst = sub.add_parser("vla-spec-timeline", help="按月回放：每月生效口径下的判定")
    vst.add_argument("--zone", default=str(ROOT / "output" / "zone" / "zone.json"))
    vst.add_argument("--from", dest="start", default="2026-06")
    vst.add_argument("--to", dest="end", default="2026-12")
    vst.add_argument("--reg-dir", default=str(ROOT / "rules" / "specs"))
    vst.add_argument("--out", default=str(ROOT / "output" / "timeline"))
    vst.add_argument("--shadow", default="latest",
                     help="对照口径：latest / r1.0 / 指纹（默认今日最新）")
    vst.add_argument("--no-shadow", action="store_true", help="不算今日口径对照组")
    vst.add_argument("--workers", type=int, default=1, help="并行机数，用于折机时")
    vst.set_defaults(func=cmd_vla_spec_timeline)

    vsl = sub.add_parser("vla-spec-list", help="列出口径包注册表")
    vsl.add_argument("--dir", default=str(ROOT / "rules" / "specs"))
    vsl.set_defaults(func=cmd_vla_spec_list)

    vsp = sub.add_parser("vla-spec", help="校验客户口径包并按段重判")
    vsp.add_argument("--spec", required=True)
    vsp.add_argument("--zone", default=str(ROOT / "output" / "zone" / "zone.json"))
    vsp.add_argument("--out", default=str(ROOT / "output" / "spec"))
    vsp.set_defaults(func=cmd_vla_spec)

    vzt = sub.add_parser("vla-zone-text", help="分区数据转检测报告措辞（含措辞防火墙）")
    vzt.add_argument("--zone", default=str(ROOT / "output" / "zone" / "zone.json"))
    vzt.add_argument("--out", default=str(ROOT / "output" / "report_text"))
    vzt.add_argument("--client", default="")
    vzt.add_argument("--model", default="")
    vzt.add_argument("--scenario", default="")
    vzt.add_argument("--spec", default="", help="客户口径包（θ 分段 + 禁词）")
    vzt.add_argument("--check", default="", help="只对给定文本跑措辞检查")
    vzt.set_defaults(func=cmd_vla_zone_text)

    vzn = sub.add_parser("vla-zone", help="速度分区验收：哪段能签字、哪段不能")
    vzn.add_argument("--out", default=str(ROOT / "output" / "zone"))
    vzn.add_argument("--theta", type=float, default=0.005, help="可接受额外撞率（占比）")
    vzn.add_argument("--knee", default=str(ROOT / "output" / "knee" / "knee.json"))
    vzn.add_argument("--arm", type=int, default=0)
    vzn.set_defaults(func=cmd_vla_zone)

    vkn = sub.add_parser("vla-knee", help="速度–撞率曲线：拐点 + 按 θ 反推样本量")
    vkn.add_argument("--out", default=str(ROOT / "output" / "knee"))
    vkn.add_argument("--n", type=int, default=300, help="每个速度点的局数")
    vkn.add_argument("--base-upto", type=float, default=2.0, help="基线区上界（m/s）")
    vkn.set_defaults(func=cmd_vla_knee)

    vrr = sub.add_parser("vla-rare", help="稀有事件口径：每千局 + 精确上界 + 等效判定")
    vrr.add_argument("--out", default=str(ROOT / "output" / "rare"))
    vrr.add_argument("--n", type=int, default=200, help="每个速度点的局数")
    vrr.set_defaults(func=cmd_vla_rare)

    vcm = sub.add_parser("vla-compare", help="版本对比：差值带区间 + 边界区验证")
    vcm.add_argument("--out", default=str(ROOT / "output" / "compare"))
    vcm.add_argument("--n", type=int, default=30)
    vcm.set_defaults(func=cmd_vla_compare)

    vac = sub.add_parser("vla-accept", help="三列指标 + 工况加权验收")
    vac.add_argument("--out", default=str(ROOT / "output" / "acceptance"))
    vac.add_argument("--run", default=str(ROOT / "output" / "embodied"))
    vac.add_argument("--n", type=int, default=30)
    vac.set_defaults(func=cmd_vla_accept)

    vct = sub.add_parser("vla-continuous", help="连续速度覆盖：离散六档 → 每局随机")
    vct.add_argument("--out", default=str(ROOT / "output" / "continuous"))
    vct.add_argument("--run", default=str(ROOT / "output" / "embodied"))
    vct.add_argument("--n", type=int, default=30)
    vct.set_defaults(func=cmd_vla_continuous)

    vcv = sub.add_parser("vla-coverage", help="覆盖 vs 特征：2×2 消融")
    vcv.add_argument("--out", default=str(ROOT / "output" / "coverage"))
    vcv.add_argument("--run", default=str(ROOT / "output" / "embodied"))
    vcv.add_argument("--n", type=int, default=30)
    vcv.set_defaults(func=cmd_vla_coverage)

    vsp = sub.add_parser("vla-speed", help="提前让：margin 随人手速度放大")
    vsp.add_argument("--out", default=str(ROOT / "output" / "speed"))
    vsp.add_argument("--run", default=str(ROOT / "output" / "embodied"))
    vsp.add_argument("--n", type=int, default=60)
    vsp.set_defaults(func=cmd_vla_speed)

    vst2 = sub.add_parser("vla-student", help="学生调优：DAgger 轮次 vs chunk 长度")
    vst2.add_argument("--out", default=str(ROOT / "output" / "student"))
    vst2.add_argument("--run", default=str(ROOT / "output" / "embodied"))
    vst2.add_argument("--n", type=int, default=30)
    vst2.set_defaults(func=cmd_vla_student)

    vst = sub.add_parser("vla-struct", help="结构改造：选边 + 转向 + 两段让开")
    vst.add_argument("--out", default=str(ROOT / "output" / "structure"))
    vst.add_argument("--run", default=str(ROOT / "output" / "embodied"))
    vst.add_argument("--n-sweep", type=int, default=60)
    vst.add_argument("--n-verify", type=int, default=120)
    vst.set_defaults(func=cmd_vla_struct)

    vt = sub.add_parser("vla-tune", help="预算化调参：允许擦几次的约束下求最快")
    vt.add_argument("--margins", default="0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15")
    vt.add_argument("--horizon", type=float, default=0.5)
    vt.add_argument("--n", type=int, default=30)
    vt.add_argument("--seed", type=int, default=20261204)
    vt.add_argument("--train-ep", type=int, default=25)
    vt.add_argument("--budget", type=float, default=1 / 30)
    vt.add_argument("--verify", type=float, default=0.12)
    vt.add_argument("--verify-n", type=int, default=30)
    vt.add_argument("--out", default=str(ROOT / "output" / "vla_tune"))
    vt.set_defaults(func=cmd_vla_tune)

    vs = sub.add_parser("vla-sweep", help="安全层强度扫描 + 目标可达性")
    vs.add_argument("--margins", default="0.10,0.12,0.15,0.18,0.20,0.22,0.25")
    vs.add_argument("--horizons", default="0.0,0.5", help="预测视界，多个用逗号分隔")
    vs.add_argument("--n", type=int, default=20)
    vs.add_argument("--seed", type=int, default=20261204)
    vs.add_argument("--train-ep", type=int, default=25)
    vs.add_argument("--target-graze", type=float, default=0.033)
    vs.add_argument("--target-steps", type=float, default=86.0)
    vs.add_argument("--out", default=str(ROOT / "output" / "vla_sweep"))
    vs.set_defaults(func=cmd_vla_sweep)

    to = sub.add_parser("tradeoff", help="撞 vs 擦：四类分类、定价排序、支配关系")
    to.add_argument("--run", required=True)
    to.add_argument("--out", default=str(ROOT / "output" / "tradeoff"))
    to.set_defaults(func=cmd_tradeoff)

    br = sub.add_parser("brief", help="客户版一页纸：结论、三个数、发现、建议（可出 PDF）")
    br.add_argument("--run", required=True, help="run 目录（含 summary.json）")
    br.add_argument("--client", default="", help="委托方名称")
    br.add_argument("--note", default="", help="附注（写进页脚）")
    br.add_argument("--out", default=str(ROOT / "output" / "brief"))
    br.add_argument("--pdf", action="store_true", help="同时生成 PDF")
    br.set_defaults(func=cmd_brief)

    cx = sub.add_parser("coexist", help="冲突判据：车/行人/舱内臂三方共存")
    cx.add_argument("--caps", default="2,3,4,5,5.5,6,6.5", help="制动上限扫描点，逗号分隔")
    cx.add_argument("--ramp", type=float, default=0.20, help="制动力上升时间 s")
    cx.add_argument("--arm-kp", dest="arm_kp", type=float, default=18.0)
    cx.add_argument("--arm-kd", dest="arm_kd", type=float, default=7.0)
    cx.add_argument("--out", default=str(ROOT / "output" / "coexist"))
    cx.set_defaults(func=cmd_coexist)

    ep = sub.add_parser("embodied", help="具身判据：任务成功率 + 末端安全距离 + 延迟扫描")
    ep.add_argument("--n", type=int, default=30)
    ep.add_argument("--seed", type=int, default=20261204)
    ep.add_argument("--conf", type=float, default=0.95)
    ep.add_argument("--chunks", default="", help="策略推理日志（JSONL），给了就只评它")
    ep.add_argument("--hand-sweep", action="store_true",
                    help="加扫人手速度×相位，给出零碰撞包线")
    ep.add_argument("--hand-amp", action="store_true",
                    help="加扫人手摆幅×速度（二维包线）")
    ep.add_argument("--out", default=str(ROOT / "output" / "embodied"))
    ep.set_defaults(func=cmd_embodied)

    sp = sub.add_parser("sil", help="开环 vs 闭环：换掉被测系统，比结论差多少")
    sp.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    sp.add_argument("--thresholds", default=str(ROOT / "rules" / "thresholds.json"))
    sp.add_argument("--n", type=int, default=3)
    sp.add_argument("--seed", type=int, default=20261204)
    sp.add_argument("--only", default="", help="只跑这些场景，逗号分隔")
    sp.add_argument("--out", default=str(ROOT / "output"))
    sp.set_defaults(func=cmd_sil)

    xp = sub.add_parser("xosc", help="OpenSCENARIO 导入：映射体检 / 转成可跑场景")
    xp.add_argument("--file", default="", help="单个 .xosc")
    xp.add_argument("--dir", default="", help="批量体检目录")
    xp.add_argument("--write", default="", help="转换后场景 JSON 的输出路径")
    xp.add_argument("--dt", type=float, default=0.05)
    xp.add_argument("--out-dir", default=str(ROOT / "output"))
    xp.set_defaults(func=cmd_xosc)

    ik = sub.add_parser("intake", help="外部数据体检：客户/供应商给的结果表能撑住什么结论")
    ik.add_argument("--data", required=True, help="CSV 或 JSONL 结果表")
    ik.add_argument("--thresholds", default="", help="对方提供的阈值文件（有则说明口径可核）")
    ik.add_argument("--conf", type=float, default=0.95)
    ik.add_argument("--target", type=float, default=0.99)
    ik.add_argument("--out-dir", default=str(ROOT / "output"))
    ik.set_defaults(func=cmd_intake)

    bd = sub.add_parser("bundle", help="证据包：打包 + 根哈希 + 离线复核")
    bdsub = bd.add_subparsers(dest="bundle_cmd", required=True)
    bdb = bdsub.add_parser("build", help="打包当前 run 与各层报告")
    bdb.add_argument("--run", required=True)
    bdb.add_argument("--out", default=str(ROOT / "dist" / "evidence-bundle.zip"))
    bdb.add_argument("--include", action="append", help="额外附带的文件，可重复")
    bdb.add_argument("--note", default="")
    bdb.set_defaults(func=cmd_bundle)
    bdv = bdsub.add_parser("verify", help="只靠包本身复核哈希")
    bdv.add_argument("zip")
    bdv.set_defaults(func=cmd_bundle)

    rdt = sub.add_parser("realdata", help="实车数据比对：数据质量门槛 + 开环一致性")
    rdt.add_argument("--log", required=True, help="实车日志 CSV/JSONL（t, v[, a, x, y]）")
    rdt.add_argument("--scenario", default="highway_lead_brake")
    rdt.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    rdt.add_argument("--anchor", default="trigger", choices=["trigger", "estimate"],
                     help="trigger=以试验触发为零点不平移；estimate=按速度曲线配时间轴")
    rdt.add_argument("--window", type=float, default=None, help="只比对齐后前 N 秒")
    rdt.add_argument("--n", type=int, default=1)
    rdt.add_argument("--seed", type=int, default=20261204)
    rdt.add_argument("--out-dir", default=str(ROOT / "output"))
    rdt.set_defaults(func=cmd_realdata)

    rb = sub.add_parser("reliability", help="可靠性样本量：这批条数能支撑多强的结论")
    rb.add_argument("--run", required=True)
    rb.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    rb.add_argument("--conf", type=float, default=0.95, help="置信水平")
    rb.add_argument("--target", type=float, default=0.99, help="要论证的目标可靠度")
    rb.add_argument("--out-dir", default=str(ROOT / "output"))
    rb.set_defaults(func=cmd_reliability)

    tl = sub.add_parser("tolerance", help="判据口径重判：换阈值不重跑仿真，看结论翻不翻")
    tl.add_argument("--run", required=True, help="已有 run 目录（含 results.jsonl）")
    tl.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    tl.add_argument("--profiles", default="default,strict,relaxed", help="逗号分隔，第一个为基线")
    tl.add_argument("--out-dir", default=str(ROOT / "output"))
    tl.set_defaults(func=cmd_tolerance)

    rg = sub.add_parser("register", help="轨迹配准：先把出生位姿对齐，再比两条轨迹")
    rg.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    rg.add_argument("--scenario", default="", help="只跑某几个场景（逗号分隔）")
    rg.add_argument("--n", type=int, default=3, help="每场景用例数")
    rg.add_argument("--seed", type=int, default=20261204)
    rg.add_argument("--anchor-frames", type=int, default=3, help="用前几帧估出生位姿")
    rg.add_argument("--adapter-a", default="mock")
    rg.add_argument("--adapter-b", default="mock")
    rg.add_argument("--b-dt", type=float, default=None, help="B 侧换步长（如 0.025）")
    rg.add_argument("--a-pose-yaw", type=float, default=0.0, help="给 A 侧注入出生航向偏移（度）")
    rg.add_argument("--a-pose-dx", type=float, default=0.0)
    rg.add_argument("--a-pose-dy", type=float, default=0.0)
    rg.add_argument("--b-pose-yaw", type=float, default=0.0, help="给 B 侧注入出生航向偏移（度）")
    rg.add_argument("--b-pose-dx", type=float, default=0.0)
    rg.add_argument("--b-pose-dy", type=float, default=0.0)
    rg.add_argument("--out-dir", default=str(ROOT / "output"))
    rg.set_defaults(func=cmd_register)

    cr = sub.add_parser("credibility", help="仿真可信度自查（附录 A 可执行部分）")
    cr.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    cr.add_argument("--adapter", default="mock", choices=["mock", "carla", "sil"])
    cr.add_argument("--host", default="127.0.0.1")
    cr.add_argument("--port", type=int, default=2000)
    cr.add_argument("--map", default="Town05")
    cr.add_argument("--n", type=int, default=30, help="不确定性检查的蒙特卡洛次数")
    cr.add_argument("--out", default=str(ROOT / "output" / "credibility.html"))
    cr.add_argument("--json", default=str(ROOT / "output" / "credibility.json"))
    cr.set_defaults(func=cmd_credibility)

    s = sub.add_parser("scenarios", help="列出场景库")
    s.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    s.set_defaults(func=cmd_scenarios)

    cl = sub.add_parser("clause", help="条款映射工作台：校核、编辑、版本、差异、差距、导出")
    cl.add_argument("clause_cmd",
                    choices=["list", "validate", "show", "add", "set", "map", "rm", "save", "log", "diff", "restore", "export", "gap"])
    cl.add_argument("id", nargs="?", default=None)
    cl.add_argument("--clauses", default=str(ROOT / "rules" / "clauses.json"))
    cl.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    cl.add_argument("--title")
    cl.add_argument("--std", default="")
    cl.add_argument("--scenario", action="append")
    cl.add_argument("--rule", action="append")
    cl.add_argument("--add-scenario", action="append")
    cl.add_argument("--rm-scenario", action="append")
    cl.add_argument("--add-rule", action="append")
    cl.add_argument("--rm-rule", action="append")
    cl.add_argument("--note", default="")
    cl.add_argument("--author", default="")
    cl.add_argument("--a", default=None, help="diff 的基准版本")
    cl.add_argument("--b", default=None, help="diff 的目标版本（缺省为当前）")
    cl.add_argument("--version", default=None, help="restore 的版本文件名")
    cl.add_argument("--run", default=None, help="export：带上某次运行的通过率")
    cl.add_argument("--out", default=str(ROOT / "output" / "clause_workbench.html"))
    cl.add_argument("--md", action="store_true", help="gap：同时导出 Markdown 到 --out 同名文件")
    cl.add_argument("--html", default=None, help="gap：导出 HTML 差距报告路径")
    cl.set_defaults(func=cmd_clause)

    e = sub.add_parser("explain", help="导出失败归因清单（整改单）")
    e.add_argument("run_dir")
    e.add_argument("--primary", default=None, help="只看某一主因，如 planning / comfort_boundary")
    e.set_defaults(func=cmd_explain)

    a = sub.add_parser("audit", help="参数敏感性自检：检测生成了却不影响结果的假参数")
    a.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    a.add_argument("--adapter", default="mock", choices=["mock", "carla", "sil"])
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=2000)
    a.set_defaults(func=cmd_audit)

    c = sub.add_parser("coverage", help="按标签统计覆盖度")
    c.add_argument("--scenarios", default=str(ROOT / "scenarios"))
    c.set_defaults(func=cmd_coverage)

    cc = sub.add_parser("clause-check", help="条款符合性判定：这次 run 能不能当某条款的证据")
    cc.add_argument("run_dir")
    cc.add_argument("--scenario", required=True, help="本次执行的场景 json，用于取限速等条款参数")
    cc.add_argument("--out", default=None, help="输出目录（写 clause_check.json / .md）")
    cc.set_defaults(func=cmd_clause_check)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
