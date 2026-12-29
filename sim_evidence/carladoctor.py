"""CARLA 真机体检：租来的卡、装了一半的环境、对不上的版本号，先在这里拦住。

为什么和 `preflight` 分开：
    preflight 是"到了客户现场，正式跑之前查六件事"，面向报告；
    这里是"这台机器到底能不能装/能不能起/版本对不对"，面向折腾。
    两件事的失败模式完全不同：preflight 失败要写进报告，doctor 失败只需要改一行。

每一条都给可直接粘的命令，不给"请检查驱动"这种废话。
所有外部动作走 `runner` / `tcp`，测试里替换掉就能在无卡机器上验证逻辑。
"""
from __future__ import annotations

import json
import re
import socket
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

PASS, WARN, FAIL = "pass", "warn", "fail"
LABEL = {PASS: "通过", WARN: "注意", FAIL: "不通过"}

GPU_MIN_MB = 6000          # CARLA 0.9.15 无头渲染实用下限
RUN_MIN_GB = 8             # 已解压之后，跑起来还要留的量
DISK_MIN_GB = 25           # 从零开始：压缩包 8.4 GB + 解压 19 GB
TAR_GB = 8.4               # 0.9.15 官方包 8386636048 字节
UNPACKED_GB = 19.0
CORE_MIN = 4               # 1 核跑 CARLA 服务端会卡到像没起来
DRIVER_MIN = 525           # 低于这个版本 Vulkan 抽风
PY_MAX = (3, 11)           # 0.9.15 官方 wheel 到 3.10，3.11 勉强，3.12 基本不行

CARLA_VER = "0.9.15"
# GitHub release 的 0.9.15 没有资产（assets 为空），releases/download 一律 404；
# 真源在 backblaze B2，单线程实测 1.3 MB/s，16 GB。
CARLA_TAR_URL = ("https://carla-releases.s3.us-east-005.backblazeb2.com"
                 "/Linux/CARLA_%s.tar.gz")
PIP_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"


def _sh(cmd: Sequence[str] | str, timeout: float = 8.0) -> str:
    """跑一条命令，返回 stdout；失败返回空串。体检不该因为查不到就崩。"""
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                           text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception:  # noqa: BLE001
        return ""


def _tcp(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except Exception:  # noqa: BLE001
        return False


def _row(cid: str, title: str, status: str, detail: str, fix: str = "") -> Dict[str, Any]:
    return {"id": cid, "title": title, "status": status, "detail": detail, "fix": fix}


def _vtuple(s: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", s)[:3] or [0])


def check(port: int = 2000, home: str = "", client_version: str = CARLA_VER,
          python: str = "python3", host: str = "127.0.0.1",
          runner: Callable[..., str] = _sh, tcp: Callable[..., bool] = _tcp,
          client_probe: Optional[Callable[[str], Dict[str, Any]]] = None
          ) -> Dict[str, Any]:
    """十二项体检。client_probe 不传就真去 import carla。"""
    rows: List[Dict[str, Any]] = []

    # 1. Python 版本：CARLA 的 wheel 是按 python 小版本编的，3.12 装不上
    pv = runner([python, "-V"]).strip() or runner(f"{python} -V").strip()
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", pv)
    if not m:
        rows.append(_row("py", "Python 版本", WARN, f"没认出：{pv or '找不到 python'}",
                         f"确认 {python} 在 PATH 里"))
    else:
        ver = (int(m.group(1)), int(m.group(2)))
        ok = ver <= PY_MAX
        rows.append(_row("py", "Python 版本", PASS if ok else WARN,
                         f"{m.group(0)}" + ("" if ok else f"（>{PY_MAX[0]}.{PY_MAX[1]}，官方 wheel 可能没有）"),
                         "" if ok else "pip install uv && uv python install 3.10"
                                       "（conda create -n carla python=3.10 -y 也行，但小规格机器上会卡十分钟）"))

    # 2. 客户端模块
    probe = client_probe or (lambda py: _probe_client(py))
    got = probe(python)
    if got.get("ok"):
        cv = str(got.get("version") or "").strip()
        if not cv:
            rows.append(_row("client", "carla 客户端", WARN,
                             f"能 import，但查不到版本（应装 {client_version}）",
                             f"pip install --force-reinstall carla=={client_version}"))
        else:
            same = _vtuple(cv)[:3] == _vtuple(client_version)[:3]
            src = got.get("source")
            rows.append(_row("client", "carla 客户端", PASS if same else FAIL,
                             f"已装 {cv}（{src}），服务端要求 {client_version}" if src
                             else f"已装 {cv}，服务端要求 {client_version}",
                             "" if same else f"pip install --force-reinstall carla=={client_version}"))
    else:
        rows.append(_row("client", "carla 客户端", FAIL,
                         got.get("error", "import carla 失败")[:120],
                         f"pip install carla=={client_version}　"
                         f"（装不上就用包里的 whl：PythonAPI/carla/dist/carla-*.whl）"))

    # 3. 端口：服务端起来了吗
    up = tcp(host, port)
    rows.append(_row("port", "服务端端口", PASS if up else FAIL,
                     f"{host}:{port} " + ("可连" if up else "连不上"),
                     "" if up else f"bash deploy/autodl/carla.sh start　# 或 "
                                   f"./CarlaUE4.sh -RenderOffScreen -carla-rpc-port={port}"))

    # 4/5. 显卡与驱动
    nv = runner("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    # 不靠型号字符串认卡；true 输出是 "NVIDIA RTX 6000D, 85851 MiB, 595.71.05"，
    # 显存那一段带 " MiB" 后缀——只认 "数字,数字" 会在这里假阴性，退回无卡分支。
    mm = re.search(r"^\s*([^,\n]+?),\s*(\d{3,6})\s*(?:MiB|MB)?\s*,\s*([\d.]+)",
                   nv or "", re.M)
    if mm:
        parts = [mm.group(1).strip(), mm.group(2), mm.group(3)]
        mem_mb = int(parts[1])
        drv = parts[2]
        rows.append(_row("gpu", "显卡", PASS if mem_mb >= GPU_MIN_MB else WARN,
                         f"{parts[0]}，{mem_mb} MB，驱动 {drv}",
                         "" if mem_mb >= GPU_MIN_MB else
                         "显存 <6 GB：只能用 -quality-level=Low，或改用 -nullrhi 只跑逻辑"))
        rows.append(_row("driver", "驱动版本", PASS if _vtuple(drv)[0] >= DRIVER_MIN else WARN,
                         f"{drv}（建议 ≥{DRIVER_MIN}）",
                         "" if _vtuple(drv)[0] >= DRIVER_MIN else "换镜像或升驱动；AutoDL 选 CUDA 12.x 镜像通常自带 ≥535"))
    else:
        rows.append(_row("gpu", "显卡", FAIL, "nvidia-smi 无输出（无卡模式 / 无驱动 / 无此命令）",
                         "无卡模式只能装依赖；要跑场景必须切 GPU 模式开机"))
        rows.append(_row("driver", "驱动版本", WARN, "无 GPU，跳过", ""))

    # 6. Vulkan：CARLA 渲染走它，缺了就起不来
    vk = runner("ldconfig -p | grep -c libvulkan")
    has_vk = re.sub(r"\D", "", vk) not in ("", "0")
    rows.append(_row("vulkan", "libvulkan", PASS if has_vk else FAIL,
                     "已安装" if has_vk else "缺 libvulkan1",
                     "" if has_vk else "apt-get update && apt-get install -y libvulkan1 vulkan-tools"))

    # 7. 磁盘：从零装要 25 GB（包 8.4 + 解压 19），已解压只需留运行余量——
    #    真机上出现过"还剩 23.2 GB 却判 FAIL"的假阴性，那是已经解压完的机器。
    target = home or "."
    try:
        base = target if Path(target).exists() else "."
    except OSError:      # 无权限 stat 的目录（如 /root 下的数据盘）退回当前目录
        base = "."
    try:
        unpacked = bool(home) and (Path(home) / "CarlaUE4.sh").exists()
    except OSError:
        unpacked = False
    need = RUN_MIN_GB if unpacked else DISK_MIN_GB
    df = runner(f"df -Pk {base}")
    free_gb = 0.0
    for line in df.strip().splitlines()[1:]:
        f = line.split()
        if len(f) >= 4:
            free_gb = int(f[3]) / 1024 / 1024
    shown = "当前目录" if base == "." else base
    why = (f"已解压，留运行余量，需 ≥{RUN_MIN_GB} GB" if unpacked
           else f"从零装要 {TAR_GB}+{UNPACKED_GB} GB，需 ≥{DISK_MIN_GB} GB")
    rows.append(_row("disk", "磁盘可用", PASS if free_gb >= need else FAIL,
                     f"{shown} 可用 {free_gb:.1f} GB（{why}）",
                     "" if free_gb >= need else
                     "把 CARLA_HOME 指到大盘：export CARLA_HOME=/root/autodl-tmp/carla"))

    # 8. 内存：7 GB 的机器起 CARLA 会 OOM
    mem = runner("free -g")
    total_gb = 0
    for line in mem.splitlines():
        if line.startswith("Mem:"):
            total_gb = int(re.sub(r"\D", "", line.split()[1]) or 0)
    rows.append(_row("mem", "内存", PASS if total_gb >= 8 else WARN,
                     f"{total_gb} GB" + ("" if total_gb >= 8 else "（8 GB 以下起服务容易 OOM）"),
                     "" if total_gb >= 8 else "AutoDL 选 ≥12 GB 内存的规格"))

    # 9. PyPI 源：直连会挂住不报错，国内源一秒装完——这条不查，setup 会像死了
    code = re.sub(r"\D", "", runner(
        f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 8 {PIP_MIRROR}/carla/") or "")
    reach = code[:3] in ("200", "301", "302")
    rows.append(_row("pypi", "PyPI 源", PASS if reach else WARN,
                     f"清华源返回 {code[:3] or '无响应'}",
                     "" if reach else f"pip 一律加 -i {PIP_MIRROR}，直连会挂住"))

    # 10. 安装包源：这个 URL 错了，后面所有步骤都是白等
    dl = re.sub(r"\D", "", runner(
        "curl -sI -o /dev/null -w '%{http_code}' --max-time 10 "
        + CARLA_TAR_URL % client_version) or "")
    dl_ok = dl[:3] in ("200", "206")
    rows.append(_row("download", "安装包源", PASS if dl_ok else WARN,
                     f"backblaze 返回 {dl[:3] or '无响应'}（包 {TAR_GB} GB，解压后 {UNPACKED_GB} GB）",
                     "" if dl_ok else "换 CARLA_URL，或先手动下好放 CARLA_HOME 再用 --skip"))

    # 11. 包结构：这三个东西少一个，之前解压就是坏的。
    #     这个包没有统一顶层目录，`--strip-components=1` 会把 CarlaUE4/Binaries 和
    #     Engine/Binaries 压成同一层互相覆盖，还会把根目录的散文件整段丢掉。
    if home:
        probe_ls = runner(f"ls -1d {home}/CarlaUE4.sh {home}/CarlaUE4/Binaries/Linux "
                          f"{home}/Engine/Binaries/Linux 2>&1")
        miss = [x for x in ("CarlaUE4.sh", "CarlaUE4/Binaries/Linux", "Engine/Binaries/Linux")
                if x not in (probe_ls or "")]
        ok_pkg = not miss
        rows.append(_row("pkg", "包结构", PASS if ok_pkg else FAIL,
                         "启动脚本 + 两棵 Binaries 齐全" if ok_pkg
                         else "缺：" + "、".join(miss),
                         "" if ok_pkg else
                         f"别带 --strip-components 重解：tar -xzf CARLA_{client_version}.tar.gz -C {home}"))
    else:
        rows.append(_row("pkg", "包结构", PASS, "未指定 CARLA_HOME，跳过", ""))

    # 12. 核数：CARLA 服务端要拿满几核做物理和网络，1 核会慢得像没起。
    #     nproc 报的是宿主机核数（容器里可能写着 192 实际只给 1 核，无卡模式就是这样），
    #     有 cgroup v2 的 cpu.max 就按配额算，取两者的小值。
    cores = int(re.sub(r"\D", "", runner("nproc") or "") or 0)
    quota = runner("cat /sys/fs/cgroup/cpu.max")
    mq = re.match(r"\s*(\d+)\s+(\d+)\s*$", (quota or "").strip())
    via = "nproc"
    if mq and int(mq.group(2)) > 0:
        eff = max(1, int(int(mq.group(1)) / int(mq.group(2))))
        cores = min(cores or eff, eff)
        via = "cgroup 配额"
    rows.append(_row("cores", "CPU 核数", PASS if cores >= CORE_MIN else WARN,
                     f"{cores} 核（{via}）" + ("" if cores >= CORE_MIN
                                              else f"，<{CORE_MIN} 核会慢到没法用"),
                     "" if cores >= CORE_MIN else "无卡模式常见 1 核；切 GPU 模式后一般给到多核"))

    fails = [r for r in rows if r["status"] == FAIL]
    return {"checks": rows, "fails": len(fails), "warns": sum(1 for r in rows if r["status"] == WARN),
            "boss": fails[0] if fails else None,
            "verdict": "这台机器现在能起 CARLA" if not fails else
                       f"先修 {len(fails)} 项，第一条：{fails[0]['title']}"}


def _probe_client(python: str) -> Dict[str, Any]:
    """0.9.15 的 wheel 没有 `carla.__version__`，只看这个属性会印出 "已装 ?" 再判 FAIL。
    退回 importlib.metadata 读包元信息，读到了就是真版本号。"""
    code = (
        "import json, importlib.metadata as md\n"
        "import carla\n"
        "v = getattr(carla, '__version__', '') or ''\n"
        "src = 'attr'\n"
        "if not v:\n"
        "    try:\n"
        "        v = md.version('carla'); src = 'metadata'\n"
        "    except Exception:\n"
        "        v = ''; src = 'none'\n"
        "print(json.dumps({'version': v, 'source': src}))\n"
    )
    out = _sh([python, "-c", code], timeout=20)
    if '"version"' in out:
        try:
            return {"ok": True, **json.loads(out[out.index("{"):out.rindex("}") + 1])}
        except Exception:  # noqa: BLE001
            return {"ok": True, "version": "?"}
    return {"ok": False, "error": out.strip().splitlines()[-1] if out.strip() else "import 失败"}


def render_text(rep: Dict[str, Any]) -> str:
    icon = {PASS: "✓", WARN: "!", FAIL: "✗"}
    lines = ["CARLA 真机体检", ""]
    for r in rep["checks"]:
        lines.append(f"  {icon[r['status']]} {r['title']:<12}{r['detail']}")
        if r["fix"]:
            lines.append(f"    → {r['fix']}")
    lines.append("")
    lines.append(f"结论：{rep['verdict']}")
    return "\n".join(lines)


def write_perf(path: str | Path, sec_per_run: float, runs: int = 0,
               elapsed_s: float = 0.0, source: str = "carla-实测") -> Dict[str, Any]:
    """把真机实测的单局耗时落盘，后面所有成本表都会优先读它。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"runs": int(runs), "elapsed_s": round(float(elapsed_s), 3),
               "sec_per_run": float(sec_per_run), "source": source}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


_CSS = """
body{margin:0;background:#f6f7f9;font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;color:#1a1d23}
.wrap{max-width:860px;margin:0 auto;background:#fff;padding:40px 44px 34px}
.kicker{font-size:11.5px;letter-spacing:.16em;color:#98a0aa;text-transform:uppercase}
h1{font-size:23px;margin:8px 0 4px}
.sub{color:#5f6672;font-size:13px;margin-bottom:18px}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin-top:6px}
th{text-align:left;font-size:11.5px;color:#5f6672;border-bottom:1px solid #e3e7ec;padding:7px 8px}
td{padding:8px;border-bottom:1px solid #f1f3f6;vertical-align:top}
.ok{color:#1f8a53;font-weight:600}.no{color:#c0392b;font-weight:600}.warn{color:#b58900;font-weight:600}
.fix{color:#5f6672;font-size:12.5px;margin-top:3px;font-family:ui-monospace,Menlo,monospace}
.box{margin-top:18px;padding:12px 14px;border-radius:0 8px 8px 0;font-size:13.5px}
.bad{background:#fdf3f2;border-left:3px solid #c0392b}
.good{background:#f7fbf9;border-left:3px solid #1f8a53}
.foot{margin-top:20px;padding-top:12px;border-top:1px solid #e3e7ec;color:#9aa2ac;font-size:11.5px}
"""


def render_html(rep: Dict[str, Any], host: str = "127.0.0.1", port: int = 2000,
                version: str = "") -> str:
    import html as h

    rows = ""
    for r in rep["checks"]:
        cls = {PASS: "ok", WARN: "warn", FAIL: "no"}[r["status"]]
        fix = f"<div class='fix'>→ {h.escape(r['fix'])}</div>" if r["fix"] else ""
        rows += (f"<tr><td class='{cls}'>{LABEL[r['status']]}</td>"
                 f"<td><b>{h.escape(r['title'])}</b>"
                 f"<div class='fix' style='font-family:inherit;color:#5f6672'>"
                 f"{h.escape(r['detail'])}</div>{fix}</td></tr>")
    if rep["fails"]:
        box = (f"<div class='box bad'><b>{h.escape(rep['verdict'])}</b><br>"
               "体检只回答“这台能不能起”，不回答“跑出来的结论可不可信”——"
               "后者要 preflight 和可信度自查。</div>")
    else:
        box = ("<div class='box good'><b>这台机器现在能起 CARLA</b><br>"
               "下一步跑 smoke：一条用例、记账真机单局耗时，"
               "回填后所有成本表自动从本机 0.89 ms 切成真机值。</div>")
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>CARLA 真机体检</title><style>{_CSS}</style></head><body><div class="wrap">
<div class="kicker">sim-evidence {h.escape(version)} · CARLA 真机体检</div>
<h1>这台机器能不能起 CARLA</h1>
<div class="sub">{len(rep["checks"])} 项检查：{" / ".join(c["title"] for c in rep["checks"])}　
{h.escape(host)}:{port}</div>
<table><thead><tr><th style="width:88px">结论</th><th>检查项</th></tr></thead>
<tbody>{rows}</tbody></table>
{box}
<div class="foot">体检不改配置，只列事实和该敲的命令。真机第一次跑通常要重试 2~3 次，
最多栽在版本号（wheel 与 Python 小版本绑定）和 libvulkan 上。</div>
</div></body></html>"""
