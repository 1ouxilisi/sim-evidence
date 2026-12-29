#!/usr/bin/env bash
# CARLA 真机 · AutoDL 专用手脚架
#
# 为什么单独给 AutoDL 写一份：
#   它不是一台普通的云主机——有"无卡模式"（约 ¥0.1/时，纯 CPU，只能下载装依赖）、
#   有数据盘 /root/autodl-tmp（快、大、关机保留）、有"关机即停费"。
#   把这三点用对，一轮真机验证的总花费是几块钱，不是几十块。
#
# 用法（AutoDL 实例里，项目根目录）：
#   bash deploy/autodl/carla.sh doctor            # 只体检，不装不跑
#   bash deploy/autodl/carla.sh setup             # 无卡模式跑这个：下载+解压+装客户端
#   bash deploy/autodl/carla.sh start             # 切 GPU 后再跑：起服务
#   bash deploy/autodl/carla.sh smoke --n 30      # 每场景 30 条；落真机单局耗时到 perf.json
#   bash deploy/autodl/carla.sh stop              # 停服务，然后立刻关机
#   bash deploy/autodl/carla.sh cost              # 看这次花了多久、约多少钱
#
# 任何子命令都能加 --dry-run：只打印要执行的命令，不动系统。
set -uo pipefail

VER="${VER:-0.9.15}"
CARLA_HOME="${CARLA_HOME:-/root/autodl-tmp/carla}"
PORT="${PORT:-2000}"
TM_PORT="${TM_PORT:-8000}"
MAP="${MAP:-Town05}"
PY="${PY:-python3}"
HOURLY="${HOURLY:-2.0}"          # 元/时，按你实际看到的卡价改
N="${N:-20}"
DRY=0
SUB="${1:-doctor}"
shift || true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --n) N="$2"; shift 2 ;;
    --map) MAP="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --home) CARLA_HOME="$2"; shift 2 ;;
    --ver) VER="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --hourly) HOURLY="$2"; shift 2 ;;
    *) echo "未知参数：$1"; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '\033[32m✓ %s\033[0m\n' "$*"; }
warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*"; exit 1; }
run()  { if [[ $DRY -eq 1 ]]; then echo "  [dry] $*"; else eval "$@"; fi; }

T0_FILE="/tmp/.carla_smoke_t0"

have_gpu() { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; }

# 数据盘检查：装到 /root 会把系统盘撑爆，AutoDL 系统盘只有 30~50 GB
check_home() {
  local base; base=$(dirname "$CARLA_HOME")
  if [[ ! -d "$base" ]]; then
    if [[ $DRY -eq 1 ]]; then
      warn "目录不存在：$base（真跑时会 mkdir -p；AutoDL 数据盘是 /root/autodl-tmp）"
      return 0
    fi
    mkdir -p "$base" || die "建不了 $base"
  fi
  local free; free=$(df -Pk "$base" | awk 'NR==2{printf "%d", $4/1024/1024}')
  echo "  安装目录 $CARLA_HOME（可用 ${free} GB）"
  [[ "$free" -lt 25 ]] && die "可用 ${free} GB 不够：CARLA 解压后约 20 GB，加压缩包要 30 GB"
  return 0
}

cmd_doctor() {
  say "体检（十二项）"
  if [[ $DRY -eq 1 ]]; then
    echo "  [dry] $PY -m sim_evidence.cli vla-carla-doctor --port $PORT --home $CARLA_HOME --html output/carla_doctor/doctor.html"
  else
    "$PY" -m sim_evidence.cli vla-carla-doctor --port "$PORT" --home "$CARLA_HOME" \
      --client-ver "$VER" --python "$PY" \
      --html output/carla_doctor/doctor.html --json output/carla_doctor/doctor.json
  fi
  echo "  页面：output/carla_doctor/doctor.html"
}

cmd_setup() {
  say "0/4 判断当前是不是无卡模式"
  if have_gpu; then
    warn "现在有卡（GPU 模式）——下载解压会按 GPU 价计费，建议先关机切无卡模式再 setup"
  else
    ok "无卡模式，现在是下载解压的最佳时机（约 ¥0.1/时）"
  fi

  say "1/4 目录"
  run "mkdir -p '$CARLA_HOME'"
  check_home

  say "2/4 下载 CARLA $VER（约 16 GB，断点续传 + 多线程）"
  # 实测：GitHub release 的 0.9.15 **没有资产**（assets 为空），
  # 走 releases/download/... 一律 404，镜像也救不了。真源在 backblaze B2。
  local tar="$CARLA_HOME/CARLA_$VER.tar.gz"
  local url="${CARLA_URL:-https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_$VER.tar.gz}"
  if [[ -x "$CARLA_HOME/CarlaUE4.sh" ]]; then
    ok "已解压过，跳过"
  elif [[ -s "$tar" ]] && tar -tzf "$tar" >/dev/null 2>&1; then
    ok "压缩包完整，跳过下载"
  else
    echo "  源：$url"
    if command -v aria2c >/dev/null 2>&1; then
      # 单线程实测 1.3 MB/s → 16 GB 要三小时半；16 线程约 3.5 MB/s，五十分钟
      run "aria2c -x16 -s16 -k1M --continue=true --file-allocation=none \
           -d '$CARLA_HOME' -o 'CARLA_$VER.tar.gz' '$url'"
    else
      warn "没装 aria2c（apt-get install -y aria2 能快三倍），退回单线程 curl"
      run "curl -fL --retry 3 --retry-delay 5 -C - -o '$tar' '$url'"
    fi
    [[ $DRY -eq 1 ]] || tar -tzf "$tar" >/dev/null 2>&1 || die "压缩包坏了或不完整：rm -f $tar 后重跑（支持续传）"
    say "   解压（16 GB，0.5 核上要十几分钟，别切 GPU）"
    run "tar -xzf '$tar' -C '$CARLA_HOME' --strip-components=1"
  fi

  say "3/4 Python 客户端（版本必须与服务端一致）"
  # 实测：PyPI 直连会挂住不报错，必须换国内源；conda 在 0.5 核上解依赖能卡十分钟，用 uv 秒成
  local IDX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  if [[ $DRY -eq 0 ]] && "$PY" -c "import carla" >/dev/null 2>&1; then
    ok "已装 $("$PY" -c 'import carla;print(getattr(carla,"__version__","?"))')"
  else
    PYVER=$("$PY" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo "?")
    case "$PYVER" in
      3.1[2-9]|3.[2-9]*)
        warn "Python $PYVER 太新，carla==$VER 的 wheel 到 3.10，先造一个 3.10"
        if command -v uv >/dev/null 2>&1 || run "pip install -q -i $IDX uv"; then
          run "uv python install 3.10 && uv venv --python 3.10 '$CARLA_HOME/../py310'"
          PY="$CARLA_HOME/../py310/bin/python"
          ok "用 uv 造的 3.10：$PY（conda 在这类小规格机器上会卡十分钟）"
        elif command -v conda >/dev/null 2>&1; then
          run "conda create -n carla python=3.10 -y"
          PY="/root/miniconda3/envs/carla/bin/python"
        else
          die "没有 uv 也没有 conda：先 pip install uv"
        fi
        ;;
    esac
    if command -v uv >/dev/null 2>&1; then
      run "uv pip install --python '$PY' -i $IDX 'carla==$VER'"
    else
      run "$PY -m pip install -q -i $IDX 'carla==$VER' || $PY -m pip install -q $CARLA_HOME/PythonAPI/carla/dist/carla-*.whl"
    fi
  fi

  say "4/4 环境变量（每次开机都要重新 source）"
  run "printf 'export CARLA_HOME=%s\nexport PY=%s\nexport PORT=%s\n' '$CARLA_HOME' '$PY' '$PORT' > $HOME/.carla_env"
  ok "写好了 $HOME/.carla_env"

  echo ""
  echo "  下一步：关机 → 切 GPU 模式开机 → bash deploy/autodl/carla.sh start"
}

cmd_start() {
  say "1/3 起服务"
  check_home
  have_gpu || warn "没有 GPU：改用 -nullrhi 只跑逻辑，不出图（指标仍有效，训练/感知类场景不行）"
  run "pkill -f CarlaUE4 2>/dev/null; sleep 1"
  local log="$CARLA_HOME/server.log"; : > "$log" 2>/dev/null || true
  local flags="-nosound -carla-rpc-port=$PORT"
  if have_gpu; then
    flags="$flags -RenderOffScreen -quality-level=Low"
  else
    flags="$flags -nullrhi"
  fi
  run "( cd '$CARLA_HOME' && nohup ./CarlaUE4.sh $flags > '$log' 2>&1 & echo \$! > '$CARLA_HOME/server.pid' )"
  echo "  PID $(cat "$CARLA_HOME/server.pid" 2>/dev/null || echo '?')，日志 $log"

  say "2/3 等端口（最多 120 秒）"
  if [[ $DRY -eq 1 ]]; then echo "  [dry] 等 $PORT"; else
    for i in $(seq 1 40); do
      if "$PY" -c "import socket,sys;socket.create_connection(('127.0.0.1',$PORT),1).close()" 2>/dev/null; then
        ok "端口就绪（约 $((i*3)) 秒）"; break
      fi
      printf '.'; sleep 3
      [[ $i -eq 40 ]] && { echo; tail -15 "$log"; die "没起来，看上面的日志尾巴：显存 / libvulkan / 驱动"; }
    done
  fi

  say "3/3 起完就体检一遍"
  run "$PY -m sim_evidence.cli vla-carla-doctor --port $PORT --home $CARLA_HOME --client-ver $VER --python $PY"
  echo ""
  echo "  下一步：bash deploy/autodl/carla.sh smoke --n $N"
}

cmd_smoke() {
  # --n 是"每个场景多少条"，一条用例 = 一个场景 + 一组参数。
  # 生成器按场景铺开，所以实际条数 = n × 场景数；预检和单局耗时都必须按
  # "实际条数"算，否则单局耗时会虚高一个场景数那么多倍（真机上就高估了 8 倍）。
  local SC
  SC=$(ls scenarios/*.json 2>/dev/null | wc -l | tr -d ' ')
  [[ "$SC" -lt 1 ]] && SC=1
  local TOTAL=$((N * SC))

  say "1/3 预检（一条空跑，顺便量单条耗时；按 $TOTAL 条算 = $N 条/场景 × $SC 个场景）"
  date +%s > "$T0_FILE"
  run "$PY -m sim_evidence.cli preflight --adapter carla --host 127.0.0.1 --port $PORT \
      --tm-port $TM_PORT --map $MAP --cases $TOTAL --workers 1 --hours 4 \
      --out output/preflight_carla.html --json output/preflight_carla.json"

  say "2/3 真跑 $N 条/场景（共 $TOTAL 条）"
  local T1 T2
  T1=$(date +%s)
  run "$PY -m sim_evidence.cli run --adapter carla --host 127.0.0.1 --port $PORT \
      --map $MAP --n $N --workers 1 --repeat 1 --out output/carla_smoke"
  local rc=$?
  T2=$(date +%s)

  say "3/3 回填真机单局耗时"
  if [[ $DRY -eq 1 ]]; then
    echo "  [dry] 用「真跑阶段的墙钟 ÷ 实际执行条数」写 output/carla_smoke/perf.json"
  else
    T_RUN=$((T2 - T1)) "$PY" - <<'EOF'
import json, os, pathlib
base = pathlib.Path("output/carla_smoke")
dirs = [p for p in base.iterdir() if p.is_dir()] if base.exists() else []
if not dirs:
    print("  ! 没有 run 目录，perf 未写")
    raise SystemExit
rd = max(dirs, key=lambda p: p.stat().st_mtime)
sm = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
n = int(sm.get("ok", 0)) + int(sm.get("errors", 0))
elapsed = float(os.environ.get("T_RUN", "0") or 0)
if n <= 0 or elapsed <= 0:
    print(f"  ! 条数={n} 耗时={elapsed}s，perf 未写")
    raise SystemExit
per = elapsed / n
pathlib.Path(base).mkdir(parents=True, exist_ok=True)
(base / "perf.json").write_text(json.dumps(
    {"runs": n, "elapsed_s": round(elapsed, 3), "sec_per_run": round(per, 4),
     "source": "carla-实测",
     "note": "墙钟÷实际执行条数；--n 是每场景条数，不是总数"},
    ensure_ascii=False, indent=1))
print(f"  ✓ 真机 {per*1000:.1f} ms/局（{n} 条 / {elapsed:.0f} s）→ output/carla_smoke/perf.json"
      f"（成本表会自动切到这个值）")
EOF
  fi
  echo ""
  echo "  重出一页纸看成本变化："
  echo "    python3 -m sim_evidence.cli vla-zone-brief --spec rules/client_spec.json --pdf"
  return $rc
}

cmd_stop() {
  say "停服务"
  local pid; pid=$(cat "$CARLA_HOME/server.pid" 2>/dev/null || true)
  [[ -n "$pid" ]] && run "kill $pid 2>/dev/null"
  run "pkill -f CarlaUE4 2>/dev/null"
  ok "已停。立刻去控制台关机——空转就是在烧钱"
}

cmd_cost() {
  say "这次花了多久"
  if [[ -f "$T0_FILE" ]]; then
    local d=$(( $(date +%s) - $(cat "$T0_FILE") ))
    echo "  smoke 起算：$((d/60)) 分 $((d%60)) 秒"
    awk -v s="$d" -v h="$HOURLY" 'BEGIN{printf "  按 %.1f 元/时 ≈ %.2f 元\n", h, s/3600*h}'
  else
    echo "  还没有 smoke 记录"
  fi
  echo ""
  echo "  完整的钱这么算（${HOURLY} 元/时）："
  awk -v h="$HOURLY" 'BEGIN{
    printf "    无卡模式 下载+解压+装依赖 50 分钟 · %.2f 元（无卡约 ¥0.1/时，几乎免费）\n", 0.0;
    printf "    GPU 模式 起服务+预检     12 分钟 · %.2f 元\n", 12/60*h;
    printf "    GPU 模式 跑 30 条        10 分钟 · %.2f 元\n", 10/60*h;
  }'
  echo "    一轮完整验证通常 20~30 分钟 GPU 时间"
}

case "$SUB" in
  doctor) cmd_doctor ;;
  setup)  cmd_setup ;;
  start)  cmd_start ;;
  smoke)  cmd_smoke ;;
  stop)   cmd_stop ;;
  cost)   cmd_cost ;;
  -h|--help|help) sed -n '2,25p' "$0" ;;
  *) echo "未知子命令：$SUB（doctor|setup|start|smoke|stop|cost）"; exit 2 ;;
esac
