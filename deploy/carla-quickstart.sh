#!/usr/bin/env bash
# CARLA 真机开跑 · 最小花费版
#
# 目标：在最便宜的 GPU 机器上，把 sim-evidence 的 carla 适配器真跑起来一条用例。
#
# 花钱的诀窍只有一个：**下载和解压不要开 GPU**。
#   无卡模式（CPU）¥0.1/小时左右，下载 8~10 GB + 解压 + 装依赖，全在这上面做；
#   然后关机、切 GPU 模式，只跑真正需要显卡的那几十分钟。
#
# 用法（在租来的 Ubuntu 机器上，项目根目录执行）：
#   bash deploy/carla-quickstart.sh --check-only      # 只体检 + 报预算，不上 GPU
#   bash deploy/carla-quickstart.sh                   # 全流程
#   bash deploy/carla-quickstart.sh --map Town05 --port 2000 --hourly 1.7
#
# 说明：本脚本没有在真实 GPU 机器上跑过（开发环境无显卡）。
#       第一次跑大概率要改一两行——大概率是 CARLA 版本号或 vulkan 相关。
set -uo pipefail

CARLA_VER="${CARLA_VER:-0.9.15}"
CARLA_HOME="${CARLA_HOME:-$HOME/carla}"
CARLA_URL="${CARLA_URL:-}"
PORT="${PORT:-2000}"
TM_PORT="${TM_PORT:-8000}"
MAP="${MAP:-Town05}"
HOURLY="${HOURLY:-1.7}"      # 元/小时，按你看到的实价改
PY="${PY:-python3}"
CHECK_ONLY=0
DOWNLOAD_ONLY=0
SKIP_DOWNLOAD=0
N_CASES="${N_CASES:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only) CHECK_ONLY=1; shift ;;
    --download-only) DOWNLOAD_ONLY=1; shift ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --map) MAP="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --hourly) HOURLY="$2"; shift 2 ;;
    --ver) CARLA_VER="$2"; shift 2 ;;
    --cases) N_CASES="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "未知参数：$1"; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*"; exit 1; }

T_START=$(date +%s)
FAILS=0

# ---------- 1. 体检 ----------
say "1/6 体检"

if nvidia-smi >/dev/null 2>&1; then
  GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)
  echo "  GPU: $GPU"
  MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ "${MEM_MB:-0}" -lt 6000 ]]; then
    warn "显存 ${MEM_MB} MB 偏小：CARLA 渲染最低要求约 6 GB，Low 画质勉强，可能起不来"
    FAILS=$((FAILS+1))
  fi
else
  warn "没有 nvidia-smi：当前可能是无卡模式，或驱动没装（无卡模式下这是正常的）"
  echo "  → 无卡模式请只做 --check-only 的下载解压部分"
  FAILS=$((FAILS+1))
fi

if ldconfig -p 2>/dev/null | grep -q libvulkan; then
  echo "  Vulkan: 有"
else
  warn "缺 libvulkan1：apt-get install -y libvulkan1 vulkan-tools（CARLA 无头渲染要用）"
fi

FREE_GB=$(df -BG --output=avail "${CARLA_HOME%/*}" 2>/dev/null | tail -1 | tr -dc '0-9')
echo "  磁盘可用: ${FREE_GB:-未知} GB（CARLA 解压后约 20 GB，压缩包 8~10 GB，留 30 GB 更稳）"
if [[ -n "${FREE_GB:-}" && "${FREE_GB}" -lt 25 ]]; then
  die "磁盘不够：请把 CARLA_HOME 指到大盘（如 /root/autodl-tmp）"
fi

echo "  内存: $(free -g | awk '/^Mem:/{print $2" GB"}')"
echo "  Python: $($PY -V 2>&1)"

if [[ $CHECK_ONLY -eq 1 ]]; then
  say "体检结论 / 预算"
  if [[ $FAILS -gt 0 ]]; then
    echo "  有 $FAILS 项不满足——如果现在是**无卡模式**，这是正常的：现在只能下载和装依赖。"
  else
    echo "  显卡与依赖齐了，可以直接跑全流程。"
  fi
  echo ""
  echo "  按 ${HOURLY} 元/小时估算："
  echo "    下载解压 ~40 分钟 ········ $(awk -v h="$HOURLY" 'BEGIN{printf "%.2f", 40/60*h}') 元（无卡模式更便宜）"
  echo "    首次起服务 ~10 分钟 ····· $(awk -v h="$HOURLY" 'BEGIN{printf "%.2f", 10/60*h}') 元"
  echo "    预检 + 跑 1 条 ~15 分钟 · $(awk -v h="$HOURLY" 'BEGIN{printf "%.2f", 15/60*h}') 元"
  echo "    --------------------------------"
  ROUND=$(awk -v h="$HOURLY" 'BEGIN{printf "%.1f", 65/60*h}')
  echo "    一轮合计约 ${ROUND} 元"
  echo "    20 元理论上够 $(awk -v r="$ROUND" 'BEGIN{r=(r>0)?20/r:0; printf "%d", r}') 轮；"
  echo "    但第一次接真机通常要重试 2~3 次（版本号/驱动/vulkan），按 4~5 轮做预算更稳"
  echo ""
  echo "  省钱顺序（一定要按这个来）："
  echo "    1. 无卡模式：bash deploy/carla-quickstart.sh --download-only"
  echo "    2. 关机 → 切 GPU 模式（按小时计费的才是这一步）"
  echo "    3. GPU 模式：bash deploy/carla-quickstart.sh --skip-download"
  exit 0
fi

# ---------- 2. 下载 ----------
say "2/6 CARLA $CARLA_VER"
if [[ $SKIP_DOWNLOAD -eq 1 ]]; then
  echo "  跳过下载（--skip-download）"
elif [[ -x "$CARLA_HOME/CarlaUE4.sh" ]]; then
  echo "  已存在：$CARLA_HOME/CarlaUE4.sh"
else
  mkdir -p "$CARLA_HOME"
  URL="${CARLA_URL:-https://github.com/carla-simulator/carla/releases/download/${CARLA_VER}/CARLA_${CARLA_VER}.tar.gz}"
  TARBALL="$CARLA_HOME/CARLA_${CARLA_VER}.tar.gz"
  if [[ ! -s "$TARBALL" ]]; then
    echo "  下载：$URL"
    # GitHub 直连慢就先试镜像；都失败再回直连
    for M in "https://ghfast.top/$URL" "https://gh-proxy.com/$URL" "$URL"; do
      echo "    → $M"
      if curl -fL --retry 3 --retry-delay 5 -C - -o "$TARBALL" "$M"; then break; fi
    done
  fi
  [[ -s "$TARBALL" ]] || die "下载失败：手动下载 CARLA_${CARLA_VER}.tar.gz 放到 $CARLA_HOME 再跑 --skip-download"
  echo "  解压（这一步慢，慢慢等，别开 GPU）"
  tar -xzf "$TARBALL" -C "$CARLA_HOME" --strip-components=1 || die "解压失败"
fi

# ---------- 3. 客户端 ----------
say "3/6 Python 客户端"
if $PY -c "import carla" >/dev/null 2>&1; then
  echo "  已装：$($PY -c 'import carla;print(getattr(carla,"__version__","?"))')"
else
  echo "  pip install carla==$CARLA_VER"
  $PY -m pip install -q "carla==$CARLA_VER" 2>/dev/null || {
    WHL=$(ls "$CARLA_HOME"/PythonAPI/carla/dist/carla-*.whl 2>/dev/null | head -1)
    [[ -n "$WHL" ]] || die "pip 装不上，包里也没找到 whl。检查 Python 版本（CARLA 0.9.15 对 3.12 支持不好，建议 3.10）"
    echo "  改用随包 wheel：$WHL"
    $PY -m pip install -q "$WHL"
  }
  $PY -c "import carla" || die "carla 模块仍不可用"
fi

if [[ $DOWNLOAD_ONLY -eq 1 ]]; then
  say "下载与依赖已备好（--download-only）"
  echo "  现在关机切换到 GPU 模式，然后执行："
  echo "    bash deploy/carla-quickstart.sh --skip-download --map $MAP"
  exit 0
fi

# ---------- 4. 起服务 ----------
say "4/6 起 CARLA 无头服务（端口 $PORT）"
pkill -f "CarlaUE4" 2>/dev/null
sleep 1
LOG="$CARLA_HOME/server.log"
: > "$LOG"
# -RenderOffScreen：无显示器也能渲染；-quality-level=Low 省显存
( cd "$CARLA_HOME" && ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port="$PORT" \
    -quality-level=Low > "$LOG" 2>&1 & echo $! > "$CARLA_HOME/server.pid" )
echo "  PID $(cat "$CARLA_HOME/server.pid")，日志 $LOG"

echo -n "  等待 RPC 就绪"
READY=0
for i in $(seq 1 60); do
  if $PY - "$PORT" <<'EOF' >/dev/null 2>&1
import socket, sys
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=0.5); s.close()
EOF
  then READY=1; break; fi
  echo -n "."; sleep 3
done
echo
if [[ $READY -ne 1 ]]; then
  warn "端口没起来，看日志尾部："
  tail -20 "$LOG"
  die "服务未就绪。常见原因：显存不足 / 缺 libvulkan / 驱动版本太旧（需 ≥ 525）"
fi
echo "  服务就绪"

# ---------- 5. 预检 ----------
say "5/6 现场预检（六项 + 容量换算）"
$PY -m sim_evidence.cli preflight --adapter carla --host 127.0.0.1 --port "$PORT" \
   --tm-port "$TM_PORT" --map "$MAP" --cases 160 --workers 1 --hours 8 \
   --out "output/preflight_carla.html" --json "output/preflight_carla.json"
PF=$?
[[ $PF -ne 0 ]] && warn "预检有未通过项，先看报告再决定要不要继续跑"

# ---------- 6. 一条用例 ----------
say "6/6 真跑 $N_CASES 条用例（这一步在烧钱，注意时间）"
$PY -m sim_evidence.cli run --adapter carla --host 127.0.0.1 --port "$PORT" --map "$MAP" \
   --n "$N_CASES" --workers 1 --repeat 1 --out "output/carla_smoke"
RC=$?

# ---------- 收尾 ----------
T_END=$(date +%s)
MINS=$(( (T_END - T_START) / 60 ))
say "结束"
echo "  用时 ${MINS} 分钟，按 ${HOURLY} 元/小时估算约 $(awk -v m="$MINS" -v h="$HOURLY" 'BEGIN{printf "%.2f", m/60*h}') 元"
echo "  服务还在跑（PID $(cat "$CARLA_HOME/server.pid" 2>/dev/null)）。确认不要了就："
echo "    kill \$(cat $CARLA_HOME/server.pid)   # 然后立刻关机，别让它空转计费"
[[ $RC -ne 0 ]] && warn "run 返回码 $RC，看 output/carla_smoke/ 里的日志"
exit $RC
