#!/usr/bin/env bash
# 真机图形栈诊断：一条命令回答"这台机器能不能把 CARLA 点着"。
#
# 为什么要有这个脚本：2026-12-06 那次真机跑，代码 5 分钟搬完，CARLA 却花了 35 分钟
# 试了六种启动方式才确认"图形栈不通"。这些试错过程每次开机都要重来一遍，
# 而它本来是可以固化的。所以这里把当时的六条路写成可执行的三条主线 + 一份结论表。
#
#   bash deploy/diagnose-gpu.sh            # 全跑：环境 → Vulkan → 试启动 → 结论
#   bash deploy/diagnose-gpu.sh env        # 只报环境
#   bash deploy/diagnose-gpu.sh vulkan     # 只查 Vulkan（含 ICD 落点）
#   bash deploy/diagnose-gpu.sh try        # 只试启动
#   bash deploy/diagnose-gpu.sh try --install   # 先 apt 装 vulkan-tools 再试
#
# 退出码：0 = 至少有一条路能把 2000 端口点开；1 = 全灭（含"根本没装 CARLA"）。
set -uo pipefail

CARLA_DIR="${CARLA_DIR:-/root/autodl-tmp/carla}"
PY="${PY:-python3}"
PORT="${PORT:-2000}"
MAP_ARGS="${MAP_ARGS:-}"
RUNAS="${RUNAS:-carla}"      # UE4 拒绝 root，默认降权到这个用户
LIMIT="${LIMIT:-95}"          # UE4 自己的 RenderThread 超时是 60 s，留 35 s 余量
MODE="${1:-all}"
INSTALL="${2:-}"

RESULTS=()
VK_DEGRADED=0      # Vulkan 已判定不可用：只留一条启动路线做证据，不再 4×95 秒

say()  { printf "\n\033[1m== %s ==\033[0m\n" "$*"; }
ok()   { printf "  \033[32m✓\033[0m %s\n" "$*"; }
bad()  { printf "  \033[31m✗\033[0m %s\n" "$*"; }
note() { printf "    %s\n" "$*"; }

port_open() { timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; }

# ---------------------------------------------------------------- 环境
env_report() {
  say "环境"
  note "host    : $(uname -sr)"
  note "user    : $(id -un) (uid $(id -u))"
  note "python  : $("$PY" -V 2>&1)  ($(command -v "$PY"))"
  if command -v nvidia-smi >/dev/null 2>&1; then
    note "gpu     : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
  else
    bad "没有 nvidia-smi：这机器没有可用的 NVIDIA 驱动"
  fi
  note "display : DISPLAY=[${DISPLAY:-}]  /tmp/.X11-unix=$([ -d /tmp/.X11-unix ] && echo 有 || echo 无)"
  if [ -d "$CARLA_DIR" ]; then
    note "carla   : $CARLA_DIR（$(du -sh "$CARLA_DIR" 2>/dev/null | cut -f1)）"
  else
    bad "找不到 CARLA 目录 $CARLA_DIR（先解包或改 CARLA_DIR）"
  fi
  if "$PY" -c 'import carla' 2>/dev/null; then
    ok "import carla 通过"
  else
    bad "import carla 失败——carla wheel 只发 cp310，先确认用的是 3.10"
  fi
  if id "$RUNAS" >/dev/null 2>&1; then
    ok "降权用户 $RUNAS 存在"
  else
    bad "用户 $RUNAS 不存在；UE4 不收 root，得建一个普通用户"
  fi
}

# ---------------------------------------------------------------- Vulkan
vulkan_report() {
  say "Vulkan（CARLA 0.9.15 = UE4.26，只能走 Vulkan/OpenGL）"
  note "loader  : $(basename "$(ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1.* 2>/dev/null | tail -1)" 2>/dev/null | sed 's/^libvulkan\.so\.//')"
  for d in /usr/share/vulkan/icd.d /etc/vulkan/icd.d; do
    if [ -d "$d" ]; then
      local l; l=$(ls "$d" 2>/dev/null | tr '\n' ' ')
      note "icd     : $d -> ${l:-（空）}"
    fi
  done
  if ls /usr/share/vulkan/icd.d 2>/dev/null | grep -qi nvidia; then
    ok "/usr/share/vulkan/icd.d 里有 NVIDIA 的 ICD（loader 默认会扫这里）"
  else
    bad "/usr/share/vulkan/icd.d 里没有 NVIDIA 的 ICD"
    note "如果 nvidia_icd.json 只在 /etc/vulkan/icd.d，可以建个软链让默认路径也能看到："
    note "  ln -sf /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/"
  fi
  if command -v vulkaninfo >/dev/null 2>&1; then
    local vs; vs=$(vulkaninfo --summary 2>&1)
    if echo "$vs" | grep -q "Could not get 'vkCreateInstance'"; then
      bad "NVIDIA 的 ICD 被 loader 拒收：Could not get 'vkCreateInstance'"
      note "先量库的体积——这一步能一次分清热镜像问题和热容器权限问题："
      local glx; glx=$(ls /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.* 2>/dev/null | head -1)
      if [ -n "$glx" ]; then
        local sz; sz=$(stat -c%s "$glx" 2>/dev/null || echo 0)
        note "  $glx = $((sz/1024)) KB（真实现通常 >5 MB；同代 libnvidia-glcore 约 39 MB）"
        if [ "$sz" -lt 3000000 ]; then
          bad "判为**容器未开 graphics capability**：图形库是被裁剪的薄壳，Vulkan 拿不到实现"
          note "换镜像、改 ICD、编 loader 都无效——已实测编过 1.4.370 的 loader，还是同一句错。"
          note "要动的是容器权限：平台给 graphics 能力，或自己起 docker --gpus all。"
        else
          note "库是完整的，那就回到 loader 版本：可自编 Vulkan-Loader 复测（这次编出来也没用，故列后）"
        fi
      else
        note "找不到 libGLX_nvidia.so：驱动图形部分根本没挂进容器"
      fi
      note "顺带记两个不必再试的：改 ICD 的 api_version（无效）、装新版 libvulkan1 deb（被 glibc 卡住）"
      VK_DEGRADED=1
    fi
    note "deviceName / driverName（这一行决定成败）："
    echo "$vs" | grep -E 'deviceName|driverName|driverInfo' | head -6 | sed 's/^/      /'
    if echo "$vs" | grep -qi 'llvmpipe\|lavapipe'; then
      bad "枚举到的是软件实现（lavapipe/llvmpipe）：UE4.26 在这上面跑不动"
      VK_DEGRADED=1
    fi
  else
    bad "没有 vulkaninfo：跑 bash deploy/diagnose-gpu.sh try --install 装上再看"
  fi
}

# ---------------------------------------------------------------- 试启动
try_start() {
  local label="$1"; shift
  local log="/tmp/carla_try_$(echo "$label" | tr -cd 'a-z0-9').log"
  pkill -9 -f CarlaUE4 >/dev/null 2>&1
  sleep 1
  printf "\n  → %s（最多等 %ss）\n" "$label" "$LIMIT"

  if [ "$(id -u)" = "0" ] && [ "$RUNAS" != "root" ]; then
    local cmd="cd '$CARLA_DIR' && exec ./CarlaUE4.sh $* -carla-rpc-port=$PORT -nosound $MAP_ARGS"
    nohup su -s /bin/bash "$RUNAS" -c "$cmd" >"$log" 2>&1 &
  else
    ( cd "$CARLA_DIR" && nohup ./CarlaUE4.sh "$@" -carla-rpc-port="$PORT" -nosound $MAP_ARGS >"$log" 2>&1 & )
  fi

  local waited=0
  while [ "$waited" -lt "$LIMIT" ]; do
    if port_open; then
      ok "$label：$PORT 端点在 ${waited}s 时通了"
      RESULTS+=("$label|通|${waited}s 端点就绪")
      pkill -9 -f CarlaUE4 >/dev/null 2>&1
      return 0
    fi
    sleep 3; waited=$((waited+3))
  done

  local key
  key=$(grep -m1 -E 'Refusing to run with the root|GameThread timed out|Signal 11|Segmentation fault|LowLevelFatalError|Vulkan' "$log" 2>/dev/null)
  bad "$label：${LIMIT}s 内端口没开"
  if [ -n "$key" ]; then
    note "日志关键行：$(echo "$key" | tr -d '\r' | cut -c1-110)"
  else
    note "日志里没有任何已知关键字（进程可能静默退出），完整日志：$log"
  fi
  RESULTS+=("$label|不通|$(echo "${key:-静默退出}" | tr -d '\r' | cut -c1-90)")
  pkill -9 -f CarlaUE4 >/dev/null 2>&1
  return 1
}

try_all() {
  say "试启动"
  if [ ! -d "$CARLA_DIR" ]; then
    bad "没有 CARLA 目录，跳过"
    RESULTS+=("（未试）|跳过|找不到 $CARLA_DIR")
    return 1
  fi
  if [ "$VK_DEGRADED" = "1" ]; then
    note "Vulkan 那节已判定不可用：只跑 default 一条留证据，vulkan/nullrhi/opengl 是同一死因，不再各等 95 s"
    try_start "default"               -RenderOffScreen -quality-level=Low
    return 1
  fi
  try_start "default"                 -RenderOffScreen -quality-level=Low
  try_start "vulkan"                  -RenderOffScreen -vulkan -quality-level=Low
  try_start "nullrhi"                 -RenderOffScreen -nullrhi
  try_start "opengl"                  -RenderOffScreen -opengl -quality-level=Low
}

summary() {
  say "结论"
  printf "  %-12s %-6s %s\n" 方式 结果 依据
  for row in "${RESULTS[@]:-}"; do
    [ -n "$row" ] || continue
    IFS='|' read -r a b c <<<"$row"
    printf "  %-12s %-6s %s\n" "$a" "$b" "$c"
  done
  echo
  local any=0
  for row in "${RESULTS[@]:-}"; do
    case "$row" in *"|通|"*) any=1;; esac
  done
  if [ "$any" = "1" ]; then
    echo "  → 有一条路能把 CARLA 点着，接着跑：bash deploy/full-run.sh"
    return 0
  fi
  if [ "$VK_DEGRADED" = "1" ]; then
    echo "  → 全灭，且是一个死因：loader 与驱动接口代差，NVIDIA 的 ICD 被跳过后只剩软件 Vulkan。"
    echo "    换参数不会好转。要么换基础镜像（首选），要么编一个配当前驱动的 loader，要么换卡。"
    return 1
  fi
  echo "  → 全灭。按这个顺序处理，别倒着来："
  echo "    1) 看 Vulkan 那节有没有枚举到 NVIDIA 的 deviceName（不是 lavapipe）"
  echo "    2) 没有 → 先补 ICD 软链、再升级 libvulkan1，最省事是换一个带图形栈的镜像"
  echo "    3) 有但 UE4 仍崩 → 这是 UE4.26 的 Vulkan RHI 与驱动的版本问题，换镜像/换卡，不要在参数上继续试"
  return 1
}

case "$MODE" in
  env)    env_report ;;
  vulkan) vulkan_report ;;
  try)
    if [ "$INSTALL" = "--install" ]; then
      command -v apt-get >/dev/null 2>&1 && { apt-get update -qq && apt-get install -y -qq vulkan-tools; }
    fi
    try_all; summary ;;
  all)
    env_report; vulkan_report; try_all; summary ;;
  *) echo "用法: bash deploy/diagnose-gpu.sh [env|vulkan|try|all] [--install]"; exit 2 ;;
esac
