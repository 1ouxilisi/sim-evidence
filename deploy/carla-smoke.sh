#!/bin/sh
# 一键自检：连 CARLA → 起在环 ADS → 跑冒烟场景 → 打印结论。
#
#   docker compose -f docker-compose.carla.yml up          # 起 CARLA 服务
#   docker compose -f docker-compose.carla.yml run --rm app # 本脚本（默认行为）
#
#   单机手动： ./deploy/carla-smoke.sh --host 127.0.0.1 --port 2000
#
# 它只回答一个问题：这台机器上，整条链路能不能跑通。
# 冒烟场景的数值没有合规意义，别拿它当证据（场景文件里也这么写的）。
set -eu

HOST="${CARLA_HOST:-carla}"
PORT="${CARLA_PORT:-2000}"
ADS_PORT="${ADS_PORT:-9009}"
OUT="${SIM_EVIDENCE_DATA:-/data}/output"
SCEN="${SMOKE_SCENARIO:-scenarios/carla/gb47025_smoke.json}"
CLAUSES="${SMOKE_CLAUSES:-rules/clauses_smoke.json}"
MAP="${SMOKE_MAP:-Town05}"
SPAWN="${SMOKE_SPAWN:-21}"
WAIT="${SMOKE_WAIT:-240}"
ADS_ID="${SMOKE_ADS_ID:-smoke-ads/0.1.0}"
USE_ADS=1

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --ads-port) ADS_PORT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --scenario) SCEN="$2"; shift 2 ;;
    --clauses) CLAUSES="$2"; shift 2 ;;
    --map) MAP="$2"; shift 2 ;;
    --spawn) SPAWN="$2"; shift 2 ;;
    --wait) WAIT="$2"; shift 2 ;;
    --no-ads) USE_ADS=0; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

wait_tcp() {
  python3 - "$1" "$2" "$3" <<'PY'
import socket, sys, time
host, port, limit = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
deadline = time.time() + limit
while time.time() < deadline:
    try:
        s = socket.create_connection((host, port), 2)
        s.close()
        sys.exit(0)
    except OSError:
        time.sleep(2)
sys.exit(1)
PY
}

mkdir -p "$OUT"

say "1/4 等 CARLA（$HOST:$PORT，最多 ${WAIT}s）"
if ! wait_tcp "$HOST" "$PORT" "$WAIT"; then
  warn "连不上 CARLA。常见原因：容器还在解压/加载地图（等更久）、端口没映射、CARLA 崩了（看它的日志）。"
  die "CARLA 不可达"
fi
echo "  CARLA 已就绪"

if [ "$USE_ADS" = 1 ]; then
  say "2/4 起在环 ADS（127.0.0.1:$ADS_PORT）"
  [ -f ads/demo_ads_server.py ] || die "找不到 ads/demo_ads_server.py（镜像里没带这个目录？）"
  python3 ads/demo_ads_server.py --port "$ADS_PORT" >/tmp/ads.log 2>&1 &
  ADS_PID=$!
  trap 'kill "$ADS_PID" 2>/dev/null || true' EXIT INT TERM
  if ! wait_tcp 127.0.0.1 "$ADS_PORT" 30; then
    warn "ADS 没起来，日志尾部："
    tail -20 /tmp/ads.log >&2 || true
    die "ADS 不可达"
  fi
  echo "  ADS 已就绪（pid $ADS_PID）"
else
  say "2/4 跳过在环 ADS（--no-ads）"
  ADS_ID=""
fi

say "3/4 跑冒烟场景"
# 缺 carla 模块时的报错长这样：ModuleNotFoundError: No module named 'carla'
# 但真正的原因通常是 Python 版本不对（wheel 只到 cp310），堆栈里看不出来，所以先点明
if [ "$USE_ADS" = 1 ]; then
  python3 - <<'PYCHK' || die "这个环境里 import carla 失败。carla 的 wheel 只发到 cp310，确认跑的是 deploy/Dockerfile.carla（python:3.10）而不是根目录那个 3.12 镜像。"
import carla
print("  carla 客户端:", carla.__file__)
PYCHK
fi
set +e
python3 -m sim_evidence.cli run \
  --scenarios "$SCEN" \
  --clauses "$CLAUSES" \
  --n 1 --repeat 1 \
  --adapter carla \
  --host "$HOST" --port "$PORT" \
  --map "$MAP" --spawn "$SPAWN" \
  --ads-host 127.0.0.1 --ads-port "$ADS_PORT" --ads-id "$ADS_ID" \
  --out "$OUT"
RC=$?
set -e

say "4/4 结论"
python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
runs = [d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))]
if not runs:
    print("  没有产出目录——跑批根本没开始，往上翻日志")
    sys.exit(2)
latest = max(runs, key=lambda d: os.path.getmtime(os.path.join(out, d)))
base = os.path.join(out, latest)
print("  run_id :", latest)

man = {}
try:
    man = json.load(open(os.path.join(base, "manifest.json"), encoding="utf-8"))
except Exception:
    pass
if man:
    print("  代码指纹:", man.get("code_fingerprint", "-"), "| 适配器:", man.get("adapter", "-"),
          "| 被测标识:", man.get("ads_id") or "(未声明)")

rows = []
try:
    for line in open(os.path.join(base, "trials.jsonl"), encoding="utf-8"):
        rows.append(json.loads(line))
except Exception:
    pass

if not rows:
    print("  没有 trials.jsonl：跑批异常退出")
    sys.exit(2)

ok = sum(1 for r in rows if r.get("passed"))
print("  用例: %d 条，通过 %d 条" % (len(rows), ok))
m = rows[-1].get("metrics") or {}
for k in ("min_gap", "ttc_min", "max_decel", "jerk_max", "min_prop_gap"):
    if m.get(k) is not None:
        print("   %-14s %s" % (k, m[k]))
clauses = rows[-1].get("clause_rows") or []
for c in clauses:
    print("   %-6s %-3s %-14s %s" % (c.get("clause", ""), c.get("item", ""),
                                     c.get("state", ""), (c.get("evidence") or "")[:70]))
print("  报告:", os.path.join(base, "report.html"))
sys.exit(0 if ok else 1)
PY
PY_RC=$?

echo
if [ "$RC" -ne 0 ]; then
  die "跑批进程返回 $RC"
fi
if [ "$PY_RC" -ne 0 ]; then
  warn "跑完了但有用例未通过（自检仍算跑通，数值不作证据）"
fi
echo "自检完成：链路通。要出正式证据请用完整场景与 --repeat 3。"
