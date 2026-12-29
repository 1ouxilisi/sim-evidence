#!/bin/sh
# 敏感性实验：只改切入时机/时长，看 max_decel 的余量由什么撑起来。
#
#   ./deploy/run-sensitivity.sh --host 127.0.0.1 --port 2000
#
# 三组，串行，每组 1 次。总共约 10~15 分钟（含每次重建场景）。
#
# 为什么不是摩擦三档：friction 在这个适配器里只用于换算内置 IDM 的减速度上限
# （carla_adapter.py 的 max_decel_cap），传到 CARLA 的轮胎是默认值。
# 在环模式下自车由客户 ADS 控制、目标车由 Pure Pursuit 跟踪，
# 改 friction 三组跑出来的数会几乎一样——那是一次花钱买不到信息的实验。
set -eu

HOST="${CARLA_HOST:-127.0.0.1}"
PORT="${CARLA_PORT:-2000}"
ADS_PORT="${ADS_PORT:-9009}"
OUT="${SIM_EVIDENCE_DATA:-./output}/sensitivity"
WAIT="${WAIT:-240}"

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --ads-port) ADS_PORT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

say(){ printf '\n\033[1m== %s\033[0m\n' "$*"; }
die(){ printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

wait_tcp(){ python3 - "$1" "$2" "$3" <<'PY'
import socket,sys,time
h,p,t=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])
end=time.time()+t
while time.time()<end:
    try: socket.create_connection((h,p),2).close(); sys.exit(0)
    except OSError: time.sleep(2)
sys.exit(1)
PY
}

mkdir -p "$OUT"
wait_tcp "$HOST" "$PORT" "$WAIT" || die "CARLA 不可达（$HOST:$PORT）"
say "CARLA 就绪"

if [ "${SKIP_ADS:-0}" != "1" ]; then
  [ -f ads/demo_ads_server.py ] || die "缺 ads/demo_ads_server.py"
  python3 ads/demo_ads_server.py --port "$ADS_PORT" >/tmp/ads_sens.log 2>&1 &
  ADS_PID=$!
  trap 'kill "$ADS_PID" 2>/dev/null || true' EXIT INT TERM
  wait_tcp 127.0.0.1 "$ADS_PORT" 30 || { tail -20 /tmp/ads_sens.log >&2; die "ADS 没起来"; }
  say "ADS 就绪（$ADS_PORT）"
fi

# 三个场景放在同一目录，一次跑批全加载——条款集要能同时看到三个 id，
# 传单个文件时会报 SCENARIO_UNKNOWN（踩过）
say "跑三组（早切缓切 / 基准 / 晚切快切）"
python3 -m sim_evidence.cli run \
  --scenarios scenarios/carla_sens \
  --clauses rules/clauses_sensitivity.json \
  --n 1 --repeat 1 \
  --adapter carla --host "$HOST" --port "$PORT" \
  --map Town05 --spawn 21 \
  --ads-host 127.0.0.1 --ads-port "$ADS_PORT" --ads-id "demo-idm-ads/0.2.0" \
  --out "$OUT" || echo "  （跑批返回非 0，仍尝试汇总）"

say "汇总"
python3 - "$OUT" <<'PY'
import json, os, sys
root=sys.argv[1]
rows=[]
for d in os.listdir(root):
    p=os.path.join(root,d,"trials.jsonl")
    if not os.path.isfile(p): continue
    for line in open(p,encoding="utf-8"):
        t=json.loads(line)
        m=t.get("metrics") or {}
        rows.append((t.get("scenario") or d, m.get("min_gap"), m.get("ttc_min"),
                     m.get("max_decel"), t.get("passed"), d))
rows.sort(key=lambda r: (r[3] is None, r[3]))
print("  %-26s %8s %7s %9s %6s" % ("场景","min_gap","ttc","dec","通过"))
for r in rows:
    print("  %-26s %8s %7s %9s %6s" % (r[0], r[1], r[2], r[3], r[4]))
if rows:
    d=[r[3] for r in rows if r[3] is not None]
    if len(d)>=2:
        print("\n  dec 跨度 %.2f ~ %.2f，差 %.2f（阈值 6.5）" % (min(d), max(d), max(d)-min(d)))
        print("  结论口径：若只有切入时机/时长变、其余不变而 dec 跨度大，说明 6.23 的 4%% 余量是被时机顶上去的，不是车的固有水平。")
PY
