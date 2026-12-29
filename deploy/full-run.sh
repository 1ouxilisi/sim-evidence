#!/usr/bin/env bash
# 一条命令跑完挂起的真机实验。设计前提：CARLA 服务已在 127.0.0.1:2000 起来。
#
#   bash deploy/full-run.sh
#
# 四步，任一步失败就停在那一步并说清楚，不往下带病跑：
#   1. 轮胎附着标定（三档全力制动 → 反推换算系数）
#   2. 三组敏感性（切入时机 × 时长，各 3 次）
#   3. 基准场景重跑（产生新 run + 新指纹，替代旧证据）
#   4. 复算自检（从落盘帧重推指标，逐字段比对）
#
# 第 4 步是这次加的重点：以前跑完只能"相信报告"，现在跑完当场能验。
# 不带 --keep-frames 的 run 事后再也补不出帧，只能重跑一次——所以这里强制开。
set -uo pipefail

PY="${PY:-python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-2000}"
MAP="${MAP:-Town05}"
SPAWN="${SPAWN:-21}"
OUT="${OUT:-output}"

say() { printf "\n\033[1m== %s ==\033[0m\n" "$*"; }
die() { printf "\033[31m✗ %s\033[0m\n" "$*"; exit 1; }

say "0/4 环境自检"
"$PY" -c "import carla" 2>/dev/null || die "import carla 失败。先确认用的是 3.10 环境（carla wheel 只发 cp310）"
"$PY" -c "import carla; c=carla.Client('$HOST',$PORT); c.set_timeout(5); print('  carla', c.get_client_version(), '->', c.get_server_version())" \
  || die "连不上 $HOST:$PORT。CARLA server 没起，或端口不通"
echo "  代码指纹 $("$PY" -c 'from sim_evidence.evidence import code_fingerprint as f; print(f())')"

say "1/4 轮胎附着标定"
"$PY" deploy/calibrate-friction.py --host "$HOST" --port "$PORT" --map "$MAP" \
      --frictions 0.55,0.70,0.85 --out "$OUT/calib_friction.json" \
  || die "标定取数失败"
"$PY" -m sim_evidence.cli calibrate --samples "$OUT/calib_friction.json" \
  || die "标定计算失败"

say "2/4 三组敏感性（各 3 次重复）"
# 传目录不传单文件：条款引用了别的场景 id，单文件会报 SCENARIO_UNKNOWN
"$PY" -m sim_evidence.cli run --scenarios scenarios/carla_sens \
      --clauses rules/clauses_sensitivity.json --n 1 --repeat 3 \
      --adapter carla --host "$HOST" --port "$PORT" --spawn "$SPAWN" \
      --workers 1 --keep-frames --out "$OUT/carla_sens" \
  || die "敏感性跑批失败"

say "3/4 基准场景重跑（F.4.4 物理目标车 + ADS 在环）"
"$PY" -m sim_evidence.cli run --scenarios scenarios/carla \
      --clauses rules/clauses_f4_case04.json --n 1 --repeat 3 \
      --adapter carla --host "$HOST" --port "$PORT" --spawn "$SPAWN" \
      --ads-host 127.0.0.1 --ads-port 8421 --ads-id reference-idm \
      --workers 1 --keep-frames --out "$OUT/carla_v79" \
  || die "基准重跑失败"

say "4/4 复算自检（从帧重推指标，逐字段比对）"
_SENS="$(ls -d "$OUT"/carla_sens/*/ 2>/dev/null | tail -1)"
_BASE="$(ls -d "$OUT"/carla_v79/*/ 2>/dev/null | tail -1)"
[ -n "$_SENS" ] || die "找不到敏感性 run 目录"
[ -n "$_BASE" ] || die "找不到基准 run 目录"
"$PY" -m sim_evidence.cli recheck "${_SENS%/}" --scenarios scenarios \
  || die "敏感性 run 复算不一致：报告里的数与帧里推出来的对不上，这份证据不能用"
"$PY" -m sim_evidence.cli recheck "${_BASE%/}" --scenarios scenarios \
  || die "基准 run 复算不一致：报告里的数与帧里推出来的对不上，这份证据不能用"

say "完成"
echo "标定结论：$OUT/calib_friction.json → 见上面 cli calibrate 的输出"
echo "敏感性报告：$(ls -d "$OUT"/carla_sens/*/ 2>/dev/null | tail -1)"
echo "基准新 run ：$(ls -d "$OUT"/carla_v76/*/ 2>/dev/null | tail -1)"
echo
echo "接下来要做的手工动作（脚本不代做）："
echo "  - 若标定建议的 scale 与 4.0 差得远，改 sim_evidence/adapters/carla_adapter.py 的 TIRE_FRICTION_SCALE"
echo "  - 用新 run_id 与 新指纹 替换一页纸与两份 README 里的旧值"
echo "  - 重出 PDF：weasyprint GB47025-F4.4-一页纸.html output/GB47025-F4.4-一页纸.pdf"
