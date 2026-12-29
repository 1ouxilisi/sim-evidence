#!/bin/sh
# 容器入口：一个镜像，四种用法。没有子命令时按 review 起审阅台。
set -eu

DATA_DIR="${SIM_EVIDENCE_DATA:-/data}"
OUT_DIR="${DATA_DIR}/output"
PORT="${PORT:-8080}"

mkdir -p "$OUT_DIR"

case "${1:-review}" in
  run)
    shift
    exec python3 -m sim_evidence.cli run --out "$OUT_DIR" "$@"
    ;;
  verify)
    shift
    # 参数是 run_id 或输出目录；只允许在数据卷内，避免误传宿主机路径
    target="${1:-}"
    [ -n "$target" ] || { echo "用法：verify <run_id>" >&2; exit 2; }
    shift || true
    exec python3 -m sim_evidence.cli verify "${OUT_DIR}/${target}" "$@"
    ;;
  explain)
    shift
    target="${1:-}"
    [ -n "$target" ] || { echo "用法：explain <run_id>" >&2; exit 2; }
    shift || true
    exec python3 -m sim_evidence.cli explain "${OUT_DIR}/${target}" "$@"
    ;;
  clause)
    shift
    exec python3 -m sim_evidence.cli clause "$@" --clauses /opt/sim-evidence/rules/clauses.json \
         --scenarios /opt/sim-evidence/scenarios
    ;;
  selfcheck)
    # 不写数据卷：条款校核 + 参数敏感性自检 + 一次最小跑批（落临时目录，跑完删）
    python3 -m sim_evidence.cli clause validate --clauses rules/clauses.json --scenarios scenarios
    python3 -m sim_evidence.cli audit --scenarios scenarios
    tmp="$(mktemp -d)"
    python3 -m sim_evidence.cli run --n 1 --workers 1 --out "$tmp" >/dev/null
    run_id="$(ls "$tmp" | head -1)"
    python3 -m sim_evidence.cli verify "$tmp/$run_id" | grep -q '"reproducible": true'
    rm -rf "$tmp"
    echo "selfcheck ok"
    ;;
  review)
    shift || true
    if [ -z "${SIM_EVIDENCE_TOKEN:-}" ]; then
      echo "警告：未设置 SIM_EVIDENCE_TOKEN，审阅台仅监听 127.0.0.1（容器外访问不到）。" >&2
      exec python3 deploy/review_server.py --output "$OUT_DIR" --host 127.0.0.1 --port "$PORT" "$@"
    fi
    exec python3 deploy/review_server.py --output "$OUT_DIR" --host 0.0.0.0 --port "$PORT" "$@"
    ;;
  shell)
    exec /bin/sh
    ;;
  *)
    exec "$@"
    ;;
esac
