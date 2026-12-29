#!/bin/sh
# 离线交付：联网机器上打包，内网机器上载入。车厂内网通常不允许镜像仓库直连。
#
#   联网机器：  ./deploy/offline-install.sh save
#   内网机器：  ./deploy/offline-install.sh load
#
# 产物：sim-evidence-<版本>.tar.gz + .sha256。校验和是为了防止 U 盘搬运途中损坏——
# 镜像坏了不会报错，只会在评审当天起不来。
set -eu

VERSION="$(python3 -c "import re,sys;print(re.search(r'VERSION = \"([^\"]+)\"', open('sim_evidence/evidence.py').read()).group(1))" 2>/dev/null || echo dev)"
IMAGE="sim-evidence:${VERSION}"
TARBALL="sim-evidence-${VERSION}.tar.gz"

case "${1:-}" in
  save)
    echo "构建 $IMAGE …"
    docker build -t "$IMAGE" .
    echo "自检镜像 …"
    docker run --rm "$IMAGE" selfcheck
    echo "导出 $TARBALL …"
    docker save "$IMAGE" | gzip -9 > "$TARBALL"
    sha256sum "$TARBALL" > "$TARBALL.sha256"
    echo "完成：$TARBALL（$(du -h "$TARBALL" | cut -f1)）"
    echo "把 $TARBALL 与 $TARBALL.sha256 一起拷进内网。"
    ;;
  load)
    [ -f "$TARBALL" ] || { echo "找不到 $TARBALL" >&2; exit 2; }
    echo "校验文件完整性 …"
    sha256sum -c "$TARBALL.sha256"
    echo "载入镜像 …"
    gunzip -c "$TARBALL" | docker load
    echo "自检 …"
    docker run --rm "$IMAGE" selfcheck
    echo "完成。启动：docker compose up -d（先复制 deploy/config.env.example 为 .env 并改 token）"
    ;;
  *)
    echo "用法：$0 save|load" >&2
    exit 2
    ;;
esac
