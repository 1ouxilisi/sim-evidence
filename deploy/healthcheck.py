"""容器健康检查：GET /healthz，200 且 ok=true 才算健康。

不用 curl：最小镜像里不一定有 curl，少一个依赖少一次安全审批。
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/healthz")
    ap.add_argument("--timeout", type=float, default=2.0)
    args = ap.parse_args()
    try:
        with urllib.request.urlopen(args.url, timeout=args.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return 0 if resp.status == 200 and body.get("ok") else 1
    except Exception as exc:
        print(f"healthcheck failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
