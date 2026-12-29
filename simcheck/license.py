"""离线授权码：不联网、不回调、不埋点。

设计前提是「卖给人自己用的工具」：
- 客户机器不出网也能验；
- 授权码里带机器绑定和到期日，签在 HMAC 里，改一个字节就废；
- 主密钥只在我们这边，泄露了换密钥重签即可。

格式：SIM1-<base64url(payload)>-<hmac 前 16 位>
payload = {"m": 机器码或 "*", "e": "pro|org", "x": 到期时间戳}
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import platform
import time
import uuid

# 正式发码时应从环境变量注入，仓库里只放占位
SECRET = os.environ.get("SIMCHECK_SECRET", "simcheck-dev-secret-change-me").encode()


def machine_id() -> str:
    """稳定机器码：主机名 + 网卡地址。换机器就要重发码。"""
    raw = f"{platform.node()}|{uuid.getnode()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12].upper()


def _sign(payload: str) -> str:
    return hmac.new(SECRET, payload.encode(), hashlib.sha256).hexdigest()[:16].upper()


def issue(machine: str = "*", edition: str = "pro", days: int = 365) -> str:
    """发一个码。machine="*" 表示不绑机器（机构授权用）。"""
    body = {"m": machine.upper(), "e": edition, "x": int(time.time()) + days * 86400}
    payload = base64.urlsafe_b64encode(
        json.dumps(body, separators=(",", ":")).encode()
    ).decode().rstrip("=")
    return f"SIM1-{payload}-{_sign(payload)}"


def verify(code: str, machine: str | None = None) -> dict:
    """返回 {ok, edition, expires, reason}。不抛异常。"""
    bad = {"ok": False, "edition": "", "expires": 0, "reason": ""}
    if not code:
        return {**bad, "reason": "未提供授权码"}
    parts = code.strip().split("-")
    if len(parts) != 3 or parts[0] != "SIM1":
        return {**bad, "reason": "格式不对"}
    payload, sig = parts[1], parts[2]
    if not hmac.compare_digest(sig.upper(), _sign(payload)):
        return {**bad, "reason": "签名不对"}
    try:
        pad = "=" * (-len(payload) % 4)
        body = json.loads(base64.urlsafe_b64decode(payload + pad))
    except Exception:
        return {**bad, "reason": "内容解析失败"}
    if body.get("x", 0) < time.time():
        return {**bad, "reason": "已过期", "expires": body.get("x", 0)}
    bound = body.get("m", "*")
    if bound != "*":
        mid = (machine or machine_id()).upper()
        if bound != mid:
            return {**bad, "reason": f"绑定机器 {bound}，本机 {mid}"}
    return {"ok": True, "edition": body.get("e", "pro"), "expires": body.get("x", 0), "reason": ""}


def describe(code: str) -> str:
    v = verify(code)
    if not v["ok"]:
        return f"授权无效：{v['reason']}"
    until = time.strftime("%Y-%m-%d", time.localtime(v["expires"]))
    return f"授权有效：{v['edition']}，到 {until}"
