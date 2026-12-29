"""LLM 后端抽象。

支持三种：
- openai:  任何 OpenAI 兼容端点（含本地 vLLM / one-api / deepseek / 豆包方舟兼容层）
- ollama:  本地 Ollama
- replay:  不调用模型，读既有的抽取结果 JSON（离线复跑、CI、审计用）

设计前提：抽取层可换，判定层不可换。判定永远是规则，模型只负责「读文本」。
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class Backend(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


@dataclass
class OpenAICompat:
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.0
    timeout: int = 120
    name: str = "openai"

    def complete(self, system: str, user: str) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


@dataclass
class Ollama:
    model: str
    host: str = "http://127.0.0.1:11434"
    name: str = "ollama"

    def complete(self, system: str, user: str) -> str:
        url = self.host.rstrip("/") + "/api/chat"
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["message"]["content"]


class Replay:
    """离线复跑：直接返回预先落盘的模型原始输出。

    这是审计链的一环——别人不信任你的模型没关心，但他可以拿同一份
    模型输出重跑判定，验证结论是否一致。
    """

    name = "replay"

    def __init__(self, raw_path: str):
        self.raw_path = raw_path
        self._calls = 0

    def complete(self, system: str, user: str) -> str:
        self._calls += 1
        data = json.loads(open(self.raw_path, encoding="utf-8").read())
        # replay 文件按调用顺序存 N 段原始输出
        outs = data.get("raw_outputs", [])
        if self._calls - 1 >= len(outs):
            raise RuntimeError(f"replay 文件只有 {len(outs)} 段输出，第 {self._calls} 次调用无内容")
        return outs[self._calls - 1]


def get_backend(spec: str) -> Backend:
    """spec 形如：openai:<base_url>:<model> / ollama:<model> / replay:<path>"""
    if spec.startswith("replay:"):
        return Replay(spec.split(":", 1)[1])
    if spec.startswith("ollama:"):
        return Ollama(model=spec.split(":", 1)[1])
    if spec.startswith("openai:"):
        _, base, model = spec.split(":", 2)
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ARK_API_KEY") or ""
        if not key:
            raise RuntimeError("openai 后端需要 OPENAI_API_KEY / ARK_API_KEY 环境变量")
        return OpenAICompat(base_url=base, api_key=key, model=model)
    raise ValueError(f"未知后端：{spec}")


def extract_json(text: str) -> str:
    """从模型回复里抠出 JSON 块，容忍 ```json 围栏和前后废话。"""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for p in parts:
            p2 = p.strip()
            if p2.startswith("json"):
                p2 = p2[4:].strip()
            if p2.startswith("{") or p2.startswith("["):
                return p2
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("回复中找不到 JSON")
    end = max(t.rfind("}"), t.rfind("]"))
    return t[start: end + 1]
