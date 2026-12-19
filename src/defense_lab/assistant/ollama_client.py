"""Model backend: a local Ollama server (https://ollama.com), no extra dependency."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_MODEL = os.environ.get("DEFENSE_LAB_MODEL", "qwen2.5:7b")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
                 timeout: float = 300.0) -> None:
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        body = json.dumps({"model": self.model, "messages": messages, "tools": tools,
                           "stream": False, "options": {"temperature": 0}}).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host} ({exc.reason}). Is it running, and did you "
                f"run `ollama pull {self.model}`?"
            ) from exc
        return parse_reply(data)


def parse_reply(data: dict) -> dict:
    msg = data.get("message", {})
    calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})}
             for c in msg.get("tool_calls") or []]
    return {"content": msg.get("content", ""), "tool_calls": calls}
