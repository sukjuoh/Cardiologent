"""Qwen3-30B brain, served locally via Ollama.

Thin wrapper over Ollama's native ``/api/chat`` endpoint (which supports
tool calling). No extra Python dependency beyond ``requests`` is required.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("PPG_AGENT_MODEL", "qwen3:30b")


class QwenClient:
    def __init__(self, model: str = MODEL, host: str = OLLAMA_HOST, timeout: int = 600):
        self.model = model
        self.host = host.rstrip("/")
        if not self.host.startswith("http"):   # OLLAMA_HOST may be "127.0.0.1:11434" (ollama CLI form)
            self.host = "http://" + self.host
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[dict]] = None,
        temperature: float = 0.2,
        no_think: bool = True,
    ) -> Dict[str, Any]:
        """One assistant turn. Returns Ollama's ``message`` object.

        The returned message may contain ``tool_calls`` (a list) instead of, or
        in addition to, ``content`` -- the caller drives the agent loop.

        ``no_think=True`` injects Qwen3's ``/no_think`` directive so the model
        returns a clean answer instead of leaking chain-of-thought into
        ``content`` (the ``think`` API flag is not honoured by this Ollama build).
        """
        if no_think and "qwen3" in self.model.lower():  # qwen2.5 has no thinking mode
            messages = self._inject_no_think(messages)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = tools

        resp = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]

    @staticmethod
    def _inject_no_think(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        msgs = [dict(m) for m in messages]
        for m in msgs:  # prefer the system message
            if m.get("role") == "system" and "/no_think" not in (m.get("content") or ""):
                m["content"] = "/no_think\n" + m["content"]
                return msgs
        for m in msgs:  # else the first user message
            if m.get("role") == "user":
                if "/no_think" not in (m.get("content") or ""):
                    m["content"] = "/no_think\n" + m["content"]
                return msgs
        return msgs

    def is_ready(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            names = {m["name"] for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except requests.RequestException:
            return False
