"""OpenAI-compatible brain/critic client (GPT-4o brain, DeepSeek critic).

Drop-in replacement for :class:`QwenClient` — exposes the SAME ``.chat(messages,
tools, temperature)`` contract the LangGraph nodes already use, so the graph code
does not change. Works for any OpenAI-compatible endpoint (OpenAI, DeepSeek,
local vLLM) by passing ``base_url`` + ``model``.

The graph speaks a *generic* message dialect (inherited from the Ollama wrapper):
  * assistant tool-call turn returned by chat():
        {"role":"assistant","content":..,"tool_calls":[{"function":{"name","arguments"}}]}
  * tool result appended by the graph:
        {"role":"tool","tool_name":NAME,"content":JSON}
OpenAI instead needs ``tool_call_id`` on each tool result and an ``id``/``type``
on each tool_call. :meth:`_to_openai` translates the generic list into the
OpenAI schema on every call, pairing tool results to tool_calls POSITIONALLY
(the graph always appends one result per call, in call order), so no ids need to
survive across turns.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI


def _load_env() -> None:
    """Load KEY=VALUE lines from a .env file into os.environ (no dependency), so
    API keys never appear on a command line. Search order: $PPG_AGENT_ENV, the
    cardio_agent dir, then CWD. Existing env vars win."""
    candidates = [os.environ.get("PPG_AGENT_ENV"),
                  os.path.expanduser("~/.cardiologent.env"),
                  os.path.join(os.getcwd(), ".env")]
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break


_load_env()

# Brain default = GPT-4o; critic swaps model/base_url via ctor args.
BRAIN_MODEL = os.environ.get("PPG_AGENT_MODEL", "gpt-4o")


class OpenAIClient:
    def __init__(self, model: str = BRAIN_MODEL, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, timeout: int = 180, max_retries: int = 4):
        self.model = model
        self.max_retries = max_retries
        key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout)

    # ------------------------------------------------------------------ #
    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[dict]] = None,
             temperature: float = 0.2, **_ignored) -> Dict[str, Any]:
        """One assistant turn. Returns a generic message dict:
        ``{"role":"assistant","content":str,"tool_calls":[...]}`` in the same
        shape the graph already consumes (``tc["function"]["name"]`` /
        ``["arguments"]`` as a JSON string)."""
        oai_messages = self._to_openai(messages)
        kwargs: Dict[str, Any] = {"model": self.model, "messages": oai_messages,
                                  "temperature": temperature}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = self._call_with_retry(kwargs)
        msg = resp.choices[0].message
        out: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        return out

    def _call_with_retry(self, kwargs: Dict[str, Any]):
        last = None
        for i in range(self.max_retries):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:  # rate limit / transient
                last = e
                time.sleep(min(2 ** i, 20))
        raise last

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_openai(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Translate the graph's generic dialect into strict OpenAI schema.

        tool_call ids are (re)assigned positionally as ``call_{k}`` and tool
        results are paired to them FIFO — valid because the graph emits exactly
        one tool result per tool_call, in order, before the next assistant turn.
        """
        out: List[Dict[str, Any]] = []
        pending: List[str] = []   # tool_call ids awaiting their tool result
        k = 0
        for m in messages:
            role = m.get("role")
            if role == "tool":
                tcid = pending.pop(0) if pending else f"call_{k}"; k += 1
                out.append({"role": "tool", "tool_call_id": tcid,
                            "content": m.get("content", "") or ""})
            elif role == "assistant" and m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    tcid = f"call_{k}"; k += 1
                    fn = tc.get("function", {})
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    tcs.append({"id": tcid, "type": "function",
                                "function": {"name": fn.get("name"), "arguments": args}})
                    pending.append(tcid)
                out.append({"role": "assistant", "content": m.get("content") or None,
                            "tool_calls": tcs})
            else:
                out.append({"role": role, "content": m.get("content", "") or ""})
        return out

    def is_ready(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception:
            return False


def make_brain():
    """Reasoning brain. Backend by env PPG_AGENT_BACKEND:
      * "ollama" (DEFAULT during system development): local Qwen 2.5-72B via Ollama
        — no API cost, privacy-preserving. Swap to the API only for final performance.
      * "openai": GPT-4o (needs OPENAI_API_KEY)."""
    if os.environ.get("PPG_AGENT_BACKEND", "ollama") == "openai":
        return OpenAIClient(model=os.environ.get("PPG_AGENT_MODEL", "gpt-4o"))
    from .llm_qwen import QwenClient
    return QwenClient(model=os.environ.get("PPG_AGENT_MODEL", "qwen2.5:72b"))


def make_critic():
    """Heterogeneous critic (different model family → catches the brain's blind
    spots). Backend by PPG_CRITIC_BACKEND (defaults to the brain backend):
      * "openai" + DEEPSEEK_API_KEY -> DeepSeek; else GPT-4o.
      * "ollama" -> local Qwen (self-critic during dev; swap a 2nd local model or
        DeepSeek for true heterogeneity later)."""
    backend = os.environ.get("PPG_CRITIC_BACKEND", os.environ.get("PPG_AGENT_BACKEND", "ollama"))
    if backend == "openai":
        ds = os.environ.get("DEEPSEEK_API_KEY")
        if ds:
            return OpenAIClient(model=os.environ.get("PPG_CRITIC_MODEL", "deepseek-chat"),
                                api_key=ds, base_url="https://api.deepseek.com")
        return OpenAIClient(model=os.environ.get("PPG_CRITIC_MODEL", "gpt-4o"))
    from .llm_qwen import QwenClient
    return QwenClient(model=os.environ.get("PPG_CRITIC_MODEL", "qwen2.5:72b"))
