"""Minimal client for any OpenAI-compatible chat endpoint (llama.cpp's llama-server, Ollama, vLLM, OpenAI)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx

BASE_URL = os.environ.get("GRIDWISE_LLM_URL", "http://127.0.0.1:8081/v1")
MODEL = os.environ.get("GRIDWISE_LLM_MODEL", "qwen3-0.6b")
API_KEY = os.environ.get("GRIDWISE_LLM_KEY", "none")


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    tokens_per_second: float = 0.0


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class LLM:
    def __init__(self, base_url: str = BASE_URL, model: str = MODEL, timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {API_KEY}"})

    def _body(self, messages: list[dict], **kw) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": kw.pop("temperature", 0.0),
                "max_tokens": kw.pop("max_tokens", 220),
                # Qwen3 "thinking" adds hundreds of tokens; off for fast, grounded answers
                "chat_template_kwargs": {"enable_thinking": False}}
        body.update({k: v for k, v in kw.items() if v is not None})
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None, **kw) -> Reply:
        t0 = time.time()
        r = self.http.post(f"{self.base_url}/chat/completions", json=self._body(messages, tools=tools, **kw))
        r.raise_for_status()
        d = r.json()
        msg = d["choices"][0]["message"]
        u = d.get("usage") or {}
        secs = time.time() - t0
        tim = d.get("timings") or {}
        return Reply(content=strip_think(msg.get("content") or ""), tool_calls=msg.get("tool_calls") or [],
                     usage=Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), secs,
                                 tim.get("predicted_per_second") or (u.get("completion_tokens", 0) / secs if secs else 0)))

    def stream(self, messages: list[dict], **kw) -> Iterator[str | Usage]:
        """Yields text deltas, then a final Usage."""
        t0 = time.time()
        n = 0
        timings: dict = {}
        prompt_tokens = 0
        with self.http.stream("POST", f"{self.base_url}/chat/completions", json=self._body(messages, stream=True, **kw)) as r:
            r.raise_for_status()
            in_think = False
            for line in r.iter_lines():
                if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                timings = d.get("timings") or timings
                if d.get("usage"):
                    prompt_tokens = d["usage"].get("prompt_tokens", prompt_tokens)
                if not d.get("choices"):
                    continue
                delta = d["choices"][0].get("delta", {}).get("content") or ""
                if "<think>" in delta:
                    in_think = True
                if in_think:
                    if "</think>" in delta:
                        in_think = False
                        delta = delta.split("</think>", 1)[1]
                    else:
                        continue
                if delta:
                    n += 1
                    yield delta
        secs = time.time() - t0
        yield Usage(timings.get("prompt_n", prompt_tokens), timings.get("predicted_n", n), secs, timings.get("predicted_per_second", n / secs if secs else 0))

    def health(self) -> dict:
        try:
            r = self.http.get(self.base_url.rsplit("/v1", 1)[0] + "/health", timeout=3)
            models = self.http.get(f"{self.base_url}/models", timeout=3).json()
            return {"ok": r.status_code == 200, "model": (models.get("data") or [{}])[0].get("id", self.model)}
        except httpx.HTTPError as e:
            return {"ok": False, "error": str(e)}


def strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()
