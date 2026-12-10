from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from .config import ProviderConfig


class ProviderError(Exception):
    def __init__(self, provider: str, message: str, status: int | None = None):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status


@dataclass
class Completion:
    provider: str
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class OpenAICompatProvider:
    """Calls any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        self.cfg = cfg
        self.name = cfg.name
        self._client = client or httpx.AsyncClient(timeout=30)

    async def complete(self, messages: list[dict], temperature: float = 0.0,
                       max_tokens: int | None = None) -> Completion:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        body: dict = {"model": self.cfg.model, "messages": messages,
                      "temperature": temperature}
        if max_tokens:
            body["max_tokens"] = max_tokens
        start = time.perf_counter()
        try:
            r = await self._client.post(
                f"{self.cfg.base_url}/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as e:
            raise ProviderError(self.name, f"network error: {e!r}") from e
        latency = (time.perf_counter() - start) * 1000
        if r.status_code != 200:
            raise ProviderError(self.name, f"HTTP {r.status_code}", r.status_code)
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(self.name, "malformed response") from e
        usage = data.get("usage") or {}
        return Completion(
            self.name, self.cfg.model, text,
            usage.get("prompt_tokens") or _approx_tokens(" ".join(m["content"] for m in messages)),
            usage.get("completion_tokens") or _approx_tokens(text), latency)


class MockProvider:
    """Deterministic offline provider: answers a few facts, echoes otherwise.
    Lets the demo, tests and CI run without any API key."""

    name = "mock"
    FACTS = {
        "capital of france": "Paris",
        "capital of japan": "Tokyo",
        "2 + 2": "4",
        "largest planet": "Jupiter",
        "chemical symbol for gold": "Au",
    }

    def __init__(self, fail: bool = False, delay: float = 0.0):
        self.fail = fail
        self.delay = delay
        self.calls = 0
        self.cfg = ProviderConfig("mock", "", None, "mock-1")

    async def complete(self, messages, temperature=0.0, max_tokens=None) -> Completion:
        self.calls += 1
        start = time.perf_counter()
        if self.delay:
            import asyncio
            await asyncio.sleep(self.delay)
        if self.fail:
            raise ProviderError(self.name, "simulated outage", 503)
        prompt = messages[-1]["content"].lower()
        text = next((v for k, v in self.FACTS.items() if k in prompt),
                    f"mock reply to: {messages[-1]['content'][:60]}")
        return Completion(
            self.name, "mock-1", text,
            _approx_tokens(" ".join(m["content"] for m in messages)),
            _approx_tokens(text), (time.perf_counter() - start) * 1000)
