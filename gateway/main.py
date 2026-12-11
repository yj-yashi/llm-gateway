"""OpenAI-compatible gateway: /v1/chat/completions, /stats, /health."""
from __future__ import annotations

import os
import time
import uuid
from collections import defaultdict

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .cache import TTLCache
from .config import load_providers, mock_enabled
from .providers import MockProvider, OpenAICompatProvider
from .router import AllProvidersFailed, Router
from .store import Store


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    provider: str | None = None  # force a backend (used by the eval harness)


class RateLimiter:
    """Fixed-window per-key limiter."""

    def __init__(self, limit: int, window_s: float = 60.0):
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        hits = [t for t in self._hits[key] if now - t < self.window_s]
        if len(hits) >= self.limit:
            self._hits[key] = hits
            return False
        hits.append(now)
        self._hits[key] = hits
        return True


class DailyCap:
    """Global ceiling on requests per UTC day, so a public demo cannot drain a free quota."""

    def __init__(self, limit: int):
        self.limit = limit
        self._day = None
        self._count = 0

    def check(self) -> bool:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        if day != self._day:
            self._day, self._count = day, 0
        if self._count >= self.limit:
            return False
        self._count += 1
        return True


def client_id(request: Request) -> str:
    """Caller identity for anonymous rate limiting. Behind Render's proxy the real
    address is the first entry of X-Forwarded-For."""
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return "ip:" + fwd.split(",")[0].strip()
    return "ip:" + (request.client.host if request.client else "unknown")


def build_app(providers: list | None = None, store: Store | None = None,
              api_key: str | None = None, rate_limit: int | None = None,
              daily_cap: int | None = None) -> FastAPI:
    if rate_limit is None:
        rate_limit = int(os.getenv("GATEWAY_RATE_LIMIT", "20"))
    if daily_cap is None:
        daily_cap = int(os.getenv("GATEWAY_DAILY_CAP", "500"))
    if providers is None:
        providers = [OpenAICompatProvider(c) for c in load_providers()]
        if mock_enabled():
            providers.append(MockProvider())
    app = FastAPI(title="LLM Gateway", version="0.1.0")
    router = Router(providers)
    cache = TTLCache()
    store = store or Store(os.getenv("GATEWAY_DB", ":memory:"))
    limiter = RateLimiter(rate_limit)
    cap = DailyCap(daily_cap)
    key_required = api_key if api_key is not None else os.getenv("GATEWAY_API_KEY")

    def auth(request: Request, authorization: str | None = Header(default=None)) -> str:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if key_required and token != key_required:
            raise HTTPException(401, "invalid api key")
        # Keyed callers are limited per key; anonymous callers per IP address.
        who = token or client_id(request)
        if not limiter.check(who):
            raise HTTPException(429, "rate limit exceeded")
        if not cap.check():
            raise HTTPException(429, "daily request cap reached, try again tomorrow")
        return who

    @app.get("/health")
    def health():
        return {"status": "ok", "providers": [p.name for p in providers]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, _: str = Depends(auth)):
        msgs = [m.model_dump() for m in req.messages]
        ck = cache.key(msgs, req.temperature, req.max_tokens, req.provider)
        # Only deterministic calls are safe to cache.
        cacheable = req.temperature == 0
        hit = cache.get(ck) if cacheable else None
        if hit:
            store.log(hit.provider, hit.model, 0.0, hit.prompt_tokens,
                      hit.completion_tokens, True, 0, "ok")
            return _response(hit, cached=True)
        try:
            comp, failed = await router.complete(
                msgs, req.temperature, req.max_tokens, req.provider)
        except AllProvidersFailed as e:
            store.log("none", "none", 0.0, 0, 0, False, len(e.errors), "error")
            raise HTTPException(502, {"error": "all providers failed", "details": e.errors})
        store.log(comp.provider, comp.model, comp.latency_ms, comp.prompt_tokens,
                  comp.completion_tokens, False, len(failed), "ok")
        if cacheable:
            cache.set(ck, comp)
        return _response(comp, cached=False, fallbacks=failed)

    @app.get("/stats")
    def stats():
        return store.stats()

    return app


def _response(c, cached: bool, fallbacks: list[str] | None = None) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": c.model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": c.text}}],
        "usage": {"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                  "total_tokens": c.prompt_tokens + c.completion_tokens},
        "gateway": {"provider": c.provider, "cached": cached,
                    "latency_ms": round(c.latency_ms, 2), "fallbacks": fallbacks or []},
    }


app = build_app()
