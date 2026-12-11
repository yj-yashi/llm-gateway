import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.evals import run_eval, score, load_dataset, to_markdown
from gateway.main import build_app
from gateway.providers import MockProvider
from gateway.router import AllProvidersFailed, Router
from gateway.store import Store

BODY = {"messages": [{"role": "user", "content": "What is the capital of France?"}]}


def client(providers, **kw):
    return TestClient(build_app(providers, Store(), **kw))


def test_basic_completion_shape():
    r = client([MockProvider()]).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    d = r.json()
    assert d["choices"][0]["message"]["content"] == "Paris"
    assert d["usage"]["total_tokens"] > 0


def test_fallback_to_next_provider():
    bad, good = MockProvider(fail=True), MockProvider()
    bad.name = "bad"
    c = client([bad, good])
    d = c.post("/v1/chat/completions", json=BODY).json()
    assert d["gateway"]["provider"] == "mock"
    assert d["gateway"]["fallbacks"] == ["bad: simulated outage"]


def test_all_fail_returns_502():
    c = client([MockProvider(fail=True)])
    r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 502


def test_cache_hit_skips_provider():
    p = MockProvider()
    c = client([p])
    c.post("/v1/chat/completions", json=BODY)
    d = c.post("/v1/chat/completions", json=BODY).json()
    assert d["gateway"]["cached"] is True
    assert p.calls == 1


def test_nonzero_temperature_not_cached():
    p = MockProvider()
    c = client([p])
    b = {**BODY, "temperature": 0.7}
    c.post("/v1/chat/completions", json=b)
    c.post("/v1/chat/completions", json=b)
    assert p.calls == 2


def test_auth_and_rate_limit():
    c = client([MockProvider()], api_key="secret", rate_limit=2)
    assert c.post("/v1/chat/completions", json=BODY).status_code == 401
    h = {"Authorization": "Bearer secret"}
    assert c.post("/v1/chat/completions", json=BODY, headers=h).status_code == 200
    assert c.post("/v1/chat/completions", json=BODY, headers=h).status_code == 200
    assert c.post("/v1/chat/completions", json=BODY, headers=h).status_code == 429


def test_forced_provider_and_unknown_provider():
    c = client([MockProvider()])
    assert c.post("/v1/chat/completions", json={**BODY, "provider": "mock"}).status_code == 200
    assert c.post("/v1/chat/completions", json={**BODY, "provider": "nope"}).status_code == 502


def test_circuit_breaker_opens_then_skips():
    import asyncio
    bad = MockProvider(fail=True)
    bad.name = "bad"
    r = Router([bad, MockProvider()], fail_threshold=2, cooldown_s=60)
    msgs = [{"role": "user", "content": "hi"}]
    for _ in range(3):
        asyncio.run(r.complete(msgs))
    assert bad.calls == 2  # third request skipped the open breaker


def test_stats_endpoint():
    c = client([MockProvider()])
    c.post("/v1/chat/completions", json=BODY)
    s = c.get("/stats").json()
    assert s["total_requests"] == 1
    assert "mock" in s["providers"]


def test_score_rules():
    assert score("It is Paris.", {"contains": ["paris"]})
    assert not score("Lyon", {"contains": ["paris"]})
    assert score("the answer is 4", {"regex": r"\b4\b"})


def test_eval_harness_end_to_end():
    app = build_app([MockProvider()], Store())
    with TestClient(app) as tc:
        data = load_dataset("evals/dataset.jsonl")[:5]  # the mock only knows the first 5 facts
        rep = run_eval(tc, "", "mock", data)
    assert rep["accuracy"] == 1.0
    assert "mock" in to_markdown([rep])


def test_anonymous_limit_is_per_ip():
    c = client([MockProvider()], rate_limit=1, daily_cap=100)
    a = {"x-forwarded-for": "1.1.1.1"}
    b = {"x-forwarded-for": "2.2.2.2"}
    assert c.post("/v1/chat/completions", json=BODY, headers=a).status_code == 200
    assert c.post("/v1/chat/completions", json=BODY, headers=a).status_code == 429
    # A different visitor is not affected by the first one's limit.
    assert c.post("/v1/chat/completions", json=BODY, headers=b).status_code == 200


def test_daily_cap_is_global_across_visitors():
    c = client([MockProvider()], rate_limit=100, daily_cap=2)
    for ip in ("1.1.1.1", "2.2.2.2"):
        assert c.post("/v1/chat/completions", json=BODY, headers={"x-forwarded-for": ip}).status_code == 200
    r = c.post("/v1/chat/completions", json=BODY, headers={"x-forwarded-for": "3.3.3.3"})
    assert r.status_code == 429 and "daily" in r.text


def test_daily_cap_resets_on_a_new_day(monkeypatch):
    from gateway import main as m
    cap = m.DailyCap(1)
    assert cap.check() and not cap.check()
    cap._day = "1999-01-01"  # pretend the stored day is old
    assert cap.check()


def test_client_id_prefers_forwarded_header():
    from types import SimpleNamespace
    from gateway.main import client_id
    req = SimpleNamespace(headers={"x-forwarded-for": "9.9.9.9, 10.0.0.1"}, client=SimpleNamespace(host="10.0.0.1"))
    assert client_id(req) == "ip:9.9.9.9"
    req2 = SimpleNamespace(headers={}, client=SimpleNamespace(host="5.5.5.5"))
    assert client_id(req2) == "ip:5.5.5.5"
