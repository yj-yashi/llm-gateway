# LLM Gateway + Eval Harness

An OpenAI-compatible gateway that sits in front of free LLM providers (Ollama, Groq, Gemini, OpenRouter). It routes with automatic fallback, caches, rate-limits, logs every call, and ships with an eval harness that compares the providers on your own test set.

**Live demo:** [llm-gateway-ot13.onrender.com](https://llm-gateway-ot13.onrender.com/health) (free instance, so the first request after idle can take about a minute). The hosted demo currently runs on the built-in mock provider, since no provider keys are set. Add `GEMINI_API_KEY` or `GROQ_API_KEY` in Render to route real models.

Everything runs on free tiers or locally, and with no keys at all it falls back to a built-in mock provider so the demo and CI still work.

```
client ──> /v1/chat/completions ──> auth + rate limit ──> cache ──> router ──> provider 1
                                                                       │  (fallback on error, circuit breaker)
                                                                       └─────> provider 2 ... mock
                                         every call ──> SQLite log ──> /stats
eval harness ──> forces each provider in turn ──> accuracy, latency, would-have-cost report
```

## Features

| Feature | Detail |
|---|---|
| OpenAI-compatible API | Point any OpenAI SDK at `http://host/v1`. |
| Fallback routing | Providers are tried in priority order. Failures are reported in the response. |
| Circuit breaker | 3 straight failures open the breaker for 30 s so a dead provider is skipped. |
| Cache | Deterministic calls (`temperature: 0`) are cached with a TTL and an LRU limit. |
| Auth and rate limits | Optional bearer key via `GATEWAY_API_KEY`. Limits are per key, or per IP address for anonymous callers (`GATEWAY_RATE_LIMIT`, default 20 a minute), plus a global daily cap (`GATEWAY_DAILY_CAP`, default 500) so a public demo cannot drain a free quota. |
| Request log and `/stats` | Latency avg and p95, tokens and cache hits per provider, errors, fallbacks. |
| Cost view | Free providers cost $0, so `/stats` shows a *would-have-cost* figure from small-model list prices. |
| Eval harness | Runs a JSONL dataset against every provider and writes a markdown comparison. |

## Quick start

```bash
pip install -r requirements-dev.txt
pytest -q
uvicorn gateway.main:app --port 8000
```

Enable providers with environment variables. Priority order is Ollama, Groq, Gemini, OpenRouter, then mock.

```bash
export OLLAMA_MODEL=llama3.2          # local, no key (needs `ollama serve`)
export GROQ_API_KEY=...               # free tier
export GEMINI_API_KEY=...             # free tier
export OPENROUTER_API_KEY=...         # models with the :free suffix
```

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}]}'
curl localhost:8000/stats
```

## Run the evals

```bash
python -m gateway.evals --url http://localhost:8000 --dataset evals/dataset.jsonl --out evals/report.md
```

The bundled dataset has 5 smoke-test questions. Replace it with your own cases (`id`, `prompt`, then `contains` or `regex`). With real keys set, the report compares the providers side by side. Free-tier limits change, so keep datasets small and rely on the cache when re-running.

## Results from the live deployment

Run on 2026-12-11 against the hosted gateway with Gemini (`gemini-3.5-flash-lite`, free tier), using the 15-case set in `evals/dataset.jsonl`, `temperature: 0`.

| Provider | Correct | Median latency | Avg latency | Max latency | Would-have-cost |
|---|---|---|---|---|---|
| gemini | 14 of 15 (93%) | 933 ms | 2.7 s | 8.3 s | $0.00005 |

The one miss was not a wrong answer: Gemini did not respond within the gateway's 30 s timeout on the `logic-1` case, and because the eval forces a single provider there was no fallback to switch to. In normal use the router would have moved on to the next provider. Latencies include a cold free-tier instance on the first calls. This is one provider on a small set, so treat it as a smoke test, not a benchmark. Add a second provider key (Groq or OpenRouter) to get the side-by-side comparison the harness is built for.

## Design notes

- **One client for every provider.** Ollama, Groq, Gemini and OpenRouter all expose the OpenAI chat-completions protocol, so adding a provider is a few lines of config.
- **Failure handling is tested.** Tests cover fallback, all-providers-down (502), cache bypass at nonzero temperature, auth, rate limiting, the circuit breaker and the eval harness end to end.
- **Known limits:** no streaming yet, the cache and rate limiter are in-process (use Redis to scale past one instance), and token counts fall back to a 4-characters-per-token estimate when a provider omits usage.

## Deploy (free)

Render: push the repo, create a Blueprint from `render.yaml`, then set `GEMINI_API_KEY` and `GROQ_API_KEY` in the dashboard. The free plan sleeps when idle and cannot run Ollama, so the hosted demo uses the hosted providers. Docker: `docker build -t gateway . && docker run -p 8000:8000 gateway`.
