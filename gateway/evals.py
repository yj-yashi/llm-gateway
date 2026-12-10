"""Eval harness: runs a JSONL dataset through the gateway once per provider
and reports accuracy, latency and what the run would have cost on a paid API.

    python -m gateway.evals --url http://localhost:8000 --out evals/report.md
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import httpx

from .store import est_cost


def load_dataset(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def score(answer: str, case: dict) -> bool:
    """Match rules: `regex` wins, else every `contains` string must appear."""
    if "regex" in case:
        return re.search(case["regex"], answer, re.I | re.S) is not None
    return all(s.lower() in answer.lower() for s in case.get("contains", []))


def run_eval(client: httpx.Client, base_url: str, provider: str, dataset: list[dict],
             headers: dict | None = None) -> dict:
    results, lats, cost, correct = [], [], 0.0, 0
    for case in dataset:
        body = {"provider": provider, "temperature": 0,
                "messages": [{"role": "user", "content": case["prompt"]}]}
        t0 = time.perf_counter()
        try:
            r = client.post(f"{base_url}/v1/chat/completions", json=body, headers=headers or {})
            r.raise_for_status()
            d = r.json()
            ans = d["choices"][0]["message"]["content"]
            u = d["usage"]
            cost += est_cost(u["prompt_tokens"], u["completion_tokens"])
            ok = score(ans, case)
        except (httpx.HTTPError, KeyError):
            ans, ok = "", False
        lats.append((time.perf_counter() - t0) * 1000)
        correct += ok
        results.append({"id": case["id"], "ok": ok, "answer": ans[:120]})
    lats_sorted = sorted(lats)
    return {
        "provider": provider, "n": len(dataset), "accuracy": correct / len(dataset),
        "avg_latency_ms": round(statistics.mean(lats), 1),
        "p95_latency_ms": round(lats_sorted[min(len(lats) - 1, int(0.95 * len(lats)))], 1),
        "would_have_cost_usd": round(cost, 6), "results": results}


def to_markdown(reports: list[dict]) -> str:
    lines = ["| Provider | Accuracy | Avg latency (ms) | p95 (ms) | Would-have-cost (USD) |",
             "|---|---|---|---|---|"]
    for r in sorted(reports, key=lambda r: -r["accuracy"]):
        lines.append(f"| {r['provider']} | {r['accuracy']:.0%} ({r['n']} cases) | "
                     f"{r['avg_latency_ms']} | {r['p95_latency_ms']} | {r['would_have_cost_usd']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--dataset", default="evals/dataset.jsonl")
    ap.add_argument("--out", default="evals/report.md")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    with httpx.Client(timeout=60) as c:
        providers = c.get(f"{a.url}/health").json()["providers"]
        data = load_dataset(a.dataset)
        reports = [run_eval(c, a.url, p, data, headers) for p in providers]
    md = to_markdown(reports)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
