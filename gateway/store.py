"""SQLite request log, plus the aggregate queries behind /stats."""
from __future__ import annotations

import sqlite3
import threading
import time

from .config import REFERENCE_PRICE

SCHEMA = """CREATE TABLE IF NOT EXISTS requests(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, provider TEXT, model TEXT,
  latency_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
  cached INTEGER, fallbacks INTEGER, status TEXT)"""


def est_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * REFERENCE_PRICE[0] + completion_tokens * REFERENCE_PRICE[1]) / 1e6


class Store:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute(SCHEMA)

    def log(self, provider, model, latency_ms, pt, ct, cached, fallbacks, status):
        with self._lock:
            self._db.execute(
                "INSERT INTO requests(ts,provider,model,latency_ms,prompt_tokens,"
                "completion_tokens,cached,fallbacks,status) VALUES(?,?,?,?,?,?,?,?,?)",
                (time.time(), provider, model, latency_ms, pt, ct, int(cached), fallbacks, status))
            self._db.commit()

    def stats(self) -> dict:
        with self._lock:
            rows = self._db.execute(
                "SELECT provider,latency_ms,prompt_tokens,completion_tokens,cached,"
                "fallbacks,status FROM requests").fetchall()
        total = len(rows)
        ok = [r for r in rows if r[6] == "ok"]
        by: dict[str, dict] = {}
        for prov, lat, pt, ct, cached, fb, st in ok:
            d = by.setdefault(prov, {"requests": 0, "lat": [], "tokens": 0, "cost": 0.0})
            d["requests"] += 1
            d["lat"].append(lat)
            d["tokens"] += pt + ct
            d["cost"] += est_cost(pt, ct)
        providers = {}
        for k, d in by.items():
            lat = sorted(d["lat"])
            providers[k] = {
                "requests": d["requests"], "tokens": d["tokens"],
                "avg_latency_ms": round(sum(lat) / len(lat), 2),
                "p95_latency_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
                "would_have_cost_usd": round(d["cost"], 6)}
        return {
            "total_requests": total,
            "errors": total - len(ok),
            "cache_hits": sum(r[4] for r in ok),
            "fallback_events": sum(r[5] for r in rows),
            "providers": providers,
            "actual_cost_usd": 0.0}
