from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict


class TTLCache:
    def __init__(self, max_items: int = 512, ttl_s: float = 600.0):
        self.max_items, self.ttl_s = max_items, ttl_s
        self._d: OrderedDict[str, tuple[float, object]] = OrderedDict()

    @staticmethod
    def key(messages, temperature, max_tokens, provider) -> str:
        raw = json.dumps([messages, temperature, max_tokens, provider], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, k: str):
        item = self._d.get(k)
        if not item:
            return None
        if time.monotonic() - item[0] > self.ttl_s:
            del self._d[k]
            return None
        self._d.move_to_end(k)
        return item[1]

    def set(self, k: str, v) -> None:
        self._d[k] = (time.monotonic(), v)
        self._d.move_to_end(k)
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)
