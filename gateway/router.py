"""Fallback routing with a simple circuit breaker."""
from __future__ import annotations

import time

from .providers import Completion, ProviderError


class AllProvidersFailed(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class Router:
    def __init__(self, providers: list, fail_threshold: int = 3, cooldown_s: float = 30.0):
        self.providers = providers
        self.fail_threshold = fail_threshold
        self.cooldown_s = cooldown_s
        self._fails: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def _available(self, p) -> bool:
        return time.monotonic() >= self._open_until.get(p.name, 0.0)

    def _record(self, name: str, ok: bool) -> None:
        if ok:
            self._fails[name] = 0
            return
        self._fails[name] = self._fails.get(name, 0) + 1
        if self._fails[name] >= self.fail_threshold:
            # Open the breaker so a dead provider is skipped instead of retried.
            self._open_until[name] = time.monotonic() + self.cooldown_s
            self._fails[name] = 0

    def get(self, name: str):
        return next((p for p in self.providers if p.name == name), None)

    async def complete(self, messages, temperature=0.0, max_tokens=None,
                       only: str | None = None) -> tuple[Completion, list[str]]:
        """Returns the completion and the list of providers that failed first."""
        candidates = [self.get(only)] if only else self.providers
        if only and candidates[0] is None:
            raise AllProvidersFailed([f"unknown provider {only!r}"])
        errors: list[str] = []
        for p in candidates:
            if not self._available(p):
                errors.append(f"{p.name}: circuit open")
                continue
            try:
                c = await p.complete(messages, temperature, max_tokens)
                self._record(p.name, True)
                return c, errors
            except ProviderError as e:
                self._record(p.name, False)
                errors.append(str(e))
        raise AllProvidersFailed(errors)
