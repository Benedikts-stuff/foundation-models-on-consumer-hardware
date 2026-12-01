from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Any


class Clock(ABC):
    """Abstract clock for deterministic TTL testing."""

    @abstractmethod
    def now(self) -> float:
        ...


class SystemClock(Clock):
    """Wall-clock time using time.monotonic()."""

    def now(self) -> float:
        return time.monotonic()


class ManualClock(Clock):
    """Controllable clock for deterministic tests."""

    def __init__(self, initial: float = 0.0) -> None:
        self._now = float(initial)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("Cannot advance clock backwards")
        self._now += seconds


def make_cache_key(prefix: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Build a deterministic cache key for function arguments."""
    parts: list[str] = [prefix]
    for arg in args:
        parts.append(str(arg))
    for k in sorted(kwargs.keys()):
        parts.append(f"{k}={kwargs[k]}")
    raw = "|".join(parts)
    if len(raw) > 128:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{prefix}:sha256:{digest}"
    return raw
