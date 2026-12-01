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


def _format_value(value: Any) -> str:
    """Render a value with its class identity so distinct values never collide."""
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}:{value!r}"


def make_cache_key(prefix: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Build a deterministic cache key for function arguments.

    Each value is rendered with its class identity (so ``1``, ``"1"`` and
    ``True`` map to distinct keys) and the argument/keyword-argument counts
    are recorded so that different argument shapes cannot collide.
    """
    parts: list[str] = [prefix, str(len(args))]
    for arg in args:
        parts.append(_format_value(arg))
    parts.append(str(len(kwargs)))
    for k in sorted(kwargs.keys()):
        parts.append(f"{k}={_format_value(kwargs[k])}")
    raw = "|".join(parts)
    if len(raw) > 128:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{prefix}:sha256:{digest}"
    return raw
