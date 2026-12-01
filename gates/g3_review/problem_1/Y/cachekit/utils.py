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


def _escape(text: str) -> str:
    """Escape the structural characters so encoded values cannot fake the key layout."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("=", "\\=")


def _encode_arg(value: Any) -> str:
    """Encode a single argument with a type tag so distinct values never collide.

    ``str()`` alone is ambiguous: ``str(1) == str("1") == "1"`` and
    ``str(True) == str("True") == "True"``. Each type gets a distinct prefix
    and ``bool`` is matched before ``int`` (it is an ``int`` subclass).
    """
    if value is True:
        return "b:True"
    if value is False:
        return "b:False"
    if value is None:
        return "n:None"
    if isinstance(value, int):
        return f"i:{value}"
    if isinstance(value, float):
        return f"f:{value!r}"
    if isinstance(value, str):
        return f"s:{_escape(value)}"
    if isinstance(value, bytes):
        return f"y:{value.hex()}"
    return f"o:{_escape(repr(value))}"


def make_cache_key(prefix: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Build a deterministic cache key for function arguments."""
    parts: list[str] = [_escape(prefix)]
    parts.extend(_encode_arg(arg) for arg in args)
    for k in sorted(kwargs.keys()):
        parts.append(f"{_encode_arg(k)}={_encode_arg(kwargs[k])}")
    raw = "|".join(parts)
    if len(raw) > 128:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{prefix}:sha256:{digest}"
    return raw
