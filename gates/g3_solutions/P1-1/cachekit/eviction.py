from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict


class EvictionPolicy(ABC):
    """Tracks key access patterns and selects eviction victims."""

    @abstractmethod
    def on_access(self, key: str) -> None:
        ...

    @abstractmethod
    def on_set(self, key: str) -> None:
        ...

    @abstractmethod
    def on_delete(self, key: str) -> None:
        ...

    @abstractmethod
    def select_victim(self) -> str | None:
        ...

    @abstractmethod
    def clear(self) -> None:
        ...


class LRUPolicy(EvictionPolicy):
    """Least Recently Used eviction policy."""

    def __init__(self) -> None:
        self._order: OrderedDict[str, None] = OrderedDict()

    def on_access(self, key: str) -> None:
        if key in self._order:
            self._order.move_to_end(key)

    def on_set(self, key: str) -> None:
        self._order[key] = None
        self._order.move_to_end(key)

    def on_delete(self, key: str) -> None:
        self._order.pop(key, None)

    def select_victim(self) -> str | None:
        if not self._order:
            return None
        return next(iter(self._order))

    def clear(self) -> None:
        self._order.clear()


class LFUPolicy(EvictionPolicy):
    """Least Frequently Used eviction policy with LRU tie-breaking."""

    def __init__(self) -> None:
        self._freqs: dict[str, int] = {}
        self._buckets: dict[int, OrderedDict[str, None]] = {}
        self._min_freq: int = 0

    def _recompute_min_freq(self) -> None:
        # The minimum can only be derived from the buckets that still exist;
        # incrementing or deleting keys may empty the current minimum bucket
        # at any frequency, not just frequency 1.
        self._min_freq = min(self._buckets) if self._buckets else 0

    def _increment(self, key: str) -> None:
        freq = self._freqs[key]
        bucket = self._buckets[freq]
        bucket.pop(key, None)
        if not bucket:
            del self._buckets[freq]
            if self._min_freq == freq:
                self._recompute_min_freq()

        new_freq = freq + 1
        self._freqs[key] = new_freq
        if new_freq not in self._buckets:
            self._buckets[new_freq] = OrderedDict()
        self._buckets[new_freq][key] = None

    def on_access(self, key: str) -> None:
        if key in self._freqs:
            self._increment(key)

    def on_set(self, key: str) -> None:
        if key in self._freqs:
            self._increment(key)
            return
        self._freqs[key] = 1
        if 1 not in self._buckets:
            self._buckets[1] = OrderedDict()
        self._buckets[1][key] = None
        self._min_freq = 1

    def on_delete(self, key: str) -> None:
        freq = self._freqs.pop(key, None)
        if freq is None:
            return
        bucket = self._buckets.get(freq)
        if bucket is not None:
            bucket.pop(key, None)
            if not bucket:
                del self._buckets[freq]
                if self._min_freq == freq:
                    self._recompute_min_freq()

    def select_victim(self) -> str | None:
        if not self._freqs:
            return None
        bucket = self._buckets.get(self._min_freq)
        if not bucket:
            return None
        return next(iter(bucket))

    def clear(self) -> None:
        self._freqs.clear()
        self._buckets.clear()
        self._min_freq = 0
