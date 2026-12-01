from __future__ import annotations

import threading
from typing import Any, Iterable

from .backend import Backend, CacheEntry, MemoryBackend
from .eviction import EvictionPolicy, LRUPolicy
from .invalidation import TagIndex
from .serializer import IdentitySerializer, Serializer
from .stats import CacheStats
from .utils import Clock, SystemClock

_MISSING = object()


class Cache:
    """Thread-safe cache with TTL, eviction policies, serialization, and tag invalidation."""

    def __init__(
        self,
        max_size: int | None = None,
        default_ttl: float | None = None,
        backend: Backend | None = None,
        eviction_policy: EvictionPolicy | None = None,
        serializer: Serializer | None = None,
        clock: Clock | None = None,
    ) -> None:
        if max_size is not None and max_size <= 0:
            raise ValueError("max_size must be positive or None")
        if default_ttl is not None and default_ttl <= 0:
            raise ValueError("default_ttl must be positive or None")

        self._max_size = max_size
        self._default_ttl = default_ttl
        self._backend = backend or MemoryBackend()
        self._policy = eviction_policy or LRUPolicy()
        self._serializer = serializer or IdentitySerializer()
        self._clock = clock or SystemClock()
        self._tags = TagIndex()
        self._stats = CacheStats()
        self._lock = threading.RLock()

    @property
    def stats(self) -> CacheStats:
        return self._stats

    def _evict_if_needed(self) -> None:
        if self._max_size is None:
            return
        while self._backend.size() >= self._max_size:
            victim = self._policy.select_victim()
            if victim is None:
                break
            self._backend.delete(victim)
            self._policy.on_delete(victim)
            self._tags.remove_key(victim)
            self._stats.record_eviction()

    def _purge_expired(self, key: str) -> None:
        self._backend.delete(key)
        self._policy.on_delete(key)
        self._tags.remove_key(key)
        self._stats.record_expiration()

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._backend.get(key)
            if entry is None:
                self._stats.record_miss()
                return default

            if entry.is_expired(self._clock.now()):
                self._purge_expired(key)
                self._stats.record_miss()
                return default

            self._policy.on_access(key)
            self._stats.record_hit()
            return self._serializer.loads(entry.value)

    def get_or_missing(self, key: str) -> Any:
        """Internal helper distinguishing cached None from a cache miss."""
        with self._lock:
            entry = self._backend.get(key)
            if entry is None:
                self._stats.record_miss()
                return _MISSING

            if entry.is_expired(self._clock.now()):
                self._purge_expired(key)
                self._stats.record_miss()
                return _MISSING

            self._policy.on_access(key)
            self._stats.record_hit()
            return self._serializer.loads(entry.value)

    def set(
        self,
        key: str,
        value: Any,
        ttl: float | None = None,
        tags: Iterable[str] | None = None,
    ) -> None:
        effective_ttl = self._default_ttl if ttl is None else ttl
        if effective_ttl is not None and effective_ttl <= 0:
            raise ValueError("ttl must be positive")

        with self._lock:
            now = self._clock.now()
            existing = self._backend.get(key)
            if existing is None:
                self._evict_if_needed()
            else:
                # Tags are replaced, not accumulated: drop any stale
                # tag associations from the previous value of this key.
                self._tags.remove_key(key)

            expires_at = (now + effective_ttl) if effective_ttl is not None else None
            stored_val = self._serializer.dumps(value)
            self._backend.set(key, CacheEntry(value=stored_val, expires_at=expires_at, created_at=now))
            self._policy.on_set(key)
            if tags:
                self._tags.add(key, tags)
            self._stats.record_set()

    def delete(self, key: str) -> bool:
        with self._lock:
            removed = self._backend.delete(key)
            self._policy.on_delete(key)
            self._tags.remove_key(key)
            if removed:
                self._stats.record_delete()
            return removed

    def invalidate_tag(self, tag: str) -> int:
        with self._lock:
            keys = self._tags.pop_tag(tag)
            now = self._clock.now()
            count = 0
            for key in keys:
                entry = self._backend.get(key)
                self._backend.delete(key)
                self._policy.on_delete(key)
                self._tags.remove_key(key)
                # Only count entries that were actually live; the tag index
                # can hold stale keys whose entries already expired or were
                # evicted before this tag was invalidated.
                if entry is not None and not entry.is_expired(now):
                    count += 1
            return count

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            matching = [k for k in self._backend.keys() if k.startswith(prefix)]
            count = 0
            now = self._clock.now()
            for key in matching:
                entry = self._backend.get(key)
                self._backend.delete(key)
                self._policy.on_delete(key)
                self._tags.remove_key(key)
                if entry is not None and not entry.is_expired(now):
                    count += 1
            return count

    def clear(self) -> None:
        with self._lock:
            self._backend.clear()
            self._policy.clear()
            self._tags.clear()

    def __len__(self) -> int:
        with self._lock:
            return self._backend.size()

    def __contains__(self, key: str) -> bool:
        with self._lock:
            entry = self._backend.get(key)
            if entry is None:
                return False
            if entry.is_expired(self._clock.now()):
                self._purge_expired(key)
                return False
            return True
