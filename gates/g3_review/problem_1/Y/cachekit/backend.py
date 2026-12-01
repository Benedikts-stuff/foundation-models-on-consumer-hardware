from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class CacheEntry:
    value: Any
    expires_at: float | None = None
    created_at: float = 0.0

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


class Backend(ABC):
    """Abstract storage backend for cache entries."""

    @abstractmethod
    def get(self, key: str) -> CacheEntry | None:
        ...

    @abstractmethod
    def set(self, key: str, entry: CacheEntry) -> None:
        ...

    @abstractmethod
    def delete(self, key: str) -> bool:
        ...

    @abstractmethod
    def keys(self) -> Iterator[str]:
        ...

    @abstractmethod
    def clear(self) -> None:
        ...

    @abstractmethod
    def size(self) -> int:
        ...


class MemoryBackend(Backend):
    """Simple dictionary-backed storage."""

    def __init__(self) -> None:
        self._store: dict[str, CacheEntry] = {}

    def get(self, key: str) -> CacheEntry | None:
        return self._store.get(key)

    def set(self, key: str, entry: CacheEntry) -> None:
        self._store[key] = entry

    def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def keys(self) -> Iterator[str]:
        return iter(list(self._store.keys()))

    def clear(self) -> None:
        self._store.clear()

    def size(self) -> int:
        return len(self._store)


class NamespacedBackend(Backend):
    """Wraps another backend and prefixes all keys with a namespace."""

    def __init__(self, backend: Backend, namespace: str, separator: str = ":") -> None:
        self._backend = backend
        self._prefix = f"{namespace}{separator}"

    def _qualify(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str) -> CacheEntry | None:
        return self._backend.get(self._qualify(key))

    def set(self, key: str, entry: CacheEntry) -> None:
        self._backend.set(self._qualify(key), entry)

    def delete(self, key: str) -> bool:
        return self._backend.delete(self._qualify(key))

    def keys(self) -> Iterator[str]:
        prefix_len = len(self._prefix)
        for full_key in self._backend.keys():
            if full_key.startswith(self._prefix):
                yield full_key[prefix_len:]

    def clear(self) -> None:
        for key in list(self.keys()):
            self.delete(key)

    def size(self) -> int:
        return sum(1 for _ in self.keys())
